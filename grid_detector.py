# -*- coding: utf-8 -*-
"""
格線交點偵測核心模組
--------------------------------
針對「暗背景 + 亮格線」的方格影像，偵測所有橫線與縱線的交接點。
使用形態學方法分別萃取橫線與縱線，取交集後找出各交點的中心座標，
可容忍格線輕微變形（非完全直線）。

主要函式：
    load_image(path)                     讀取影像 (支援中文路徑、BMP)
    detect_intersections(img, params)    偵測交點，回傳結果 dict
"""

import cv2
import numpy as np


# 預設參數（可由 GUI 調整）
DEFAULT_PARAMS = {
    "thresh_k": 2.5,        # 二值化門檻 = mean + k*std，k 越大越嚴格
    "line_ratio": 90,       # 線段萃取核心長度 = 影像尺寸 / line_ratio
    "min_area": 30,         # 交點區塊最小面積（過濾雜訊）
    "merge_dist": 15,       # 交點合併/膨脹半徑
    "row_tol_ratio": 0.4,   # 列分群容忍度 = 平均列間距 * 此比例
    "complete_grid": True,  # 是否補全格線陣列中漏偵的節點（如邊角）
}


def load_image(path):
    """讀取灰階影像，支援中文路徑與 BMP。失敗回傳 None。"""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        return img
    except Exception:
        return None


def detect_intersections(img, params=None):
    """
    偵測格線交點。

    參數:
        img    : 灰階 numpy 影像 (H, W)
        params : dict，見 DEFAULT_PARAMS

    回傳 dict:
        points       : list[(x, y)]  交點座標（原始解析度、浮點）
        rows, cols   : 交點所在的列/欄索引（與 points 對應）
        n_rows,n_cols: 推估的列數與欄數
        horiz, vert  : 橫線 / 縱線遮罩 (uint8)
        binary       : 二值化影像
        threshold    : 實際使用的門檻值
    """
    if params is None:
        params = DEFAULT_PARAMS
    p = {**DEFAULT_PARAMS, **params}

    h, w = img.shape[:2]

    # --- 1. 平滑 + 二值化（亮線提取）---
    blur = cv2.GaussianBlur(img, (0, 0), 1.0)
    thr = float(img.mean() + p["thresh_k"] * img.std())
    thr = min(max(thr, 1), 254)
    _, bw = cv2.threshold(blur, thr, 255, cv2.THRESH_BINARY)

    # --- 2. 邊界補值：避免最外圈格線因核心長度不足而漏偵 ---
    pad = max(h, w) // p["line_ratio"]
    bw_pad = cv2.copyMakeBorder(bw, pad, pad, pad, pad,
                                cv2.BORDER_CONSTANT, value=0)

    # --- 3. 形態學萃取橫線與縱線 ---
    hlen = max(20, w // p["line_ratio"])
    vlen = max(20, h // p["line_ratio"])
    hker = cv2.getStructuringElement(cv2.MORPH_RECT, (hlen, 1))
    vker = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vlen))
    horiz_pad = cv2.morphologyEx(bw_pad, cv2.MORPH_OPEN, hker)
    vert_pad = cv2.morphologyEx(bw_pad, cv2.MORPH_OPEN, vker)

    # --- 4. 取交集 → 交點區塊 ---
    # 先各自略微加粗（橫線加厚縱向、縱線加厚橫向），
    # 讓「L 形」角落與「T 形」邊界交點也能產生足夠重疊，避免漏偵四角。
    t = max(3, p["merge_dist"])
    horiz_t = cv2.dilate(horiz_pad, cv2.getStructuringElement(cv2.MORPH_RECT, (1, t)))
    vert_t = cv2.dilate(vert_pad, cv2.getStructuringElement(cv2.MORPH_RECT, (t, 1)))
    inter = cv2.bitwise_and(horiz_t, vert_t)
    r = max(3, p["merge_dist"])
    inter = cv2.dilate(inter, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(inter, connectivity=8)
    points = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < p["min_area"]:
            continue
        cx, cy = centroids[i]
        # 還原 padding 位移
        points.append((float(cx - pad), float(cy - pad)))

    # 去除落在影像外的偽點
    points = [(x, y) for (x, y) in points if -pad < x < w + pad and -pad < y < h + pad]

    # --- 5. 將交點分群成 列 / 欄 並編號 ---
    rows, cols, n_rows, n_cols = _assign_grid_index(points, p["row_tol_ratio"])
    # 讓「列」由下而上編號（第 1 列 = 最底列），
    # 使項目編號從左下角開始、右上角結束（符合數學 / CAD 由下往上習慣）。
    rows = [(n_rows - 1) - r for r in rows]

    # 去掉 padding 的線遮罩以供顯示
    horiz = horiz_pad[pad:pad + h, pad:pad + w]
    vert = vert_pad[pad:pad + h, pad:pad + w]

    # --- 6. 補全格線陣列中漏偵的節點（例如較淡的邊角交點）---
    interpolated = [False] * len(points)
    if p["complete_grid"]:
        points, rows, cols, interpolated = _complete_grid(
            points, rows, cols, n_rows, n_cols, bw)

    # 依 (列, 欄) 排序 → 左下角為第 1 號、右上角為最後一號
    order = sorted(range(len(points)), key=lambda i: (rows[i], cols[i]))
    points = [points[i] for i in order]
    rows = [rows[i] for i in order]
    cols = [cols[i] for i in order]
    interpolated = [interpolated[i] for i in order]

    # --- 7. 判定中心十字交點作為原點 (0,0) ---
    origin_index, origin = _find_center_origin(points, rows, cols, n_rows, n_cols)

    return {
        "points": points,
        "rows": rows,
        "cols": cols,
        "interpolated": interpolated,   # 該點是否為補全推估而非直接偵測
        "n_rows": n_rows,
        "n_cols": n_cols,
        "origin_index": origin_index,   # 原點在 points 中的索引 (無則 -1)
        "origin": origin,               # 原點的絕對像素座標 (ox, oy)
        "horiz": horiz,
        "vert": vert,
        "binary": bw,
        "threshold": thr,
    }


def _complete_grid(points, rows, cols, n_rows, n_cols, bw):
    """補全 n_rows×n_cols 陣列中漏偵的節點。
    先以鄰點外推估計位置，再於二值影像局部重新萃取橫/縱線交叉點加以修正。
    回傳 (points, rows, cols, interpolated)。"""
    n = len(points)
    interpolated = [False] * n
    # 需有合理數量的偵測點與明確格線結構才進行補全，避免誤加
    if n < 4 or n_rows < 2 or n_cols < 2 or n < 0.5 * n_rows * n_cols:
        return points, rows, cols, interpolated

    grid = {(rows[i], cols[i]): points[i] for i in range(n)}

    # 以格線整體跨距估算格距（避免受變形抖動影響），作為局部搜尋視窗大小
    xs = [pt[0] for pt in points]
    ys = [pt[1] for pt in points]
    sx = (max(xs) - min(xs)) / (n_cols - 1) if n_cols > 1 else 50.0
    sy = (max(ys) - min(ys)) / (n_rows - 1) if n_rows > 1 else 50.0
    spacing = min(sx, sy)
    win = max(40, int(spacing * 0.4))

    H, W = bw.shape
    for r in range(n_rows):
        for c in range(n_cols):
            if (r, c) in grid:
                continue
            est = _estimate_node(grid, r, c)
            if est is None:
                continue
            refined = _refine_crossing(est, bw, win, W, H)
            pt = refined if refined is not None else est
            grid[(r, c)] = pt
            points.append(pt)
            rows.append(r)
            cols.append(c)
            interpolated.append(True)
    return points, rows, cols, interpolated


def _estimate_node(grid, r, c):
    """以鄰點外推估計 (r,c) 節點座標：綜合線性外推與平行四邊形法。"""
    est = []
    # 線性外推：p(r,c) = 2*p(r+d,c+d) - p(r+2d,c+2d)
    for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        a, b = (r + dr, c + dc), (r + 2 * dr, c + 2 * dc)
        if a in grid and b in grid:
            est.append((2 * grid[a][0] - grid[b][0], 2 * grid[a][1] - grid[b][1]))
    # 平行四邊形：p(r,c) = p(r+dr,c) + p(r,c+dc) - p(r+dr,c+dc)
    for dr, dc in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        a, b, d = (r + dr, c), (r, c + dc), (r + dr, c + dc)
        if a in grid and b in grid and d in grid:
            est.append((grid[a][0] + grid[b][0] - grid[d][0],
                        grid[a][1] + grid[b][1] - grid[d][1]))
    if not est:
        return None
    return (sum(e[0] for e in est) / len(est), sum(e[1] for e in est) / len(est))


def _refine_crossing(est, bw, win, W, H):
    """在估計點附近的視窗內，用較短的核心重新萃取局部水平線與垂直線，
    分別取其 Y、X 交會即為真正的交叉點。較短核心可保留邊角較短的線臂，
    同時濾除手寫數字（筆劃長度不足）。即使兩線端點在 L 形角落未實際相接也能定位。
    採「視窗漸縮、重複定位」以收斂至真正角點。找不到明確線段時回傳 None。"""
    cur = est
    result = None
    for w in (win, max(60, win // 2), max(40, win // 4)):
        found = _crossing_in_window(cur, bw, w, W, H)
        if found is None:
            break
        # 收斂則提早結束
        if result is not None and abs(found[0] - result[0]) < 2 and abs(found[1] - result[1]) < 2:
            result = found
            break
        result = found
        cur = found
    return result


def _crossing_in_window(center, bw, win, W, H):
    """單次在視窗內定位橫、縱線交會點。"""
    ex, ey = center
    x0, x1 = max(0, int(ex - win)), min(W, int(ex + win) + 1)
    y0, y1 = max(0, int(ey - win)), min(H, int(ey + win) + 1)
    if x1 - x0 < 15 or y1 - y0 < 15:
        return None
    sub = bw[y0:y1, x0:x1]
    klen = max(9, win // 3)   # 足以濾除數字筆劃、又能保留邊角線臂
    hker = cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1))
    vker = cv2.getStructuringElement(cv2.MORPH_RECT, (1, klen))
    lh = cv2.morphologyEx(sub, cv2.MORPH_OPEN, hker)
    lv = cv2.morphologyEx(sub, cv2.MORPH_OPEN, vker)
    row_sum = lh.sum(axis=1).astype(np.float64)   # 各列的水平線亮度
    col_sum = lv.sum(axis=0).astype(np.float64)   # 各欄的垂直線亮度
    # 需在視窗內找到夠明顯的水平線與垂直線
    if row_sum.max() < 255 * 5 or col_sum.max() < 255 * 5:
        return None
    ry = _peak_centroid(row_sum)
    cx = _peak_centroid(col_sum)
    return (x0 + cx, y0 + ry)


def _peak_centroid(profile, band=6):
    """回傳投影曲線主峰附近的加權質心位置（次像素）。"""
    pk = int(np.argmax(profile))
    lo, hi = max(0, pk - band), min(len(profile), pk + band + 1)
    seg = profile[lo:hi]
    idx = np.arange(lo, hi)
    total = seg.sum()
    return float((idx * seg).sum() / total) if total > 0 else float(pk)


def to_relative(x, y, origin, y_up=True):
    """將絕對像素座標轉為以 origin 為 (0,0) 的相對座標。
    y_up=True 時 Y 軸向上為正 (機械/CAD 慣例)；False 時沿用影像向下為正。"""
    if origin is None:
        return x, y
    rx = x - origin[0]
    ry = (origin[1] - y) if y_up else (y - origin[1])
    return rx, ry


def _find_center_origin(points, rows, cols, n_rows, n_cols):
    """找出最接近格線中心的交點作為原點。
    優先取 (中間列, 中間欄) 的交點；若不存在則取最接近所有點幾何中心者。"""
    if not points:
        return -1, None

    cx = sum(pt[0] for pt in points) / len(points)
    cy = sum(pt[1] for pt in points) / len(points)

    # 期望的中心列/欄索引
    tr = round((n_rows - 1) / 2.0)
    tc = round((n_cols - 1) / 2.0)
    candidates = [i for i in range(len(points)) if rows[i] == tr and cols[i] == tc]
    if candidates:
        # 若同格有多點，取最接近幾何中心者
        i = min(candidates, key=lambda i: (points[i][0] - cx) ** 2 + (points[i][1] - cy) ** 2)
        return i, points[i]

    # 後備：最接近幾何中心的交點
    i = min(range(len(points)), key=lambda i: (points[i][0] - cx) ** 2 + (points[i][1] - cy) ** 2)
    return i, points[i]


def _cluster_1d(values, tol):
    """將一維座標值分群，回傳每個值所屬群組索引 (依群中心由小到大排序)。"""
    if not values:
        return [], 0
    idx = sorted(range(len(values)), key=lambda i: values[i])
    group_of = [0] * len(values)
    centers = []
    cur_group = 0
    group_vals = [values[idx[0]]]
    group_of[idx[0]] = 0
    for k in range(1, len(idx)):
        i = idx[k]
        if values[i] - values[idx[k - 1]] > tol:
            centers.append(sum(group_vals) / len(group_vals))
            cur_group += 1
            group_vals = []
        group_of[i] = cur_group
        group_vals.append(values[i])
    centers.append(sum(group_vals) / len(group_vals))
    return group_of, cur_group + 1


def _assign_grid_index(points, row_tol_ratio):
    """依 y 分列、x 分欄，回傳 (rows, cols, n_rows, n_cols)。"""
    if not points:
        return [], [], 0, 0
    xs = [pt[0] for pt in points]
    ys = [pt[1] for pt in points]

    # 估算平均間距作為分群容忍度
    def avg_gap(vals):
        s = sorted(vals)
        gaps = [b - a for a, b in zip(s, s[1:]) if b - a > 1e-6]
        if not gaps:
            return 1.0
        gaps.sort()
        # 取中位數附近較大的間距代表格距，避免同一線上的點被當成間距
        med = gaps[len(gaps) // 2]
        big = [g for g in gaps if g > med * 1.5]
        return (sum(big) / len(big)) if big else med

    y_gap = avg_gap(ys)
    x_gap = avg_gap(xs)
    rows, n_rows = _cluster_1d(ys, y_gap * row_tol_ratio if y_gap > 1 else 10)
    cols, n_cols = _cluster_1d(xs, x_gap * row_tol_ratio if x_gap > 1 else 10)
    return rows, cols, n_rows, n_cols
