# -*- coding: utf-8 -*-
"""
格線交點分析器 (Grid Intersection Analyzer)
============================================
提供圖形介面，讓使用者上傳方格影像 (BMP 等格式)，
自動偵測所有格線交接點並顯示座標位置資訊，可匯出 CSV / 標記圖。

執行:  python grid_analyzer.py
相依:  opencv-python, pillow, numpy  (皆已安裝)
"""

import csv
import math
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import grid_detector as gd


class GridAnalyzerApp:
    DISPLAY_MAX = 900          # 畫布最大顯示邊長 (px)

    def __init__(self, root):
        self.root = root
        root.title("格線交點分析器")
        root.geometry("1280x860")
        root.minsize(1000, 700)

        self.img = None            # 原始灰階影像 (numpy)
        self.result = None         # 偵測結果 dict
        self.img_path = None
        self.scale = 1.0           # 顯示縮放比例
        self.tkimg = None          # 保留參考避免被 GC
        self.show_markers = tk.BooleanVar(value=True)
        self.show_labels = tk.BooleanVar(value=True)
        self.show_lines = tk.BooleanVar(value=False)
        self.y_up = tk.BooleanVar(value=True)   # Y 軸向上為正（以中心十字為原點）

        # 參數
        self.p_thresh = tk.DoubleVar(value=gd.DEFAULT_PARAMS["thresh_k"])
        self.p_ratio = tk.IntVar(value=gd.DEFAULT_PARAMS["line_ratio"])
        self.p_minarea = tk.IntVar(value=gd.DEFAULT_PARAMS["min_area"])

        # 比例尺（以最中間橫線實際長度校正）
        self.mid_real = tk.StringVar()          # 使用者輸入的實際長度
        self.unit = tk.StringVar(value="mm")    # 單位
        self.scale_factor = None                # 每像素代表的實際長度；None=顯示像素
        self.mid_px_len = None                  # 中間橫線量得的像素長度
        self._edit_entry = None                 # 表格內嵌編輯用 Entry

        self._build_ui()

    # ---------------------------------------------------------------- UI
    def _build_ui(self):
        # 頂部工具列
        top = ttk.Frame(self.root, padding=(8, 6))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="📂 開啟圖片", command=self.open_image).pack(side=tk.LEFT)
        ttk.Button(top, text="🔍 重新分析", command=self.analyze).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)
        ttk.Button(top, text="💾 匯出 CSV", command=self.export_csv).pack(side=tk.LEFT)
        ttk.Button(top, text="🖼 匯出標記圖", command=self.export_overlay).pack(side=tk.LEFT, padx=(6, 0))

        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)
        ttk.Checkbutton(top, text="標記點", variable=self.show_markers,
                        command=self.redraw).pack(side=tk.LEFT)
        ttk.Checkbutton(top, text="編號", variable=self.show_labels,
                        command=self.redraw).pack(side=tk.LEFT)
        ttk.Checkbutton(top, text="格線遮罩", variable=self.show_lines,
                        command=self.redraw).pack(side=tk.LEFT)
        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)
        ttk.Checkbutton(top, text="Y 軸向上為正", variable=self.y_up,
                        command=self._refresh_coords).pack(side=tk.LEFT)

        # 主體：左畫布 + 右面板
        body = ttk.Frame(self.root)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # 左：影像畫布
        left = ttk.Frame(body, padding=6)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(left, bg="#1e1e1e", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        self.canvas.bind("<Motion>", self._on_hover)

        # 右：參數 + 表格
        right = ttk.Frame(body, padding=6, width=380)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        # 參數區
        pf = ttk.LabelFrame(right, text="偵測參數", padding=8)
        pf.pack(fill=tk.X)
        self._param_row(pf, "門檻靈敏度 (mean+k·std)", self.p_thresh, 1.0, 6.0, 0.1)
        self._param_row(pf, "線段長度比 (影像/N)", self.p_ratio, 20, 120, 1)
        self._param_row(pf, "最小交點面積", self.p_minarea, 5, 200, 1)

        # 比例尺校正區
        sf = ttk.LabelFrame(right, text="座標比例尺（依中間橫線校正）", padding=8)
        sf.pack(fill=tk.X, pady=(6, 0))
        self.mid_px_label = ttk.Label(sf, text="中間橫線像素長度：—")
        self.mid_px_label.pack(anchor=tk.W)
        row = ttk.Frame(sf)
        row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(row, text="實際長度：").pack(side=tk.LEFT)
        ent = ttk.Entry(row, textvariable=self.mid_real, width=10)
        ent.pack(side=tk.LEFT)
        ent.bind("<Return>", lambda e: self.apply_scale())
        ttk.Entry(row, textvariable=self.unit, width=5).pack(side=tk.LEFT, padx=(4, 4))
        ttk.Button(row, text="套用", command=self.apply_scale).pack(side=tk.LEFT)
        self.scale_label = ttk.Label(sf, text="目前以像素顯示座標", foreground="#0a5")
        self.scale_label.pack(anchor=tk.W, pady=(4, 0))

        # 摘要
        self.summary = ttk.Label(right, text="尚未載入影像", padding=(2, 8),
                                 foreground="#0a5", font=("", 10, "bold"))
        self.summary.pack(fill=tk.X)

        # 表格
        tf = ttk.LabelFrame(right, text="交點座標清單（雙擊 X / Y 可編輯）", padding=4)
        tf.pack(fill=tk.BOTH, expand=True)
        cols = ("no", "row", "col", "x", "y", "src")
        self.tree = ttk.Treeview(tf, columns=cols, show="headings", height=20)
        headers = {"no": "序號", "row": "列", "col": "欄", "x": "X", "y": "Y", "src": "來源"}
        widths = {"no": 45, "row": 40, "col": 40, "x": 80, "y": 80, "src": 55}
        for c in cols:
            self.tree.heading(c, text=headers[c])
            self.tree.column(c, width=widths[c], anchor=tk.CENTER)
        vsb = ttk.Scrollbar(tf, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.bind("<<TreeviewSelect>>", self._on_select_row)
        self.tree.bind("<Double-1>", self._on_tree_double_click)

        # 狀態列
        self.status = ttk.Label(self.root, text="就緒", relief=tk.SUNKEN,
                                anchor=tk.W, padding=(6, 3))
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

    def _param_row(self, parent, label, var, lo, hi, step):
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text=label, width=22).pack(side=tk.LEFT)
        val = ttk.Label(row, text=self._fmt(var.get()), width=6)
        val.pack(side=tk.RIGHT)
        s = ttk.Scale(row, from_=lo, to=hi, variable=var, orient=tk.HORIZONTAL,
                      command=lambda e, v=var, l=val, st=step: l.config(text=self._fmt(self._snap(v, st))))
        s.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)

    @staticmethod
    def _snap(var, step):
        v = var.get()
        if step >= 1:
            v = round(v)
            var.set(int(v))
        else:
            v = round(v / step) * step
            var.set(round(v, 3))
        return var.get()

    @staticmethod
    def _fmt(v):
        return f"{v:.1f}" if isinstance(v, float) else str(v)

    # ------------------------------------------------------------- 動作
    def open_image(self):
        path = filedialog.askopenfilename(
            title="選擇方格影像",
            filetypes=[("影像檔", "*.bmp *.png *.jpg *.jpeg *.tif *.tiff"),
                       ("BMP", "*.bmp"), ("所有檔案", "*.*")])
        if not path:
            return
        self.status.config(text="讀取影像中…")
        self.root.update_idletasks()
        img = gd.load_image(path)
        if img is None:
            messagebox.showerror("錯誤", "無法讀取此影像檔。")
            self.status.config(text="讀取失敗")
            return
        self.img = img
        self.img_path = path
        self.result = None
        h, w = img.shape
        self.status.config(text=f"已載入：{os.path.basename(path)}  ({w}×{h})")
        self.analyze()

    def analyze(self):
        if self.img is None:
            messagebox.showinfo("提示", "請先開啟一張圖片。")
            return
        self.status.config(text="分析中，請稍候…")
        self.root.config(cursor="watch")
        self.root.update_idletasks()

        params = {
            "thresh_k": float(self.p_thresh.get()),
            "line_ratio": int(self.p_ratio.get()),
            "min_area": int(self.p_minarea.get()),
        }
        try:
            res = gd.detect_intersections(self.img, params)
        except Exception as e:
            res = e
        self._analyze_done(res)

    def _analyze_done(self, res):
        self.root.config(cursor="")
        if isinstance(res, Exception):
            messagebox.showerror("分析錯誤", str(res))
            self.status.config(text="分析失敗")
            return
        self.result = res
        n = len(res["points"])
        res["edited"] = [False] * n          # 使用者手動調整過的點
        n_interp = sum(res.get("interpolated", []))
        n_direct = n - n_interp
        og = res.get("origin")
        og_txt = f"原點(中心十字)：像素({og[0]:.0f}, {og[1]:.0f})" if og else "原點：未定"
        interp_txt = f"（直接偵測 {n_direct}、補全 {n_interp}）" if n_interp else ""
        self.summary.config(
            text=f"共 {n} 個交點 {interp_txt}\n"
                 f"格線結構：{res['n_rows']} 列 × {res['n_cols']} 欄\n"
                 f"{og_txt}\n"
                 f"二值化門檻：{res['threshold']:.1f}")
        # 量測中間橫線像素長度並套用比例尺
        self.mid_px_len = self._measure_mid_line()
        self._update_scale_labels()
        self.apply_scale(refresh=False)
        self._fill_table()
        self.redraw()
        self.status.config(text=f"完成：共 {n} 個交點（座標以中心十字為原點）")

    def _refresh_coords(self):
        """切換 Y 軸方向後，重新填表並重繪。"""
        if self.result:
            self._fill_table()
            self.redraw()

    # ----------------------------------------------------------- 比例尺
    def _measure_mid_line(self):
        """量測「最中間橫線」的像素長度：中心列最左與最右交點的距離。"""
        res = self.result
        if not res or res.get("origin_index", -1) < 0:
            return None
        oi = res["origin_index"]
        orow = res["rows"][oi]
        row_pts = [(res["cols"][i], res["points"][i])
                   for i in range(len(res["points"])) if res["rows"][i] == orow]
        if len(row_pts) < 2:
            return None
        row_pts.sort(key=lambda t: t[0])
        p0, p1 = row_pts[0][1], row_pts[-1][1]
        return math.hypot(p1[0] - p0[0], p1[1] - p0[1])

    def _update_scale_labels(self):
        if self.mid_px_len:
            self.mid_px_label.config(text=f"中間橫線像素長度：{self.mid_px_len:.1f} px")
        else:
            self.mid_px_label.config(text="中間橫線像素長度：—")

    def apply_scale(self, refresh=True):
        """依使用者輸入的中間橫線實際長度計算比例尺（每像素實際長度）。"""
        txt = self.mid_real.get().strip()
        if not txt:
            self.scale_factor = None
        else:
            try:
                real = float(txt)
                if real <= 0 or not self.mid_px_len:
                    raise ValueError
                self.scale_factor = real / self.mid_px_len
            except ValueError:
                self.scale_factor = None
                if refresh:
                    messagebox.showwarning("比例尺", "請輸入大於 0 的有效長度數值。")
        u = self._unit()
        if self.scale_factor:
            self.scale_label.config(
                text=f"1 px = {self.scale_factor:.5g} {u}　座標單位：{u}")
        else:
            self.scale_label.config(text="目前以像素顯示座標")
        self._update_headers()
        if refresh and self.result:
            self._fill_table()

    def _unit(self):
        return self.unit.get().strip() or "mm"

    def _coord_unit(self):
        return self._unit() if self.scale_factor else "px"

    def _rel_coord(self, x, y):
        """回傳以中心為原點、已套用比例尺與 Y 軸方向的座標。"""
        rx, ry = gd.to_relative(x, y, self.result.get("origin"), self.y_up.get())
        if self.scale_factor:
            return rx * self.scale_factor, ry * self.scale_factor
        return rx, ry

    def _update_headers(self):
        u = self._coord_unit()
        self.tree.heading("x", text=f"X ({u})")
        self.tree.heading("y", text=f"Y ({u})")

    def _fill_table(self):
        self.tree.delete(*self.tree.get_children())
        og_idx = self.result.get("origin_index", -1)
        interp = self.result.get("interpolated", [])
        edited = self.result.get("edited", [])
        fmt = "{:.3f}" if self.scale_factor else "{:.1f}"
        for i, (x, y) in enumerate(self.result["points"], 1):
            r = self.result["rows"][i - 1] + 1
            c = self.result["cols"][i - 1] + 1
            rx, ry = self._rel_coord(x, y)
            is_interp = interp[i - 1] if i - 1 < len(interp) else False
            is_edited = edited[i - 1] if i - 1 < len(edited) else False
            if is_edited:
                src = "手動"
            elif is_interp:
                src = "補全"
            else:
                src = "偵測"
            if (i - 1) == og_idx:
                tag = ("origin",)
            elif is_edited:
                tag = ("edited",)
            elif is_interp:
                tag = ("interp",)
            else:
                tag = ()
            self.tree.insert("", tk.END, iid=str(i - 1), tags=tag,
                             values=(i, r, c, fmt.format(rx), fmt.format(ry), src))
        self.tree.tag_configure("origin", background="#173", foreground="#dfffe0")
        self.tree.tag_configure("interp", background="#5a3a00", foreground="#ffd9a0")
        self.tree.tag_configure("edited", background="#4a0d3d", foreground="#ffb3ec")

    # --------------------------------------------------- 表格內編輯座標
    def _abs_from_rel(self, rx, ry):
        """由（相對中心、已套用比例尺與 Y 方向的）座標反推回絕對像素座標。"""
        origin = self.result.get("origin")
        if not origin:
            return rx, ry
        sf = self.scale_factor
        rx_rel = rx / sf if sf else rx
        ry_rel = ry / sf if sf else ry
        x = origin[0] + rx_rel
        y = origin[1] - ry_rel if self.y_up.get() else origin[1] + ry_rel
        return x, y

    def _on_tree_double_click(self, event):
        if not self.result:
            return
        if self.tree.identify("region", event.x, event.y) != "cell":
            return
        col = self.tree.identify_column(event.x)     # 例如 "#4"
        row = self.tree.identify_row(event.y)        # iid = 0-based 索引字串
        if not row or not col:
            return
        cols = ("no", "row", "col", "x", "y", "src")
        col_idx = int(col[1:]) - 1
        if col_idx < 0 or col_idx >= len(cols) or cols[col_idx] not in ("x", "y"):
            return
        idx = int(row)
        if idx == self.result.get("origin_index", -1):
            self.status.config(text="原點固定為 (0, 0)，不可編輯。")
            return
        self._open_cell_editor(row, col, cols[col_idx], idx)

    def _open_cell_editor(self, row, col, axis, idx):
        self._cancel_edit()
        bbox = self.tree.bbox(row, col)
        if not bbox:
            return
        x, y, w, h = bbox
        cur = self.tree.set(row, axis)
        ent = tk.Entry(self.tree, justify=tk.CENTER)
        ent.insert(0, cur)
        ent.select_range(0, tk.END)
        ent.focus_set()
        ent.place(x=x, y=y, width=w, height=h)
        ent.bind("<Return>", lambda e: self._commit_edit(idx, axis))
        ent.bind("<Escape>", lambda e: self._cancel_edit())
        ent.bind("<FocusOut>", lambda e: self._commit_edit(idx, axis))
        self._edit_entry = ent

    def _commit_edit(self, idx, axis):
        ent = getattr(self, "_edit_entry", None)
        if ent is None:
            return
        txt = ent.get().strip()
        self._cancel_edit()
        try:
            v = float(txt)
        except ValueError:
            self.status.config(text="輸入無效，座標未變更。")
            return
        rx, ry = self._rel_coord(*self.result["points"][idx])
        if axis == "x":
            rx = v
        else:
            ry = v
        self.result["points"][idx] = self._abs_from_rel(rx, ry)
        if idx < len(self.result.get("edited", [])):
            self.result["edited"][idx] = True
        self._fill_table()
        self.tree.selection_set(str(idx))
        self.tree.see(str(idx))
        self.redraw()
        self.status.config(text=f"已更新第 {idx + 1} 號交點座標。")

    def _cancel_edit(self):
        if getattr(self, "_edit_entry", None) is not None:
            self._edit_entry.destroy()
            self._edit_entry = None

    # ------------------------------------------------------------- 繪圖
    def _compose_display(self):
        """依開關組合要顯示的底圖 (BGR)。"""
        if self.show_lines.get() and self.result:
            base = np.zeros((*self.img.shape, 3), np.uint8)
            base[..., 1] = self.result["horiz"]      # 橫線 → 綠
            base[..., 2] = self.result["vert"]       # 縱線 → 紅
            # 疊上淡淡原圖
            g = (self.img * 0.4).astype(np.uint8)
            base = cv2.max(base, cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
            return base
        return cv2.cvtColor(self.img, cv2.COLOR_GRAY2BGR)

    def redraw(self):
        self.canvas.delete("all")
        if self.img is None:
            self.canvas.create_text(
                self.canvas.winfo_width() // 2 or 300,
                self.canvas.winfo_height() // 2 or 200,
                text="請點選「開啟圖片」載入方格影像", fill="#888", font=("", 14))
            return

        cw = max(self.canvas.winfo_width(), 50)
        ch = max(self.canvas.winfo_height(), 50)
        h, w = self.img.shape
        self.scale = min(cw / w, ch / h)
        dw, dh = int(w * self.scale), int(h * self.scale)

        disp = self._compose_display()
        disp = cv2.resize(disp, (dw, dh), interpolation=cv2.INTER_AREA)
        disp_rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        self.tkimg = ImageTk.PhotoImage(Image.fromarray(disp_rgb))
        self.ox = (cw - dw) // 2
        self.oy = (ch - dh) // 2
        self.canvas.create_image(self.ox, self.oy, anchor=tk.NW, image=self.tkimg)

        if self.result and self.show_markers.get():
            self._draw_markers()

    def _draw_markers(self):
        s, ox, oy = self.scale, self.ox, self.oy
        show_lbl = self.show_labels.get()
        sel = set(self.tree.selection())
        og_idx = self.result.get("origin_index", -1)
        interp = self.result.get("interpolated", [])
        edited = self.result.get("edited", [])
        for i, (x, y) in enumerate(self.result["points"]):
            cx, cy = ox + x * s, oy + y * s
            if i == og_idx:
                # 原點：綠色十字 + 圓圈
                self.canvas.create_line(cx - 16, cy, cx + 16, cy, fill="#39ff14", width=2)
                self.canvas.create_line(cx, cy - 16, cx, cy + 16, fill="#39ff14", width=2)
                self.canvas.create_oval(cx - 9, cy - 9, cx + 9, cy + 9,
                                        outline="#39ff14", width=2)
                if show_lbl:
                    self.canvas.create_text(cx + 12, cy - 12, text="(0,0)",
                                            fill="#39ff14", anchor=tk.W,
                                            font=("", 9, "bold"))
                continue
            hot = str(i) in sel
            is_interp = interp[i] if i < len(interp) else False
            is_edited = edited[i] if i < len(edited) else False
            if hot:
                color = "#00e5ff"
            elif is_edited:
                color = "#ff2d95"   # 手動調整點：洋紅
            elif is_interp:
                color = "#ff9500"   # 補全點：橙色
            else:
                color = "#ff3b30"
            rad = 8 if hot else 5
            self.canvas.create_oval(cx - rad, cy - rad, cx + rad, cy + rad,
                                    outline=color, width=2)
            if show_lbl:
                self.canvas.create_text(cx + 8, cy - 8, text=str(i + 1),
                                        fill="#ffd60a", anchor=tk.W,
                                        font=("", 8, "bold"))

    def _on_select_row(self, _evt):
        self.redraw()

    def _on_hover(self, evt):
        if self.img is None:
            return
        ix = (evt.x - getattr(self, "ox", 0)) / max(self.scale, 1e-9)
        iy = (evt.y - getattr(self, "oy", 0)) / max(self.scale, 1e-9)
        h, w = self.img.shape
        if 0 <= ix < w and 0 <= iy < h:
            txt = f"像素座標： ({ix:.0f}, {iy:.0f})"
            if self.result and self.result.get("origin"):
                rx, ry = self._rel_coord(ix, iy)
                u = self._coord_unit()
                p = 3 if self.scale_factor else 0
                txt += f"    相對中心： ({rx:.{p}f}, {ry:.{p}f}) {u}"
            self.status.config(text=txt)

    # ------------------------------------------------------------- 匯出
    def export_csv(self):
        if not self.result or not self.result["points"]:
            messagebox.showinfo("提示", "沒有可匯出的交點，請先分析影像。")
            return
        default = self._default_name(".csv")
        path = filedialog.asksaveasfilename(
            title="匯出交點座標 CSV", defaultextension=".csv",
            initialfile=default, filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            origin = self.result.get("origin")
            y_up = self.y_up.get()
            u = self._coord_unit()
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                wtr = csv.writer(f)
                ydir = "Y向上為正" if y_up else "Y向下為正"
                if origin:
                    f.write(f"# 原點(中心十字)像素座標,{origin[0]:.2f},{origin[1]:.2f},{ydir}\r\n")
                if self.scale_factor:
                    f.write(f"# 中間橫線,像素長度,{self.mid_px_len:.2f},"
                            f"實際長度,{self.mid_real.get().strip()},{self._unit()},"
                            f"比例尺,{self.scale_factor:.6g},{self._unit()}/px\r\n")
                wtr.writerow(["序號", f"X({u})", f"Y({u})", "列", "欄",
                              "X_像素", "Y_像素", "來源"])
                interp = self.result.get("interpolated", [])
                edited = self.result.get("edited", [])
                for i, (x, y) in enumerate(self.result["points"], 1):
                    r = self.result["rows"][i - 1] + 1
                    c = self.result["cols"][i - 1] + 1
                    rx, ry = self._rel_coord(x, y)
                    if i - 1 < len(edited) and edited[i - 1]:
                        src = "手動"
                    elif i - 1 < len(interp) and interp[i - 1]:
                        src = "補全"
                    else:
                        src = "偵測"
                    wtr.writerow([i, f"{rx:.4f}", f"{ry:.4f}", r, c,
                                  f"{x:.2f}", f"{y:.2f}", src])
            self.status.config(text=f"已匯出 CSV：{path}")
            messagebox.showinfo("完成", f"已匯出 {len(self.result['points'])} 個交點座標。")
        except Exception as e:
            messagebox.showerror("匯出失敗", str(e))

    def export_overlay(self):
        if not self.result or not self.result["points"]:
            messagebox.showinfo("提示", "沒有可匯出的結果，請先分析影像。")
            return
        default = self._default_name("_標記.png")
        path = filedialog.asksaveasfilename(
            title="匯出標記圖", defaultextension=".png",
            initialfile=default, filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if not path:
            return
        try:
            vis = cv2.cvtColor(self.img, cv2.COLOR_GRAY2BGR)
            og_idx = self.result.get("origin_index", -1)
            interp = self.result.get("interpolated", [])
            for i, (x, y) in enumerate(self.result["points"], 1):
                xi, yi = int(round(x)), int(round(y))
                if (i - 1) == og_idx:
                    # 原點：綠色十字 + 圓圈 + (0,0)
                    cv2.line(vis, (xi - 55, yi), (xi + 55, yi), (0, 255, 0), 4)
                    cv2.line(vis, (xi, yi - 55), (xi, yi + 55), (0, 255, 0), 4)
                    cv2.circle(vis, (xi, yi), 28, (0, 255, 0), 4)
                    cv2.putText(vis, "(0,0)", (xi + 32, yi - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 4, cv2.LINE_AA)
                else:
                    is_interp = (i - 1 < len(interp) and interp[i - 1])
                    # 補全點：橙 (BGR)；直接偵測：紅
                    color = (0, 149, 255) if is_interp else (0, 0, 255)
                    cv2.circle(vis, (xi, yi), 22, color, 4)
                    cv2.putText(vis, str(i), (xi + 26, yi - 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 215, 255), 3, cv2.LINE_AA)
            ext = os.path.splitext(path)[1].lower()
            ok, buf = cv2.imencode(ext if ext in (".png", ".jpg", ".jpeg") else ".png", vis)
            if ok:
                buf.tofile(path)   # 支援中文路徑
            self.status.config(text=f"已匯出標記圖：{path}")
            messagebox.showinfo("完成", "標記圖已匯出（原始解析度）。")
        except Exception as e:
            messagebox.showerror("匯出失敗", str(e))

    def _default_name(self, suffix):
        if not self.img_path:
            return "grid" + suffix
        base = os.path.splitext(os.path.basename(self.img_path))[0]
        return base + suffix


def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("clam")
    except Exception:
        pass
    GridAnalyzerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
