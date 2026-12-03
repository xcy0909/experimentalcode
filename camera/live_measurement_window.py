"""实时双目窗口的预览、测量参数和结果表。"""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

from stereo_measurement import summarize


class LiveMeasurementWindow:
    def __init__(self, object_name, reference_mm, tolerance_mm):
        self.root = tk.Tk()
        self.root.title("双目视觉 · 实时测量")
        self.root.geometry("1260x840")
        self.root.minsize(840, 620)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.closed = False
        self.actions = []
        self.preview_region = None
        self.photo = None
        self.table_state = None

        content = ttk.Frame(self.root, padding=12)
        content.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(content, background="#181d24", highlightthickness=0, takefocus=True,
                                width=1, height=1)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_text(16, 16, anchor="nw", fill="white", text="等待双目相机画面…")
        self.preview = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<Button-1>", self._click)

        form = ttk.Frame(content, padding=(0, 9))
        form.pack(fill="x")
        self.object_name = tk.StringVar(value=object_name)
        self.reference = tk.StringVar(value="" if reference_mm is None else str(reference_mm))
        self.tolerance = tk.StringVar(value=str(tolerance_mm))
        fields = [("物体 / 测量边", self.object_name, 20), ("实测真值 (mm)", self.reference, 10),
                  ("允许误差 (mm)", self.tolerance, 8)]
        for column, (label, variable, width) in enumerate(fields):
            field = ttk.Frame(form)
            field.grid(row=0, column=column, padx=(0, 14), sticky="w")
            ttk.Label(field, text=label).pack(anchor="w")
            entry = ttk.Entry(field, textvariable=variable, width=width)
            entry.pack(anchor="w", pady=(3, 0))
            entry.bind("<Return>", self._apply)
        ttk.Button(form, text="应用真值", command=self._apply).grid(row=0, column=3, sticky="s")

        self.guide = tk.StringVar(value="等画面出现后，在左图点 A、B。")
        ttk.Label(content, textvariable=self.guide, foreground="#214d73").pack(anchor="w", pady=(0, 6))
        controls = ttk.Frame(content)
        controls.pack(fill="x", pady=(0, 7))
        self.buttons = {}
        for label, key in [("记录并继续", 13), ("连续测量（固定物体）", ord("b")),
                           ("实时 / 冻结", 32), ("清除选点", ord("x")),
                           ("导出表格和报告", ord("e")), ("打开结果目录", "open")]:
            button = ttk.Button(controls, text=label, command=lambda value=key: self._control(value))
            button.pack(side="left", padx=(0, 7))
            self.buttons[key] = button
        for key in (13, ord("b"), ord("e"), "open"):
            self.buttons[key].state(["disabled"])

        results = ttk.Frame(content)
        results.pack(fill="x")
        columns = [("index", "序号", 52), ("reference", "真值 (mm)", 110), ("measured", "测量值 (mm)", 115),
                   ("error", "误差 (mm)", 108), ("absolute", "绝对误差 (mm)", 120),
                   ("relative", "相对误差 (%)", 108), ("within", "允差内", 68)]
        self.table = ttk.Treeview(results, columns=[key for key, _, _ in columns], show="headings", height=4)
        for key, label, width in columns:
            self.table.heading(key, text=label)
            self.table.column(key, anchor="center", width=width, minwidth=width, stretch=key != "index")
        scrollbar = ttk.Scrollbar(results, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.table.pack(fill="x", expand=True)

        self.summary = tk.StringVar(value="用尺或卡尺量出 A、B 对应位置的距离，填入实测真值后应用。")
        self.notice = tk.StringVar(value="")
        ttk.Label(content, textvariable=self.summary).pack(anchor="w", pady=(6, 0))
        ttk.Label(content, textvariable=self.notice).pack(anchor="w", pady=(3, 0))
        self.root.bind("<KeyPress>", self._key)
        self.canvas.focus_set()

    def _apply(self, _event=None):
        self.actions.append("apply")
        return "break"

    def _control(self, action):
        self.canvas.focus_set()
        self.actions.append(action)

    def _key(self, event):
        if event.widget not in (self.canvas, self.root):
            return
        shortcuts = {"Return": 13, "space": 32, "Escape": 27}
        key = shortcuts.get(event.keysym)
        if key is None and len(event.char) == 1 and event.char.lower() in "qcdvrspxmbe":
            key = ord(event.char.lower())
        if key is not None:
            self.actions.append(key)
            return "break"

    def _click(self, event):
        self.canvas.focus_set()
        if self.preview_region is None:
            return
        x, y, draw_w, draw_h, source_w, source_h = self.preview_region
        if x <= event.x < x + draw_w and y <= event.y < y + draw_h:
            # 与 cv2.resize 的像素中心对齐，缩放显示时仍用原尺寸坐标测量。
            u = (2 * (event.x - x) + 1) * source_w // (2 * draw_w)
            v = (2 * (event.y - y) + 1) * source_h // (2 * draw_h)
            self.actions.append((u, v))

    def experiment(self):
        try:
            reference, tolerance = float(self.reference.get()), float(self.tolerance.get())
        except ValueError as exc:
            raise ValueError("请填写真实长度和允许误差（单位 mm）。") from exc
        if not all(math.isfinite(value) and value > 0 for value in (reference, tolerance)):
            raise ValueError("真实长度和允许误差都必须是大于 0 的数字。")
        return self.object_name.get().strip() or "未命名测量", reference, tolerance

    def show(self, bgr):
        source_h, source_w = bgr.shape[:2]
        width = max(self.canvas.winfo_width(), 1)
        height = max(self.canvas.winfo_height(), 1)
        scale = min(width / source_w, height / source_h)
        draw_w, draw_h = max(1, int(source_w * scale)), max(1, int(source_h * scale))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if (draw_w, draw_h) != (source_w, source_h):
            rgb = cv2.resize(rgb, (draw_w, draw_h), interpolation=cv2.INTER_LINEAR)
        x, y = (width - draw_w) // 2, (height - draw_h) // 2
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb), master=self.root)
        self.canvas.coords(self.preview, x, y)
        self.canvas.itemconfigure(self.preview, image=self.photo)
        self.preview_region = (x, y, draw_w, draw_h, source_w, source_h)

    def show_results(self, session):
        if session is None:
            return
        state = (session, len(session.rows))
        if state == self.table_state:
            return
        old_count = 0
        if self.table_state and self.table_state[0] is session:
            old_count = self.table_state[1]
        else:
            existing = self.table.get_children()
            if existing:
                self.table.delete(*existing)
        for row in session.rows[old_count:]:
            item = self.table.insert("", "end", values=(row["index"], f'{row["reference_mm"]:.3f}',
                                     f'{row["measured_mm"]:.3f}', f'{row["error_mm"]:+.3f}',
                                     f'{row["abs_error_mm"]:.3f}', f'{row["relative_error_pct"]:.2f}',
                                     "是" if row["within_tolerance"] else "否"))
            self.table.see(item)
        stats = summarize([row["measured_mm"] for row in session.rows], session.reference_mm, session.tolerance_mm)
        line = f"{session.object_name} · 真值 {session.reference_mm:g} mm · {stats['n']} 次记录"
        if stats["n"]:
            line += f" · 均值 {stats['mean_mm']:.3f} mm · 平均绝对误差 {stats['mae_mm']:.3f} mm"
            if stats["std_mm"] is not None:
                line += f" · 样本标准差 {stats['std_mm']:.3f} mm · 极差 {stats['range_mm']:.3f} mm"
            else:
                line += " · 至少两次独立记录可算标准差"
        self.summary.set(line)
        self.table_state = state
        for key in (ord("e"), "open"):
            self.buttons[key].state(["!disabled" if session.rows else "disabled"])

    def show_selection(self, measurement, frame_id):
        if measurement is None:
            self.guide.set("当前标定缺少单目尺寸，无法测量。")
            return
        if frame_id is None:
            return
        self.guide.set(measurement.selection_hint)
        self.buttons[13].state(["!disabled" if measurement.manual_record_issue(frame_id) is None else "disabled"])
        batch = self.buttons[ord("b")]
        batch.state(["!disabled" if measurement.can_batch else "disabled"])
        label = "停止连续测量" if measurement.remaining else "连续测量（固定物体）"
        if batch.cget("text") != label:
            batch.configure(text=label)

    def poll(self):
        if self.closed:
            return []
        self.root.update()
        actions, self.actions = self.actions, []
        return actions

    def close(self):
        if not self.closed:
            self.closed = True
            self.root.destroy()
