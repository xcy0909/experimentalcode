"""测量交互控制器：左图选点、冻结帧、防重复记录及连续采样。"""
from __future__ import annotations

import json
import time
from datetime import datetime

import cv2
import numpy as np

from stereo_measurement import EndpointMeasurementError, MeasurementError, measure_length


class MeasurementUI:
    FOOTER_HEIGHT = 120
    SELECT_PROMPT = "Click two points on the LEFT image"

    def __init__(self, session, q_matrix, settings, repeat_samples=10, interval=0.5):
        self.session, self.q, self.settings = session, q_matrix, settings
        self.repeat_samples, self.interval = repeat_samples, interval
        self.frozen = False
        self.endpoints = []
        self.image_size = None
        self.result = None
        self.bad_endpoint = None
        self.message = self.SELECT_PROMPT
        self.remaining = 0
        self.last_sample_time = -float("inf")
        self.last_attempt_frame = None

    def reset_selection(self, *, frozen):
        self.frozen, self.remaining = frozen, 0
        self.endpoints.clear()
        self.result = None
        self.bad_endpoint = None
        self.message = self.SELECT_PROMPT

    def on_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or self.image_size is None:
            return
        width, height = self.image_size
        if not (0 <= x < width and 0 <= y < height):
            return
        if self.frozen and len(self.endpoints) == 2 and self.bad_endpoint is not None:
            self.endpoints[self.bad_endpoint] = (x, y)
        else:
            if not self.frozen or len(self.endpoints) == 2:
                self.reset_selection(frozen=True)
            self.endpoints.append((x, y))
        self.frozen, self.remaining = True, 0
        self.result = None
        self.bad_endpoint = None
        if len(self.endpoints) == 1:
            self.message = "A selected. Click point B on the LEFT image"
        return True

    def evaluate(self, left, disparity):
        self.image_size = left.shape[1], left.shape[0]
        self.result = None
        self.bad_endpoint = None
        if len(self.endpoints) == 2:
            try:
                self.result = measure_length(disparity, self.q, self.endpoints, **self.settings)
                self.message = ("ENTER: record | B: repeat series" if self.session is not None
                                else "Click again to select a new pair of points")
            except MeasurementError as exc:
                if isinstance(exc, EndpointMeasurementError):
                    self.bad_endpoint = exc.index
                self.message = str(exc)

    @property
    def selection_hint(self):
        if self.remaining:
            return f"还需采集 {self.remaining} 帧。请保持相机和物体静止。"
        if self.bad_endpoint is not None:
            label = "AB"[self.bad_endpoint]
            hint = f"{label} 点附近深度不稳。请点物体正面、离外轮廓几像素的位置"
            return hint + (f"，只替换红色的 {label}。" if self.frozen else "，重新选点。")
        if not self.endpoints:
            return "在左图点 A、B。第一点会冻结画面。"
        if len(self.endpoints) == 1:
            return "A 已选好，请点 B。"
        if self.result is None:
            return "这两个点暂时无法测量。请清除选点，再选择两个不同的表面点。"
        length = f"当前长度 {self.result['length_mm']:.3f} mm。"
        if self.session is None:
            return length + "要加入结果表，请先填写并应用真值。"
        return length + ("可记录或开始连续测量。" if self.frozen else "点击左图可重新选点。")

    def manual_record_issue(self, frame_id):
        if self.session is None:
            return "先填写实测真值，再点「应用真值」。"
        if self.remaining:
            return "连续测量正在采集，请先停止连续测量。"
        if str(frame_id) in self.session.used_frames:
            return "这一帧已记录。请等实时画面更新后，再选择下一次的 A、B。"
        if not self.frozen or self.result is None:
            return self.selection_hint
        return None

    @property
    def can_batch(self):
        return self.session is not None and (self.remaining > 0 or (self.frozen and self.result is not None))

    def _event(self, frame_id, status, reason):
        self.session.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.session.output_dir / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": datetime.now().astimezone().isoformat(),
                                "frame_id": str(frame_id), "status": status, "reason": reason},
                               ensure_ascii=False) + "\n")

    def record(self, frame_id, left, disparity, mode="manual"):
        if self.session is None:
            return False
        if self.result is None:
            self._event(frame_id, "rejected", self.message)
            print("测量未记录：" + self.message)
            return False
        try:
            row = self.session.record(self.result, frame_id, left, disparity,
                                      mode=mode, q_matrix=self.q)
        except MeasurementError as exc:
            self.message = str(exc)
            self._event(frame_id, "rejected", self.message)
            print("测量未记录：" + self.message)
            return False
        self._event(frame_id, "recorded", mode)
        print(f"测量 #{row['index']}: {row['measured_mm']:.3f} mm，"
              f"真值 {row['reference_mm']:.3f} mm，误差 {row['error_mm']:+.3f} mm")
        return True

    def auto_record(self, frame_id, left, disparity):
        now = time.monotonic()
        if (not self.remaining or self.frozen or frame_id == self.last_attempt_frame
                or now - self.last_sample_time < self.interval):
            return
        self.last_attempt_frame, self.last_sample_time = frame_id, now
        if self.record(frame_id, left, disparity, mode="fixed_pixels"):
            self.remaining -= 1
            if self.remaining == 0:
                print(f"连续测量完成。报告：{self.session.output_dir / 'report.html'}")
        else:
            self.remaining = 0
            print("连续测量已暂停：存在无效端点或重复帧，请检查物体/选点后按 B 重启。")

    def handle_key(self, key, frame_id, left, disparity):
        if key in (ord('m'), ord('M')):
            self.reset_selection(frozen=True)
        elif key == 32:
            self.frozen = not self.frozen
            self.remaining = 0
            if not self.frozen and self.session is None:
                self.reset_selection(frozen=False)
        elif key in (ord('x'), ord('X')):
            self.reset_selection(frozen=self.frozen)
        elif self.session is None:
            return
        elif key in (10, 13):
            self.record(frame_id, left, disparity)
        elif key in (ord('b'), ord('B')):
            if self.remaining:
                self.remaining = 0
                print("已停止连续测量")
            elif self.result is not None:
                self.remaining, self.frozen = self.repeat_samples, False
                self.last_attempt_frame = frame_id  # 下一张新采集帧才开始记录
                self.last_sample_time = -float("inf")
                print(f"开始 {self.repeat_samples} 次固定端点测量：请保持相机与物体静止。")
            else:
                self.message = "Select two valid points on the LEFT image first"
        elif key in (ord('e'), ord('E')):
            self.session.export()
            print(f"实验报告：{self.session.output_dir / 'report.html'}")

    def draw(self, left, right, view_mode, inference_ms, fps, view_details=""):
        left, right = left.copy(), right.copy()
        for i, point in enumerate(self.endpoints):
            color = (40, 55, 255) if i == self.bad_endpoint else (0, 255, 255)
            for panel in ([left, right] if view_mode == "disparity" else [left]):
                cv2.circle(panel, point, 5, color, 2, cv2.LINE_AA)
                cv2.putText(panel, "AB"[i], (point[0]+7, max(14, point[1]-7)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if len(self.endpoints) == 2:
            cv2.line(left, *self.endpoints, (0, 255, 255), 1, cv2.LINE_AA)
        combined = np.hstack((left, right))
        footer = np.full((self.FOOTER_HEIGHT, combined.shape[1], 3), 25, np.uint8)
        state = "FROZEN" if self.frozen else "LIVE"
        length = f"Length: {self.result['length_mm']:.3f} mm" if self.result else "Length: --"
        summary = f"{state} | {length}"
        view_status = f"Left: camera | Right: {view_mode} | inference: {inference_ms:.1f} ms | FPS: {fps:.2f}"
        if view_details:
            view_status += f" | {view_details}"
        controls = "SPACE live/freeze | X clear | D/C view | Q quit"
        if self.session is not None:
            summary += f" | true: {self.session.reference_mm:.3f} mm"
            if self.result:
                summary += f" | error: {self.result['length_mm'] - self.session.reference_mm:+.3f} mm"
            summary += f" | records: {len(self.session.rows)} | remaining: {self.remaining}"
            controls += " | ENTER record | B batch | E report"
        lines = [summary, view_status, self.message, controls]
        for i, line in enumerate(lines):
            cv2.putText(footer, line, (10, 24 + 27*i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (200, 240, 230), 1, cv2.LINE_AA)
        return np.vstack((combined, footer))
