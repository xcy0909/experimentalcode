"""IGEV++ 实时双目演示界面。

默认假设摄像头输出一张左右拼接图（1280×480）：
    左半边 -> 左相机，右半边 -> 右相机

窗口左侧显示极线校正后的左相机画面，右侧默认显示实时斜视点云。
按 D 显示 IGEV++ 视差图，按 C 回到斜视点云，按 V 在两者之间切换，按 R 切换点云正视/斜视。
按 P 可将当前帧保存为 PLY 点云，按 S 保存左右图、视差数据和 PLY，按 Q 退出。
左键在左侧画面点选两点即可测长度，第一点会冻结当前帧，空格恢复实时画面。
指定 --reference-mm 开启精度验证后，Enter 记录，B 连续测量，E 导出报告。
"""

from __future__ import annotations

import argparse
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from measurement_ui import MeasurementUI
from stereo_measurement import MeasurementSession, calibration_image_size, file_sha256

from igev_inference import (
    IGEVStereoRunner,
    colorize_disparity,
    configure_console,
    load_q_matrix,
    load_rectification_maps,
    reproject_to_pointcloud,
    write_ply_rgb,
)


class LatestStereoCamera:
    """持续读取摄像头，只保留最新帧，避免推理速度低于相机时积压旧帧。"""

    def __init__(self, index: int, width: int, height: int, directshow: bool = False):
        backend = cv2.CAP_DSHOW if directshow else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开摄像头 index={index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._lock = threading.Lock()
        self._latest = None
        self._frame_id = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if ok and frame is not None:
                with self._lock:
                    self._frame_id += 1
                    self._latest = frame
            else:
                time.sleep(0.01)

    def latest(self):
        with self._lock:
            return None if self._latest is None else (self._frame_id, self._latest.copy())

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.cap.release()


def add_text(image, title: str, lines: list[str]):
    header = np.full((32 + 20 * len(lines) + 6, image.shape[1], 3), 19, dtype=np.uint8)
    cv2.putText(header, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    for i, line in enumerate(lines):
        cv2.putText(
            header,
            line,
            (12, 43 + i * 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
    return np.vstack((header, image))


def render_pointcloud(
    points: np.ndarray,
    colors_rgb: np.ndarray,
    image_size: tuple[int, int],
    max_points: int = 307_200,
    min_depth: float = 0.05,
    max_depth: float = 20.0,
    *,
    intrinsics: tuple[float, float, float],
    angled: bool = False,
):
    """将 XYZ 点投到观察画面，返回 BGR 图像、被绘制的像素数和输入深度范围。"""
    height, width = image_size
    canvas = np.full((height, width, 3), 18, dtype=np.uint8)
    points = np.asarray(points, dtype=np.float32)
    colors_rgb = np.asarray(colors_rgb, dtype=np.uint8)

    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        return canvas, 0, None, None
    if colors_rgb.ndim != 2 or colors_rgb.shape[0] != points.shape[0] or colors_rgb.shape[1] != 3:
        raise ValueError("点云颜色必须是 N×3，并且与点坐标数量一致")

    valid = np.isfinite(points).all(axis=1)
    valid &= points[:, 2] > min_depth
    valid &= points[:, 2] < max_depth
    if not valid.all():
        points, colors_rgb = points[valid], colors_rgb[valid]
    if len(points) == 0:
        return canvas, 0, None, None

    depth_min = float(points[:, 2].min())
    depth_max = float(points[:, 2].max())

    # 640×480 默认显示全部有效点。超预算时避免等步长抽点形成条纹。
    if max_points > 0 and len(points) > max_points:
        selected = np.random.default_rng(0).choice(len(points), max_points, replace=False)
        points, colors_rgb = points[selected], colors_rgb[selected]

    focal, cx, cy = intrinsics
    x, y, z = points.T
    if angled:
        # 绕画面中心附近的三维点轻微转动，保留原来的透视比例。
        pivot_z = np.median(z[::16])
        pivot_x = ((width - 1) * 0.5 - cx) * pivot_z / focal
        yaw = np.deg2rad(-15.0)
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        dx, dz = x - pivot_x, z - pivot_z
        x = pivot_x + cos_yaw * dx + sin_yaw * dz
        z = pivot_z - sin_yaw * dx + cos_yaw * dz
        in_front = z > min_depth
        x, y, z, colors_rgb = x[in_front], y[in_front], z[in_front], colors_rgb[in_front]

    pixel_x = focal * x / z + cx
    pixel_y = focal * y / z + cy
    on_screen = (
        (pixel_x >= -0.5)
        & (pixel_x < width - 0.5)
        & (pixel_y >= -0.5)
        & (pixel_y < height - 0.5)
    )
    round_pixel = np.floor if angled else np.rint
    draw_x = round_pixel(pixel_x[on_screen]).astype(np.intp)
    draw_y = round_pixel(pixel_y[on_screen]).astype(np.intp)
    columns = np.maximum(draw_x, 0)
    rows = np.maximum(draw_y, 0) * width
    pixel_groups = [rows + columns]
    if angled:
        # 斜视用 2×2 像素画每个点，覆盖点之间的细缝。四个像素均判断遮挡。
        next_columns = np.minimum(draw_x + 1, width - 1)
        next_rows = np.minimum(draw_y + 1, height - 1) * width
        pixel_groups.extend((rows + next_columns, next_rows + columns, next_rows + next_columns))
    depths = z[on_screen]
    draw_colors = colors_rgb[on_screen, ::-1]
    # 多个点投到同一像素时，只画最靠近观察者的点。
    z_buffer = np.full(height * width, np.inf, dtype=z.dtype)
    for pixels in pixel_groups:
        np.minimum.at(z_buffer, pixels, depths)
    flat_canvas = canvas.reshape(-1, 3)
    for pixels in pixel_groups:
        visible = depths == z_buffer[pixels]
        flat_canvas[pixels[visible]] = draw_colors[visible]
    return canvas, int(np.count_nonzero(np.isfinite(z_buffer))), depth_min, depth_max


def save_current_frame(
    output_dir: Path,
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    disparity: np.ndarray,
    q_matrix: np.ndarray,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(str(output_dir / f"{stamp}_left.png"), left_bgr)
    cv2.imwrite(str(output_dir / f"{stamp}_right.png"), right_bgr)
    np.save(output_dir / f"{stamp}_disp.npy", disparity.astype(np.float32))
    color = colorize_disparity(disparity)
    cv2.imwrite(str(output_dir / f"{stamp}_disp_color.png"), color)
    points, colors = reproject_to_pointcloud(left_bgr, disparity, q_matrix)
    point_count = write_ply_rgb(output_dir / f"{stamp}.ply", points, colors)
    return stamp, point_count


def parse_args():
    parser = argparse.ArgumentParser(description="IGEV++ 实时双目视差/点云界面")
    parser.add_argument("--camera-index", type=int, default=1)
    parser.add_argument("--capture-width", type=int, default=1280)
    parser.add_argument("--capture-height", type=int, default=480)
    parser.add_argument("--directshow", action="store_true", help="Windows 摄像头使用 DirectShow")
    parser.add_argument("--calib-file", default="stereo_calibration.xml")
    parser.add_argument("--repo-dir", default="igev-plusplus")
    parser.add_argument(
        "--checkpoint",
        default="igev-plusplus/pretrained_models/igev_plusplus/kitti2015.pth",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--scale", type=float, default=0.5, help="模型输入缩放，追求精度时可设为 1.0")
    parser.add_argument("--valid-iters", type=int, default=8)
    parser.add_argument("--precision-dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--no-mixed-precision", action="store_true")
    parser.add_argument(
        "--view-mode",
        choices=["disparity", "pointcloud"],
        default="pointcloud",
        help="右侧实时结果，默认显示斜视点云",
    )
    parser.add_argument(
        "--pointcloud-max-points",
        type=int,
        default=307_200,
        help="实时点云显示的取点上限，默认保留 640×480 的全部有效点",
    )
    parser.add_argument(
        "--pointcloud-max-depth",
        type=float,
        default=20.0,
        help="实时点云显示的最大深度（与 Q 矩阵单位一致，通常为米）",
    )
    parser.add_argument("--output-dir", default="realtime_outputs")
    parser.add_argument("--reference-mm", type=float, help="用于精度验证的真实长度（毫米），直接测长度时可省略")
    parser.add_argument("--object-name", default="object", help="本组物体及测量边的名称")
    parser.add_argument("--tolerance-mm", type=float, default=1.0, help="绝对误差阈值（毫米），默认 1")
    parser.add_argument("--unit-to-mm", type=float, default=1000.0, help="Q 坐标到毫米的倍率；米为1000，毫米为1")
    parser.add_argument("--calibration-size", type=int, nargs=2, metavar=("W", "H"), help="旧标定文件缺少尺寸时，指定标定单目尺寸")
    parser.add_argument("--measure-radius", type=int, default=1, help="端点视差中位数采样半径，默认1（3x3）")
    parser.add_argument("--measure-max-spread", type=float, default=3.0, help="端点邻域视差最大极差（像素）")
    parser.add_argument("--measure-max-depth-mm", type=float, default=20000.0)
    parser.add_argument("--repeat-samples", type=int, default=10)
    parser.add_argument("--sample-interval", type=float, default=0.5, help="连续测量最小间隔（秒）")
    return parser.parse_args()


def start_measurement_session(args, settings, q_matrix, experiment):
    object_name, reference_mm, tolerance_mm = experiment
    session_dir = Path(args.output_dir) / "measurements" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    parameters = dict(vars(args), object_name=object_name, reference_mm=reference_mm, tolerance_mm=tolerance_mm)
    return MeasurementSession(session_dir, reference_mm, object_name, tolerance_mm,
                              metadata={"settings": settings, "arguments": parameters,
                                        "calibration_sha256": file_sha256(args.calib_file),
                                        "calibration_file": str(Path(args.calib_file).resolve()),
                                        "q_matrix": q_matrix.tolist(), "algorithm": "IGEV++"})


def main():
    configure_console()
    args = parse_args()
    from live_measurement_window import LiveMeasurementWindow

    if args.capture_width < 2 or args.capture_height < 2:
        raise ValueError("摄像头采集尺寸无效")

    q_matrix = load_q_matrix(args.calib_file)
    # stereoRectify 的 Q 包含校正左相机的焦距及主点，和 P1 里的值相同。
    intrinsics = (float(q_matrix[2, 3]), -float(q_matrix[0, 3]), -float(q_matrix[1, 3]))
    if not np.isfinite(q_matrix).all() or intrinsics[0] <= 0:
        raise ValueError("双目标定的 Q 矩阵缺少有效焦距或坐标参数")
    session = None
    measurement = None
    try:
        expected_size = calibration_image_size(args.calib_file, args.calibration_size)
    except ValueError as exc:
        if args.reference_mm is not None or args.calibration_size is not None:
            raise
        print(f"当前标定无法启用实时测量：{exc}")
    else:
        if args.repeat_samples < 2 or not np.isfinite(args.sample_interval) or args.sample_interval <= 0:
            raise ValueError("连续测量次数至少为2，采样间隔必须为正")
        if (not np.isfinite(args.unit_to_mm) or args.unit_to_mm <= 0
                or args.measure_radius < 0 or not np.isfinite(args.measure_max_spread)
                or args.measure_max_spread < 0 or not np.isfinite(args.measure_max_depth_mm)
                or args.measure_max_depth_mm <= 50):
            raise ValueError("测量参数无效：请检查单位倍率、采样半径和深度范围")
        settings = dict(unit_to_mm=args.unit_to_mm, radius=args.measure_radius,
                        max_spread_px=args.measure_max_spread, max_depth_mm=args.measure_max_depth_mm,
                        expected_size=expected_size)
        if args.reference_mm is not None:
            session = start_measurement_session(args, settings, q_matrix,
                                                (args.object_name.strip() or "未命名测量",
                                                 args.reference_mm, args.tolerance_mm))
        measurement = MeasurementUI(session, q_matrix, settings, args.repeat_samples, args.sample_interval)
        print("在左侧画面点击第一个点会冻结当前帧，再点击第二个点即可测毫米长度。空格恢复实时画面。")

    runner = IGEVStereoRunner(
        repo_dir=args.repo_dir,
        checkpoint=args.checkpoint,
        device=args.device,
        mixed_precision=not args.no_mixed_precision,
        precision_dtype=args.precision_dtype,
        valid_iters=args.valid_iters,
    )
    camera = LatestStereoCamera(
        index=args.camera_index,
        width=args.capture_width,
        height=args.capture_height,
        directshow=args.directshow,
    )

    last_time = time.perf_counter()
    fps_ema = 0.0
    rectification_maps = None
    output_dir = Path(args.output_dir)
    last_result = None
    view_mode = args.view_mode
    angled_cloud = True
    last_frame_id = None
    preview_key = None
    window = None

    print(f"✅ IGEV++ 已加载：{runner.device_name}")
    print("✅ 窗口操作：Q 退出，D 视差图，C 斜视点云，R 点云正视/斜视，V 切换，S 保存全部，P 保存点云")

    try:
        window = LiveMeasurementWindow(args.object_name, args.reference_mm, args.tolerance_mm)
        while not window.closed:
            for action in window.poll():
                if action in (27, ord("q")):
                    window.close()
                    break
                if isinstance(action, tuple):
                    if measurement and last_result is not None:
                        if action[0] >= last_result[0].shape[1] or action[1] >= last_result[0].shape[0]:
                            continue
                        if not measurement.frozen and session and str(last_frame_id) in session.used_frames:
                            window.notice.set("请等画面更新，再选择下一次测量的 A、B。")
                            continue
                        if measurement.on_mouse(cv2.EVENT_LBUTTONDOWN, *action, 0, None):
                            measurement.evaluate(last_result[0], last_result[2])
                            window.notice.set("")
                    continue
                if action == "apply":
                    if measurement is None:
                        window.notice.set("标定文件缺少单目尺寸，当前无法测量。")
                        continue
                    if last_result is not None and last_result[0].shape[:2][::-1] != expected_size:
                        window.notice.set("相机分辨率和标定尺寸不一致，无法开始测量。")
                        continue
                    try:
                        experiment = window.experiment()
                        active = (session.object_name, session.reference_mm, session.tolerance_mm) if session else None
                        if experiment != active:
                            new_session = start_measurement_session(args, settings, q_matrix, experiment)
                            if session is not None and session.rows:
                                session.export()
                            session = new_session
                            measurement.session = session
                            measurement.remaining = 0
                            window.notice.set("已应用真值。在左图选 A、B，再点「记录并继续」。")
                        else:
                            window.notice.set("当前组已使用这个真值和允差。")
                    except (ValueError, OSError) as exc:
                        window.notice.set(str(exc))
                    continue
                if action in (13, ord("b"), ord("e"), "open"):
                    if session is None:
                        window.notice.set("先填入实测真值，再点击「应用真值」。")
                        continue
                    if action == 13 or (action == ord("b") and not measurement.remaining):
                        try:
                            if window.experiment() != (session.object_name, session.reference_mm, session.tolerance_mm):
                                window.notice.set("输入有修改，请先点击「应用真值」。")
                                continue
                        except ValueError as exc:
                            window.notice.set(str(exc))
                            continue
                    if action in (ord("e"), "open"):
                        if not session.rows:
                            window.notice.set("请先记录至少一次有效测量。")
                            continue
                        try:
                            if action == "open":
                                os.startfile(session.output_dir.resolve())
                            else:
                                session.export()
                                window.notice.set(f"已导出至 {session.output_dir.resolve()}")
                        except OSError as exc:
                            window.notice.set(f"无法访问输出：{exc}")
                        continue
                if measurement is not None and last_result is not None:
                    left_rect, _, disparity = last_result
                    measurement.evaluate(left_rect, disparity)
                    if action == 13:
                        issue = measurement.manual_record_issue(last_frame_id)
                        if issue is not None:
                            window.notice.set(issue)
                            continue
                        try:
                            if measurement.record(last_frame_id, left_rect, disparity):
                                measurement.reset_selection(frozen=False)
                                window.notice.set(f"已记录第 {len(session.rows)} 次。实时画面已恢复，可以重新选 A、B。")
                            else:
                                window.notice.set(measurement.message)
                        except OSError as exc:
                            window.notice.set(f"保存失败：{exc}")
                    else:
                        if action == ord("b") and not measurement.can_batch:
                            window.notice.set(measurement.selection_hint)
                            continue
                        was_batch = measurement.remaining > 0
                        measurement.handle_key(action, last_frame_id, left_rect, disparity)
                        if action == ord("b"):
                            if measurement.remaining:
                                status = f"正在采集 {measurement.remaining} 帧，请保持相机和物体静止。"
                            else:
                                status = "已停止连续测量。" if was_batch else measurement.message
                            window.notice.set(status)
                if action == ord("d"):
                    view_mode = "disparity"
                elif action == ord("c"):
                    view_mode, angled_cloud = "pointcloud", True
                elif action == ord("v"):
                    view_mode = "pointcloud" if view_mode == "disparity" else "disparity"
                elif action == ord("r") and view_mode == "pointcloud":
                    angled_cloud = not angled_cloud
                elif action == ord("s") and last_result is not None:
                    stamp, count = save_current_frame(output_dir, *last_result, q_matrix)
                    print(f"✅ 已保存 {stamp}，点云点数：{count}")
                elif action == ord("p") and last_result is not None:
                    points, colors = reproject_to_pointcloud(last_result[0], last_result[2], q_matrix)
                    stamp = time.strftime("%Y%m%d_%H%M%S")
                    path = output_dir / f"{stamp}.ply"
                    count = write_ply_rgb(path, points, colors)
                    print(f"✅ 已保存点云：{path}，点数：{count}")
            if window.closed:
                break
            window.show_results(session)

            if not (measurement and measurement.frozen):
                captured = camera.latest()
                if captured is None or captured[0] == last_frame_id:
                    window.show_selection(measurement, last_frame_id)
                    time.sleep(0.01)
                    continue
                last_frame_id, frame = captured
                height, width = frame.shape[:2]
                if width < 2 or width % 2:
                    raise RuntimeError(f"左右拼接帧宽度无效：{frame.shape}")
                half_width = width // 2
                if session is not None and (half_width, height) != expected_size:
                    raise RuntimeError("相机实际单目尺寸与标定尺寸不一致，无法进行毫米测量。请调整相机或重新标定。")
                if rectification_maps is None or rectification_maps[2] != (half_width, height):
                    left_map, right_map = load_rectification_maps(args.calib_file, (half_width, height))
                    rectification_maps = (left_map, right_map, (half_width, height))

                left_raw = frame[:, :half_width]
                right_raw = frame[:, half_width : half_width * 2]
                left_rect = cv2.remap(left_raw, rectification_maps[0][0], rectification_maps[0][1], cv2.INTER_LINEAR)
                right_rect = cv2.remap(right_raw, rectification_maps[1][0], rectification_maps[1][1], cv2.INTER_LINEAR)

                left_rgb = cv2.cvtColor(left_rect, cv2.COLOR_BGR2RGB)
                right_rgb = cv2.cvtColor(right_rect, cv2.COLOR_BGR2RGB)
                disparity, inference_ms = runner.predict_rgb(left_rgb, right_rgb, scale=args.scale)
                now = time.perf_counter()
                loop_fps = 1.0 / max(now - last_time, 1e-6)
                last_time = now
                fps_ema = loop_fps if fps_ema == 0 else 0.85 * fps_ema + 0.15 * loop_fps
                last_result = (left_rect, right_rect, disparity.copy())
            if measurement:
                measurement.evaluate(left_rect, disparity)
                remaining = measurement.remaining
                old_count = len(session.rows) if session else 0
                try:
                    measurement.auto_record(last_frame_id, left_rect, disparity)
                except OSError as exc:
                    measurement.remaining = 0
                    window.notice.set(f"连续测量保存失败：{exc}")
                else:
                    if remaining and not measurement.remaining:
                        if len(session.rows) > old_count:
                            window.notice.set("连续测量已完成，可查看记录表或导出报告。")
                        else:
                            measurement.frozen = True
                            window.notice.set("连续测量已暂停。请按提示重选端点，再开始连续测量。")

            current_view = (last_frame_id, view_mode, angled_cloud)
            if current_view != preview_key:
                preview_key = current_view
                if view_mode == "pointcloud":
                    points, colors = reproject_to_pointcloud(left_rect, disparity, q_matrix,
                                                             max_depth=args.pointcloud_max_depth)
                    right_image, visible_pixels, depth_min, depth_max = render_pointcloud(
                        points, colors, (height, half_width), max_points=args.pointcloud_max_points,
                        max_depth=args.pointcloud_max_depth, intrinsics=intrinsics, angled=angled_cloud)
                    depth_text = f"depth: {depth_min:.2f}-{depth_max:.2f}" if depth_min is not None else "depth: n/a"
                    cloud_view = "angled" if angled_cloud else "front"
                    right_title = f"POINT CLOUD ({cloud_view.upper()})"
                    view_label = f"point cloud ({cloud_view}, R switches)"
                    view_details = f"{visible_pixels:,} px | {depth_text}"
                else:
                    valid_mask = np.isfinite(disparity) & (disparity > 0)
                    right_image = colorize_disparity(disparity, valid_mask)
                    right_title = "IGEV++ DISPARITY"
                    view_label = "disparity"
                    view_details = f"valid: {valid_mask.mean() * 100.0:.1f}%"
            if measurement:
                # 测量时将文字移至底栏，左图顶部也可精确选点，不覆盖图像坐标。
                combined = measurement.draw(left_rect, right_image, view_label, inference_ms, fps_ema,
                                            view_details=view_details)
            else:
                left_panel = add_text(left_rect, "LEFT CAMERA (RECTIFIED)",
                                      [f"frame: {width}x{height}", "input: side-by-side stereo"])
                right_panel = add_text(right_image, right_title,
                                       [f"inference: {inference_ms:.1f} ms | FPS: {fps_ema:.2f}", view_details])
                combined = np.hstack((left_panel, right_panel))
            window.show(combined)
            window.show_selection(measurement, last_frame_id)
            if measurement and measurement.frozen:
                time.sleep(0.015)
    finally:
        camera.close()
        if window is not None:
            window.close()
        if session is not None and session.rows:
            try:
                session.export()
                print(f"实验报告已保存：{session.output_dir / 'report.html'}")
            except OSError as exc:
                print(f"实验报告保存失败：{exc}")


if __name__ == "__main__":
    main()
