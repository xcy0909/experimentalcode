"""从校正左图和 float32 视差测量两点间的三维长度，可选做精度验证。"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from igev_inference import configure_console, load_q_matrix
from stereo_measurement import (MeasurementError, MeasurementSession, calibration_image_size,
                                file_sha256, measure_length)

ROOT = Path(__file__).resolve().parent


def find_input_path(label, default, check):
    path = ROOT / default
    while not check(path):
        print(f"找不到{label}：{path}")
        value = input(f"请输入{label}路径（相对路径以脚本目录为准）：").strip().strip('"').strip("'")
        path = ROOT / (value or default)
    print(f"{label}：{path}")
    return str(path)


def prompt_integers(label, count):
    while True:
        fields = input(f"{label}：").replace(",", " ").replace("，", " ").split()
        if len(fields) == count:
            try:
                return list(map(int, fields))
            except ValueError:
                pass
        print(f"请输入 {count} 个整数，用空格分隔。")


def prompt_positive(label, default=None):
    hint = f" [{default:g}]" if default is not None else ""
    while True:
        value = input(f"{label}{hint}：").strip()
        if not value and default is not None:
            return default
        try:
            number = float(value)
        except ValueError:
            number = 0.0
        if np.isfinite(number) and number > 0:
            return number
        print("请输入大于 0 的有限数值。")


def prompt_args(args):
    print("=== Step 7 离线测量 ===")
    print("1. 直接测长度")
    print("2. 精度验证（需要实物真值）")
    while True:
        mode = input("选择模式 [1]：").strip() or "1"
        if mode in ("1", "2"):
            break
        print("请输入 1 或 2。")
    args.left_dir = find_input_path("校正左图目录", args.left_dir, Path.is_dir)
    args.disp_dir = find_input_path("浮点视差目录（含 *_disp.npy）", args.disp_dir, Path.is_dir)
    args.calib_file = find_input_path("双目标定文件", args.calib_file, Path.is_file)
    try:
        size = calibration_image_size(args.calib_file)
    except ValueError:
        print("标定文件未记录图像尺寸，请填写标定时的单目尺寸。")
        while True:
            size = tuple(prompt_integers("单目宽 高（像素）", 2))
            if min(size) > 0:
                break
            print("宽和高必须大于 0。")
    args.calibration_size = size

    if mode == "2":
        args.reference_mm = prompt_positive("实物真实长度（毫米）")
        args.object_name = input(f"测量对象名称 [{args.object_name}]：").strip() or args.object_name
        args.tolerance_mm = prompt_positive("允许绝对误差（毫米）", args.tolerance_mm)
        args.unit_to_mm = prompt_positive("标定单位转毫米倍率（米填 1000，毫米填 1）", args.unit_to_mm)
    args.output_dir = str(ROOT / args.output_dir)
    return args


def parse_args(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left-dir", default="left_dis")
    parser.add_argument("--disp-dir", default="disparities_igev")
    parser.add_argument("--calib-file", default="stereo_calibration.xml")
    parser.add_argument("--calibration-size", type=int, nargs=2)
    parser.add_argument("--reference-mm", type=float, help="有真值时生成精度验证报告（毫米）")
    parser.add_argument("--points", type=int, nargs=4, metavar=("AX", "AY", "BX", "BY"),
                        help="指定端点直接批量测量。省略时打开选点窗口。")
    parser.add_argument("--object-name", default="object")
    parser.add_argument("--tolerance-mm", type=float, default=1.0)
    parser.add_argument("--unit-to-mm", type=float, default=1000.0)
    parser.add_argument("--measure-radius", type=int, default=1)
    parser.add_argument("--measure-max-spread", type=float, default=3.0)
    parser.add_argument("--measure-max-depth-mm", type=float, default=20000.0)
    parser.add_argument("--output-dir", default="measurement_outputs")
    args = parser.parse_args(argv)
    return args if argv else prompt_args(args)


def load_pair(left_path, disparity_path):
    if left_path is None:
        raise MeasurementError("没有同名校正左图")
    try:
        image = cv2.imdecode(np.fromfile(left_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        disp = np.load(disparity_path, allow_pickle=False)
    except (OSError, ValueError, cv2.error) as exc:
        raise MeasurementError(f"无法读取左图或视差：{exc}") from exc
    if not isinstance(disp, np.ndarray):
        disp.close()
        raise MeasurementError("视差必须是单张 NPY 数组")
    if image is None or image.shape[:2] != disp.shape:
        raise MeasurementError("图像与视差尺寸不匹配")
    return image, disp


def select_endpoints(left_paths, disparities, q, settings):
    for path in disparities:
        left_path = left_paths.get(path.stem.removesuffix("_disp"))
        try:
            image, disp = load_pair(left_path, path)
            if not np.issubdtype(disp.dtype, np.floating):
                raise MeasurementError("需要浮点像素视差")
            if disp.shape[::-1] != settings["expected_size"]:
                raise MeasurementError("图像与标定尺寸不一致")
        except MeasurementError as exc:
            print(f"跳过 {path.name}：{exc}")
            continue
        break
    else:
        raise MeasurementError("没有可用的校正左图和视差，无法打开选点窗口")

    height, width = disp.shape
    title = "Step 7 - Length Measurement"
    points = []
    length = None
    message = "Click point A on the image"
    dirty = True

    def clear():
        nonlocal length, message, dirty
        points.clear()
        length = None
        message = "Click point A on the image"
        dirty = True

    def on_mouse(event, x, y, _flags, _param):
        nonlocal length, message, dirty
        if event == cv2.EVENT_RBUTTONDOWN:
            clear()
        if event != cv2.EVENT_LBUTTONDOWN or not (0 <= x < width and 0 <= y < height):
            return
        if len(points) == 2:
            clear()
        points.append((x, y))
        dirty = True
        if len(points) == 1:
            message = "Click point B"
            return
        try:
            length = measure_length(disp, q, points, **settings)["length_mm"]
        except MeasurementError as exc:
            message = str(exc)
            print(f"请重选端点：{exc}")
            return
        message = f"Length: {length:.3f} mm"
        print(f"{left_path.name} 两点间长度 {length:.3f} mm")

    def draw():
        canvas = cv2.copyMakeBorder(image, 0, 86, 0, 0, cv2.BORDER_CONSTANT, value=(26, 26, 26))
        accent = (65, 235, 255)
        if len(points) == 2:
            cv2.line(canvas, points[0], points[1], accent, 2, cv2.LINE_AA)
        for label, (x, y) in zip("AB", points):
            cv2.circle(canvas, (x, y), 5, accent, 2, cv2.LINE_AA)
            cv2.putText(canvas, label, (x + 7, max(16, y - 7)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, accent, 2, cv2.LINE_AA)
        lines = (message, "Left click: select | Right click or X: clear", "Enter: apply to batch | Q / Esc: close")
        font = cv2.FONT_HERSHEY_SIMPLEX
        for i, line in enumerate(lines):
            thickness = 2 if i == 0 else 1
            text_width = cv2.getTextSize(line, font, 1, thickness)[0][0]
            scale = min(0.7 if i == 0 else 0.47, max(width - 20, 1) / text_width)
            cv2.putText(canvas, line, (10, height + 26 + i * 23), font, scale,
                        accent if i == 0 else (225, 225, 225), thickness, cv2.LINE_AA)
        cv2.imshow(title, canvas)

    print(f"选点图像：{left_path}")
    print("在图上左键点 A、B 即可查看长度。右键或 X 清除，Enter 把这两个端点用于整批图像。")
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    try:
        cv2.resizeWindow(title, min(width, 1200), min(height + 86, 900))
        cv2.setMouseCallback(title, on_mouse)
        while True:
            if dirty:
                draw()
                dirty = False
            key = cv2.waitKey(25) & 0xFF
            try:
                is_open = cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1
            except cv2.error:
                is_open = False
            if not is_open or key in (27, ord("q"), ord("Q")):
                return None
            if key in (ord("x"), ord("X")):
                clear()
            if key in (10, 13) and length is not None:
                return [coordinate for point in points for coordinate in point]
    finally:
        try:
            cv2.destroyWindow(title)
        except cv2.error:
            pass  # 窗口可能已被用户关闭。


def main():
    configure_console()
    try:
        args = parse_args()
    except (EOFError, KeyboardInterrupt):
        print("\n已取消测量。")
        return
    q = load_q_matrix(args.calib_file)
    size = calibration_image_size(args.calib_file, args.calibration_size)
    settings = dict(unit_to_mm=args.unit_to_mm, radius=args.measure_radius,
                    max_spread_px=args.measure_max_spread, expected_size=size,
                    max_depth_mm=args.measure_max_depth_mm)
    # 文件名匹配，禁止按排序顺序把不对应的图像和视差拼成一对。
    left_paths = {}
    for path in Path(args.left_dir).iterdir():
        if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
            key = path.stem.removeprefix("left_").removesuffix("_left")
            if key in left_paths:
                raise ValueError(f"存在同名左图，请移除歧义：{key}")
            left_paths[key] = path
    disparities = sorted(Path(args.disp_dir).glob("*_disp.npy"))
    if not disparities:
        raise FileNotFoundError("没有找到 *_disp.npy")
    if args.points is None:
        try:
            args.points = select_endpoints(left_paths, disparities, q, settings)
        except (MeasurementError, cv2.error) as exc:
            print(f"无法启动选点：{exc}", file=sys.stderr)
            return 1
        if args.points is None:
            return
    endpoints = [args.points[:2], args.points[2:]]
    session = None
    if args.reference_mm is not None:
        folder = Path(args.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        session = MeasurementSession(folder, args.reference_mm, args.object_name, args.tolerance_mm,
                                     metadata={"source": "saved_rectified_images", "settings": settings,
                                               "arguments": vars(args), "q_matrix": q.tolist(),
                                               "calibration_sha256": file_sha256(args.calib_file)})
    rejected = []
    for path in disparities:
        key = path.stem.removesuffix("_disp")
        left_path = left_paths.get(key)
        try:
            image, disp = load_pair(left_path, path)
            result = measure_length(disp, q, endpoints, **settings)
            if session is None:
                print(f"{key}: 两点间长度 {result['length_mm']:.3f} mm")
                continue
            # 相同图像和视差的副本不能伪装成独立实验帧。
            frame_id = file_sha256(left_path) + ":" + file_sha256(path)
            row = session.record(result, frame_id, image, disp, mode="saved_pair", q_matrix=q)
            print(f"{key}: {row['measured_mm']:.3f} mm，误差 {row['error_mm']:+.3f} mm")
        except MeasurementError as exc:
            rejected.append({"disparity": str(path), "reason": str(exc)})
            print(f"跳过 {key}: {exc}")
    if session is None:
        print(f"测量完成，有效 {len(disparities) - len(rejected)} 张，跳过 {len(rejected)} 张。")
        return
    session.export()
    (folder / "rejected.json").write_text(json.dumps(rejected, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"有效 {len(session.rows)} 次，拒绝 {len(rejected)} 次；报告：{folder / 'report.html'}")
    if len(session.rows) < 2:
        print("有效帧不足两张，尚不能验证重复精度。")


if __name__ == "__main__":
    sys.exit(main())
