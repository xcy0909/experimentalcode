"""IGEV++ 批量推理：将已极线校正的左右图像转换为视差图。

默认输入 left_dis/right_dis，输出 disparities_igev。输出格式与 step6_PointCloud.py
兼容：*_disp.npy 为实际浮点视差，*_mask.npy 为有效掩码。
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np

from igev_inference import IGEVStereoRunner, colorize_disparity, configure_console


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def extract_number(path: Path) -> int:
    numbers = re.findall(r"\d+", path.stem)
    return int(numbers[-1]) if numbers else -1


def get_pairs(left_dir: Path, right_dir: Path):
    if not left_dir.is_dir() or not right_dir.is_dir():
        raise FileNotFoundError(f"输入目录不存在：{left_dir} / {right_dir}")
    left = [p for p in left_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
    right = [p for p in right_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
    left_by_number = {extract_number(p): p for p in left}
    right_by_number = {extract_number(p): p for p in right}
    common = sorted(n for n in left_by_number.keys() & right_by_number.keys() if n >= 0)
    if not common:
        raise RuntimeError("左右目录中没有按编号匹配的图像对")
    return [(left_by_number[n], right_by_number[n], n) for n in common]


def parse_args():
    parser = argparse.ArgumentParser(description="使用 IGEV++ 生成双目视差图")
    parser.add_argument("--left-dir", default="left_dis")
    parser.add_argument("--right-dir", default="right_dis")
    parser.add_argument("--out-dir", default="disparities_igev")
    parser.add_argument("--repo-dir", default="igev-plusplus")
    parser.add_argument(
        "--checkpoint",
        default="igev-plusplus/pretrained_models/igev_plusplus/kitti2015.pth",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--valid-iters", type=int, default=16)
    parser.add_argument("--precision-dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--no-mixed-precision", action="store_true")
    parser.add_argument("--max-pairs", type=int, default=0)
    return parser.parse_args()


def main():
    configure_console()
    args = parse_args()
    pairs = get_pairs(Path(args.left_dir), Path(args.right_dir))
    if args.max_pairs > 0:
        pairs = pairs[: args.max_pairs]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runner = IGEVStereoRunner(
        repo_dir=args.repo_dir,
        checkpoint=args.checkpoint,
        device=args.device,
        mixed_precision=not args.no_mixed_precision,
        precision_dtype=args.precision_dtype,
        valid_iters=args.valid_iters,
    )
    print(f"✅ IGEV++ 已加载：{runner.device_name}，共 {len(pairs)} 对图像")

    for index, (left_path, right_path, number) in enumerate(pairs, start=1):
        left_bgr = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
        right_bgr = cv2.imread(str(right_path), cv2.IMREAD_COLOR)
        if left_bgr is None or right_bgr is None:
            raise RuntimeError(f"无法读取图像：{left_path} / {right_path}")
        if left_bgr.shape != right_bgr.shape:
            raise ValueError(f"左右图像尺寸不一致：{left_bgr.shape} / {right_bgr.shape}")

        left_rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB)
        right_rgb = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB)
        disparity, elapsed_ms = runner.predict_rgb(left_rgb, right_rgb, scale=args.scale)
        mask = np.isfinite(disparity) & (disparity > 0)
        color = colorize_disparity(disparity, mask)
        stem = f"{number:03d}"
        np.save(out_dir / f"{stem}_disp.npy", disparity)
        np.save(out_dir / f"{stem}_mask.npy", mask.astype(np.uint8))
        cv2.imwrite(str(out_dir / f"{stem}_disp_color.png"), color)

        values = disparity[mask]
        print(
            f"[{index}/{len(pairs)}] {left_path.name} -> {elapsed_ms:.1f} ms，"
            f"有效像素 {mask.mean() * 100:.1f}%"
            + (f"，视差 {values.min():.2f}–{values.max():.2f} px" if values.size else "")
        )

    print(f"🎉 IGEV++ 视差图已保存：{out_dir.resolve()}")


if __name__ == "__main__":
    main()
