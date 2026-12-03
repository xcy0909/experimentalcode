"""
step5_deep_raftstereo.py
-----------------------
使用预训练 RAFT-Stereo 对已经完成极线校正的左右图像进行深度学习立体匹配。

输入：
    left_dis/   校正后的左图
    right_dis/  校正后的右图

输出：
    disparities_dl/000_disp.npy       float32，实际视差（单位：像素）
    disparities_dl/000_mask.npy       uint8，有效视差掩码
    disparities_dl/000_disp_color.png 仅用于查看的伪彩色视差图

RAFT-Stereo 的官方代码和权重不随本项目复制。运行前请准备：
    1. 一个 RAFT-Stereo 官方仓库目录，例如 ./raft-stereo
    2. 对应的 .pth 预训练权重

示例：
    python step5_deep_raftstereo.py \
        --raft-repo raft-stereo \
        --checkpoint raft-stereo/models/raftstereo-middlebury.pth \
        --scale 0.5 --valid-iters 12

注意：本脚本默认认为 step4_rectify.py 已经完成极线校正；不要把未校正的
原始双目图直接送入模型，否则视差和后续点云会失真。
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
import numpy as np


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def configure_console() -> None:
    """Windows 默认 GBK 控制台无法输出部分中文/emoji，启动时切换为 UTF-8。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def extract_number(path: Path) -> int:
    """从文件名末尾提取图像编号，兼容 left_000.jpg 等命名方式。"""
    numbers = re.findall(r"\d+", path.stem)
    return int(numbers[-1]) if numbers else -1


def image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"图像目录不存在：{directory}")
    return sorted(
        [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
        key=lambda p: (extract_number(p), p.name.lower()),
    )


def get_image_pairs(left_dir: Path, right_dir: Path) -> list[tuple[Path, Path, int]]:
    """按文件名中的编号匹配左右图，避免左右目录排序不一致时错配。"""
    left_files = image_files(left_dir)
    right_files = image_files(right_dir)

    left_by_number = {extract_number(p): p for p in left_files}
    right_by_number = {extract_number(p): p for p in right_files}
    common = sorted(n for n in left_by_number.keys() & right_by_number.keys() if n >= 0)

    if not common:
        raise RuntimeError(
            f"没有找到可匹配的图像对：{left_dir} ({len(left_files)})，"
            f"{right_dir} ({len(right_files)})。"
        )

    unmatched_left = sorted(set(left_by_number) - set(common))
    unmatched_right = sorted(set(right_by_number) - set(common))
    if unmatched_left:
        print(f"⚠️ 左图中没有对应右图的编号：{unmatched_left}")
    if unmatched_right:
        print(f"⚠️ 右图中没有对应左图的编号：{unmatched_right}")

    return [(left_by_number[n], right_by_number[n], n) for n in common]


def load_rgb(path: Path) -> np.ndarray:
    """读取为 H×W×3 的 RGB uint8 数组。"""
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("缺少 Pillow，请先安装 requirements_deep.txt。") from exc

    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def resize_rgb(image: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-8:
        return image

    from PIL import Image

    height, width = image.shape[:2]
    new_width = max(32, int(round(width * scale)))
    new_height = max(32, int(round(height * scale)))
    resample = getattr(Image, "Resampling", Image).BILINEAR
    resized = Image.fromarray(image).resize((new_width, new_height), resample)
    return np.asarray(resized, dtype=np.uint8)


def save_rgb(path: Path, image: np.ndarray) -> None:
    from PIL import Image

    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").save(path)


def jet_colormap(values: np.ndarray) -> np.ndarray:
    """不依赖 matplotlib/OpenCV 的 JET 伪彩色，用于保存视差预览图。"""
    values = np.asarray(values, dtype=np.float32)
    red = np.clip(1.5 - np.abs(4.0 * values - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * values - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * values - 1.0), 0.0, 1.0)
    return np.stack([red, green, blue], axis=-1) * 255.0


def save_disparity_preview(path: Path, disparity: np.ndarray, valid_mask: np.ndarray) -> None:
    valid = disparity[valid_mask]
    color = np.zeros((*disparity.shape, 3), dtype=np.uint8)

    if valid.size:
        low = float(np.percentile(valid, 2.0))
        high = float(np.percentile(valid, 98.0))
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            low = float(valid.min())
            high = float(valid.max())
        if high > low:
            normalized = np.clip((disparity - low) / (high - low), 0.0, 1.0)
            color = np.rint(jet_colormap(normalized)).astype(np.uint8)
            color[~valid_mask] = 0

    save_rgb(path, color)


def add_raft_import_path(raft_repo: Path) -> None:
    """让官方仓库的 core/ 代码可以被当前脚本导入。"""
    raft_repo = raft_repo.expanduser().resolve()
    core_dir = raft_repo / "core"
    if not (core_dir / "raft_stereo.py").is_file():
        raise FileNotFoundError(
            f"无效的 RAFT-Stereo 仓库目录：{raft_repo}\n"
            "应能找到 <raft_repo>/core/raft_stereo.py。"
        )

    # 官方 demo 同时需要把仓库根目录和 core 目录加入模块搜索路径。
    for candidate in (str(core_dir), str(raft_repo)):
        if candidate not in sys.path:
            sys.path.insert(0, candidate)


def build_model(args: argparse.Namespace):
    """加载官方 RAFT-Stereo 网络和检查点。"""
    try:
        import torch
        from raft_stereo import RAFTStereo
    except ImportError as exc:
        raise RuntimeError(
            "无法导入 PyTorch/RAFT-Stereo。请先安装 requirements_deep.txt，"
            "并通过 --raft-repo 指向官方 RAFT-Stereo 仓库。"
        ) from exc

    if args.device == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_name = args.device
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前 PyTorch 未检测到可用 GPU。请改用 --device cpu。")

    corr_implementation = args.corr_implementation
    if corr_implementation == "auto":
        # alt 是官方提供的纯 PyTorch 实现，CPU 和没有编译 CUDA sampler 的环境都可用。
        corr_implementation = "alt"

    model_args = argparse.Namespace(
        hidden_dims=[128, 128, 128],
        corr_implementation=corr_implementation,
        shared_backbone=args.shared_backbone,
        corr_levels=4,
        corr_radius=4,
        n_downsample=args.n_downsample,
        context_norm=args.context_norm,
        slow_fast_gru=args.slow_fast_gru,
        n_gru_layers=args.n_gru_layers,
        mixed_precision=bool(args.mixed_precision and device.type == "cuda"),
    )
    model = RAFTStereo(model_args)

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"找不到 RAFT-Stereo 权重：{checkpoint}\n"
            "请下载官方预训练权重，并通过 --checkpoint 指定 .pth 文件。"
        )

    payload = torch.load(checkpoint, map_location="cpu")
    if isinstance(payload, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in payload and isinstance(payload[key], dict):
                payload = payload[key]
                break
    if not isinstance(payload, dict):
        raise RuntimeError(f"无法识别权重文件格式：{checkpoint}")

    state_dict = {}
    for key, value in payload.items():
        if not isinstance(key, str) or not hasattr(value, "shape"):
            continue
        while key.startswith("module."):
            key = key[len("module.") :]
        state_dict[key] = value

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "RAFT-Stereo 权重与当前网络结构不匹配。\n"
            f"缺少参数（前5个）：{list(missing)[:5]}\n"
            f"多余参数（前5个）：{list(unexpected)[:5]}\n"
            "如果使用 realtime/RVC 权重，请使用其对应的网络配置参数。"
        )

    model.to(device)
    model.eval()
    return model, device, torch, model_args


def tensor_from_rgb(image: np.ndarray, torch, device):
    # Pillow 返回的数组可能是只读的；复制一份后再交给 torch，避免只读张量警告。
    array = np.ascontiguousarray(image).copy()
    tensor = torch.from_numpy(array).permute(2, 0, 1).float().unsqueeze(0)
    return tensor.to(device)


def predict_disparity(model, left: np.ndarray, right: np.ndarray, args, device, torch, model_args):
    """对一对校正图推理，返回与输入同尺寸的正视差。"""
    from utils.utils import InputPadder

    left_input = resize_rgb(left, args.scale)
    right_input = resize_rgb(right, args.scale)
    image_left = tensor_from_rgb(left_input, torch, device)
    image_right = tensor_from_rgb(right_input, torch, device)

    padder = InputPadder(image_left.shape, divis_by=32)
    image_left, image_right = padder.pad(image_left, image_right)

    with torch.inference_mode():
        _, flow_up = model(
            image_left,
            image_right,
            iters=args.valid_iters,
            test_mode=True,
        )

    # RAFT-Stereo 的输出是 x_right - x_left；左图视差定义为 x_left - x_right。
    flow = padder.unpad(flow_up).squeeze().detach().cpu().numpy().astype(np.float32)
    disparity = -flow

    original_height, original_width = left.shape[:2]
    input_height, input_width = left_input.shape[:2]
    if (input_height, input_width) != (original_height, original_width):
        from PIL import Image

        resized = Image.fromarray(disparity).resize(
            (original_width, original_height),
            getattr(Image, "Resampling", Image).BILINEAR,
        )
        disparity = np.asarray(resized, dtype=np.float32)
        # 视差是像素位移，横向缩放后要恢复到原图像素单位。
        disparity *= float(original_width) / float(input_width)

    valid_mask = np.isfinite(disparity)
    valid_mask &= disparity > args.min_disparity
    valid_mask &= disparity < args.max_disparity
    disparity = np.where(valid_mask, disparity, 0.0).astype(np.float32)
    return disparity, valid_mask.astype(np.uint8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用 RAFT-Stereo 对校正后的双目图像生成视差图。"
    )
    parser.add_argument("--left-dir", default="left_dis", help="校正后的左图目录")
    parser.add_argument("--right-dir", default="right_dis", help="校正后的右图目录")
    parser.add_argument(
        "--out-dir", default="disparities_dl", help="深度学习视差输出目录"
    )
    parser.add_argument(
        "--raft-repo",
        default="raft-stereo",
        help="官方 RAFT-Stereo 仓库目录（目录内应有 core/raft_stereo.py）",
    )
    parser.add_argument(
        "--checkpoint",
        default="raft-stereo/models/raftstereo-middlebury.pth",
        help="RAFT-Stereo .pth 预训练权重",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="推理设备：auto、cpu、cuda 或 cuda:0",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="模型输入缩放比例；CPU 可用 0.5，输出会恢复为原图尺寸和视差单位",
    )
    parser.add_argument(
        "--valid-iters",
        type=int,
        default=20,
        help="RAFT 迭代次数，越大通常越准但越慢",
    )
    parser.add_argument(
        "--corr-implementation",
        choices=["auto", "reg", "alt"],
        default="auto",
        help="相关性计算实现；auto/alt 不需要编译 CUDA 扩展",
    )
    parser.add_argument("--mixed-precision", action="store_true", help="CUDA 上启用混合精度")
    parser.add_argument("--shared-backbone", action="store_true")
    parser.add_argument("--slow-fast-gru", action="store_true")
    parser.add_argument("--n-gru-layers", type=int, default=3)
    parser.add_argument("--n-downsample", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument(
        "--context-norm",
        choices=["group", "batch", "instance", "none"],
        default="batch",
    )
    parser.add_argument("--min-disparity", type=float, default=0.1)
    parser.add_argument("--max-disparity", type=float, default=600.0)
    parser.add_argument("--max-pairs", type=int, default=0, help="只处理前 N 对，0 表示全部")
    return parser.parse_args()


def main() -> None:
    configure_console()
    args = parse_args()
    if args.scale <= 0:
        raise ValueError("--scale 必须大于 0")
    if args.valid_iters <= 0:
        raise ValueError("--valid-iters 必须大于 0")

    left_dir = Path(args.left_dir)
    right_dir = Path(args.right_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = get_image_pairs(left_dir, right_dir)
    if args.max_pairs > 0:
        pairs = pairs[: args.max_pairs]
    print(f"✅ 找到 {len(pairs)} 对校正图像")

    add_raft_import_path(Path(args.raft_repo))
    model, device, torch, model_args = build_model(args)
    print(f"✅ RAFT-Stereo 已加载，设备：{device}，相关性实现：{model_args.corr_implementation}")

    for index, (left_path, right_path, number) in enumerate(pairs, start=1):
        left = load_rgb(left_path)
        right = load_rgb(right_path)
        if left.shape != right.shape:
            raise ValueError(
                f"左右图像尺寸不一致：{left_path.name} {left.shape}，"
                f"{right_path.name} {right.shape}。请先重新采集或校正。"
            )

        print(f"[{index}/{len(pairs)}] {left_path.name} + {right_path.name}")
        disparity, valid_mask = predict_disparity(
            model, left, right, args, device, torch, model_args
        )

        output_id = number if number >= 0 else index - 1
        np.save(out_dir / f"{output_id:03d}_disp.npy", disparity)
        np.save(out_dir / f"{output_id:03d}_mask.npy", valid_mask)
        save_disparity_preview(
            out_dir / f"{output_id:03d}_disp_color.png", disparity, valid_mask.astype(bool)
        )

        valid = disparity[valid_mask.astype(bool)]
        ratio = float(valid.size) / float(valid_mask.size) * 100.0
        if valid.size:
            print(
                f"   ✅ 有效像素：{ratio:.1f}%；视差范围："
                f"{float(valid.min()):.2f} - {float(valid.max()):.2f} px"
            )
        else:
            print("   ⚠️ 没有通过视差阈值的有效像素")

    print(f"🎉 深度学习视差生成完成：{out_dir.resolve()}")
    print("   .npy 保存的是实际浮点视差，step6_PointCloud.py 可直接读取。")


if __name__ == "__main__":
    main()
