"""共享的 IGEV++ 推理、视差可视化和点云辅助函数。

IGEV++ 官方仓库位于 ``igev-plusplus``，本文件只负责推理，不包含训练逻辑。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def configure_console() -> None:
    """兼容 Windows 默认 GBK 控制台。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def add_igev_repo_to_path(repo_dir: str | Path) -> Path:
    repo = Path(repo_dir).expanduser().resolve()
    if not (repo / "core" / "igev_stereo.py").is_file():
        raise FileNotFoundError(
            f"无效的 IGEV++ 仓库目录：{repo}\n"
            "应能找到 <repo>/core/igev_stereo.py。"
        )
    repo_text = str(repo)
    core_text = str(repo / "core")
    for candidate in (repo_text, core_text):
        if candidate not in sys.path:
            sys.path.insert(0, candidate)
    return repo


def _resolve_device(torch, device_name: str):
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前 PyTorch 没有可用 GPU。")
    return device


def _strip_module_prefix(state_dict: dict) -> dict:
    stripped = {}
    for key, value in state_dict.items():
        if not isinstance(key, str) or not hasattr(value, "shape"):
            continue
        while key.startswith("module."):
            key = key[len("module.") :]
        stripped[key] = value
    return stripped


class IGEVStereoRunner:
    """加载一次 IGEV++，然后重复处理校正后的 RGB 双目图像。"""

    def __init__(
        self,
        repo_dir: str | Path,
        checkpoint: str | Path,
        device: str = "auto",
        mixed_precision: bool = True,
        precision_dtype: str = "float16",
        valid_iters: int = 16,
        max_disp: int = 768,
    ) -> None:
        if valid_iters <= 0:
            raise ValueError("valid_iters 必须大于 0")

        add_igev_repo_to_path(repo_dir)
        try:
            import torch
            from core.igev_stereo import IGEVStereo
            from core.utils.utils import InputPadder
        except ImportError as exc:
            raise RuntimeError(
                "无法导入 IGEV++。请确认 G:\\DeepLearning\\py310 中已安装 "
                "torch、torchvision、timm==0.5.4 和 Pillow。"
            ) from exc

        self.torch = torch
        self.device = _resolve_device(torch, device)
        self.padder_cls = InputPadder
        self.valid_iters = valid_iters
        self.max_disp = max_disp

        if precision_dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError("precision_dtype 必须是 float16、bfloat16 或 float32")
        if self.device.type != "cuda":
            mixed_precision = False
            precision_dtype = "float32"

        model_args = SimpleNamespace(
            hidden_dims=[128, 128, 128],
            corr_levels=2,
            corr_radius=4,
            n_downsample=2,
            n_gru_layers=3,
            max_disp=max_disp,
            s_disp_range=48,
            m_disp_range=96,
            l_disp_range=192,
            s_disp_interval=1,
            m_disp_interval=2,
            l_disp_interval=4,
            mixed_precision=bool(mixed_precision),
            precision_dtype=precision_dtype,
        )
        self.model_args = model_args
        self.model = IGEVStereo(model_args)

        checkpoint_path = Path(checkpoint).expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"找不到 IGEV++ 权重：{checkpoint_path}")
        payload = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(payload, dict) and "state_dict" in payload:
            payload = payload["state_dict"]
        if not isinstance(payload, dict):
            raise RuntimeError(f"无法识别 IGEV++ 权重格式：{checkpoint_path}")

        state_dict = _strip_module_prefix(payload)
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                "IGEV++ 权重与网络结构不匹配。\n"
                f"缺少参数（前5个）：{list(missing)[:5]}\n"
                f"多余参数（前5个）：{list(unexpected)[:5]}"
            )

        self.model.to(self.device).eval()

    @property
    def device_name(self) -> str:
        return str(self.device)

    def predict_rgb(
        self,
        left_rgb: np.ndarray,
        right_rgb: np.ndarray,
        scale: float = 1.0,
    ) -> tuple[np.ndarray, float]:
        """返回原图尺寸的正视差和推理耗时（毫秒）。"""
        if left_rgb.shape != right_rgb.shape:
            raise ValueError(f"左右图尺寸不一致：{left_rgb.shape} vs {right_rgb.shape}")
        if left_rgb.ndim != 3 or left_rgb.shape[2] != 3:
            raise ValueError("输入图像必须是 H×W×3 RGB 数组")
        if scale <= 0:
            raise ValueError("scale 必须大于 0")

        left_input = _resize_rgb(left_rgb, scale)
        right_input = _resize_rgb(right_rgb, scale)
        left_tensor = self._to_tensor(left_input)
        right_tensor = self._to_tensor(right_input)
        padder = self.padder_cls(left_tensor.shape, divis_by=32)
        left_tensor, right_tensor = padder.pad(left_tensor, right_tensor)

        if self.device.type == "cuda":
            torch = self.torch
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        with self.torch.inference_mode():
            disparity = self.model(
                left_tensor,
                right_tensor,
                iters=self.valid_iters,
                test_mode=True,
            )
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        disparity = (
            padder.unpad(disparity)
            .float()
            .squeeze()
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        original_height, original_width = left_rgb.shape[:2]
        input_height, input_width = left_input.shape[:2]
        if (input_height, input_width) != (original_height, original_width):
            disparity = _resize_float(disparity, (original_width, original_height))
            disparity *= float(original_width) / float(input_width)

        valid = np.isfinite(disparity) & (disparity > 0.1) & (disparity < self.max_disp)
        return np.where(valid, disparity, 0.0).astype(np.float32), elapsed_ms

    def _to_tensor(self, image_rgb: np.ndarray):
        image = np.ascontiguousarray(image_rgb).copy()
        return self.torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(0).to(self.device)


def _resize_rgb(image: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-8:
        return image
    from PIL import Image

    height, width = image.shape[:2]
    new_size = (max(32, int(round(width * scale))), max(32, int(round(height * scale))))
    resample = getattr(Image, "Resampling", Image).BILINEAR
    return np.asarray(Image.fromarray(image).resize(new_size, resample), dtype=np.uint8)


def _resize_float(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    resample = getattr(Image, "Resampling", Image).BILINEAR
    return np.asarray(Image.fromarray(image).resize(size, resample), dtype=np.float32).copy()


def colorize_disparity(
    disparity: np.ndarray,
    valid_mask: np.ndarray | None = None,
    low_percentile: float = 2.0,
    high_percentile: float = 98.0,
) -> np.ndarray:
    """生成 OpenCV BGR 伪彩色图，不改变原始视差。"""
    import cv2

    disparity = np.asarray(disparity, dtype=np.float32)
    if valid_mask is None:
        valid_mask = np.isfinite(disparity) & (disparity > 0)
    else:
        valid_mask = valid_mask.astype(bool)

    result = np.zeros((*disparity.shape, 3), dtype=np.uint8)
    values = disparity[valid_mask]
    if values.size == 0:
        return result
    low = float(np.percentile(values, low_percentile))
    high = float(np.percentile(values, high_percentile))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low, high = float(values.min()), float(values.max())
    if high <= low:
        result[valid_mask] = (255, 255, 255)
        return result

    normalized = np.clip((disparity - low) / (high - low) * 255.0, 0, 255).astype(np.uint8)
    result = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
    result[~valid_mask] = 0
    return result


def load_q_matrix(calib_file: str | Path) -> np.ndarray:
    import cv2

    fs = cv2.FileStorage(str(calib_file), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise RuntimeError(f"无法打开双目标定文件：{calib_file}")
    q = fs.getNode("Q").mat()
    fs.release()
    if q is None or q.shape != (4, 4):
        raise RuntimeError("标定文件中的 Q 矩阵无效")
    return q


def load_rectification_maps(calib_file: str | Path, image_size: tuple[int, int]):
    import cv2

    fs = cv2.FileStorage(str(calib_file), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise RuntimeError(f"无法打开双目标定文件：{calib_file}")
    left_cam = fs.getNode("left_camera_matrix").mat()
    left_dist = fs.getNode("left_distortion_coefficients").mat()
    right_cam = fs.getNode("right_camera_matrix").mat()
    right_dist = fs.getNode("right_distortion_coefficients").mat()
    r1 = fs.getNode("R1").mat()
    r2 = fs.getNode("R2").mat()
    p1 = fs.getNode("P1").mat()
    p2 = fs.getNode("P2").mat()
    fs.release()
    nodes = (left_cam, left_dist, right_cam, right_dist, r1, r2, p1, p2)
    if any(node is None for node in nodes):
        raise RuntimeError("双目标定文件缺少极线校正参数")

    left_map = cv2.initUndistortRectifyMap(
        left_cam, left_dist, r1, p1, image_size, cv2.CV_32FC1
    )
    right_map = cv2.initUndistortRectifyMap(
        right_cam, right_dist, r2, p2, image_size, cv2.CV_32FC1
    )
    return left_map, right_map


def reproject_to_pointcloud(
    left_bgr: np.ndarray,
    disparity: np.ndarray,
    q_matrix: np.ndarray,
    min_depth: float = 0.05,
    max_depth: float = 100.0,
):
    import cv2

    points = cv2.reprojectImageTo3D(disparity.astype(np.float32), q_matrix)
    valid = np.isfinite(points).all(axis=2)
    valid &= np.isfinite(disparity) & (disparity > 0)
    valid &= points[:, :, 2] > min_depth
    valid &= points[:, :, 2] < max_depth
    colors_rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB)
    return points[valid], colors_rgb[valid]


def write_ply_rgb(path: str | Path, points: np.ndarray, colors_rgb: np.ndarray) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(points)
    colors_rgb = np.asarray(colors_rgb)
    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    colors_rgb = colors_rgb[valid]
    with path.open("w", encoding="ascii") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(points)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for point, color in zip(points, colors_rgb):
            r, g, b = [max(0, min(255, int(value))) for value in color]
            handle.write(
                f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} {r} {g} {b}\n"
            )
    return int(len(points))
