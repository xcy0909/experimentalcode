"""双目长度测量、重复性统计和可独立打开的 HTML 实验报告。无需额外依赖。"""
from __future__ import annotations

import csv
import hashlib
import html
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


class MeasurementError(ValueError):
    """数据不足以可靠地计算当前端点的长度。"""


class EndpointMeasurementError(MeasurementError):
    def __init__(self, index, message):
        self.index = index
        super().__init__(f"{'AB'[index]}: {message}")


def calibration_image_size(calib_file, explicit_size=None):
    """优先读双目标定尺寸，兼容旧项目中同目录的左相机标定尺寸。"""
    if explicit_size is not None:
        size = tuple(map(int, explicit_size))
        if min(size) <= 0:
            raise ValueError("标定尺寸必须为正数")
        return size
    for path in (Path(calib_file), Path(calib_file).parent / "camera_calibration_left.xml"):
        if not path.is_file():
            continue
        fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
        try:
            width, height = fs.getNode("image_width"), fs.getNode("image_height")
            if not width.empty() and not height.empty():
                return int(width.real()), int(height.real())
        finally:
            fs.release()
    raise ValueError("标定文件未记录图像尺寸，请通过 --calibration-size 宽 高 指定标定时的单目尺寸")


def measure_length(disparity, q_matrix, endpoints, *, unit_to_mm=1000.0,
                   radius=1, max_spread_px=3.0, min_depth_mm=50.0,
                   max_depth_mm=20000.0, expected_size=None):
    """Q@[u,v,d,1] 齐次除法后求两端点的欧氏距离；视差必须为实际像素值。"""
    disp = np.asarray(disparity)
    q = np.asarray(q_matrix, dtype=np.float64)
    if disp.ndim != 2 or q.shape != (4, 4) or not np.isfinite(q).all():
        raise MeasurementError("Invalid disparity or Q matrix")
    if not np.issubdtype(disp.dtype, np.floating):
        raise MeasurementError("Use float disparity in pixels; convert SGBM int16 / 16 first")
    if expected_size is not None and disp.shape[::-1] != tuple(expected_size):
        raise MeasurementError(f"Calibration size mismatch: {disp.shape[::-1]} vs {expected_size}")
    if (not np.isfinite(unit_to_mm) or unit_to_mm <= 0 or radius < 0
            or int(radius) != radius or not np.isfinite(max_spread_px) or max_spread_px < 0
            or not 0 <= min_depth_mm < max_depth_mm < np.inf):
        raise ValueError("Invalid measurement settings")
    if len(endpoints) != 2 or tuple(endpoints[0]) == tuple(endpoints[1]):
        raise MeasurementError("Select two different endpoints")
    height, width = disp.shape
    samples = []
    for index, pixel in enumerate(endpoints):
        u, v = map(int, pixel)
        if tuple(pixel) != (u, v) or not (0 <= u < width and 0 <= v < height):
            raise EndpointMeasurementError(index, "endpoint must be a pixel inside the image")
        center = float(disp[v, u])
        if not np.isfinite(center) or center <= 0:
            raise EndpointMeasurementError(index, "no valid disparity")
        patch = disp[max(0, v-radius):min(height, v+radius+1),
                     max(0, u-radius):min(width, u+radius+1)]
        values = patch[np.isfinite(patch) & (patch > 0)]
        if len(values) < max(1, int(np.ceil(patch.size * 0.6))):
            raise EndpointMeasurementError(index, "too few valid disparities nearby")
        spread = float(np.ptp(values))
        if spread > max_spread_px:
            raise EndpointMeasurementError(index, f"disparity jump {spread:.1f} px (limit {max_spread_px:g})")
        d = float(np.median(values))
        homogeneous = q @ np.array([u, v, d, 1.0])
        if not np.isfinite(homogeneous).all() or abs(homogeneous[3]) < 1e-12:
            raise EndpointMeasurementError(index, "invalid 3D reprojection")
        xyz = homogeneous[:3] / homogeneous[3] * unit_to_mm
        if not np.isfinite(xyz).all() or not min_depth_mm < xyz[2] < max_depth_mm:
            raise EndpointMeasurementError(index, "depth outside the measurement range")
        samples.append({"pixel": [u, v], "disparity_px": d,
                        "spread_px": spread, "xyz_mm": xyz.tolist()})
    length = float(np.linalg.norm(np.subtract(samples[0]["xyz_mm"], samples[1]["xyz_mm"])))
    if not np.isfinite(length) or length <= 0:
        raise MeasurementError("Invalid measured length")
    return {"length_mm": length, "endpoints": samples}


def summarize(lengths, reference_mm, tolerance_mm):
    values = np.asarray(lengths, dtype=np.float64)
    if (values.ndim != 1 or not np.isfinite(values).all() or np.any(values <= 0)
            or not np.isfinite(reference_mm) or reference_mm <= 0
            or not np.isfinite(tolerance_mm) or tolerance_mm <= 0):
        raise ValueError("尺寸、真实值和允许误差必须为有限正数")
    n = len(values)
    result = {"n": n, "reference_mm": float(reference_mm), "tolerance_mm": float(tolerance_mm)}
    if not n:
        return result
    errors = values - reference_mm
    result.update({
        "mean_mm": float(values.mean()), "bias_mm": float(errors.mean()),
        "mae_mm": float(np.abs(errors).mean()), "rmse_mm": float(np.sqrt(np.mean(errors**2))),
        "max_abs_error_mm": float(np.abs(errors).max()),
        "mean_relative_error_pct": float(np.abs(errors).mean() / reference_mm * 100),
        "std_mm": float(values.std(ddof=1)) if n >= 2 else None,
        "range_mm": float(np.ptp(values)) if n >= 2 else None,
        "within_tolerance_pct": float(np.mean(np.abs(errors) <= tolerance_mm) * 100),
    })
    return result


def error_curve_svg(rows, tolerance_mm):
    """报告用矢量曲线：单次有符号误差和相对本组均值的偏差。"""
    errors = np.array([r["error_mm"] for r in rows], dtype=float)
    deviations = errors - errors.mean() if len(errors) else errors
    limit = max(float(np.max(np.abs(errors))) if len(errors) else 0,
                float(np.max(np.abs(deviations))) if len(errors) else 0, tolerance_mm, 0.1) * 1.2
    x = lambda i: 75 + (i / max(len(rows)-1, 1)) * 790
    y = lambda v: 190 - v / limit * 125
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="390" viewBox="0 0 960 390">',
             '<rect width="960" height="390" fill="white"/>',
             '<g font-family="sans-serif" font-size="14" fill="#334155">',
             '<text x="75" y="28">Measurement errors (mm)</text>']
    for value in np.linspace(-limit, limit, 5):
        py = y(value)
        parts.append(f'<path d="M75 {py:.2f} H865" stroke="#e2e8f0"/>')
        parts.append(f'<text x="12" y="{py+5:.2f}">{value:.3f}</text>')
    for value in (-tolerance_mm, tolerance_mm):
        parts.append(f'<path d="M75 {y(value):.2f} H865" stroke="#e11d48" stroke-dasharray="6 4"/>')
    for series, color in ((errors, "#2563eb"), (deviations, "#16a34a")):
        coords = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(series))
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
        for i, value in enumerate(series):
            parts.append(f'<circle cx="{x(i):.2f}" cy="{y(value):.2f}" r="3" fill="{color}"/>')
    for i in sorted(set([0, max(0, len(rows)-1)] + list(range(0, len(rows), max(1, len(rows)//10))))):
        if i < len(rows):
            parts.append(f'<text x="{x(i):.2f}" y="338">{i+1}</text>')
    parts.extend(['<text x="360" y="360">Measurement index</text>',
                  '<text x="75" y="382" fill="#2563eb">Measured - reference</text>',
                  '<text x="340" y="382" fill="#16a34a">Measured - mean</text>',
                  '<text x="620" y="382" fill="#e11d48">Dashed: tolerance</text>', '</g></svg>'])
    return "\n".join(parts)


class MeasurementSession:
    """一组固定真实尺寸的测量；同一捕获帧不能作为两次独立测量。"""
    def __init__(self, output_dir, reference_mm, object_name="object", tolerance_mm=1.0,
                 metadata=None):
        summarize([], reference_mm, tolerance_mm)
        self.output_dir = Path(output_dir)
        self.reference_mm, self.tolerance_mm = float(reference_mm), float(tolerance_mm)
        self.object_name = object_name
        self.metadata = metadata or {}
        self.rows = []
        self.used_frames = set()

    def record(self, result, frame_id, left_bgr, disparity, *, mode="manual", q_matrix=None):
        frame_id = str(frame_id)
        if frame_id in self.used_frames:
            raise MeasurementError("This frame is already recorded; acquire a new frame")
        length = float(result["length_mm"])
        if not np.isfinite(length) or length <= 0:
            raise MeasurementError("Invalid measured length")
        index = len(self.rows) + 1
        self.output_dir.mkdir(parents=True, exist_ok=True)
        stem = f"sample_{index:03d}"
        image = left_bgr.copy()
        endpoints = [tuple(e["pixel"]) for e in result["endpoints"]]
        cv2.line(image, endpoints[0], endpoints[1], (0, 255, 255), 2, cv2.LINE_AA)
        for point in endpoints:
            cv2.circle(image, point, 5, (0, 0, 255), 2)
        cv2.putText(image, f"{length:.3f} mm | true {self.reference_mm:.3f} mm",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise OSError("无法编码测量截图")
        encoded.tofile(str(self.output_dir / f"{stem}.png"))
        np.savez_compressed(self.output_dir / f"{stem}_data.npz", disparity=disparity,
                            left_bgr=left_bgr, q_matrix=q_matrix,
                            endpoints=np.asarray(endpoints, dtype=np.int32))
        row = {"index": index, "timestamp": datetime.now().astimezone().isoformat(),
               "frame_id": frame_id, "object": self.object_name, "mode": mode,
               "reference_mm": self.reference_mm, "measured_mm": length,
               "error_mm": length - self.reference_mm,
               "abs_error_mm": abs(length - self.reference_mm),
               "relative_error_pct": abs(length - self.reference_mm) / self.reference_mm * 100,
               "within_tolerance": abs(length - self.reference_mm) <= self.tolerance_mm,
               "evidence": f"{stem}.png", "data": f"{stem}_data.npz"}
        for name, endpoint in zip(("a", "b"), result["endpoints"]):
            row.update({f"{name}_u": endpoint["pixel"][0], f"{name}_v": endpoint["pixel"][1],
                        f"{name}_disparity_px": endpoint["disparity_px"],
                        f"{name}_spread_px": endpoint["spread_px"]})
            row.update({f"{name}_{axis}_mm": value for axis, value in zip("xyz", endpoint["xyz_mm"])})
        self.rows.append(row)
        self.used_frames.add(frame_id)
        self.export()
        return row

    def export(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        stats = summarize([r["measured_mm"] for r in self.rows], self.reference_mm, self.tolerance_mm)
        if self.rows:
            with (self.output_dir / "measurements.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
                writer.writeheader()
                writer.writerows(self.rows)
        with (self.output_dir / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(stats))
            writer.writeheader()
            writer.writerow(stats)
        (self.output_dir / "session.json").write_text(json.dumps({
            "object": self.object_name, "metadata": self.metadata, "summary": stats,
            "measurements": self.rows}, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        svg = error_curve_svg(self.rows, self.tolerance_mm)
        (self.output_dir / "error_curve.svg").write_text(svg, encoding="utf-8")
        labels = {"n": "有效测量次数", "reference_mm": "真实长度 (mm)", "tolerance_mm": "允许绝对误差 (mm)",
                  "mean_mm": "测量均值 (mm)", "bias_mm": "有符号平均误差 (mm)",
                  "mae_mm": "平均绝对误差 MAE (mm)", "rmse_mm": "均方根误差 RMSE (mm)",
                  "max_abs_error_mm": "最大绝对误差 (mm)", "mean_relative_error_pct": "平均绝对相对误差 (%)",
                  "std_mm": "重复性：样本标准差 (mm)", "range_mm": "重复性：极差 (mm)",
                  "within_tolerance_pct": "允许误差内比例 (%)"}
        format_value = lambda v: "不足两次，无法计算" if v is None else f"{v:.3f}"
        summary_html = "".join(f"<tr><td>{labels[k]}</td><td>{format_value(v)}</td></tr>" for k,v in stats.items())
        table_html = "".join(
            f'<tr><td>{r["index"]}</td><td>{r["reference_mm"]:.3f}</td>'
            f'<td>{r["measured_mm"]:.3f}</td><td>{r["error_mm"]:+.3f}</td>'
            f'<td>{r["abs_error_mm"]:.3f}</td><td>{r["relative_error_pct"]:.3f}</td>'
            f'<td>{"是" if r["within_tolerance"] else "否"}</td><td>{html.escape(r["mode"])}</td>'
            f'<td><a href="{r["evidence"]}">截图</a> / <a href="{r["data"]}">原始数据</a></td></tr>'
            for r in self.rows)
        conclusion = "尚无实测数据，无法判断测量精度。"
        if stats["n"]:
            conclusion = (f'本组 {stats["n"]} 次记录的最大绝对误差为 {stats["max_abs_error_mm"]:.3f} mm，'
                          f'允许误差内比例为 {stats["within_tolerance_pct"]:.1f}%。')
            conclusion += (" 仅一次记录，尚未完成重复精度验证。" if stats["n"] < 2 else
                           f' 样本标准差为 {stats["std_mm"]:.3f} mm；重复性与绝对误差须分别评价。')
        modes = {r["mode"] for r in self.rows}
        if "fixed_pixels" in modes:
            conclusion += " 包含固定像素连续采样：反映静止相机/物体的时间稳定性，不包含重新定位与选点误差。"
        if self.metadata.get("synthetic"):
            conclusion = "【合成测试数据，非真实物体精度实验】" + conclusion
        meta = html.escape(json.dumps(self.metadata, ensure_ascii=False, indent=2))
        data_label = "【合成数据测试示例，非实物实验】" if self.metadata.get("synthetic") else ""
        report = f'''<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<title>双目测量精度验证</title><style>body{{font:16px/1.6 sans-serif;max-width:1100px;margin:32px auto;padding:0 24px;color:#182234}}
table{{border-collapse:collapse;width:100%;margin:16px 0}}td,th{{border:1px solid #ccd5df;padding:7px;text-align:left}}
th{{background:#eef3f9}}svg{{max-width:100%;height:auto}}pre{{white-space:pre-wrap}}h1,h2{{color:#173d76}}
@media print{{body{{margin:0}}a{{color:inherit}}}}</style>
<h1>{data_label}双目视觉测量精度验证实验</h1><p>物体/测量边：{html.escape(self.object_name)}</p>
<h2>实验方法</h2><p>使用校正左图中的两端点及浮点视差，经标定 Q 矩阵反投影得到三维坐标，
长度 L = ‖P₁ − P₂‖，统一换算为毫米。端点局部取有效视差中位数，并拒绝无效点或视差突变邻域。</p>
<p>有符号误差 eᵢ = Lᵢ − L真；MAE = mean(|eᵢ|)；RMSE = sqrt(mean(eᵢ²))；
重复性采用样本标准差 s = sqrt(Σ(Lᵢ − L均)²/(n−1)) 和极差 max(Lᵢ) − min(Lᵢ)。</p>
<h2>实验结果</h2><table><tr><th>指标</th><th>结果</th></tr>{summary_html}</table>
<table><tr><th>次数</th><th>真值 mm</th><th>测值 mm</th><th>误差 mm</th><th>绝对误差 mm</th>
<th>相对误差 %</th><th>容差内</th><th>采样模式</th><th>依据</th></tr>{table_html}</table>
<h2>误差曲线</h2>{svg}<p>蓝线：测量值减真值；绿线：测量值减本组均值；红虚线：±允许误差。</p>
<h2>结论与实验条件</h2><p>{conclusion}</p>
<p>毫米数值输出并不代表达到毫米级准确度。需要核实真实棋盘格尺寸、标定单位、物体真值、标定/采集分辨率和选点位置。
同一冻结帧只记录一次；建议同一条件下至少 10 次独立采样，固定像素采样时相机与物体必须静止。
未通过的有效测量也计入统计；被拒绝的无效采样原因另见 events.jsonl（实时模式）。</p>
<p>请在实验报告中补充：实物照片、真值测量工具及其分辨率、拍摄距离、光照、标定棋盘格实测边长。
输出的小数位只表示数值分辨率；本报告没有给出完整的测量不确定度预算。</p>
<details><summary>参数及来源记录</summary><pre>{meta}</pre></details></html>'''
        (self.output_dir / "report.html").write_text(report, encoding="utf-8")
        return stats


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
