"""旋转 XA cine：由 DICOM 帧时间、机架角度和 ECG 构建重建输入。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .meta import CArmGeometry, FrameInfo, RotatedParameters, XRayMeta


def read_dicom_header(path: Path):
    try:
        from pydicom import dcmread
    except ImportError as exc:
        raise ImportError("DICOM loading requires pydicom (pip install -e '.[dicom]')") from exc
    return dcmread(path, stop_before_pixels=True)


def _read_heart_rate(directory: Path) -> float:
    for name in ("EXG.txt", "ECG.txt"):
        path = directory / name
        if path.is_file():
            values = re.findall(r"\bnHeartRate:\s*([+-]?\d+(?:\.\d+)?)",
                                path.read_text(encoding="utf-8-sig"))
            rates = [float(value) for value in values if float(value) > 0]
            if not rates:
                raise ValueError(f"no positive nHeartRate values in {path}")
            return float(np.median(rates))
    raise FileNotFoundError(f"EXG.txt or ECG.txt not found in {directory}")


@dataclass
class XACine:
    path: Path
    frame_indices: list[int]
    black_level: float
    white_level: float
    intensity_alpha: float

    def read_frame(self, index: int) -> np.ndarray:
        from pydicom.pixels import pixel_array

        frame_index = self.frame_indices[index]
        pixels = pixel_array(self.path, index=frame_index).astype(np.float32)
        intensity = (pixels - self.black_level) / (self.white_level - self.black_level)
        # Beer–Lambert：I = exp(-τ)。对光学厚度 τ = -log(I) 乘 alpha，
        # 等价于对归一化透射强度取 I ** alpha，并保留原始灰度的单调方向。
        return np.power(np.clip(intensity, 0.0, 1.0), self.intensity_alpha)


@dataclass
class XARaw:
    path: Path
    shape: tuple[int, int]
    start_frame: int
    p_low: float
    p_high: float

    @classmethod
    def calibrate(cls, path: Path, shape: tuple[int, int], start_frame: int, count: int) -> XARaw:
        offset = start_frame * shape[0] * shape[1] * np.dtype("<f4").itemsize
        pixels = np.memmap(path, mode="r", dtype="<f4", offset=offset, shape=(count, *shape))
        frames = pixels.astype(np.float32)
        cls._apply_png_gamma(frames, path)
        p_low, p_high = np.percentile(frames.ravel(), [0.01, 99.9], overwrite_input=True)
        return cls(path, shape, start_frame, float(np.float32(p_low)), float(np.float32(p_high)))

    @staticmethod
    def _apply_png_gamma(pixels: np.ndarray, path: Path) -> None:
        # 临时修正：照模拟数据导出 PNG 的顺序做 exp(-τ) 和 gamma 校正。
        if not np.isfinite(pixels).all():
            raise ValueError(f"nonfinite RAW line integral: {path}")
        np.negative(pixels, out=pixels)
        np.exp(pixels, out=pixels)
        np.power(pixels, 0.1, out=pixels)
        if not np.isfinite(pixels).all():
            raise ValueError(f"nonfinite RAW transmission after preprocessing: {path}")

    def read_frame(self, index: int) -> np.ndarray:
        offset = (self.start_frame + index) * self.shape[0] * self.shape[1] * np.dtype("<f4").itemsize
        pixels = np.memmap(self.path, mode="r", dtype="<f4", offset=offset, shape=self.shape)
        frame = pixels.astype(np.float32)
        self._apply_png_gamma(frame, self.path)
        # 临时修正：使用整个造影序列的分位数，并复现无噪声的 PNG 量化。
        frame -= self.p_low
        frame /= max(float(np.float32(self.p_high) - np.float32(self.p_low)), 1e-8)
        np.clip(frame, 0.0, 1.0, out=frame)
        frame *= 255.0
        np.rint(frame, out=frame)
        frame /= 255.0
        return frame


def _alpha_from_peak(samples: np.ndarray, black: float, white: float) -> tuple[float, float | None]:
    # 去除接近黑白端点的像素，减少准直边缘和空气峰的影响。
    normalized = (samples.astype(np.float32) - black) / (white - black)
    interior = normalized[(normalized > 0.02) & (normalized < 0.98)]
    if not interior.size:
        return 0.4, None

    counts, edges = np.histogram(interior, bins=128, range=(0.02, 0.98))
    smoothed = np.convolve(counts, [1, 2, 3, 2, 1], mode="same")
    peak_bin = int(smoothed.argmax())
    if smoothed[peak_bin] <= 1.2 * np.median(smoothed):
        return 0.4, None
    peak = float((edges[peak_bin] + edges[peak_bin + 1]) / 2)
    # 峰值映射到与已有重建输入相近的中间灰度，限制极端序列的校正幅度。
    alpha = float(np.clip(np.log(0.35) / np.log(peak), 0.15, 3.0))
    return alpha, peak


def _intensity_calibration(
    path: Path, indices: list[int], intensity_alpha: float | str,
) -> tuple[float, float, float, float | None]:
    from pydicom.pixels import pixel_array

    sampled = np.linspace(indices[0], indices[-1], min(16, len(indices)), dtype=int)
    images = [pixel_array(path, index=int(i))[::8, ::8].copy() for i in sampled]
    pixels = np.concatenate([image.ravel() for image in images])
    black, white = map(float, np.percentile(pixels, [0.1, 99.9]))
    if white <= black:
        # 稀疏或小幅图像的百分位可能重合，优先保留样本中的实际灰度跨度。
        black = float(pixels.min())
        white = max(float(pixels.max()), black + 1.0)
    if intensity_alpha != "auto":
        return black, white, float(intensity_alpha), None

    height, width = images[0].shape
    border_y, border_x = height // 5, width // 5
    central = [im[border_y:height - border_y, border_x:width - border_x].ravel() for im in images]
    alpha, peak = _alpha_from_peak(np.concatenate(central), black, white)
    return black, white, alpha, peak


def _frame_times(ds, count: int, fps: float) -> np.ndarray:
    if "FrameTimeVector" in ds:
        increments = np.asarray(ds.FrameTimeVector, dtype=np.float64)
        if (increments.shape != (count,) or not np.isfinite(increments).all()
                or increments[0] != 0 or np.any(increments[1:] <= 0)):
            raise ValueError("invalid XA FrameTimeVector")
        return np.cumsum(increments) / 1000.0
    step_s = float(ds.get("FrameTime", 0)) / 1000.0
    return np.arange(count, dtype=np.float64) * (step_s or 1.0 / fps)


def _frame_angles(ds, axis: str, count: int) -> np.ndarray:
    start = float(ds.get(f"Positioner{axis}Angle", 0))
    offsets = ds.get(f"Positioner{axis}AngleIncrement")
    if offsets is None:
        return np.full(count, start)
    offsets = np.atleast_1d(np.asarray(offsets, dtype=np.float64))
    if offsets.shape != (count,):
        raise ValueError(f"expected one XA {axis.lower()} angle offset per frame")
    return start + offsets


def load_xa_meta(path: Path, *, intensity_alpha: float | str = 0.4,
                 raw_path: Path | None = None) -> XRayMeta:
    ds = read_dicom_header(path)
    count = int(ds.get("NumberOfFrames", 1))
    if ds.Modality != "XA" or count < 2 or int(ds.SamplesPerPixel) != 1:
        raise ValueError(f"expected a multi-frame grayscale XA DICOM: {path}")
    if raw_path is None and intensity_alpha != "auto" and (
        isinstance(intensity_alpha, bool) or not isinstance(intensity_alpha, (int, float))
        or not np.isfinite(intensity_alpha) or intensity_alpha <= 0
    ):
        raise ValueError('data.xa_intensity_alpha must be a positive finite number or "auto"')

    bpm = _read_heart_rate(path.parent)
    fps = float(ds.get("CineRate", ds.get("RecommendedDisplayFrameRate", 0)))
    if fps <= 0 and float(ds.get("FrameTime", 0)) > 0:
        fps = 1000.0 / float(ds.FrameTime)
    if fps <= 0 and "FrameTimeVector" in ds:
        fps = 1000.0 / float(np.median(np.asarray(ds.FrameTimeVector, dtype=np.float64)[1:]))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"missing valid XA frame rate: {path}")

    # 前半段未注入造影剂，后半段用于带背景重建。
    indices = list(range(count // 2, count))
    times = _frame_times(ds, count, fps)[indices]
    times -= times[0]
    cycles = times * bpm / 60.0
    # DICOM 毫秒间隔的小数舍入可能让整周期落在 0 或 1 的任意一侧。
    nearest_cycle = np.rint(cycles)
    at_cycle_boundary = np.isclose(cycles, nearest_cycle, rtol=0, atol=1e-8)
    cycles[at_cycle_boundary] = nearest_cycle[at_cycle_boundary]
    phase = cycles % 1.0
    alpha = _frame_angles(ds, "Primary", count)[indices]
    beta = _frame_angles(ds, "Secondary", count)[indices]
    frames = [FrameInfo(i, float(t), float(p), float(a), float(b))
              for i, (t, p, a, b) in enumerate(zip(times, phase, alpha, beta))]
    duration = float(times[-1])
    velocity = float(alpha[-1] - alpha[0]) / duration if duration > 0 else 0.0

    height, width = int(ds.Rows), int(ds.Columns)
    dely, delx = map(float, ds.ImagerPixelSpacing)
    sdd, sod = float(ds.DistanceSourceToDetector), float(ds.DistanceSourceToPatient)
    # XA 投影没有配套体数据时，以等中心视野给出居中的重建体。
    size = np.array([256, 256, 256], dtype=np.float64)
    fov = np.array([width * delx, width * delx, height * dely]) * sod / sdd
    affine = np.diag([*(fov / size), 1.0])
    affine[:3, 3] = -fov / 2
    metadata = {"heart_rate_bpm": bpm}
    if raw_path is None:
        black, white, calibrated_alpha, peak = _intensity_calibration(path, indices, intensity_alpha)
        cine = XACine(path, indices, black, white, calibrated_alpha)
        metadata.update(xa_black_level=black, xa_white_level=white,
                        xa_intensity_alpha=calibrated_alpha, xa_normalized_gray_peak=peak)
    else:
        frame_bytes = height * width * np.dtype("<f4").itemsize
        raw_bytes = raw_path.stat().st_size
        if raw_bytes == frame_bytes * len(indices):
            start_frame = 0
        elif raw_bytes == frame_bytes * count:
            start_frame = indices[0]
        else:
            raise ValueError(f"RAW size mismatch for {raw_path}: got {raw_bytes} bytes, expected "
                             f"{frame_bytes * len(indices)} or {frame_bytes * count} bytes")
        cine = XARaw.calibrate(raw_path, (height, width), start_frame, len(indices))
        metadata.update(raw_path=str(raw_path), raw_png_p_low=cine.p_low, raw_png_p_high=cine.p_high)
    return XRayMeta(
        raw_data=metadata,
        coronary_type="RCA" if path.parent.name.upper() == "RCA" else "LCA",
        num_frames=len(frames),
        volume_size=size,
        centering_affine_dict={"LCA": affine, "RCA": affine},
        c_arm_geometry=CArmGeometry(sdd, sod, height, width, delx, dely, orientation_type="PA"),
        rotated_parameters=RotatedParameters(len(frames), float(alpha[0]), float(beta[0]), velocity, fps),
        frames=frames,
        xa_cine=cine,
    )
