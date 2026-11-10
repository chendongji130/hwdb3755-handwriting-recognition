"""B0: image-only global horizontal projection; no annotations or line counts."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/baseline.json"


@dataclass
class DetectedLine:
    order: int
    bbox: list[int]
    image: Image.Image
    peak_y: int


@dataclass
class SegmentationResult:
    status: str
    lines: list[DetectedLine]
    diagnostics: dict
    projection: np.ndarray
    smooth_projection: np.ndarray
    transform: list[list[float]]


def load_config(path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config["algorithm"] != "B0_global_projection_v1" or config["threshold"] != "otsu":
        raise ValueError("Unsupported B0 configuration")
    if config["deskew"]:
        raise ValueError("Deskew is not validated or implemented in B0 v1")
    for key in ("smoothing_sigma_height_ratio", "minimum_peak_distance_height_ratio"):
        if config[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if not 0 <= config["scale_height_percentile"] <= 100:
        raise ValueError("Invalid scale percentile")
    for key in ("peak_prominence_max_ratio", "peak_height_max_ratio", "padding_height_ratio"):
        if not 0 <= config[key] <= 1:
            raise ValueError(f"Invalid {key}")
    return config


def grayscale(image):
    if isinstance(image, Image.Image):
        return np.array(image.convert("L"))
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8 or image.ndim not in (2, 3):
            raise ValueError("Expected uint8 grayscale or RGB image")
        if image.ndim == 3 and image.shape[2] != 3:
            raise ValueError("Expected three RGB channels")
        return np.array(Image.fromarray(image).convert("L"))
    with Image.open(image) as source:
        return np.array(source.convert("L"))


def segment_page(page_image, config=None):
    """Only pixels and fixed settings enter detection. Coordinates are half-open."""
    config = load_config() if config is None else dict(config)
    if config.get("deskew"):
        raise ValueError("Deskew is not implemented")
    image = grayscale(page_image)
    if image.size == 0 or min(image.shape) == 0:
        raise ValueError("Empty image dimensions")
    height, width = image.shape
    identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    zero = np.zeros(height, dtype=np.float64)
    if np.min(image) == 255:
        return SegmentationResult("blank", [], {"reason": "all_white"}, zero, zero, identity)
    if image.max() == image.min():
        return SegmentationResult("failed", [], {"reason": "uniform_nonwhite_image"}, zero, zero, identity)
    threshold, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    component = stats[1:]
    keep = np.ones(count, dtype=bool)
    keep[0] = False
    keep[1:] = component[:, cv2.CC_STAT_AREA] >= config["minimum_component_area"]
    foreground = keep[labels]
    ink_count = int(foreground.sum())
    if ink_count < config["minimum_foreground_pixels"]:
        return SegmentationResult("insufficient_foreground", [],
                                  {"reason": "too_little_ink", "foreground_pixels": ink_count},
                                  zero, zero, identity)
    candidates = component[
        (component[:, cv2.CC_STAT_AREA] >= config["scale_component_min_area"])
        & (component[:, cv2.CC_STAT_HEIGHT] >= config["scale_component_min_height"])
        & (component[:, cv2.CC_STAT_HEIGHT] < height * .1)
        & (component[:, cv2.CC_STAT_WIDTH] < width * .15)]
    if len(candidates) < 3:
        # For small pages, allow larger character-to-page proportions.
        candidates = component[(component[:, cv2.CC_STAT_AREA] >= config["scale_component_min_area"])
                               & (component[:, cv2.CC_STAT_HEIGHT] >= 2)
                               & (component[:, cv2.CC_STAT_HEIGHT] < height * .8)]
    if not len(candidates):
        return SegmentationResult("failed", [], {"reason": "unstable_character_scale"}, zero, zero, identity)
    scale = float(np.percentile(candidates[:, cv2.CC_STAT_HEIGHT], config["scale_height_percentile"]))
    projection = foreground.sum(axis=1).astype(np.float64)
    sigma = max(1., scale * config["smoothing_sigma_height_ratio"])
    smooth = gaussian_filter1d(projection, sigma=sigma, mode="constant")
    peaks, _ = find_peaks(smooth,
                         distance=max(1, round(scale * config["minimum_peak_distance_height_ratio"])),
                         prominence=smooth.max() * config["peak_prominence_max_ratio"],
                         height=smooth.max() * config["peak_height_max_ratio"])
    diagnostics = {"threshold_otsu": float(threshold), "character_scale_px": scale,
                   "scale_component_count": len(candidates), "foreground_pixels": ink_count,
                   "removed_noise_pixels": int(np.count_nonzero(binary)) - ink_count,
                   "sigma_px": sigma, "peaks_y": peaks.tolist(),
                   "warning": "Global projection can cut strokes, merge or split lines; crops require inspection."}
    if not len(peaks):
        diagnostics["reason"] = "no_stable_projection_peaks"
        return SegmentationResult("failed", [], diagnostics, projection, smooth, identity)
    # Separate adjacent peaks at a local projection minimum, not a GT boundary.
    seams = []
    for left, right in zip(peaks, peaks[1:]):
        start, end = int(left)+1, int(right)
        minimum = smooth[start:end].min()
        indices = np.flatnonzero(smooth[start:end] == minimum) + start
        seam = int(indices[np.argmin(np.abs(indices-(left+right)/2))])
        seams.append(seam)
    bounds = [0, *seams, height]
    padding = max(2, round(scale * config["padding_height_ratio"]))
    lines = []
    for peak, lo, hi in zip(peaks, bounds, bounds[1:]):
        ys, xs = np.nonzero(foreground[lo:hi])
        if not len(xs):
            continue
        x0, x1 = max(0, int(xs.min())-padding), min(width, int(xs.max())+1+padding)
        y0, y1 = max(lo, lo+int(ys.min())-padding), min(hi, lo+int(ys.max())+1+padding)
        crop = Image.fromarray(image[y0:y1, x0:x1].copy())
        lines.append(DetectedLine(len(lines), [x0, y0, x1, y1], crop, int(peak)))
    diagnostics["seams_y"] = seams
    diagnostics["seam_foreground_pixels"] = [int(projection[y]) for y in seams]
    diagnostics["foreground_band_coverage"] = 1.0  # all foreground assigned to some row band
    return SegmentationResult("ok", lines, diagnostics, projection, smooth, identity)
