"""Fast low-light and thermal preprocessing optimized for <120ms E2E surveillance."""

from __future__ import annotations

import cv2
import numpy as np

from intruder_cv.config import PreprocessConfig


def letterbox_resize(
    image: np.ndarray,
    target_w: int,
    target_h: int,
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> np.ndarray:
    """Resize image preserving aspect ratio with padding to (target_h, target_w)."""
    h, w = image.shape[:2]
    if h == target_h and w == target_w:
        return image
    scale = min(target_w / float(w), target_h / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_LINEAR if scale >= 1.0 else cv2.INTER_AREA
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    dw = (target_w - new_w) // 2
    dh = (target_h - new_h) // 2
    top = dh
    bottom = target_h - new_h - dh
    left = dw
    right = target_w - new_w - dw
    return cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color
    )


def compute_auto_gamma(mean_luma: float, target_luma: float = 105.0) -> float:
    """Estimate a bounded gamma value (<1 brightens dark scenes, >1 darkens)."""
    clamped_mean = max(8.0, min(245.0, float(mean_luma)))
    ratio = math_log(target_luma / 255.0) / math_log(clamped_mean / 255.0)
    return max(0.45, min(1.8, ratio))


def math_log(x: float) -> float:
    return float(np.log(max(1e-6, x)))


class FramePreprocessor:
    """Preprocesses thermal and low-light BGR frames before YOLOv8 inference."""

    def __init__(self, config: PreprocessConfig) -> None:
        self.config = config
        self._clahe = cv2.createCLAHE(
            clipLimit=float(config.clahe_clip_limit),
            tileGridSize=(int(config.clahe_grid_size), int(config.clahe_grid_size)),
        )
        self._gamma_cache: dict[int, np.ndarray] = {}

    def _get_gamma_lut(self, gamma: float) -> np.ndarray:
        key = int(round(gamma * 20))  # 0.05 quantization for fast LUT reuse
        lut = self._gamma_cache.get(key)
        if lut is None:
            g = key / 20.0
            inv = 1.0 / max(0.1, g)
            table = np.array(
                [min(255, int(round(((i / 255.0) ** inv) * 255.0))) for i in range(256)],
                dtype=np.uint8,
            )
            lut = table
            self._gamma_cache[key] = lut
        return lut

    def enhance_for_inference(
        self,
        frame: np.ndarray,
        modality: str = "low_light",
    ) -> np.ndarray:
        """Enhance visibility while keeping per-frame preprocessing to a few milliseconds."""
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        work = letterbox_resize(
            frame, self.config.target_width, self.config.target_height
        )

        if modality == "thermal":
            gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
            if self.config.enable_clahe:
                gray = self._clahe.apply(gray)
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        # Low-light RGB/IR enhancement in YCrCb luminance channel only (preserves color balance)
        ycrcb = cv2.cvtColor(work, cv2.COLOR_BGR2YCrCb)
        y_chan, cr, cb = cv2.split(ycrcb)

        if self.config.enable_auto_gamma:
            mean_y = float(np.mean(y_chan))
            if mean_y < self.config.target_mean_luma * 0.9:
                # Brighten dark scenes using inverse-gamma LUT
                gamma = max(0.45, min(1.0, mean_y / self.config.target_mean_luma))
                lut = self._get_gamma_lut(1.0 / max(0.45, gamma))
                y_chan = cv2.LUT(y_chan, lut)

        if self.config.enable_clahe:
            y_chan = self._clahe.apply(y_chan)

        merged = cv2.merge((y_chan, cr, cb))
        out = cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)

        if self.config.enable_denoise:
            out = cv2.bilateralFilter(out, d=5, sigmaColor=35, sigmaSpace=35)

        return out
