"""Heuristic flood-region segmentation using HSV/LAB colour and texture cues.

This module implements a lightweight, deterministic water-extent mask for
RGB/BGR aerial imagery. Output is explicitly marked as a heuristic estimate
and is NOT a validated hydrological or damage-assessment model.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

FLOOD_DISCLAIMER = "Heuristic estimate, not a validated model"


@dataclass(frozen=True)
class FloodEstimate:
    """Result of heuristic flood-region estimation on a single frame."""

    mask: np.ndarray  # uint8 binary mask (0 or 255), same HxW as resized input
    overlay_rgb: np.ndarray  # uint8 RGB image with translucent flood overlay
    water_coverage_pct: float
    severity_score: float  # Normalised 0.0 - 1.0 heuristic indicator
    label: str = FLOOD_DISCLAIMER


def estimate_flood_region(
    image_rgb: np.ndarray,
    max_dim: int = 960,
    alpha: float = 0.38,
) -> FloodEstimate:
    """Estimate potential standing/muddy floodwater regions using colour and texture.

    Combines HSV/LAB muddy-brown and murky-cyan/slate water colour ranges with a
    low-local-gradient smoothness cue to suppress high-frequency rooftops and
    foliage. Returns a heuristic mask and translucent overlay.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image array of shape (H, W, 3).")

    h, w = image_rgb.shape[:2]
    scale = min(1.0, max_dim / float(max(h, w)))
    if scale < 1.0:
        resized = cv2.resize(
            image_rgb,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = image_rgb.copy()

    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

    # 1. Muddy / silt-laden floodwater: moderate-to-low saturation, ochre/olive-brown hues
    muddy_mask = cv2.inRange(hsv, np.array([8, 22, 35]), np.array([38, 175, 200]))

    # 2. Murky blue-teal / dark standing water: hue 75-128 or very low saturation dark surfaces
    teal_water_mask = cv2.inRange(hsv, np.array([72, 20, 30]), np.array([130, 185, 210]))

    # 3. LAB b-channel suppression of vivid green vegetation (a-channel very low = bright green)
    a_channel = lab[:, :, 1]
    not_bright_green = (a_channel >= 116).astype(np.uint8) * 255

    colour_candidate = cv2.bitwise_or(muddy_mask, teal_water_mask)
    colour_candidate = cv2.bitwise_and(colour_candidate, not_bright_green)

    # 4. Texture smoothness cue: water has relatively low local gradient magnitude
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)
    smooth_grad = cv2.GaussianBlur(grad_mag, (9, 9), 0)
    low_texture = (smooth_grad < 42.0).astype(np.uint8) * 255

    raw_mask = cv2.bitwise_and(colour_candidate, low_texture)

    # Morphological cleanup to remove isolated speckle and fill small ripples
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    total_pixels = float(cleaned.shape[0] * cleaned.shape[1])
    water_pixels = float(np.count_nonzero(cleaned))
    coverage_pct = round((water_pixels / total_pixels) * 100.0, 2) if total_pixels > 0 else 0.0

    # Normalise coverage into 0-1 severity heuristic (60%+ inundation saturates at 1.0)
    severity = round(min(1.0, coverage_pct / 60.0), 3)

    # Create earthy slate-teal overlay (#0E7490) for accessible visual contrast
    overlay = resized.copy()
    tint = np.zeros_like(resized)
    tint[:, :] = (14, 116, 144)
    mask_bool = cleaned > 0
    overlay[mask_bool] = (
        (1.0 - alpha) * resized[mask_bool].astype(np.float32)
        + alpha * tint[mask_bool].astype(np.float32)
    ).astype(np.uint8)

    # Subtle contour outline around estimated flood region
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (190, 242, 255), 1)

    return FloodEstimate(
        mask=cleaned,
        overlay_rgb=overlay,
        water_coverage_pct=coverage_pct,
        severity_score=severity,
        label=FLOOD_DISCLAIMER,
    )
