"""Skin-pixel detection and RGB frame averaging."""

from __future__ import annotations

import numpy as np


def skin_mask(rgb: np.ndarray, bit_depth: int = 8) -> np.ndarray:
    """Return a boolean skin mask for an RGB array of shape (..., 3)."""
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim < 1 or rgb.shape[-1] != 3:
        raise ValueError("RGB input must have shape (..., 3)")

    scale = 1 if bit_depth == 8 else 16 if bit_depth == 12 else None
    if scale is None:
        raise ValueError("bit_depth must be 8 or 12")

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maximum = np.max(rgb, axis=-1)
    minimum = np.min(rgb, axis=-1)
    return (
        (r > 95 * scale)
        & (g > 40 * scale)
        & (b > 20 * scale)
        & ((maximum - minimum) > 15 * scale)
        & (np.abs(r - g) > 15 * scale)
        & (r > g)
        & (r > b)
    )


def average_rgb_frames(
    frames: np.ndarray,
    bit_depth: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Average skin RGB values for each frame and return traces and valid-frame mask."""
    frames = np.asarray(frames, dtype=np.float64)
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("Frames must have shape (frames, height, width, 3)")

    traces = np.empty((frames.shape[0], 3), dtype=np.float64)
    valid = np.zeros(frames.shape[0], dtype=bool)
    for index, frame in enumerate(frames):
        mask = skin_mask(frame, bit_depth=bit_depth)
        count = int(np.count_nonzero(mask))
        if count > 0:
            traces[index] = np.mean(frame[mask], axis=0)
            valid[index] = True
        else:
            traces[index] = np.nan

    return traces, valid
