"""Frame-rate conversion for RGB traces."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly


def resample_traces(
    traces: np.ndarray,
    source_fps: float,
    target_fps: float,
) -> np.ndarray:
    """Resample RGB traces to a positive target rate, preserving duration."""
    if not np.isfinite(source_fps) or source_fps <= 0:
        raise ValueError(f"Invalid source video frame rate: {source_fps}")
    if not np.isfinite(target_fps) or target_fps <= 0:
        raise ValueError(f"Invalid target frame rate: {target_fps}")
    if np.isclose(source_fps, target_fps):
        return np.asarray(traces, dtype=np.float64)

    ratio = Fraction(target_fps / source_fps).limit_denominator(10_000)
    return resample_poly(
        np.asarray(traces, dtype=np.float64),
        up=ratio.numerator,
        down=ratio.denominator,
        axis=0,
        padtype="line",
    )
