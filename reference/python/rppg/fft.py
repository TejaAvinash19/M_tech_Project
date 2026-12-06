"""256-point FFT and physiological heart-rate estimation."""

from __future__ import annotations

import numpy as np


def estimate_bpm(
    sources: np.ndarray,
    fps: float = 16.0,
    fft_size: int = 256,
) -> tuple[int | None, dict]:
    """Select the strongest peak in the 0.75-4.0 Hz physiological range."""
    sources = np.asarray(sources, dtype=np.float64)
    if sources.ndim != 2 or sources.shape[1] == 0:
        raise ValueError("Sources must have shape (samples, components)")
    if len(sources) < 2:
        raise ValueError("At least two source samples are required")
    if not np.all(np.isfinite(sources)):
        return None, {"valid": False, "reason": "non_finite_sources"}
    if not np.isfinite(fps) or fps <= 0 or fft_size < 2:
        raise ValueError("FPS must be positive and FFT size must be at least two")
    if fft_size < len(sources):
        raise ValueError("FFT size must not truncate source samples")

    window = np.hanning(len(sources))
    spectra = np.fft.rfft(sources * window[:, None], n=fft_size, axis=0)
    frequencies = np.fft.rfftfreq(fft_size, d=1.0 / fps)
    physiological = (frequencies >= 0.75) & (frequencies <= 4.0)
    magnitudes = np.abs(spectra)

    best = None
    best_bpm = None
    best_index = None
    for component in range(sources.shape[1]):
        component_magnitude = magnitudes[:, component].copy()
        component_magnitude[~physiological] = -np.inf
        index = int(np.argmax(component_magnitude))
        magnitude = float(component_magnitude[index])
        if best is None or magnitude > best:
            best = magnitude
            best_index = index
            best_bpm = int(round(float(frequencies[index] * 60.0)))

    if best is None or not np.isfinite(best):
        return None, {"valid": False, "reason": "no_physiological_peak"}
    if best <= np.finfo(np.float64).eps:
        return None, {"valid": False, "reason": "no_signal"}

    metadata = {
        "valid": True,
        "reason": None,
        "bpm": best_bpm,
        "frequency_hz": float(frequencies[best_index]),
        "fft_bin": int(best_index),
        "peak_magnitude": float(best),
        "fps": float(fps),
        "fft_size": int(fft_size),
        "window": "hann_symmetric",
    }
    return best_bpm, metadata
