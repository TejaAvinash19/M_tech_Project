"""Centering, covariance, whitening, and FFT-ready trace preparation."""

from __future__ import annotations

import numpy as np


def center_and_whiten(traces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center, covariance, and whiten RGB traces using shape (samples, 3)."""
    rgb = np.asarray(traces, dtype=np.float64)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError("RGB traces must have shape (samples, 3)")
    if len(rgb) < 2 or not np.all(np.isfinite(rgb)):
        raise ValueError("RGB traces require at least two finite samples")

    centered = rgb - np.mean(rgb, axis=0, keepdims=True)
    covariance = np.cov(centered, rowvar=False, ddof=1)
    covariance = np.asarray(covariance, dtype=np.float64).reshape(3, 3)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    tolerance = (
        np.finfo(np.float64).eps
        * max(covariance.shape)
        * max(float(eigenvalues[-1]), 0.0)
    )
    if eigenvalues[-1] <= 0 or eigenvalues[0] <= tolerance:
        raise ValueError("RGB covariance is singular or numerically ill-conditioned")
    whitening_matrix = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
    whitened = centered @ whitening_matrix
    return whitened, covariance, whitening_matrix
