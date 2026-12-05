"""Deterministic bounded FastICA reference implementation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FastICAResult:
    sources: np.ndarray
    weights: np.ndarray
    converged: tuple[bool, bool, bool]
    iterations: tuple[int, int, int]


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= np.finfo(np.float64).eps:
        raise ValueError("Cannot normalize a zero or non-finite vector")
    return vector / norm


def fastica(
    whitened: np.ndarray,
    max_iterations: int = 50,
    tolerance: float = 1e-6,
) -> FastICAResult:
    """Separate three whitened channels with convergence and iteration metadata."""
    x = np.asarray(whitened, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("Whitened data must have shape (samples, 3)")
    if len(x) < 2:
        raise ValueError("FastICA needs at least two samples")
    if not 1 <= max_iterations <= 50:
        raise ValueError("max_iterations must be between 1 and 50")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")

    rng = np.random.default_rng(0)
    vectors = []
    converged = []
    iteration_counts = []
    x_t = x.T

    for _ in range(3):
        w = _normalize(rng.normal(size=3))
        is_converged = False
        iterations = 0
        for iterations in range(1, max_iterations + 1):
            projected = w @ x_t
            tanh_projected = np.tanh(projected)
            new_w = np.mean(x * tanh_projected[:, None], axis=0)
            derivative_mean = np.mean(1.0 - tanh_projected**2)
            new_w -= derivative_mean * w
            for previous in vectors:
                new_w -= float(new_w @ previous) * previous
            new_w = _normalize(new_w)
            if abs(float(np.abs(new_w @ w) - 1.0)) < tolerance:
                is_converged = True
            w = new_w
            if is_converged:
                break
        vectors.append(w)
        converged.append(is_converged)
        iteration_counts.append(iterations)

    weights = np.asarray(vectors).T
    sources = x @ weights
    return FastICAResult(
        sources=sources,
        weights=weights,
        converged=tuple(converged),
        iterations=tuple(iteration_counts),
    )
