"""End-to-end camera-independent rPPG reference pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .fastica import fastica
from .fft import estimate_bpm
from .preprocessing import center_and_whiten


@dataclass(frozen=True)
class PipelineResult:
    bpm: int | None
    valid: bool
    reason: str | None
    frame_count: int
    fps: float
    window_seconds: float
    fft_metadata: dict
    fastica_converged: tuple[bool, bool, bool]
    fastica_iterations: tuple[int, int, int] = (0, 0, 0)

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_heart_rate(
    rgb_traces: np.ndarray,
    fps: float = 16.0,
    window_seconds: float = 16.0,
    fft_size: int = 256,
) -> PipelineResult:
    """Estimate BPM from an RGB trace array of shape (frames, 3)."""
    rgb = np.asarray(rgb_traces, dtype=np.float64)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError("RGB traces must have shape (frames, 3)")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("FPS must be finite and positive")
    if not np.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("window_seconds must be finite and positive")

    required = int(round(fps * window_seconds))
    if required < 2:
        raise ValueError("The configured window must contain at least two samples")
    if len(rgb) < required:
        return PipelineResult(
            bpm=None,
            valid=False,
            reason=f"insufficient_samples:{len(rgb)}<{required}",
            frame_count=len(rgb),
            fps=fps,
            window_seconds=window_seconds,
            fft_metadata={"valid": False, "reason": "insufficient_samples"},
            fastica_converged=(False, False, False),
        )

    rgb = rgb[-required:]
    if not np.all(np.isfinite(rgb)):
        invalid_count = int(np.count_nonzero(~np.all(np.isfinite(rgb), axis=1)))
        return PipelineResult(
            bpm=None,
            valid=False,
            reason=f"non_finite_rgb_frames:{invalid_count}",
            frame_count=len(rgb),
            fps=fps,
            window_seconds=window_seconds,
            fft_metadata={"valid": False, "reason": "non_finite_rgb_frames"},
            fastica_converged=(False, False, False),
        )

    try:
        whitened, _, _ = center_and_whiten(rgb)
        ica_result = fastica(whitened)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return PipelineResult(
            bpm=None,
            valid=False,
            reason=f"preprocessing_error:{exc}",
            frame_count=len(rgb),
            fps=fps,
            window_seconds=window_seconds,
            fft_metadata={"valid": False, "reason": "preprocessing_error"},
            fastica_converged=(False, False, False),
        )

    converged_tuple = ica_result.converged
    if not all(converged_tuple):
        return PipelineResult(
            bpm=None,
            valid=False,
            reason="fastica_not_converged",
            frame_count=len(rgb),
            fps=fps,
            window_seconds=window_seconds,
            fft_metadata={"valid": False, "reason": "fastica_not_converged"},
            fastica_converged=converged_tuple,
            fastica_iterations=ica_result.iterations,
        )

    bpm, fft_metadata = estimate_bpm(
        ica_result.sources, fps=fps, fft_size=fft_size
    )
    valid = fft_metadata["valid"]
    return PipelineResult(
        bpm=bpm,
        valid=valid,
        reason=None if valid else fft_metadata["reason"],
        frame_count=len(rgb),
        fps=fps,
        window_seconds=window_seconds,
        fft_metadata=fft_metadata,
        fastica_converged=converged_tuple,
        fastica_iterations=ica_result.iterations,
    )
