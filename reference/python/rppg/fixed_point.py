"""Stage-quantized fixed-point reference for the floating-point rPPG pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import permutations

import numpy as np

from .fastica import FastICAResult, fastica
from .fft import estimate_bpm
from .preprocessing import center_and_whiten


@dataclass(frozen=True)
class FixedFormat:
    total_bits: int
    fractional_bits: int

    def __post_init__(self) -> None:
        if not 2 <= self.total_bits <= 62:
            raise ValueError("total_bits must be between 2 and 62")
        if not 0 <= self.fractional_bits < self.total_bits - 1:
            raise ValueError("fractional_bits must leave a sign and integer bit")

    @property
    def scale(self) -> int:
        return 1 << self.fractional_bits

    @property
    def minimum(self) -> int:
        return -(1 << (self.total_bits - 1))

    @property
    def maximum(self) -> int:
        return (1 << (self.total_bits - 1)) - 1


FORMATS = {
    "rgb": FixedFormat(32, 16),
    "centered": FixedFormat(32, 20),
    "covariance": FixedFormat(40, 24),
    "eigenvalues": FixedFormat(40, 24),
    "eigenvectors": FixedFormat(32, 28),
    "whitening_matrix": FixedFormat(40, 24),
    "whitened": FixedFormat(40, 24),
    "ica_weights": FixedFormat(32, 28),
    "ica_projection": FixedFormat(40, 24),
    "ica_nonlinearity": FixedFormat(32, 28),
    "ica_products": FixedFormat(40, 24),
    "ica_expectation": FixedFormat(40, 24),
    "ica_derivative": FixedFormat(32, 28),
    "ica_correction": FixedFormat(40, 24),
    "ica_update": FixedFormat(32, 28),
    "sources": FixedFormat(40, 24),
    "fft_window": FixedFormat(32, 30),
    "fft_input": FixedFormat(40, 24),
    "fft_output": FixedFormat(48, 24),
    "fft_magnitude": FixedFormat(48, 24),
    "frequency_hz": FixedFormat(32, 16),
    "bpm": FixedFormat(24, 8),
}


@dataclass(frozen=True)
class FixedPointResult:
    bpm: int | None
    valid: bool
    reason: str | None
    frame_count: int
    fps: float
    window_seconds: float
    fft_metadata: dict
    fastica_converged: tuple[bool, bool, bool]
    stage_max_abs_error: dict[str, float]
    stage_rms_error: dict[str, float]
    saturation_counts: dict[str, int]
    formats: dict[str, dict[str, int]]
    fastica_iterations: tuple[int, int, int] = (0, 0, 0)
    stage_quantization_max_abs_error: dict[str, float] = field(default_factory=dict)
    stage_quantization_rms_error: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def quantize(
    values: np.ndarray,
    fixed_format: FixedFormat,
) -> tuple[np.ndarray, int]:
    """Round to nearest-even, saturate to a signed format, and return integer values."""
    data = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(data)):
        raise ValueError("Fixed-point input must contain only finite values")
    scaled = np.rint(data * fixed_format.scale)
    saturated = (scaled < fixed_format.minimum) | (scaled > fixed_format.maximum)
    integers = np.clip(
        scaled,
        fixed_format.minimum,
        fixed_format.maximum,
    ).astype(np.int64)
    return integers, int(np.count_nonzero(saturated))


def dequantize(integers: np.ndarray, fixed_format: FixedFormat) -> np.ndarray:
    """Convert fixed-point integers back to float64 values."""
    return np.asarray(integers, dtype=np.float64) / fixed_format.scale


def _quantize_stage(
    name: str,
    values: np.ndarray,
    records: dict[str, int],
    quantization_errors: dict[str, tuple[float, float, int]] | None = None,
) -> np.ndarray:
    integers, count = quantize(values, FORMATS[name])
    records[name] = records.get(name, 0) + count
    output = dequantize(integers, FORMATS[name])
    if quantization_errors is not None:
        difference = np.asarray(values, dtype=np.float64) - output
        previous_max, previous_sum_squares, previous_count = quantization_errors.get(
            name, (0.0, 0.0, 0)
        )
        quantization_errors[name] = (
            max(previous_max, float(np.max(np.abs(difference), initial=0.0))),
            previous_sum_squares + float(np.sum(difference**2)),
            previous_count + difference.size,
        )
    return output


def _summarize_quantization_errors(
    errors: dict[str, tuple[float, float, int]],
) -> tuple[dict[str, float], dict[str, float]]:
    maximum = {name: values[0] for name, values in errors.items()}
    rms = {
        name: float(np.sqrt(values[1] / values[2])) if values[2] else 0.0
        for name, values in errors.items()
    }
    return maximum, rms


def _errors(reference: np.ndarray, candidate: np.ndarray) -> tuple[float, float]:
    difference = np.asarray(reference, dtype=np.float64) - np.asarray(
        candidate, dtype=np.float64
    )
    return float(np.max(np.abs(difference))), float(np.sqrt(np.mean(difference**2)))


def _complex_errors(
    reference: np.ndarray, candidate: np.ndarray
) -> tuple[float, float]:
    difference = np.abs(
        np.asarray(reference, dtype=np.complex128)
        - np.asarray(candidate, dtype=np.complex128)
    )
    return float(np.max(difference)), float(np.sqrt(np.mean(difference**2)))


def _align_fastica_result(
    reference: FastICAResult,
    candidate: FastICAResult,
) -> FastICAResult:
    reference_sources = reference.sources - reference.sources.mean(axis=0)
    candidate_sources = candidate.sources - candidate.sources.mean(axis=0)
    reference_norms = np.linalg.norm(reference_sources, axis=0)
    candidate_norms = np.linalg.norm(candidate_sources, axis=0)
    denominator = np.outer(reference_norms, candidate_norms)
    correlations = np.divide(
        reference_sources.T @ candidate_sources,
        denominator,
        out=np.zeros((3, 3), dtype=np.float64),
        where=denominator > np.finfo(np.float64).eps,
    )
    order = max(
        permutations(range(3)),
        key=lambda permutation: sum(
            abs(correlations[index, permutation[index]]) for index in range(3)
        ),
    )
    aligned_sources = np.empty_like(candidate.sources)
    aligned_weights = np.empty_like(candidate.weights)
    aligned_converged = []
    aligned_iterations = []
    for index, source_index in enumerate(order):
        sign = 1.0 if correlations[index, source_index] >= 0 else -1.0
        aligned_sources[:, index] = candidate.sources[:, source_index] * sign
        aligned_weights[:, index] = candidate.weights[:, source_index] * sign
        aligned_converged.append(candidate.converged[source_index])
        aligned_iterations.append(candidate.iterations[source_index])
    return FastICAResult(
        sources=aligned_sources,
        weights=aligned_weights,
        converged=tuple(aligned_converged),
        iterations=tuple(aligned_iterations),
    )


def _fixed_fastica(
    whitened: np.ndarray,
    records: dict[str, int],
    quantization_errors: dict[str, tuple[float, float, int]],
    max_iterations: int = 50,
    tolerance: float = 1e-6,
) -> FastICAResult:
    x = np.asarray(whitened, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("Whitened data must have shape (samples, 3)")
    if len(x) < 2:
        raise ValueError("FastICA needs at least two samples")

    rng = np.random.default_rng(0)
    vectors: list[np.ndarray] = []
    converged: list[bool] = []
    iteration_counts: list[int] = []

    def normalized(vector: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= np.finfo(np.float64).eps:
            raise ValueError("Cannot normalize a zero or non-finite vector")
        return _quantize_stage(
            "ica_weights", vector / norm, records, quantization_errors
        )

    for _ in range(3):
        weight = normalized(rng.normal(size=3))
        is_converged = False
        iterations = 0
        for iterations in range(1, max_iterations + 1):
            projected = _quantize_stage(
                "ica_projection",
                weight @ x.T,
                records,
                quantization_errors,
            )
            nonlinear = _quantize_stage(
                "ica_nonlinearity",
                np.tanh(projected),
                records,
                quantization_errors,
            )
            products = _quantize_stage(
                "ica_products",
                x * nonlinear[:, None],
                records,
                quantization_errors,
            )
            expectation = _quantize_stage(
                "ica_expectation",
                np.mean(products, axis=0),
                records,
                quantization_errors,
            )
            derivative = _quantize_stage(
                "ica_derivative",
                1.0 - nonlinear**2,
                records,
                quantization_errors,
            )
            correction = _quantize_stage(
                "ica_correction",
                np.mean(derivative) * weight,
                records,
                quantization_errors,
            )
            updated = _quantize_stage(
                "ica_update",
                expectation - correction,
                records,
                quantization_errors,
            )
            for previous in vectors:
                dot = _quantize_stage(
                    "ica_weights",
                    np.dot(updated, previous),
                    records,
                    quantization_errors,
                )
                updated = _quantize_stage(
                    "ica_update",
                    updated - dot * previous,
                    records,
                    quantization_errors,
                )
            updated = normalized(updated)
            is_converged = abs(float(np.abs(updated @ weight) - 1.0)) < tolerance
            weight = updated
            if is_converged:
                break
        vectors.append(weight)
        converged.append(is_converged)
        iteration_counts.append(iterations)

    weights = np.asarray(vectors).T
    sources = _quantize_stage(
        "sources", x @ weights, records, quantization_errors
    )
    return FastICAResult(
        sources=sources,
        weights=weights,
        converged=tuple(converged),
        iterations=tuple(iteration_counts),
    )


def _invalid_result(
    frame_count: int,
    fps: float,
    window_seconds: float,
    reason: str,
    saturation_counts: dict[str, int] | None = None,
    stage_max_abs_error: dict[str, float] | None = None,
    stage_rms_error: dict[str, float] | None = None,
    fastica_converged: tuple[bool, bool, bool] = (False, False, False),
    fastica_iterations: tuple[int, int, int] = (0, 0, 0),
    quantization_errors: dict[str, tuple[float, float, int]] | None = None,
) -> FixedPointResult:
    quantization_max, quantization_rms = _summarize_quantization_errors(
        quantization_errors or {}
    )
    return FixedPointResult(
        bpm=None,
        valid=False,
        reason=reason,
        frame_count=frame_count,
        fps=fps,
        window_seconds=window_seconds,
        fft_metadata={"valid": False, "reason": reason},
        fastica_converged=fastica_converged,
        stage_max_abs_error=stage_max_abs_error or {},
        stage_rms_error=stage_rms_error or {},
        saturation_counts=saturation_counts or {},
        formats={
            name: {
                "total_bits": fmt.total_bits,
                "fractional_bits": fmt.fractional_bits,
            }
            for name, fmt in FORMATS.items()
        },
        fastica_iterations=fastica_iterations,
        stage_quantization_max_abs_error=quantization_max,
        stage_quantization_rms_error=quantization_rms,
    )


def estimate_fixed_point(
    rgb_traces: np.ndarray,
    fps: float = 16.0,
    window_seconds: float = 16.0,
    fft_size: int = 256,
) -> FixedPointResult:
    """Run the rPPG stages with explicit quantization and saturation at each boundary."""
    rgb = np.asarray(rgb_traces, dtype=np.float64)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError("RGB traces must have shape (frames, 3)")
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("FPS and window_seconds must be finite and positive")
    if fft_size < 2:
        raise ValueError("fft_size must be at least two")

    required = int(round(fps * window_seconds))
    if len(rgb) < required:
        return _invalid_result(
            len(rgb), fps, window_seconds, f"insufficient_samples:{len(rgb)}<{required}"
        )
    if fft_size < required:
        raise ValueError("FFT size must not truncate the configured window")
    rgb = rgb[-required:]
    if not np.all(np.isfinite(rgb)):
        return _invalid_result(
            len(rgb), fps, window_seconds, "non_finite_rgb_frames"
        )

    saturation_counts: dict[str, int] = {}
    quantization_errors: dict[str, tuple[float, float, int]] = {}
    errors_max: dict[str, float] = {}
    errors_rms: dict[str, float] = {}
    try:
        reference_centered = rgb - np.mean(rgb, axis=0, keepdims=True)
        q_rgb = _quantize_stage(
            "rgb", rgb, saturation_counts, quantization_errors
        )
        centered = _quantize_stage(
            "centered",
            q_rgb - np.mean(q_rgb, axis=0, keepdims=True),
            saturation_counts,
            quantization_errors,
        )
        covariance = _quantize_stage(
            "covariance",
            np.cov(centered, rowvar=False, ddof=1),
            saturation_counts,
            quantization_errors,
        )
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        eigenvalues = _quantize_stage(
            "eigenvalues", eigenvalues, saturation_counts, quantization_errors
        )
        eigenvectors = _quantize_stage(
            "eigenvectors",
            eigenvectors,
            saturation_counts,
            quantization_errors,
        )
        eigenvalue_tolerance = (
            np.finfo(np.float64).eps
            * 3
            * max(float(np.max(eigenvalues)), 0.0)
        )
        if np.max(eigenvalues) <= 0 or np.min(eigenvalues) <= eigenvalue_tolerance:
            saturated_stage = next(
                (name for name, count in saturation_counts.items() if count),
                None,
            )
            return _invalid_result(
                len(rgb),
                fps,
                window_seconds,
                (
                    f"fixed_point_saturation:{saturated_stage}"
                    if saturated_stage
                    else "singular_quantized_covariance"
                ),
                saturation_counts,
                quantization_errors=quantization_errors,
            )
        reference_white, reference_covariance, reference_whitening = (
            center_and_whiten(rgb)
        )
        ref_eigenvalues, ref_eigenvectors = np.linalg.eigh(reference_covariance)
        reference_whitened = reference_white
        whitening = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
        whitening = _quantize_stage(
            "whitening_matrix",
            whitening,
            saturation_counts,
            quantization_errors,
        )
        whitened = _quantize_stage(
            "whitened",
            centered @ whitening,
            saturation_counts,
            quantization_errors,
        )
        fixed_ica_result = _fixed_fastica(
            whitened, saturation_counts, quantization_errors
        )
    except (ValueError, np.linalg.LinAlgError) as exc:
        return _invalid_result(
            len(rgb),
            fps,
            window_seconds,
            f"fixed_point_error:{exc}",
            saturation_counts,
            quantization_errors=quantization_errors,
        )

    for name, reference, candidate in (
        ("rgb", rgb, q_rgb),
        ("centered", reference_centered, centered),
        ("covariance", reference_covariance, covariance),
        ("eigenvalues", ref_eigenvalues, eigenvalues),
        ("eigenvectors", ref_eigenvectors, eigenvectors),
        ("whitening_matrix", reference_whitening, whitening),
        ("whitened", reference_whitened, whitened),
    ):
        errors_max[name], errors_rms[name] = _errors(reference, candidate)

    converged_tuple = fixed_ica_result.converged
    iterations_tuple = fixed_ica_result.iterations
    saturated_stage = next(
        (name for name, count in saturation_counts.items() if count),
        None,
    )
    if saturated_stage:
        return _invalid_result(
            len(rgb),
            fps,
            window_seconds,
            f"fixed_point_saturation:{saturated_stage}",
            saturation_counts,
            errors_max,
            errors_rms,
            converged_tuple,
            iterations_tuple,
            quantization_errors,
        )

    if not all(converged_tuple):
        reason = "fastica_not_converged"
        quantization_max, quantization_rms = _summarize_quantization_errors(
            quantization_errors
        )
        return FixedPointResult(
            bpm=None,
            valid=False,
            reason=reason,
            frame_count=len(rgb),
            fps=fps,
            window_seconds=window_seconds,
            fft_metadata={"valid": False, "reason": reason},
            fastica_converged=converged_tuple,
            stage_max_abs_error=errors_max,
            stage_rms_error=errors_rms,
            saturation_counts=saturation_counts,
            formats={
                name: {
                    "total_bits": fmt.total_bits,
                    "fractional_bits": fmt.fractional_bits,
                }
                for name, fmt in FORMATS.items()
            },
            fastica_iterations=iterations_tuple,
            stage_quantization_max_abs_error=quantization_max,
            stage_quantization_rms_error=quantization_rms,
        )

    float_ica_result = fastica(reference_whitened)
    aligned_ica_result = _align_fastica_result(
        float_ica_result, fixed_ica_result
    )
    errors_max["ica_weights"], errors_rms["ica_weights"] = _errors(
        float_ica_result.weights, aligned_ica_result.weights
    )
    errors_max["sources"], errors_rms["sources"] = _errors(
        float_ica_result.sources, aligned_ica_result.sources
    )
    sources = fixed_ica_result.sources
    reference_window = np.hanning(len(sources))
    window = _quantize_stage(
        "fft_window",
        reference_window,
        saturation_counts,
        quantization_errors,
    )
    fft_input = _quantize_stage(
        "fft_input",
        sources * window[:, None],
        saturation_counts,
        quantization_errors,
    )
    fft_values = np.fft.rfft(fft_input, n=fft_size, axis=0)
    fft_values = _quantize_stage(
        "fft_output", fft_values.real, saturation_counts, quantization_errors
    ) + 1j * _quantize_stage(
        "fft_output", fft_values.imag, saturation_counts, quantization_errors
    )
    magnitudes = _quantize_stage(
        "fft_magnitude",
        np.abs(fft_values),
        saturation_counts,
        quantization_errors,
    )
    reference_fft_input = float_ica_result.sources * reference_window[:, None]
    reference_fft_values = np.fft.rfft(
        reference_fft_input, n=fft_size, axis=0
    )
    reference_magnitudes = np.abs(reference_fft_values)
    errors_max["fft_window"], errors_rms["fft_window"] = _errors(
        reference_window, window
    )
    errors_max["fft_input"], errors_rms["fft_input"] = _errors(
        reference_fft_input, fft_input
    )
    errors_max["fft_output"], errors_rms["fft_output"] = _complex_errors(
        reference_fft_values, fft_values
    )
    errors_max["fft_magnitude"], errors_rms["fft_magnitude"] = _errors(
        reference_magnitudes, magnitudes
    )
    saturated_stage = next(
        (name for name, count in saturation_counts.items() if count),
        None,
    )
    if saturated_stage:
        return _invalid_result(
            len(rgb),
            fps,
            window_seconds,
            f"fixed_point_saturation:{saturated_stage}",
            saturation_counts,
            errors_max,
            errors_rms,
            converged_tuple,
            iterations_tuple,
            quantization_errors,
        )
    frequencies = np.fft.rfftfreq(fft_size, d=1.0 / fps)
    physiological = (frequencies >= 0.75) & (frequencies <= 4.0)
    best: tuple[float, int, int] | None = None
    for component in range(sources.shape[1]):
        component_magnitude = magnitudes[:, component].copy()
        component_magnitude[~physiological] = -np.inf
        index = int(np.argmax(component_magnitude))
        magnitude = float(component_magnitude[index])
        if best is None or magnitude > best[0]:
            best = (magnitude, index, component)

    if best is None or not np.isfinite(best[0]):
        reason = "no_physiological_peak"
        return FixedPointResult(
            bpm=None,
            valid=False,
            reason=reason,
            frame_count=len(rgb),
            fps=fps,
            window_seconds=window_seconds,
            fft_metadata={"valid": False, "reason": reason},
            fastica_converged=converged_tuple,
            stage_max_abs_error=errors_max,
            stage_rms_error=errors_rms,
            saturation_counts=saturation_counts,
            formats={
                name: {
                    "total_bits": fmt.total_bits,
                    "fractional_bits": fmt.fractional_bits,
                }
                for name, fmt in FORMATS.items()
            },
            fastica_iterations=iterations_tuple,
            stage_quantization_max_abs_error=_summarize_quantization_errors(
                quantization_errors
            )[0],
            stage_quantization_rms_error=_summarize_quantization_errors(
                quantization_errors
            )[1],
        )

    magnitude, index, component = best
    frequency_hz = float(frequencies[index])
    quantized_frequency = _quantize_stage(
        "frequency_hz",
        np.asarray(frequency_hz),
        saturation_counts,
        quantization_errors,
    )
    bpm_value = _quantize_stage(
        "bpm",
        np.asarray(quantized_frequency * 60.0),
        saturation_counts,
        quantization_errors,
    )
    bpm = int(round(float(bpm_value)))
    saturated_stage = next(
        (name for name, count in saturation_counts.items() if count),
        None,
    )
    if saturated_stage:
        return _invalid_result(
            len(rgb),
            fps,
            window_seconds,
            f"fixed_point_saturation:{saturated_stage}",
            saturation_counts,
            errors_max,
            errors_rms,
            converged_tuple,
            iterations_tuple,
            quantization_errors,
        )
    reference_bpm, reference_fft_metadata = estimate_bpm(
        float_ica_result.sources, fps=fps, fft_size=fft_size
    )
    reference_frequency = (
        float(reference_fft_metadata["frequency_hz"])
        if reference_fft_metadata["valid"]
        else None
    )
    if reference_frequency is not None:
        errors_max["frequency_hz"], errors_rms["frequency_hz"] = _errors(
            np.asarray(reference_frequency), np.asarray(quantized_frequency)
        )
    if reference_bpm is not None:
        bpm_error = float(abs(reference_bpm - bpm))
        errors_max["bpm"] = bpm_error
        errors_rms["bpm"] = bpm_error
    fft_metadata = {
        "valid": True,
        "reason": None,
        "bpm": bpm,
        "reference_bpm": reference_bpm,
        "frequency_hz": float(quantized_frequency),
        "fft_bin": index,
        "component": component,
        "peak_magnitude": magnitude,
        "fps": float(fps),
        "fft_size": int(fft_size),
        "window": "hann_symmetric",
    }
    quantization_max, quantization_rms = _summarize_quantization_errors(
        quantization_errors
    )
    return FixedPointResult(
        bpm=bpm,
        valid=True,
        reason=None,
        frame_count=len(rgb),
        fps=fps,
        window_seconds=window_seconds,
        fft_metadata=fft_metadata,
        fastica_converged=converged_tuple,
        stage_max_abs_error=errors_max,
        stage_rms_error=errors_rms,
        saturation_counts=saturation_counts,
        formats={
            name: {
                "total_bits": fmt.total_bits,
                "fractional_bits": fmt.fractional_bits,
            }
            for name, fmt in FORMATS.items()
        },
        fastica_iterations=iterations_tuple,
        stage_quantization_max_abs_error=quantization_max,
        stage_quantization_rms_error=quantization_rms,
    )
