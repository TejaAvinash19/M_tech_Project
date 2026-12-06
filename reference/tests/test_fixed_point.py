import numpy as np
import pytest

from generate_synthetic import generate_rgb_traces
from rppg.fixed_point import FixedFormat, estimate_fixed_point, quantize


def test_quantize_rounds_and_saturates():
    fmt = FixedFormat(total_bits=8, fractional_bits=2)

    integers, saturated = quantize(np.array([-40.0, -0.375, 0.375, 40.0]), fmt)

    np.testing.assert_array_equal(integers, [-128, -2, 2, 127])
    assert saturated == 2


def test_fixed_point_pipeline_reports_stage_errors_and_256_point_fft():
    traces = generate_rgb_traces(90, fps=16, samples=256, seed=7)

    result = estimate_fixed_point(traces)

    assert result.valid
    assert abs(result.bpm - 90) <= 4
    assert result.fft_metadata["fft_size"] == 256
    assert {"centered", "covariance", "whitening_matrix", "whitened", "sources"} <= (
        result.stage_max_abs_error.keys()
    )
    assert result.formats["covariance"] == {
        "total_bits": 40,
        "fractional_bits": 24,
    }
    assert result.formats["bpm"] == {"total_bits": 24, "fractional_bits": 8}
    assert result.stage_max_abs_error["covariance"] < 1e-5
    assert result.stage_max_abs_error["whitened"] < 1e-3
    assert "ica_weights" in result.stage_max_abs_error
    assert result.stage_max_abs_error["fft_output"] < 1e-2
    assert result.stage_max_abs_error["bpm"] == 0
    assert all(1 <= iterations <= 50 for iterations in result.fastica_iterations)
    assert {
        "ica_projection",
        "ica_nonlinearity",
        "ica_products",
        "ica_expectation",
        "ica_derivative",
        "ica_correction",
        "ica_update",
    } <= result.stage_quantization_max_abs_error.keys()


def test_fixed_point_pipeline_handles_fast_128_sample_window():
    traces = generate_rgb_traces(90, fps=16, samples=128, seed=7)

    result = estimate_fixed_point(traces, window_seconds=8, fft_size=256)

    assert result.valid
    assert result.frame_count == 128
    assert result.fft_metadata["fft_size"] == 256


@pytest.mark.parametrize("bpm", [45, 60, 90, 120])
def test_fixed_point_estimates_synthetic_pulse_rates(bpm):
    traces = generate_rgb_traces(bpm, fps=16, samples=256, seed=7)

    result = estimate_fixed_point(traces)

    assert result.valid
    assert abs(result.bpm - bpm) <= 4


def test_fixed_point_pipeline_rejects_singular_covariance():
    traces = np.full((256, 3), [120.0, 100.0, 80.0])

    result = estimate_fixed_point(traces)

    assert not result.valid
    assert result.reason == "singular_quantized_covariance"


def test_fixed_point_pipeline_rejects_saturation():
    traces = generate_rgb_traces(90, fps=16, samples=256, seed=7)
    mean = traces.mean(axis=0)
    saturated_traces = mean + (traces - mean) * 100

    result = estimate_fixed_point(saturated_traces)

    assert not result.valid
    assert result.bpm is None
    assert result.reason == "fixed_point_saturation:eigenvalues"
    assert result.saturation_counts["eigenvalues"] > 0


def test_fixed_point_pipeline_rejects_fft_that_would_truncate_window():
    traces = generate_rgb_traces(90, fps=16, samples=256, seed=7)

    with pytest.raises(ValueError, match="must not truncate"):
        estimate_fixed_point(traces, fft_size=128)
