import numpy as np

from generate_synthetic import generate_rgb_traces
from rppg.fastica import FastICAResult
from rppg.pipeline import estimate_heart_rate


def test_pipeline_rejects_insufficient_samples():
    result = estimate_heart_rate(np.ones((255, 3)), fps=16, window_seconds=16)
    assert not result.valid
    assert result.reason is not None


def test_synthetic_rgb_trace_generation_is_deterministic():
    first = generate_rgb_traces(90, seed=7)
    second = generate_rgb_traces(90, seed=7)
    assert np.array_equal(first, second)


def test_synthetic_pipeline_produces_bpm_for_90():
    rgb = generate_rgb_traces(90, fps=16, samples=256, seed=7)
    result = estimate_heart_rate(rgb, fps=16, window_seconds=16, fft_size=256)
    assert result.valid
    assert abs(result.bpm - 90) <= 4
    assert all(1 <= iterations <= 50 for iterations in result.fastica_iterations)


def test_synthetic_pipeline_supports_fast_128_sample_window():
    rgb = generate_rgb_traces(90, fps=16, samples=128, seed=7)

    result = estimate_heart_rate(rgb, fps=16, window_seconds=8, fft_size=256)

    assert result.valid
    assert result.frame_count == 128
    assert result.fft_metadata["fft_size"] == 256


def test_pipeline_rejects_nonconverged_fastica_component(monkeypatch):
    rgb = generate_rgb_traces(90, fps=16, samples=256, seed=7)

    def unconverged(whitened):
        return FastICAResult(
            sources=whitened,
            weights=np.eye(3),
            converged=(True, False, True),
            iterations=(4, 50, 7),
        )

    monkeypatch.setattr("rppg.pipeline.fastica", unconverged)
    result = estimate_heart_rate(rgb, fps=16, window_seconds=16, fft_size=256)

    assert not result.valid
    assert result.reason == "fastica_not_converged"
    assert result.fastica_converged == (True, False, True)
    assert result.fastica_iterations == (4, 50, 7)
