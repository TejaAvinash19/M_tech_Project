import numpy as np
import pytest

from rppg.fft import estimate_bpm


def test_fft_estimates_pure_tones():
    fps = 16.0
    samples = 256
    time = np.arange(samples) / fps
    for bpm in (45, 60, 90, 120):
        source = np.sin(2 * np.pi * bpm / 60 * time)
        estimated, metadata = estimate_bpm(source[:, None], fps=fps, fft_size=256)
        assert metadata["valid"]
        assert abs(estimated - bpm) <= 4
        assert metadata["window"] == "hann_symmetric"


def test_fft_rejects_zero_signal_instead_of_emitting_a_peak():
    estimated, metadata = estimate_bpm(np.zeros((256, 3)), fps=16, fft_size=256)

    assert estimated is None
    assert not metadata["valid"]
    assert metadata["reason"] == "no_signal"


def test_fft_rejects_size_that_would_truncate_samples():
    with pytest.raises(ValueError, match="must not truncate"):
        estimate_bpm(np.ones((256, 1)), fps=16, fft_size=128)
