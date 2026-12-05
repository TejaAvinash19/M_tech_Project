import numpy as np
import pytest

from rppg.preprocessing import center_and_whiten


def test_centering_covariance_and_whitening_match_reference():
    rng = np.random.default_rng(23)
    traces = rng.normal(size=(256, 3)) @ np.array(
        [[1.0, 0.2, 0.4], [0.3, 1.0, 0.1], [0.2, 0.5, 1.0]]
    )

    whitened, covariance, whitening = center_and_whiten(traces)
    centered = traces - traces.mean(axis=0)

    np.testing.assert_allclose(centered.mean(axis=0), 0.0, atol=1e-14)
    np.testing.assert_allclose(covariance, np.cov(centered, rowvar=False), atol=1e-14)
    np.testing.assert_allclose(whitening @ covariance @ whitening, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.cov(whitened, rowvar=False), np.eye(3), atol=1e-12)


def test_whitening_rejects_singular_covariance():
    traces = np.column_stack(
        (np.arange(256), np.arange(256) * 2.0, np.arange(256) * 3.0)
    )

    with pytest.raises(ValueError, match="singular or numerically ill-conditioned"):
        center_and_whiten(traces)
