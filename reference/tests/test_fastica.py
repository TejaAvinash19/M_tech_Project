from itertools import permutations

import numpy as np
import pytest

from rppg.fastica import fastica
from rppg.preprocessing import center_and_whiten


def test_fastica_separates_three_synthetic_independent_sources():
    rng = np.random.default_rng(42)
    sources = np.column_stack(
        (
            rng.laplace(size=512),
            rng.uniform(-1, 1, size=512),
            rng.standard_t(5, size=512),
        )
    )
    mixing = np.array([[1.0, 0.4, 0.2], [0.3, 1.0, 0.6], [0.5, 0.2, 1.0]])
    whitened, _, _ = center_and_whiten(sources @ mixing.T)

    result = fastica(whitened)

    assert all(result.converged)
    assert all(1 <= iterations <= 50 for iterations in result.iterations)
    correlations = np.abs(np.corrcoef(sources.T, result.sources.T)[:3, 3:])
    best_assignment = max(
        min(correlations[source, component] for source, component in enumerate(order))
        for order in permutations(range(3))
    )
    assert best_assignment > 0.9
    np.testing.assert_allclose(
        np.cov(result.sources, rowvar=False), np.eye(3), atol=1e-6
    )


def test_fastica_rejects_iteration_limit_above_project_bound():
    with pytest.raises(ValueError, match="between 1 and 50"):
        fastica(np.ones((8, 3)), max_iterations=51)
