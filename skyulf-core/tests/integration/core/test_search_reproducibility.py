"""Verify resource scheduling and candidate order for seeded tuning strategies."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from skyulf.modeling._tuning.schemas import TuningConfig
from skyulf.modeling._tuning.strategies.halving import build_halving_searcher


@pytest.mark.parametrize("strategy", ["halving_grid", "halving_random"])
def test_halving_uses_the_validated_candidate_space(strategy):
    """A progress callback must not change the search space after resource validation."""
    config = TuningConfig(
        strategy=strategy,
        n_trials=4,
        search_space={"alpha": [0.1, 1.0, 10.0, 100.0]},
        strategy_params={"min_resources": 12, "max_resources": 48, "factor": 2},
        random_state=7,
    )

    def update_next_run(message):
        """Change the caller's next search only after this one has started."""
        config.search_space["alpha"] = [42.0]

    cv = KFold(3)
    X = np.arange(48).reshape(-1, 1)
    y = np.sin(X[:, 0])
    baseline = build_halving_searcher(config, Ridge(), cv, "neg_mean_squared_error", None)
    search = build_halving_searcher(config, Ridge(), cv, "neg_mean_squared_error", update_next_run)
    baseline.fit(X, y)
    search.fit(X, y)
    assert search.n_resources_ == [12, 24, 48]
    assert search.n_candidates_ == [4, 2, 1]
    assert search.cv_results_["params"] == baseline.cv_results_["params"]
    np.testing.assert_allclose(
        search.cv_results_["mean_test_score"], baseline.cv_results_["mean_test_score"]
    )
