"""Verify that paired models keep independent fit, metadata and UI defaults."""

import pytest

# Basic mode sends no overrides until the user enables customization.
# These pre-existing UI presets differ from an unconfigured Core fit.
_CUSTOM_PRESETS = {
    "random_forest": {
        "n_estimators": (50, 100),
        "max_depth": (10, None),
        "min_samples_split": (5, 2),
        "min_samples_leaf": (2, 1),
    },
    "xgboost": {"subsample": (0.8, 1.0), "colsample_bytree": (0.8, 1.0)},
}


@pytest.mark.parametrize(
    "family",
    [
        "random_forest",
        "svm",
        "k_neighbors",
        "gradient_boosting",
        "adaboost",
        "extra_trees",
        "hist_gradient_boosting",
        "xgboost",
        "lgbm",
    ],
)
def test_paired_model_defaults_are_isolated(family, monkeypatch):
    """Editing one model must not change its sibling, subsequent fits or UI controls."""
    if family in {"xgboost", "lgbm"}:
        pytest.importorskip("lightgbm" if family == "lgbm" else "xgboost")

    from skyulf.modeling.hyperparameters import get_hyperparameters
    from skyulf.registry import NodeRegistry

    classifier, regressor = (
        ("svc", "svr") if family == "svm" else (f"{family}_classifier", f"{family}_regressor")
    )
    metadata = NodeRegistry.get_all_metadata()
    for key in (classifier, regressor):
        fit = NodeRegistry.get_calculator(key)().default_params
        ui = {field["name"]: field["default"] for field in get_hyperparameters(key)}
        assert metadata[key]["params"].items() <= fit.items()
        assert fit.keys() & ui.keys()
        differences = {k: (fit[k], ui[k]) for k in fit.keys() & ui.keys() if fit[k] != ui[k]}
        assert differences == _CUSTOM_PRESETS.get(family, {})

    original = metadata[regressor]["params"].copy()
    classifier_fit = NodeRegistry.get_calculator(classifier)().default_params
    for name in original:
        monkeypatch.setitem(metadata[classifier]["params"], name, object())
        monkeypatch.setitem(classifier_fit, name, object())
    assert metadata[regressor]["params"] == original
    for key in (classifier, regressor):
        assert original.items() <= NodeRegistry.get_calculator(key)().default_params.items()
