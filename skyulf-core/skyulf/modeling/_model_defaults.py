"""Scalar defaults shared by paired classifiers and regressors.

Base maps describe node metadata. Fit maps also include estimator-only settings.
Both are copied by their consumers so metadata edits never change a future fit.
"""

RANDOM_FOREST = {"n_estimators": 50, "max_depth": 10, "min_samples_split": 5}
RANDOM_FOREST_FIT = {**RANDOM_FOREST, "min_samples_leaf": 2, "n_jobs": -1}

SVM = {"C": 1.0, "kernel": "rbf", "gamma": "scale"}

K_NEIGHBORS = {"n_neighbors": 5, "weights": "uniform", "algorithm": "auto"}
K_NEIGHBORS_FIT = {**K_NEIGHBORS, "n_jobs": -1}

GRADIENT_BOOSTING = {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3}

ADA_BOOST = {"n_estimators": 50, "learning_rate": 1.0}

EXTRA_TREES = {"n_estimators": 100, "max_depth": None, "min_samples_split": 2}

HIST_GRADIENT_BOOSTING = {"max_iter": 100, "learning_rate": 0.1, "max_leaf_nodes": 31}
HIST_GRADIENT_BOOSTING_FIT = {
    **HIST_GRADIENT_BOOSTING,
    "max_depth": None,
    "min_samples_leaf": 20,
    "l2_regularization": 0.0,
    "max_bins": 255,
}

XGBOOST = {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.3}
XGBOOST_FIT = {**XGBOOST, "subsample": 0.8, "colsample_bytree": 0.8, "n_jobs": -1}

LIGHTGBM = {"n_estimators": 100, "num_leaves": 31, "learning_rate": 0.1}
LIGHTGBM_FIT = {
    **LIGHTGBM,
    "max_depth": -1,
    "min_child_samples": 20,
    "subsample": 1.0,
    "subsample_freq": None,
    "colsample_bytree": 1.0,
    "reg_alpha": 0.0,
    "reg_lambda": 0.0,
    "boosting_type": "gbdt",
    "n_jobs": -1,
    "verbose": -1,
    "verbosity": -1,
}
