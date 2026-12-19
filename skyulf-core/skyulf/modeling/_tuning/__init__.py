"""Hyperparameter-tuning package: the tuning engine and all its plumbing.

This package is private and may change between releases. The public import
path is ``skyulf.modeling``, which re-exports :class:`TuningCalculator` (tunes
a wrapped base-model calculator and refits it with the best parameters),
:class:`TuningApplier`, :class:`TuningConfig` (the strategy/metric/search-space
schema) and :class:`TuningResult`. The machinery lives in the leaf modules
(``engine`` orchestration, ``params``, ``splitters``, ``metrics``, the
``grid_random`` fold loop, ``refit``, ``fold_pipeline``, ``reporter``) and in
the ``strategies/`` subpackage (successive halving, Optuna, and the shared
searcher runner).
"""

from .engine import TuningApplier, TuningCalculator
from .schemas import TuningConfig, TuningResult

__all__ = ["TuningApplier", "TuningCalculator", "TuningConfig", "TuningResult"]
