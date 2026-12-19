"""The tuning classes are importable from the public ``skyulf.modeling`` path."""

import pytest

import skyulf.modeling as modeling
from skyulf.modeling._tuning import engine, schemas

NAMES = {
    "TuningCalculator": engine,
    "TuningApplier": engine,
    "TuningConfig": schemas,
    "TuningResult": schemas,
}


@pytest.mark.parametrize("name", sorted(NAMES))
def test_tuning_name_is_public_and_identical_to_private(name):
    assert name in modeling.__all__
    assert getattr(modeling, name) is getattr(NAMES[name], name)


def test_private_package_still_exports_tuning_names():
    from skyulf.modeling import _tuning

    for name in NAMES:
        assert getattr(_tuning, name) is getattr(modeling, name)


def test_all_is_sorted():
    assert modeling.__all__ == sorted(modeling.__all__)
