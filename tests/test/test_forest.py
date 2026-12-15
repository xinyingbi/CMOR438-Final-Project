import numpy as np
import pytest

from dsm_project.algorithms.student.forest import (
    RandomForestClassifier,
    RandomForestRegressor,
)

FEATURES = np.array([[0.0]] * 10 + [[10.0]] * 10)
NUMBERS = np.array([0.0] * 10 + [10.0] * 10)
LABELS = np.array(["a"] * 10 + ["b"] * 10)
NEW_ROWS = np.array([[1.0], [9.0]])


def test_classifier_separates_two_groups():
    model = RandomForestClassifier(n_estimators=25, random_state=0)
    model.fit(FEATURES, LABELS)

    np.testing.assert_array_equal(model.predict(NEW_ROWS), ["a", "b"])


def test_regressor_is_reproducible():
    first = RandomForestRegressor(n_estimators=10, random_state=0)
    second = RandomForestRegressor(n_estimators=10, random_state=0)
    first.fit(FEATURES, NUMBERS)
    second.fit(FEATURES, NUMBERS)

    assert first.predict(NEW_ROWS).shape == (2,)
    np.testing.assert_array_equal(first.predict(NEW_ROWS), second.predict(NEW_ROWS))


def test_forest_rejects_bad_use():
    with pytest.raises(RuntimeError):
        RandomForestRegressor().predict(NEW_ROWS)
    with pytest.raises(ValueError):
        RandomForestRegressor(n_estimators=0)
