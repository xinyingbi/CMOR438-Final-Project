import numpy as np
import pytest

from dsm_project.algorithms.student.boosting import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)

FEATURES = np.array([[1.0], [2.0], [3.0], [4.0]])
NUMBERS = np.array([0.0, 0.0, 10.0, 10.0])
LABELS = np.array(["a", "a", "b", "b"])


def test_one_full_step_matches_hand_calculation():
    model = GradientBoostingRegressor(n_estimators=1, learning_rate=1.0)
    model.fit(FEATURES, NUMBERS)

    np.testing.assert_allclose(model.predict(FEATURES), NUMBERS)


def test_half_step_moves_halfway_from_the_mean():
    model = GradientBoostingRegressor(n_estimators=1, learning_rate=0.5)
    model.fit(FEATURES, NUMBERS)

    np.testing.assert_allclose(model.predict(FEATURES), [2.5, 2.5, 7.5, 7.5])


def test_classifier_separates_two_groups():
    model = GradientBoostingClassifier(n_estimators=20).fit(FEATURES, LABELS)

    np.testing.assert_array_equal(model.predict(FEATURES), LABELS)
    np.testing.assert_allclose(model.predict_proba(FEATURES).sum(axis=1), 1)


def test_boosting_rejects_bad_use():
    with pytest.raises(RuntimeError):
        GradientBoostingRegressor().predict(FEATURES)
    with pytest.raises(ValueError):
        GradientBoostingRegressor(learning_rate=0)
    with pytest.raises(ValueError):
        GradientBoostingClassifier().fit(FEATURES, ["a", "a", "a", "a"])
