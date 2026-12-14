"""Tests for the student CART regression tree."""

import numpy as np
import pytest

from dsm_project.algorithms.student.tree import RegressionTree
from dsm_project.algorithms.student.tree import ClassificationTree


FEATURES = np.array([[1], [2], [3], [4]])
TARGETS = np.array([0, 0, 10, 10])


def test_predicts_hand_checked_example():
    model = RegressionTree().fit(FEATURES, TARGETS)

    np.testing.assert_allclose(model.predict(FEATURES), TARGETS)
    assert model.tree_["threshold"] == 2.5

def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        RegressionTree().predict(FEATURES)

def test_invalid_input_raises():
    with pytest.raises(ValueError):
        RegressionTree().fit([1, 2, 3, 4], TARGETS)
    with pytest.raises(ValueError):
        RegressionTree().fit([[1], [np.nan], [3], [4]], TARGETS)

    model = RegressionTree().fit(FEATURES, TARGETS)
    with pytest.raises(ValueError):
        model.predict([[1, 2]])

def test_ignores_useless_feature():
    features = np.array([[1, 7], [2, 7], [3, 7], [4, 7]])
    model = RegressionTree().fit(features, TARGETS)

    assert model.n_features_in_ == 2
    assert model.tree_["feature"] == 0

def test_classification_tree_hand_checked_example():
    labels = np.array(["a", "a", "b", "b"])
    model = ClassificationTree().fit(FEATURES, labels)

    np.testing.assert_array_equal(model.predict(FEATURES), labels)
    assert model.tree_["threshold"] == 2.5