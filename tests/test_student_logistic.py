"""Tests for the student logistic-regression classifier."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression as ReferenceLogistic

from dsm_project.algorithms.student.logistic import (
    LogisticClassifier,
    loss_and_gradients,
    sigmoid,
    softmax,
)


def make_blobs(seed=0, per_class=60, centers=((-2, 0), (2, 0), (0, 3))):
    rng = np.random.default_rng(seed)
    features = np.vstack(
        [rng.normal(loc=c, scale=1.2, size=(per_class, 2)) for c in centers]
    )
    labels = np.repeat(np.arange(len(centers)), per_class)
    return features, labels


def test_sigmoid_hand_values_and_stability():
    np.testing.assert_allclose(sigmoid([0.0]), [0.5])
    np.testing.assert_allclose(sigmoid([np.log(3.0)]), [0.75])
    extreme = sigmoid([-1000.0, 1000.0])
    assert np.isfinite(extreme).all()
    np.testing.assert_allclose(extreme, [0.0, 1.0], atol=1e-12)


def test_softmax_rows_sum_to_one_and_is_stable():
    probabilities = softmax([[1000.0, 1001.0, 1002.0], [0.0, 0.0, 0.0]])
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_allclose(probabilities[1], [1 / 3] * 3)


def test_softmax_of_two_scores_matches_sigmoid_of_difference():
    scores = np.array([[0.3, 1.7], [-2.0, 0.5]])
    expected = sigmoid(scores[:, 1] - scores[:, 0])
    np.testing.assert_allclose(softmax(scores)[:, 1], expected)


def test_loss_hand_computed_at_zero_weights():
    # With zero weights every class has probability 1/K, so the loss is log K.
    features = np.array([[1.0, 2.0], [3.0, 4.0]])
    onehot = np.eye(3)[[0, 2]]
    loss, _, _ = loss_and_gradients(
        np.zeros((2, 3)), np.zeros(3), features, onehot, alpha=0.0
    )
    np.testing.assert_allclose(loss, np.log(3.0))


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(1)
    features = rng.normal(size=(12, 3))
    onehot = np.eye(3)[rng.integers(0, 3, size=12)]
    weights = rng.normal(size=(3, 3))
    intercepts = rng.normal(size=3)
    alpha = 0.3
    _, grad_w, grad_b = loss_and_gradients(
        weights, intercepts, features, onehot, alpha
    )
    eps = 1e-6
    for i in range(3):
        for j in range(3):
            plus, minus = weights.copy(), weights.copy()
            plus[i, j] += eps
            minus[i, j] -= eps
            numeric = (
                loss_and_gradients(plus, intercepts, features, onehot, alpha)[0]
                - loss_and_gradients(minus, intercepts, features, onehot, alpha)[0]
            ) / (2 * eps)
            np.testing.assert_allclose(grad_w[i, j], numeric, atol=1e-7)
    for j in range(3):
        plus, minus = intercepts.copy(), intercepts.copy()
        plus[j] += eps
        minus[j] -= eps
        numeric = (
            loss_and_gradients(weights, plus, features, onehot, alpha)[0]
            - loss_and_gradients(weights, minus, features, onehot, alpha)[0]
        ) / (2 * eps)
        np.testing.assert_allclose(grad_b[j], numeric, atol=1e-7)


def test_separable_binary_data_is_learned():
    rng = np.random.default_rng(2)
    features = np.vstack(
        [rng.normal(-3, 1, size=(50, 2)), rng.normal(3, 1, size=(50, 2))]
    )
    labels = np.array([0] * 50 + [1] * 50)
    model = LogisticClassifier(learning_rate=0.5, max_iterations=3000)
    model.fit(features, labels)
    assert model.score(features, labels) > 0.97


def test_matches_trusted_multinomial_solver():
    # sklearn minimizes C*sum(loss) + 0.5*||W||^2; ours is mean(loss) +
    # (alpha/2)*||W||^2, so the same optimum needs alpha = 1 / (C * n).
    features, labels = make_blobs()
    n = len(labels)
    alpha = 0.05
    ours = LogisticClassifier(
        learning_rate=0.5, max_iterations=20000, alpha=alpha, tolerance=1e-14
    ).fit(features, labels)
    reference = ReferenceLogistic(C=1.0 / (alpha * n), tol=1e-10, max_iter=10000)
    reference.fit(features, labels)
    np.testing.assert_allclose(ours.coef_, reference.coef_, atol=2e-2)
    np.testing.assert_allclose(
        ours.predict_proba(features), reference.predict_proba(features), atol=2e-2
    )
    np.testing.assert_array_equal(ours.predict(features), reference.predict(features))


def test_loss_decreases_monotonically_for_small_step():
    features, labels = make_blobs()
    model = LogisticClassifier(learning_rate=0.05, max_iterations=200).fit(
        features, labels
    )
    assert np.all(np.diff(model.loss_history_) <= 1e-12)


def test_output_contracts_and_fitted_state():
    features, labels = make_blobs()
    model = LogisticClassifier(max_iterations=50).fit(features, labels)
    assert model.coef_.shape == (3, 2)
    assert model.intercept_.shape == (3,)
    assert model.n_features_in_ == 2
    np.testing.assert_array_equal(model.classes_, [0, 1, 2])
    proba = model.predict_proba(features)
    assert proba.shape == (len(labels), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert model.predict(features).shape == (len(labels),)


def test_string_labels_are_preserved():
    features, labels = make_blobs()
    names = np.array(["low", "mid", "high"])[labels]
    model = LogisticClassifier(max_iterations=200).fit(features, names)
    assert set(model.predict(features)) <= {"low", "mid", "high"}
    assert list(model.classes_) == ["high", "low", "mid"]


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        LogisticClassifier().predict([[1.0, 2.0]])
    with pytest.raises(RuntimeError):
        LogisticClassifier().predict_proba([[1.0, 2.0]])


def test_invalid_input_raises():
    features, labels = make_blobs()
    with pytest.raises(ValueError):
        LogisticClassifier().fit(features[:, 0], labels)  # 1-D features
    with pytest.raises(ValueError):
        LogisticClassifier().fit(features, labels[:-1])  # length mismatch
    with pytest.raises(ValueError):
        LogisticClassifier().fit(np.full((4, 2), np.nan), [0, 1, 0, 1])
    with pytest.raises(ValueError):
        LogisticClassifier().fit(features, np.zeros(len(labels)))  # one class
    with pytest.raises(ValueError):
        LogisticClassifier(alpha=-1.0).fit(features, labels)
    with pytest.raises(ValueError):
        LogisticClassifier(learning_rate=0.0).fit(features, labels)
    model = LogisticClassifier(max_iterations=5).fit(features, labels)
    with pytest.raises(ValueError):
        model.predict([[1.0, 2.0, 3.0]])


def test_deterministic():
    features, labels = make_blobs()
    first = LogisticClassifier(max_iterations=100).fit(features, labels)
    second = LogisticClassifier(max_iterations=100).fit(features, labels)
    np.testing.assert_array_equal(first.coef_, second.coef_)
