"""Tests for the student neural networks."""

import numpy as np
import pytest

from dsm_project.algorithms.student.neural_network import (
    NeuralNetworkClassifier,
    NeuralNetworkRegressor,
)


def numeric_gradient(model, features, targets, kind, layer, eps=1e-6):
    """Central finite-difference gradient of the loss for one parameter array."""
    parameters = model.weights_[layer] if kind == "w" else model.biases_[layer]
    gradient = np.zeros_like(parameters)
    iterator = np.nditer(parameters, flags=["multi_index"])
    for _ in iterator:
        index = iterator.multi_index
        original = parameters[index]
        parameters[index] = original + eps
        plus = model._loss_and_gradients(features, targets)[0]
        parameters[index] = original - eps
        minus = model._loss_and_gradients(features, targets)[0]
        parameters[index] = original
        gradient[index] = (plus - minus) / (2 * eps)
    return gradient


def assert_backprop_matches_numeric(model, features, targets):
    model._initialize(features.shape[1], targets.shape[1], np.random.default_rng(0))
    _, grad_w, grad_b = model._loss_and_gradients(features, targets)
    for layer in range(len(model.weights_)):
        np.testing.assert_allclose(
            grad_w[layer],
            numeric_gradient(model, features, targets, "w", layer),
            atol=1e-6,
            rtol=1e-4,
        )
        np.testing.assert_allclose(
            grad_b[layer],
            numeric_gradient(model, features, targets, "b", layer),
            atol=1e-6,
            rtol=1e-4,
        )


def test_regression_backprop_gradient_check():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(8, 3))
    targets = rng.normal(size=(8, 1))
    model = NeuralNetworkRegressor(
        hidden_layer_sizes=(5, 4), activation="tanh", l2=0.1
    )
    assert_backprop_matches_numeric(model, features, targets)


def test_classification_backprop_gradient_check():
    rng = np.random.default_rng(1)
    features = rng.normal(size=(9, 3))
    targets = np.eye(3)[rng.integers(0, 3, size=9)]
    model = NeuralNetworkClassifier(
        hidden_layer_sizes=(6,), activation="tanh", l2=0.05
    )
    assert_backprop_matches_numeric(model, features, targets)


def test_relu_backprop_gradient_check():
    rng = np.random.default_rng(2)
    features = rng.normal(size=(7, 2)) + 0.3
    targets = rng.normal(size=(7, 1))
    model = NeuralNetworkRegressor(hidden_layer_sizes=(4,), activation="relu")
    assert_backprop_matches_numeric(model, features, targets)


def test_learns_xor_which_a_linear_model_cannot():
    features = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]] * 25)
    labels = np.array([0, 1, 1, 0] * 25)
    model = NeuralNetworkClassifier(
        hidden_layer_sizes=(8,),
        activation="tanh",
        learning_rate=0.5,
        max_epochs=400,
        batch_size=16,
        random_state=0,
    ).fit(features, labels)
    assert model.score(features, labels) == 1.0


def test_regressor_fits_a_nonlinear_function():
    rng = np.random.default_rng(0)
    features = rng.uniform(-2, 2, size=(300, 1))
    targets = np.sin(features.ravel())
    model = NeuralNetworkRegressor(
        hidden_layer_sizes=(32,),
        activation="tanh",
        learning_rate=0.1,
        max_epochs=300,
        random_state=0,
    ).fit(features, targets)
    assert model.score(features, targets) > 0.95


def test_training_loss_decreases():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(100, 2))
    labels = (features[:, 0] + features[:, 1] > 0).astype(int)
    model = NeuralNetworkClassifier(max_epochs=50, random_state=0)
    model.fit(features, labels)
    assert model.loss_history_[-1] < model.loss_history_[0]


def test_reproducible_with_seed_and_different_across_seeds():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(60, 2))
    targets = features[:, 0] * 2.0
    first = NeuralNetworkRegressor(max_epochs=20, random_state=7).fit(features, targets)
    again = NeuralNetworkRegressor(max_epochs=20, random_state=7).fit(features, targets)
    other = NeuralNetworkRegressor(max_epochs=20, random_state=8).fit(features, targets)
    np.testing.assert_array_equal(first.predict(features), again.predict(features))
    assert not np.allclose(first.predict(features), other.predict(features))


def test_output_contracts_and_fitted_state():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(20, 4))
    labels = rng.integers(0, 3, size=20)
    classifier = NeuralNetworkClassifier(
        hidden_layer_sizes=(5, 3), max_epochs=3, random_state=0
    ).fit(features, labels)
    proba = classifier.predict_proba(features)
    assert proba.shape == (20, len(classifier.classes_))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert classifier.predict(features).shape == (20,)
    shapes = [weight.shape for weight in classifier.weights_]
    assert shapes == [(4, 5), (5, 3), (3, len(classifier.classes_))]
    regressor = NeuralNetworkRegressor(max_epochs=3, random_state=0)
    regressor.fit(features, features[:, 0])
    assert regressor.predict(features).shape == (20,)
    assert regressor.loss_history_.shape == (3,)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        NeuralNetworkClassifier().predict(np.ones((2, 2)))
    with pytest.raises(RuntimeError):
        NeuralNetworkRegressor().predict(np.ones((2, 2)))


def test_invalid_input_raises():
    features = np.ones((5, 2))
    targets = np.arange(5.0)
    with pytest.raises(ValueError):
        NeuralNetworkRegressor().fit(features[:, 0], targets)
    with pytest.raises(ValueError):
        NeuralNetworkRegressor().fit(features, targets[:-1])
    with pytest.raises(ValueError):
        NeuralNetworkRegressor().fit(np.full((5, 2), np.inf), targets)
    with pytest.raises(ValueError):
        NeuralNetworkClassifier().fit(features, np.zeros(5))  # one class
    with pytest.raises(ValueError):
        NeuralNetworkRegressor(activation="swish").fit(features, targets)
    with pytest.raises(ValueError):
        NeuralNetworkRegressor(hidden_layer_sizes=()).fit(features, targets)
    with pytest.raises(ValueError):
        NeuralNetworkRegressor(learning_rate=0.0).fit(features, targets)
    model = NeuralNetworkRegressor(max_epochs=2).fit(features, targets)
    with pytest.raises(ValueError):
        model.predict(np.ones((3, 5)))
