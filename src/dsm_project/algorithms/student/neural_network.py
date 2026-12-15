"""Feed-forward neural networks trained by backpropagation and mini-batch SGD."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student._validation import (
    check_feature_count,
    check_features,
    check_features_targets,
    check_is_fitted,
)
from dsm_project.algorithms.student.logistic import softmax

_ACTIVATIONS = {
    "relu": (lambda z: np.maximum(z, 0.0), lambda z: (z > 0).astype(float)),
    "tanh": (np.tanh, lambda z: 1.0 - np.tanh(z) ** 2),
}


class _BaseNetwork(BaseEstimator):
    r"""Shared forward pass, backpropagation and optimizer.

    For layer :math:`\ell`, :math:`z^{(\ell)} = a^{(\ell-1)}W^{(\ell)}+b^{(\ell)}`
    and :math:`a^{(\ell)}=g(z^{(\ell)})` with hidden activation ``g``; the last
    layer uses a task-specific output activation. Both tasks use a loss whose
    derivative with respect to the output pre-activation is
    :math:`(\hat y-y)/m` (identity output with half squared error, or softmax
    output with cross-entropy), so backpropagation is

    .. math::
        \delta^{(\ell-1)} = (\delta^{(\ell)} W^{(\ell)\top})\odot g'(z^{(\ell-1)}),
        \qquad \nabla_{W^{(\ell)}} = a^{(\ell-1)\top}\delta^{(\ell)}.
    """

    def __init__(
        self,
        *,
        hidden_layer_sizes: Sequence[int] = (32,),
        activation: str = "relu",
        learning_rate: float = 0.01,
        max_epochs: int = 200,
        batch_size: int = 32,
        l2: float = 0.0,
        random_state: int | None = None,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.random_state = random_state

    def _validate_params(self) -> None:
        if self.activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(_ACTIVATIONS)}")
        sizes = list(self.hidden_layer_sizes)
        if not sizes or any(int(size) < 1 for size in sizes):
            raise ValueError("hidden_layer_sizes must be positive integers")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.max_epochs < 1 or self.batch_size < 1:
            raise ValueError("max_epochs and batch_size must be at least 1")
        if self.l2 < 0:
            raise ValueError("l2 must be nonnegative")

    def _initialize(self, n_inputs: int, n_outputs: int, rng) -> None:
        sizes = [n_inputs, *[int(s) for s in self.hidden_layer_sizes], n_outputs]
        gain = 2.0 if self.activation == "relu" else 1.0
        self.weights_: list[NDArray[np.float64]] = []
        self.biases_: list[NDArray[np.float64]] = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:], strict=True):
            scale = np.sqrt(gain / fan_in)
            self.weights_.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases_.append(np.zeros(fan_out))

    def _output_activation(self, scores: NDArray[np.float64]) -> NDArray[np.float64]:
        raise NotImplementedError

    def _data_loss(self, outputs: NDArray, targets: NDArray) -> float:
        raise NotImplementedError

    def _forward(self, features: NDArray[np.float64]):
        hidden, _ = _ACTIVATIONS[self.activation]
        activations = [features]
        pre_activations = []
        current = features
        last = len(self.weights_) - 1
        layers = zip(self.weights_, self.biases_, strict=True)
        for index, (weight, bias) in enumerate(layers):
            scores = current @ weight + bias
            pre_activations.append(scores)
            current = (
                self._output_activation(scores) if index == last else hidden(scores)
            )
            activations.append(current)
        return activations, pre_activations

    def _loss_and_gradients(self, features: NDArray, targets: NDArray):
        """Return (loss, weight gradients, bias gradients) for a batch."""
        _, hidden_derivative = _ACTIVATIONS[self.activation]
        rows = features.shape[0]
        activations, pre_activations = self._forward(features)
        loss = self._data_loss(activations[-1], targets)
        loss += 0.5 * self.l2 * sum(float(np.sum(w**2)) for w in self.weights_)

        grad_w = [np.zeros_like(w) for w in self.weights_]
        grad_b = [np.zeros_like(b) for b in self.biases_]
        delta = (activations[-1] - targets) / rows
        for layer in range(len(self.weights_) - 1, -1, -1):
            grad_w[layer] = (
                activations[layer].T @ delta + self.l2 * self.weights_[layer]
            )
            grad_b[layer] = delta.sum(axis=0)
            if layer > 0:
                delta = (delta @ self.weights_[layer].T) * hidden_derivative(
                    pre_activations[layer - 1]
                )
        return float(loss), grad_w, grad_b

    def _train(self, features: NDArray, targets: NDArray) -> None:
        rng = np.random.default_rng(self.random_state)
        self._initialize(features.shape[1], targets.shape[1], rng)
        rows = features.shape[0]
        history = []
        for _ in range(self.max_epochs):
            order = rng.permutation(rows)
            for start in range(0, rows, self.batch_size):
                batch = order[start : start + self.batch_size]
                _, grad_w, grad_b = self._loss_and_gradients(
                    features[batch], targets[batch]
                )
                for layer in range(len(self.weights_)):
                    self.weights_[layer] -= self.learning_rate * grad_w[layer]
                    self.biases_[layer] -= self.learning_rate * grad_b[layer]
            epoch_loss, _, _ = self._loss_and_gradients(features, targets)
            if not np.isfinite(epoch_loss):
                raise ValueError("loss diverged; lower learning_rate")
            history.append(epoch_loss)
        self.loss_history_ = np.array(history)

    def _network_outputs(self, features: ArrayLike) -> NDArray[np.float64]:
        check_is_fitted(self, ["weights_", "biases_"])
        matrix = check_features(features)
        check_feature_count(self, matrix)
        activations, _ = self._forward(matrix)
        return activations[-1]


class NeuralNetworkRegressor(RegressorMixin, _BaseNetwork):
    """Multilayer perceptron for regression (half mean squared error).

    Parameters
    ----------
    hidden_layer_sizes
        Units in each hidden layer.
    activation
        ``"relu"`` or ``"tanh"``.
    learning_rate
        Positive SGD step size.
    max_epochs
        Passes over the training data.
    batch_size
        Rows per mini-batch.
    l2
        Nonnegative L2 weight penalty.
    random_state
        Seed for initialization and shuffling (same seed, same result).

    Attributes
    ----------
    weights_, biases_ : list of numpy.ndarray
        Learned parameters, one entry per layer.
    loss_history_ : numpy.ndarray
        Full-data training loss after each epoch.
    n_features_in_ : int
        Number of feature columns seen during fit.

    Notes
    -----
    Standardize features, and ideally the target, before fitting.
    """

    def _output_activation(self, scores):
        return scores

    def _data_loss(self, outputs, targets):
        return 0.5 * float(np.mean((outputs - targets) ** 2))

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Train the network by backpropagation and mini-batch SGD.

        Raises
        ------
        ValueError
            For invalid hyperparameters, shapes, non-finite values, or a
            diverging optimization.
        """
        self._validate_params()
        matrix, values = check_features_targets(features, targets)
        self.n_features_in_ = matrix.shape[1]
        self._train(matrix, values.reshape(-1, 1))
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict one value per row."""
        return self._network_outputs(features).ravel()


class NeuralNetworkClassifier(ClassifierMixin, _BaseNetwork):
    """Multilayer perceptron classifier (softmax output, cross-entropy loss).

    Parameters
    ----------
    See :class:`NeuralNetworkRegressor`.

    Attributes
    ----------
    classes_ : numpy.ndarray
        Sorted unique labels; probability columns follow this order.
    weights_, biases_, loss_history_, n_features_in_
        As in :class:`NeuralNetworkRegressor`.
    """

    def _output_activation(self, scores):
        return softmax(scores)

    def _data_loss(self, outputs, targets):
        return float(-np.mean(np.sum(targets * np.log(outputs + 1e-12), axis=1)))

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Train the network on class labels (at least two classes)."""
        self._validate_params()
        matrix, labels = check_features_targets(
            features, targets, numeric_targets=False
        )
        classes, indices = np.unique(labels, return_inverse=True)
        if classes.shape[0] < 2:
            raise ValueError("targets must contain at least two classes")
        self.classes_ = classes
        self.n_features_in_ = matrix.shape[1]
        self._train(matrix, np.eye(classes.shape[0])[indices])
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return class probabilities of shape (rows, classes)."""
        return self._network_outputs(features)

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict the most probable class for each row."""
        proba = self.predict_proba(features)
        return self.classes_[np.argmax(proba, axis=1)]
