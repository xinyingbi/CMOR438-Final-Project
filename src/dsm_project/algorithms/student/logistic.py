"""Logistic regression (sigmoid / softmax) trained by batch gradient descent."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin

from dsm_project.algorithms.student._validation import (
    check_feature_count,
    check_features,
    check_features_targets,
    check_is_fitted,
)


def sigmoid(scores: ArrayLike) -> NDArray[np.float64]:
    r"""Numerically stable logistic function :math:`1 / (1 + e^{-z})`."""
    z = np.asarray(scores, dtype=float)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def softmax(scores: ArrayLike) -> NDArray[np.float64]:
    r"""Row-wise softmax, stabilized by subtracting each row's maximum."""
    z = np.asarray(scores, dtype=float)
    exp_z = np.exp(z - z.max(axis=1, keepdims=True))
    return exp_z / exp_z.sum(axis=1, keepdims=True)


def loss_and_gradients(
    weights: NDArray[np.float64],
    intercepts: NDArray[np.float64],
    features: NDArray[np.float64],
    onehot: NDArray[np.float64],
    alpha: float,
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    r"""Regularized cross-entropy and its gradients.

    With probabilities :math:`P=\mathrm{softmax}(XW+b)` the objective is

    .. math::
        J=-\frac{1}{n}\sum_i\sum_k Y_{ik}\log P_{ik}+\frac{\alpha}{2}\lVert W\rVert^2

    and the gradients are :math:`\nabla_W J = X^\top(P-Y)/n+\alpha W` and
    :math:`\nabla_b J = \mathrm{mean}(P-Y)`.

    Parameters
    ----------
    weights
        Matrix of shape (columns, classes).
    intercepts
        Vector of shape (classes,).
    features
        Matrix of shape (rows, columns).
    onehot
        One-hot label matrix of shape (rows, classes).
    alpha
        L2 penalty strength (the intercepts are not penalized).

    Returns
    -------
    tuple
        ``(loss, grad_weights, grad_intercepts)``.
    """
    n = features.shape[0]
    probabilities = softmax(features @ weights + intercepts)
    loss = -np.mean(np.sum(onehot * np.log(probabilities + 1e-12), axis=1))
    loss += 0.5 * alpha * float(np.sum(weights**2))
    error = probabilities - onehot
    grad_weights = features.T @ error / n + alpha * weights
    grad_intercepts = error.mean(axis=0)
    return float(loss), grad_weights, grad_intercepts


class LogisticClassifier(ClassifierMixin, BaseEstimator):
    r"""Logistic regression with optional L2 regularization.

    Class scores are :math:`z_k = x^\top w_k + b_k` and probabilities are
    :math:`p_k = e^{z_k}/\sum_j e^{z_j}`. For two classes this is the
    familiar sigmoid model in the log-odds difference. Fitting minimizes the
    regularized cross-entropy in :func:`loss_and_gradients` by batch
    gradient descent.

    Parameters
    ----------
    learning_rate
        Positive gradient-descent step size.
    max_iterations
        Maximum number of gradient steps.
    alpha
        Nonnegative L2 penalty on the weights.
    tolerance
        Stop when the loss improves by less than this amount.

    Attributes
    ----------
    classes_ : numpy.ndarray
        Sorted unique labels; probability columns follow this order.
    coef_ : numpy.ndarray
        Weights of shape (classes, columns).
    intercept_ : numpy.ndarray
        Intercepts of shape (classes,).
    n_features_in_ : int
        Number of feature columns seen during fit.
    loss_history_ : numpy.ndarray
        Objective value before each update.

    Notes
    -----
    Standardize features first (for example with ``StandardScaler`` in a
    pipeline); gradient descent converges slowly on unscaled columns.
    """

    def __init__(
        self,
        *,
        learning_rate: float = 0.1,
        max_iterations: int = 2000,
        alpha: float = 0.0,
        tolerance: float = 1e-9,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.alpha = alpha
        self.tolerance = tolerance

    def _validate_params(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        if self.alpha < 0:
            raise ValueError("alpha must be nonnegative")

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the model by batch gradient descent.

        Parameters
        ----------
        features
            Array of shape (rows, columns).
        targets
            Class labels, one per row (at least two distinct classes).

        Returns
        -------
        Self
            The fitted estimator.

        Raises
        ------
        ValueError
            For invalid hyperparameters, shapes, non-finite features, a single
            class, or a diverging optimization.
        """
        self._validate_params()
        matrix, labels = check_features_targets(
            features, targets, numeric_targets=False
        )
        classes, indices = np.unique(labels, return_inverse=True)
        if classes.shape[0] < 2:
            raise ValueError("targets must contain at least two classes")
        onehot = np.eye(classes.shape[0])[indices]

        weights = np.zeros((matrix.shape[1], classes.shape[0]))
        intercepts = np.zeros(classes.shape[0])
        history: list[float] = []
        previous = np.inf
        for _ in range(self.max_iterations):
            loss, grad_w, grad_b = loss_and_gradients(
                weights, intercepts, matrix, onehot, self.alpha
            )
            if not np.isfinite(loss):
                raise ValueError("loss diverged; lower learning_rate")
            history.append(loss)
            if abs(previous - loss) < self.tolerance:
                break
            previous = loss
            weights = weights - self.learning_rate * grad_w
            intercepts = intercepts - self.learning_rate * grad_b

        self.classes_ = classes
        self.n_features_in_ = matrix.shape[1]
        self.coef_ = weights.T
        self.intercept_ = intercepts
        self.loss_history_ = np.array(history)
        return self

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return class scores of shape (rows, classes)."""
        check_is_fitted(self, ["coef_", "intercept_", "classes_"])
        matrix = check_features(features)
        check_feature_count(self, matrix)
        return matrix @ self.coef_.T + self.intercept_

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return probabilities of shape (rows, classes), ordered as classes_."""
        return softmax(self.decision_function(features))

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict the most probable class label for each row."""
        scores = self.decision_function(features)
        return self.classes_[np.argmax(scores, axis=1)]
