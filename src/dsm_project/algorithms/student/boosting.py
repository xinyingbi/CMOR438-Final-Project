"""Gradient boosting built from the CART regression tree in this package."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student.tree import RegressionTree


def _sigmoid(scores: NDArray) -> NDArray:
    """Turn raw scores into probabilities."""
    return 1 / (1 + np.exp(-scores))


class _BaseBoosting(BaseEstimator):
    """Shared training logic for both gradient boosting models.

    Parameters
    ----------
    n_estimators : int
        Number of boosting rounds.
    learning_rate : float
        How much each tree contributes.
    max_depth : int
        Maximum depth of each tree.
    min_samples_leaf : int
        Minimum number of rows in a leaf.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_leaf: int = 1,
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def _check_data(
        self, features: ArrayLike, targets: ArrayLike
    ) -> tuple[NDArray, NDArray]:
        """Convert the inputs to arrays and validate their shapes."""
        features = np.asarray(features, dtype=float)
        targets = np.asarray(targets)

        if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
            raise ValueError("features must be a nonempty two-dimensional array")
        if targets.shape != (features.shape[0],):
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(features).all():
            raise ValueError("features must be finite")
        return features, targets

    def _boost(self, features: NDArray, targets: NDArray, initial: float) -> None:
        """Add trees one at a time, each fitted to the current errors."""
        self.initial_prediction_ = initial
        self.trees_ = []
        scores = np.full(features.shape[0], initial)

        for _ in range(self.n_estimators):
            residuals = targets - self._transform(scores)
            tree = RegressionTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
            )
            tree.fit(features, residuals)
            scores = scores + self.learning_rate * tree.predict(features)
            self.trees_.append(tree)

        self.n_features_in_ = features.shape[1]

    def _raw_scores(self, features: ArrayLike) -> NDArray:
        """Add up the starting value and every tree's correction."""
        if not hasattr(self, "trees_"):
            raise RuntimeError("fit must be called before predict")
        corrections = sum(tree.predict(features) for tree in self.trees_)
        return self.initial_prediction_ + self.learning_rate * corrections


class GradientBoostingRegressor(RegressorMixin, _BaseBoosting):
    """Gradient boosting for numbers, using squared error."""

    def _transform(self, scores: NDArray) -> NDArray:
        return scores

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the model, starting from the mean of the targets."""
        features, targets = self._check_data(features, targets)
        targets = targets.astype(float)
        if not np.isfinite(targets).all():
            raise ValueError("targets must be finite")

        self._boost(features, targets, float(targets.mean()))
        return self

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict one number per row."""
        return self._raw_scores(features)


class GradientBoostingClassifier(ClassifierMixin, _BaseBoosting):
    """Gradient boosting for two classes, using log loss."""

    def _transform(self, scores: NDArray) -> NDArray:
        return _sigmoid(scores)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the model, starting from the log odds of the second class."""
        features, targets = self._check_data(features, targets)
        self.classes_ = np.unique(targets)
        if self.classes_.size != 2:
            raise ValueError("targets must contain exactly two classes")

        encoded = (targets == self.classes_[1]).astype(float)
        share = encoded.mean()
        self._boost(features, encoded, float(np.log(share / (1 - share))))
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray:
        """Return the probability of each class, one column per class."""
        positive = _sigmoid(self._raw_scores(features))
        return np.column_stack([1 - positive, positive])

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict the more likely class for each row."""
        positive = self.predict_proba(features)[:, 1]
        return self.classes_[(positive >= 0.5).astype(int)]
