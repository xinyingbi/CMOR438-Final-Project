"""Random forests built from the CART trees in this package."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student.tree import ClassificationTree, RegressionTree


class _BaseForest(BaseEstimator):
    """Shared training logic for both random forests.

    Parameters
    ----------
    n_estimators : int
        Number of trees.
    max_depth : int
        Maximum depth of each tree.
    min_samples_leaf : int
        Minimum number of rows in a leaf.
    max_features : int or None
        Features tried at each split. None uses one third of the features
        for regression and the square root for classification.
    random_state : int or None
        Seed for reproducible results.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 3,
        min_samples_leaf: int = 1,
        max_features: int | None = None,
        random_state: int | None = None,
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Train each tree on its own bootstrap sample.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training features.
        targets : array-like of shape (n_samples,)
            Training targets or labels.

        Returns
        -------
        Self
            The fitted forest.
        """
        features = np.asarray(features, dtype=float)
        targets = np.asarray(targets)

        if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
            raise ValueError("features must be a nonempty two-dimensional array")
        if targets.shape != (features.shape[0],):
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(features).all():
            raise ValueError("features must be finite")

        n_samples, n_features = features.shape
        max_features = self.max_features
        if max_features is None:
            max_features = self._default_max_features(n_features)

        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        for _ in range(self.n_estimators):
            rows = rng.integers(0, n_samples, size=n_samples)
            tree = self._tree_class(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_features,
                random_state=int(rng.integers(0, 2**32)),
            )
            self.trees_.append(tree.fit(features[rows], targets[rows]))

        self.n_features_in_ = n_features
        return self

    def _tree_predictions(self, features: ArrayLike) -> NDArray:
        """Return predictions with shape (n_estimators, n_samples)."""
        if not hasattr(self, "trees_"):
            raise RuntimeError("fit must be called before predict")
        return np.array([tree.predict(features) for tree in self.trees_])


class RandomForestRegressor(RegressorMixin, _BaseForest):
    """Random forest that averages the predictions of regression trees."""

    _tree_class = RegressionTree

    def _default_max_features(self, n_features: int) -> int:
        return max(1, n_features // 3)

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict the average over all trees."""
        return self._tree_predictions(features).mean(axis=0)


class RandomForestClassifier(ClassifierMixin, _BaseForest):
    """Random forest that takes a majority vote of classification trees."""

    _tree_class = ClassificationTree

    def _default_max_features(self, n_features: int) -> int:
        return max(1, int(np.sqrt(n_features)))

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Train the forest and record the class labels."""
        super().fit(features, targets)
        self.classes_ = np.unique(targets)
        return self

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict the most common vote for each row."""
        votes = self._tree_predictions(features)
        winners = []
        for row_votes in votes.T:
            labels, counts = np.unique(row_votes, return_counts=True)
            winners.append(labels[np.argmax(counts)])
        return np.array(winners)
