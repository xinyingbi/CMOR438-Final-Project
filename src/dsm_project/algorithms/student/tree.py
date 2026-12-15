"""tree implementation."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


class RegressionTree(RegressorMixin, BaseEstimator):
    """Fit a regression tree using recursive binary splitting.

    Parameters
    ----------
    max_depth
        Positive integer specifying the maximum depth of the tree.
    min_sample_leaf
        Positive integer specifying the minimum number of samples.

    Notes
    -----
    This transparent implementation is intended for mathematical verification,
    not as a claim of production superiority over mature numerical libraries.
    Scale features before fitting when their units differ substantially.
    """

    def __init__(
        self,
        *,
        max_depth: int = 3,
        min_samples_leaf: int = 1,
        max_features: int | None = None,
        random_state: int | None = None,
    ) -> None:
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1")
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features: int | None = (None,)
        self.random_state: int | None = (None,)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Build the regression tree from training data.

        Parameters
        ----------
        features
            Array of shape (rows, columns) holding the inputs.
        targets
            Array with one value per row.

        Returns
        -------
        Self
            The fitted tree.

        Raises
        ------
        ValueError
            If the inputs have the wrong shape or non-finite values.
        """
        features = np.asarray(features, dtype=float)
        targets = np.asarray(targets, dtype=float)

        if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
            raise ValueError("features must be a nonempty two-dimensional array")
        if targets.shape != (features.shape[0],):
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(features).all() or not np.isfinite(targets).all():
            raise ValueError("features and targets must be finite")

        self.n_features_in_ = features.shape[1]
        if self.max_features is not None and not (
            1 <= self.max_features <= features.shape[1]
        ):
            raise ValueError("max_features must be between 1 and the feature count")
        self._rng = np.random.default_rng(self.random_state)
        self.tree_ = self._build_tree(features, targets, 0)
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict a value for each row.

        Parameters
        ----------
        features
            Array with the same columns used in fit.

        Returns
        -------
        numpy.ndarray
            One prediction per row.

        Raises
        ------
        RuntimeError
            If fit has not been called.
        ValueError
            If features has the wrong shape or non-finite values.
        """
        if not hasattr(self, "tree_"):
            raise RuntimeError("fit has to be called first")
        features = np.asarray(features, dtype=float)
        if features.ndim != 2 or features.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        if not np.isfinite(features).all():
            raise ValueError("features must be finite")
        predictions = []
        for row in features:
            predictions.append(self._predict_row(row, self.tree_))
        return np.array(predictions)

    def _sum_squared_error(self, targets) -> float:
        """Compute the sum of squared errors for the given features and targets."""
        return np.sum((targets - np.mean(targets)) ** 2)

    def _best_split(
        self, features: NDArray[np.float64], targets: NDArray[np.float64]
    ) -> tuple[int, float]:
        """Return the best (feature, threshold), or None."""
        best_error = self._sum_squared_error(targets)
        best_split = None
        n_features = features.shape[1]
        if self.max_features is None:
            columns = range(n_features)
        else:
            columns = self._rng.choice(
                n_features, size=self.max_features, replace=False
            ).tolist()

        for feature_index in columns:
            values = features[:, feature_index]
            unique_values = np.unique(values)
            thresholds = (unique_values[:-1] + unique_values[1:]) / 2
            for threshold in thresholds:
                mask = values <= threshold
                left_count = mask.sum()
                right_count = len(targets) - left_count
                if (
                    left_count < self.min_samples_leaf
                    or right_count < self.min_samples_leaf
                ):
                    continue
                left_targets = targets[mask]  # tells left_targets only keep True
                right_targets = targets[~mask]
                sum_error = self._sum_squared_error(
                    left_targets
                ) + self._sum_squared_error(right_targets)
                if sum_error < best_error:
                    best_error = sum_error
                    best_split = (feature_index, threshold)
        return best_split

    def _build_tree(
        self, features: NDArray[np.float64], targets: NDArray[np.float64], depth: int
    ) -> dict:
        """Recursively build the regression tree."""
        # make a node -> prediction = avg of all targets.
        # if the maximum depth reached, all the targets have the same values return node
        # find best split
        # if there is no best feature (no split), return the node
        # get the best split add to the dictionary.
        # mask: values less than or eq threshold goes to node.left
        # otherwise node.right
        # node["left"] = build tree, depth + 1
        # node["right"] = same thing

        node = {"prediction": np.average(targets)}
        if depth >= self.max_depth or np.all(targets == targets[0]):
            return node
        best_split = self._best_split(features, targets)
        if best_split is None:
            return node
        feature_index, threshold = best_split
        node["feature"], node["threshold"] = feature_index, threshold
        mask = features[:, feature_index] <= threshold  # returns rows for left
        node["left"] = self._build_tree(features[mask], targets[mask], depth + 1)
        node["right"] = self._build_tree(features[~mask], targets[~mask], depth + 1)
        return node

    def _predict_row(self, row: NDArray[np.float64], node: dict) -> float:
        """Follow one row down to its leaf."""
        if "feature" not in node:
            return node["prediction"]
        if row[node["feature"]] <= node["threshold"]:
            return self._predict_row(row, node["left"])
        return self._predict_row(row, node["right"])


class ClassificationTree(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        *,
        max_depth: int = 3,
        min_samples_leaf: int = 1,
        max_features: int | None = None,
        random_state: int | None = None,
    ) -> None:
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1")
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def _gini(self, targets):
        """calculates gini score"""
        _, counts = np.unique(targets, return_counts=True)
        proportions = counts / counts.sum()
        return 1.0 - np.sum(proportions**2)

    def _best_split(
        self, features: NDArray[np.float64], targets: NDArray[np.float64]
    ) -> tuple[int, float]:
        """Return the best (feature, threshold), or None."""
        best_error = len(targets) * self._gini(targets)
        best_split = None
        n_features = features.shape[1]
        if self.max_features is None:
            columns = range(n_features)
        else:
            columns = self._rng.choice(
                n_features, size=self.max_features, replace=False
            ).tolist()

        for feature_index in columns:
            values = features[:, feature_index]
            unique_values = np.unique(values)
            thresholds = (unique_values[:-1] + unique_values[1:]) / 2
            for threshold in thresholds:
                mask = values <= threshold
                left_count = mask.sum()
                right_count = len(targets) - left_count
                if (
                    left_count < self.min_samples_leaf
                    or right_count < self.min_samples_leaf
                ):
                    continue
                left_targets = targets[mask]  # tells left_targets only keep True
                right_targets = targets[~mask]
                sum_error = len(left_targets) * self._gini(left_targets) + len(
                    right_targets
                ) * self._gini(right_targets)
                if sum_error < best_error:
                    best_error = sum_error
                    best_split = (feature_index, threshold)
        return best_split

    def _build_tree(
        self, features: NDArray[np.float64], targets: NDArray[np.float64], depth: int
    ) -> dict:
        """Recursively build the regression tree."""

        labels, counts = np.unique(targets, return_counts=True)
        node = {"prediction": labels[np.argmax(counts)]}
        if depth >= self.max_depth or np.all(targets == targets[0]):
            return node
        best_split = self._best_split(features, targets)
        if best_split is None:
            return node
        feature_index, threshold = best_split
        node["feature"], node["threshold"] = feature_index, threshold
        mask = features[:, feature_index] <= threshold  # returns rows for left
        node["left"] = self._build_tree(features[mask], targets[mask], depth + 1)
        node["right"] = self._build_tree(features[~mask], targets[~mask], depth + 1)
        return node

    def _predict_row(self, row: NDArray[np.float64], node: dict) -> float:
        """Follow one row down to its leaf."""
        if "feature" not in node:
            return node["prediction"]
        if row[node["feature"]] <= node["threshold"]:
            return self._predict_row(row, node["left"])
        return self._predict_row(row, node["right"])

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Build the classification tree from training data."""
        features = np.asarray(features, dtype=float)
        targets = np.asarray(targets)

        if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
            raise ValueError("features must be a nonempty two-dimensional array")
        if targets.shape != (features.shape[0],):
            raise ValueError("targets must contain one label per observation")
        if not np.isfinite(features).all():
            raise ValueError("features must be finite")

        self.classes_ = np.unique(targets)
        self.n_features_in_ = features.shape[1]
        if self.max_features is not None and not (
            1 <= self.max_features <= features.shape[1]
        ):
            raise ValueError("max_features must be between 1 and the feature count")
        self._rng = np.random.default_rng(self.random_state)
        self.tree_ = self._build_tree(features, targets, 0)
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict a value for each row.

        Parameters
        ----------
        features
            Array with the same columns used in fit.

        Returns
        -------
        numpy.ndarray
            One prediction per row.

        Raises
        ------
        RuntimeError
            If fit has not been called.
        ValueError
            If features has the wrong shape or non-finite values.
        """
        if not hasattr(self, "tree_"):
            raise RuntimeError("fit has to be called first")
        features = np.asarray(features, dtype=float)
        if features.ndim != 2 or features.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        if not np.isfinite(features).all():
            raise ValueError("features must be finite")
        predictions = []
        for row in features:
            predictions.append(self._predict_row(row, self.tree_))
        return np.array(predictions)
