"""tree implementation."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin


class RegressionTree(RegressorMixin, BaseEstimator):
    """Fit a regression tree using recursive binary splitting.

    Parameters
    ----------
    max_depth
        Positive integer specifying the maximum depth of the tree.
    min_sample_leaf
        Positive integer specifying the minimum number of samples required to be at a leaf node.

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
        min_sample_leaf: int = 1,
    ) -> None:
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1")
        if min_sample_leaf < 1:
            raise ValueError("min_sample_leaf must be at least 1")
        self.max_depth = max_depth
        self.min_sample_leaf = min_sample_leaf

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the affine model and retain a reproducible objective trace."""

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict the continuous response for each input row."""

    def _sum_squared_error(self, targets) -> float:
        """Compute the sum of squared errors for the given features and targets."""
        return np.sum((targets - np.mean(targets)) ** 2)

    def _best_split(self, features: NDArray[np.float64], targets: NDArray[np.float64]) -> tuple[int, float]:
        """Find the lowest sum squared error for each feature and threshold, and return the best split."""
        #for each possible split, compute the sum squared error for the left and right child nodes
        #find the best candidate split
        # choose the best feature
        best_error = self._sum_squared_error(targets)
        best_feature = None
        for feature_index in range(features.shape[1]):
            values = features[:, feature_index]
            unique_values = np.unique(values)
            thresholds = (unique_values[:-1] + unique_values[1:])/2
            for threshold in thresholds:
                mask = values <= threshold
                left_count = mask.sum()
                right_count = len(targets) - left_count
                if left_count < self.min_sample_leaf or right_count < self.min_sample_leaf:
                    continue
                left_targets = targets[mask] #tells left_targets only keep True
                right_targets = targets[~mask]
                sum_error = self._sum_squared_error(left_targets) + self._sum_squared_error(right_targets)
                if sum_error < best_error:
                    best_error = sum_error
                    best_feature = (feature_index, threshold)
        return best_feature


    def _build_tree(self, features: NDArray[np.float64], targets: NDArray[np.float64], depth: int) -> dict:
        """Recursively build the regression tree."""

    def _predict_row(self, row: NDArray[np.float64], node: dict) -> float:
        """Predict the response for a single input row using the regression tree."""
    