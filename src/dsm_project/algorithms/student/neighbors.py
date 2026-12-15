"""K-nearest-neighbor classification and regression (exact brute-force search)."""

from __future__ import annotations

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


class _NeighborSearch(BaseEstimator):
    r"""Shared neighbor search and weighting.

    Distances between a query :math:`q` and a training row :math:`x` are
    Euclidean, :math:`\sqrt{\sum_j (q_j-x_j)^2}`, or Manhattan,
    :math:`\sum_j |q_j-x_j|`. With ``weights="distance"`` a neighbor at
    distance :math:`d` gets weight :math:`1/d`; if the query coincides with
    training rows (:math:`d=0`) only those rows vote.
    """

    def __init__(
        self,
        *,
        n_neighbors: int = 5,
        weights: str = "uniform",
        metric: str = "euclidean",
        chunk_size: int = 128,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric
        self.chunk_size = chunk_size

    def _validate_params(self) -> None:
        if not isinstance(self.n_neighbors, (int, np.integer)):
            raise ValueError("n_neighbors must be an integer")
        if self.n_neighbors < 1:
            raise ValueError("n_neighbors must be at least 1")
        if self.weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        if self.metric not in ("euclidean", "manhattan"):
            raise ValueError("metric must be 'euclidean' or 'manhattan'")
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")

    def _store(self, matrix: NDArray[np.float64]) -> None:
        if self.n_neighbors > matrix.shape[0]:
            raise ValueError(
                f"n_neighbors={self.n_neighbors} exceeds the "
                f"{matrix.shape[0]} training rows"
            )
        self.train_features_ = matrix
        self.n_features_in_ = matrix.shape[1]

    def _distances(self, queries: NDArray[np.float64]) -> NDArray[np.float64]:
        train = self.train_features_
        if self.metric == "euclidean":
            squared = (
                (queries**2).sum(axis=1)[:, None]
                + (train**2).sum(axis=1)[None, :]
                - 2.0 * queries @ train.T
            )
            return np.sqrt(np.maximum(squared, 0.0))
        return np.abs(queries[:, None, :] - train[None, :, :]).sum(axis=2)

    def kneighbors(
        self, features: ArrayLike, n_neighbors: int | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
        """Find the closest training rows for each query row.

        Parameters
        ----------
        features
            Query matrix of shape (rows, columns).
        n_neighbors
            Number of neighbors; defaults to the constructor value.

        Returns
        -------
        tuple
            ``(distances, positions)``, each of shape (rows, n_neighbors),
            sorted from nearest to farthest. ``positions`` index the
            training rows.
        """
        check_is_fitted(self, ["train_features_"])
        matrix = check_features(features)
        check_feature_count(self, matrix)
        k = self.n_neighbors if n_neighbors is None else n_neighbors
        if k < 1 or k > self.train_features_.shape[0]:
            raise ValueError("n_neighbors must be between 1 and the training size")
        all_distances, all_positions = [], []
        for start in range(0, matrix.shape[0], self.chunk_size):
            block = self._distances(matrix[start : start + self.chunk_size])
            nearest = np.argpartition(block, k - 1, axis=1)[:, :k]
            nearest_dist = np.take_along_axis(block, nearest, axis=1)
            order = np.argsort(nearest_dist, axis=1, kind="stable")
            all_distances.append(np.take_along_axis(nearest_dist, order, axis=1))
            all_positions.append(np.take_along_axis(nearest, order, axis=1))
        return np.vstack(all_distances), np.vstack(all_positions)

    def _neighbor_weights(self, distances: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.weights == "uniform":
            return np.ones_like(distances)
        exact = distances == 0
        with np.errstate(divide="ignore"):
            weights = 1.0 / distances
        has_exact = exact.any(axis=1)
        weights[has_exact] = exact[has_exact].astype(float)
        return weights


class NearestNeighborsClassifier(ClassifierMixin, _NeighborSearch):
    """Classify by a (distance-weighted) vote of the nearest training rows.

    Parameters
    ----------
    n_neighbors
        Number of neighbors that vote.
    weights
        ``"uniform"`` or ``"distance"``.
    metric
        ``"euclidean"`` or ``"manhattan"``.
    chunk_size
        Query rows processed at once; only affects memory use.

    Attributes
    ----------
    classes_ : numpy.ndarray
        Sorted unique labels; probability columns follow this order. Ties
        in votes go to the earliest class.
    train_features_ : numpy.ndarray
        Stored training matrix.
    train_class_index_ : numpy.ndarray
        Training labels encoded as positions in ``classes_``.
    n_features_in_ : int
        Number of feature columns seen during fit.

    Notes
    -----
    Distances depend on units: standardize features first.
    """

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Store the training data.

        Raises
        ------
        ValueError
            For invalid hyperparameters, shapes, or non-finite features.
        """
        self._validate_params()
        matrix, labels = check_features_targets(
            features, targets, numeric_targets=False
        )
        self._store(matrix)
        self.classes_, self.train_class_index_ = np.unique(
            labels, return_inverse=True
        )
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return weighted vote shares of shape (rows, classes)."""
        distances, positions = self.kneighbors(features)
        weights = self._neighbor_weights(distances)
        votes = self.train_class_index_[positions]
        shares = np.zeros((votes.shape[0], self.classes_.shape[0]))
        for index in range(self.classes_.shape[0]):
            shares[:, index] = (weights * (votes == index)).sum(axis=1)
        return shares / shares.sum(axis=1, keepdims=True)

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict the class with the largest (weighted) vote."""
        proba = self.predict_proba(features)
        return self.classes_[np.argmax(proba, axis=1)]


class NearestNeighborsRegressor(RegressorMixin, _NeighborSearch):
    """Predict the (distance-weighted) mean target of the nearest rows.

    Parameters
    ----------
    See :class:`NearestNeighborsClassifier`.

    Attributes
    ----------
    train_features_, train_targets_ : numpy.ndarray
        Stored training data.
    n_features_in_ : int
        Number of feature columns seen during fit.
    """

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Store the training data."""
        self._validate_params()
        matrix, values = check_features_targets(features, targets)
        self._store(matrix)
        self.train_targets_ = values
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict the weighted average target of the neighbors."""
        distances, positions = self.kneighbors(features)
        weights = self._neighbor_weights(distances)
        values = self.train_targets_[positions]
        return (weights * values).sum(axis=1) / weights.sum(axis=1)
