"""K-means clustering using Lloyd's algorithm and NumPy."""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _matrix(X: ArrayLike) -> NDArray[np.float64]:
    """Validate and convert a feature matrix."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or min(X.shape) == 0:
        raise ValueError("X must be a nonempty 2D array.")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite values.")
    return X


def _positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _squared_distances(
    X: NDArray[np.float64], centers: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return all squared Euclidean distances to cluster centers."""
    # Work one center at a time to avoid an n-by-k-by-p temporary array.
    distances = np.empty((len(X), len(centers)), dtype=np.float64)
    for j, center in enumerate(centers):
        difference = X - center
        distances[:, j] = np.sum(difference**2, axis=1)
    return distances


class KMeans:
    """Partition observations by minimizing within-cluster squared distances.

    Parameters
    ----------
    n_clusters : int, default=3
        Number of cluster centers.
    max_iter : int, default=300
        Maximum number of Lloyd iterations per initialization.
    tol : float, default=1e-4
        Absolute tolerance for the largest centroid displacement.
    n_init : int, default=10
        Number of independent initializations; retain the lowest inertia.
    random_state : int or None, default=None
        Seed for reproducible initialization.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features_in_)
        Final cluster centroids.
    labels_ : ndarray of shape (n_samples,)
        Index of the nearest centroid for each training observation.
    inertia_ : float
        Sum of squared distances to the assigned centroids.
    n_iter_ : int
        Number of iterations for the retained initialization.
    n_features_in_ : int
        Number of features used at fit time.

    Notes
    -----
    Each iteration assigns points to their nearest center, then updates
    centers using within-cluster means. Empty clusters are reseeded with
    observations farthest from their assigned centers. A final assignment
    ensures labels and inertia agree with the returned centroids even if
    the iteration limit is reached. Scaling should be performed separately.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        max_iter: int = 300,
        tol: float = 1e-4,
        n_init: int = 10,
        random_state: int | None = None,
    ) -> None:
        _positive_int(n_clusters, "n_clusters")
        _positive_int(max_iter, "max_iter")
        _positive_int(n_init, "n_init")
        if isinstance(tol, bool) or not isinstance(tol, Real) or not (
            np.isfinite(tol) and tol >= 0
        ):
            raise ValueError("tol must be a finite nonnegative number.")
        if random_state is not None and (
            isinstance(random_state, bool)
            or not isinstance(random_state, Integral)
            or random_state < 0
        ):
            raise ValueError("random_state must be a nonnegative integer or None.")
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> KMeans:
        """Estimate centroids with repeated Lloyd iterations.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training observations.
        y : array-like or None, default=None
            Ignored.

        Returns
        -------
        KMeans
            Fitted estimator.

        Raises
        ------
        ValueError
            If X is invalid or has fewer distinct rows than n_clusters.
        """
        X = _matrix(X)
        unique = np.unique(X, axis=0)
        if len(unique) < self.n_clusters:
            raise ValueError("n_clusters cannot exceed the number of distinct rows.")
        rng = np.random.default_rng(self.random_state)
        best_inertia = np.inf

        for _ in range(self.n_init):
            # Initialize distinct centers to avoid duplicate seeds.
            indices = rng.choice(len(unique), size=self.n_clusters, replace=False)
            centers = unique[indices].copy()

            for _iteration in range(1, self.max_iter + 1):
                distances = _squared_distances(X, centers)
                labels = distances.argmin(axis=1)
                nearest = distances[np.arange(len(X)), labels]
                updated = centers.copy()
                empty = []

                for j in range(self.n_clusters):
                    members = X[labels == j]
                    if len(members):
                        updated[j] = members.mean(axis=0)
                    else:
                        empty.append(j)

                # Reseed empty clusters with distinct, poorly represented points.
                if empty:
                    used = [
                        updated[j] for j in range(self.n_clusters) if j not in empty
                    ]
                    candidates = np.argsort(-nearest, kind="stable")
                    for j in empty:
                        index = next(
                            i for i in candidates
                            if not any(np.array_equal(X[i], c) for c in used)
                        )
                        updated[j] = X[index]
                        used.append(updated[j])

                shift = np.linalg.norm(updated - centers, axis=1).max()
                centers = updated
                if not empty and shift <= self.tol:
                    break

            distances = _squared_distances(X, centers)
            labels = distances.argmin(axis=1)
            inertia = float(distances[np.arange(len(X)), labels].sum())
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers.copy()
                best_labels = labels.copy()
                best_iteration = _iteration

        if not np.isfinite(best_inertia):
            raise ValueError("Distances overflowed; rescale X before fitting.")
        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_iter_ = best_iteration
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.intp]:
        """Assign new observations to their closest fitted center.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features_in_)
            Observations to assign.

        Returns
        -------
        ndarray of shape (n_samples,)
            Cluster labels, starting at zero.
        """
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("KMeans must be fitted before predict.")
        X = _matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than fit data.")
        return _squared_distances(X, self.cluster_centers_).argmin(axis=1)

    def fit_predict(
        self, X: ArrayLike, y: ArrayLike | None = None
    ) -> NDArray[np.intp]:
        """Fit centers and return training cluster labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training observations.
        y : array-like or None, default=None
            Ignored.

        Returns
        -------
        ndarray of shape (n_samples,)
            Training cluster labels.
        """
        return self.fit(X, y).labels_.copy()
