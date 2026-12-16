"""Density-based spatial clustering with noise, implemented using NumPy."""

from __future__ import annotations

from collections import deque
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


class DBSCAN:
    """Find density-connected clusters and identify noise observations.

    Parameters
    ----------
    eps : float, default=0.5
        Maximum Euclidean distance between neighboring observations.
    min_samples : int, default=5
        Minimum neighborhood size for a core point, including itself.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Cluster labels starting at zero; -1 denotes noise.
    core_sample_indices_ : ndarray of shape (n_core_samples,)
        Indices of core observations.
    components_ : ndarray of shape (n_core_samples, n_features_in_)
        Copy of the core observations.
    n_clusters_ : int
        Number of discovered clusters (excluding noise).
    n_features_in_ : int
        Number of input features.

    Notes
    -----
    A core point has at least min_samples observations within eps.
    Clusters expand through neighboring core points; adjacent non-core
    points are assigned as border points but do not expand the cluster.
    Remaining observations are noise. The implementation is deterministic
    for a fixed input order; ambiguous border assignments can depend on
    that order. Brute-force neighborhood queries cost O(n**2 * p) time
    for n observations and p features, but avoid an n-by-n distance matrix.
    DBSCAN is transductive and does not provide a predict method for
    unseen observations.
    """

    def __init__(self, eps: float = 0.5, min_samples: int = 5) -> None:
        if isinstance(eps, bool) or not isinstance(eps, Real) or not (
            np.isfinite(eps) and eps > 0
        ):
            raise ValueError("eps must be a positive finite number.")
        if (
            isinstance(min_samples, bool)
            or not isinstance(min_samples, Integral)
            or min_samples < 1
        ):
            raise ValueError("min_samples must be a positive integer.")
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> DBSCAN:
        """Discover clusters and noise from the input observations.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Observations, usually standardized for Euclidean distances.
        y : array-like or None, default=None
            Ignored.

        Returns
        -------
        DBSCAN
            Fitted estimator.

        Raises
        ------
        ValueError
            If X is empty, is not two-dimensional, or has nonfinite values.
        """
        X = _matrix(X)
        n_samples = len(X)

        def neighbors(i: int) -> NDArray[np.intp]:
            # Divide by eps before squaring to avoid overflow in eps**2.
            # Differences larger than eps cannot be in the neighborhood.
            with np.errstate(over="ignore", under="ignore"):
                delta = (X - X[i]) / self.eps
                squared = np.sum(delta**2, axis=1)
            return np.flatnonzero(squared <= 1.0)

        # Determine which points can expand a cluster.
        is_core = np.array(
            [len(neighbors(i)) >= self.min_samples for i in range(n_samples)],
            dtype=bool,
        )

        # Noise and unassigned points begin at -1. A later core expansion
        # may relabel a previously unassigned point as a border observation.
        labels = np.full(n_samples, -1, dtype=np.intp)
        cluster_id = 0

        for i in range(n_samples):
            if not is_core[i] or labels[i] != -1:
                continue
            labels[i] = cluster_id
            queue = deque([i])

            while queue:
                point = queue.popleft()
                for j in neighbors(point):
                    if labels[j] != -1:
                        continue
                    labels[j] = cluster_id
                    # Non-core border points receive a label but cannot expand.
                    if is_core[j]:
                        queue.append(j)

            cluster_id += 1

        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(is_core)
        self.components_ = X[is_core].copy()
        self.n_clusters_ = cluster_id
        self.n_features_in_ = X.shape[1]
        return self

    def fit_predict(
        self, X: ArrayLike, y: ArrayLike | None = None
    ) -> NDArray[np.intp]:
        """Fit DBSCAN and return the cluster assignment for each point.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Observations to cluster.
        y : array-like or None, default=None
            Ignored.

        Returns
        -------
        ndarray of shape (n_samples,)
            Cluster labels, with -1 indicating noise.
        """
        return self.fit(X, y).labels_.copy()
