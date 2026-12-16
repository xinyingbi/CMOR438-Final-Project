"""Principal component analysis implemented using NumPy."""

from __future__ import annotations

from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _matrix(X: ArrayLike) -> NDArray[np.float64]:
    """Convert input to a finite, nonempty two-dimensional float matrix."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or min(X.shape) == 0:
        raise ValueError("X must be a nonempty 2D array.")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite values.")
    return X


class PCA:
    """Center data and project it onto directions of greatest variance.

    Parameters
    ----------
    n_components : int or None, default=None
        Number of components to retain. None retains min(n_samples,
        n_features) components.

    Attributes
    ----------
    mean_ : ndarray of shape (n_features,)
        Feature means of the fitting data.
    components_ : ndarray of shape (n_components_, n_features)
        Principal axes, ordered by decreasing explained variance.
    explained_variance_ : ndarray of shape (n_components_,)
        Sample variance along each retained axis.
    explained_variance_ratio_ : ndarray of shape (n_components_,)
        Fraction of total sample variance explained by each retained axis.
    singular_values_ : ndarray of shape (n_components_,)
        Singular values associated with retained axes.
    n_components_ : int
        Number of retained components.
    n_features_in_ : int
        Number of input features.

    Notes
    -----
    Uses the SVD of centered X: X_centered = U S V.T. The principal
    axes are rows of V.T; their variances are S**2 / (n_samples - 1).
    Features are centered but not scaled. Standardize separately when
    feature units or magnitudes differ.
    """

    def __init__(self, n_components: int | None = None) -> None:
        if n_components is not None and (
            isinstance(n_components, bool)
            or not isinstance(n_components, Integral)
            or n_components < 1
        ):
            raise ValueError("n_components must be a positive integer or None.")
        self.n_components = n_components

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> PCA:
        """Estimate principal axes from X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training matrix with at least two samples.
        y : array-like or None, default=None
            Ignored; included for estimator compatibility.

        Returns
        -------
        PCA
            Fitted estimator.

        Raises
        ------
        ValueError
            If data are invalid, have zero total variance, or request too
            many components.
        """
        X = _matrix(X)
        n_samples, n_features = X.shape
        if n_samples < 2:
            raise ValueError("PCA requires at least two samples.")
        limit = min(n_samples, n_features)
        k = limit if self.n_components is None else int(self.n_components)
        if k > limit:
            raise ValueError(f"n_components must not exceed {limit}.")

        mean = X.mean(axis=0)
        centered = X - mean
        _, singular_values, axes = np.linalg.svd(centered, full_matrices=False)
        variances = singular_values**2 / (n_samples - 1)
        total_variance = variances.sum()
        if not np.isfinite(total_variance) or total_variance <= 0:
            raise ValueError("PCA requires positive, finite total variance.")

        # Resolve arbitrary axis signs for consistent visualizations.
        peaks = np.argmax(np.abs(axes), axis=1)
        signs = np.sign(axes[np.arange(len(axes)), peaks])
        axes *= signs[:, None]

        self.mean_ = mean
        self.components_ = axes[:k].copy()
        self.explained_variance_ = variances[:k].copy()
        self.explained_variance_ratio_ = variances[:k] / total_variance
        self.singular_values_ = singular_values[:k].copy()
        self.n_components_ = k
        self.n_features_in_ = n_features
        return self

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project observations using the previously fitted axes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Observations in the original feature space.

        Returns
        -------
        ndarray of shape (n_samples, n_components_)
            Principal component scores.
        """
        if not hasattr(self, "components_"):
            raise RuntimeError("PCA must be fitted before transform.")
        X = _matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than fit data.")
        return (X - self.mean_) @ self.components_.T

    def fit_transform(
        self, X: ArrayLike, y: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """Fit principal axes and return scores for X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training observations.
        y : array-like or None, default=None
            Ignored.

        Returns
        -------
        ndarray of shape (n_samples, n_components_)
            Principal component scores.
        """
        return self.fit(X, y).transform(X)

    def inverse_transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Reconstruct observations from retained component scores.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_components_)
            Principal component scores.

        Returns
        -------
        ndarray of shape (n_samples, n_features_in_)
            Approximate original observations.
        """
        if not hasattr(self, "components_"):
            raise RuntimeError("PCA must be fitted before inverse_transform.")
        X = _matrix(X)
        if X.shape[1] != self.n_components_:
            raise ValueError("X must have one column per retained component.")
        return X @ self.components_ + self.mean_
