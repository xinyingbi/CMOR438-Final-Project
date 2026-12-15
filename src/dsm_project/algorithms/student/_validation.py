"""Input-validation helpers shared by the student-owned estimators."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


class NotFittedError(RuntimeError, ValueError, AttributeError):
    """Raised when a fitted-only method is called before ``fit``."""


def check_features(features: ArrayLike) -> NDArray[np.float64]:
    """Validate a feature matrix and return it as a float64 array.

    Parameters
    ----------
    features
        Array-like of shape (rows, columns).

    Returns
    -------
    numpy.ndarray
        The validated matrix.

    Raises
    ------
    ValueError
        If the input is non-numeric, not 2-D, empty, or contains NaN/inf.
    """
    try:
        matrix = np.asarray(features, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("features must contain only numeric values") from error
    if matrix.ndim != 2:
        raise ValueError(
            "features must be two-dimensional (rows, columns); "
            "reshape a single column with features.reshape(-1, 1)"
        )
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("features must have at least one row and one column")
    if not np.isfinite(matrix).all():
        raise ValueError("features must be finite")
    return matrix


def check_features_targets(
    features: ArrayLike, targets: ArrayLike, *, numeric_targets: bool = True
) -> tuple[NDArray[np.float64], NDArray[Any]]:
    """Validate features together with one target value per row.

    Parameters
    ----------
    features
        Array-like of shape (rows, columns).
    targets
        Array-like with one value per row.
    numeric_targets
        If True, targets are converted to finite float64 values. If False
        (classification), labels of any type are kept.

    Returns
    -------
    tuple
        ``(features, targets)`` as validated arrays.
    """
    matrix = check_features(features)
    vector = np.asarray(targets)
    if vector.ndim == 2 and vector.shape[1] == 1:
        vector = vector.ravel()
    if vector.shape != (matrix.shape[0],):
        raise ValueError("targets must contain one value per observation")
    if numeric_targets:
        try:
            vector = vector.astype(float)
        except (TypeError, ValueError) as error:
            raise ValueError("targets must contain only numeric values") from error
        if not np.isfinite(vector).all():
            raise ValueError("targets must be finite")
    return matrix, vector


def check_is_fitted(estimator: object, attributes: Iterable[str]) -> None:
    """Raise :class:`NotFittedError` unless every attribute exists."""
    if not all(hasattr(estimator, name) for name in attributes):
        raise NotFittedError(
            f"{type(estimator).__name__} is not fitted; call fit first"
        )


def check_feature_count(estimator: Any, features: NDArray[np.float64]) -> None:
    """Raise ValueError if ``features`` has the wrong number of columns."""
    if features.shape[1] != estimator.n_features_in_:
        raise ValueError(
            f"features have {features.shape[1]} columns, but the model was "
            f"fitted with {estimator.n_features_in_}"
        )
