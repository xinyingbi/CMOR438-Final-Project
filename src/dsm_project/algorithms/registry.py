"""Explicit registry for student-owned algorithm implementations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dsm_project.algorithms.linear import BatchLinearRegressor
from dsm_project.algorithms.student.boosting import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from dsm_project.algorithms.student.forest import (
    RandomForestClassifier,
    RandomForestRegressor,
)
from dsm_project.algorithms.student.logistic import LogisticClassifier
from dsm_project.algorithms.student.neighbors import (
    NearestNeighborsClassifier,
    NearestNeighborsRegressor,
)
from dsm_project.algorithms.student.neural_network import (
    NeuralNetworkClassifier,
    NeuralNetworkRegressor,
)
from dsm_project.algorithms.student.tree import ClassificationTree, RegressionTree

EstimatorFactory = Callable[..., Any]

# The transparent linear regressor is the completed exemplar. Students add
# reviewed implementations here; trusted-library references do not belong in
# this mapping.
STUDENT_ALGORITHMS: dict[str, EstimatorFactory] = {
    "batch_linear_regression": BatchLinearRegressor,
    "regression_tree": RegressionTree,
    "classification_tree": ClassificationTree,
    "logistic_classifier": LogisticClassifier,
    "knn_classifier": NearestNeighborsClassifier,
    "knn_regressor": NearestNeighborsRegressor,
    "neural_network_classifier": NeuralNetworkClassifier,
    "neural_network_regressor": NeuralNetworkRegressor,
    "random_forest_classifier": RandomForestClassifier,
    "random_forest_regressor": RandomForestRegressor,
    "gradient_boosting_classifier": GradientBoostingClassifier,
    "gradient_boosting_regressor": GradientBoostingRegressor,
}


def registered_student_algorithms() -> tuple[str, ...]:
    """Return stable public names for student-owned implementations."""

    return tuple(sorted(STUDENT_ALGORITHMS))


def create_student_algorithm(name: str, **parameters: Any) -> Any:
    """Construct a registered student estimator.

    Parameters
    ----------
    name
        Stable registry name recorded in configuration and model metadata.
    **parameters
        Explicit constructor parameters for the selected estimator.

    Raises
    ------
    ValueError
        If ``name`` has not been registered as student-owned code.
    """

    try:
        factory = STUDENT_ALGORITHMS[name]
    except KeyError as error:
        choices = ", ".join(registered_student_algorithms())
        message = f"Unknown student algorithm {name!r}; choose from: {choices}"
        raise ValueError(message) from error
    return factory(**parameters)
