"""Registry and scikit-learn pipeline integration for the student estimators."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.registry import (
    create_student_algorithm,
    registered_student_algorithms,
)

CLASSIFIERS = ("logistic_classifier", "knn_classifier", "neural_network_classifier")
REGRESSORS = ("knn_regressor", "neural_network_regressor")


def test_new_algorithms_are_registered():
    names = registered_student_algorithms()
    for name in (*CLASSIFIERS, *REGRESSORS):
        assert name in names


def test_unknown_algorithm_raises():
    with pytest.raises(ValueError):
        create_student_algorithm("not_registered")


def test_classifiers_work_in_a_scaling_pipeline_and_clone():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(60, 3)) * [1.0, 100.0, 0.01]
    labels = (features[:, 0] > 0).astype(int)
    for name in CLASSIFIERS:
        params = {"max_epochs": 5, "random_state": 0} if "neural" in name else {}
        estimator = create_student_algorithm(name, **params)
        pipeline = make_pipeline(StandardScaler(), estimator)
        pipeline.fit(features, labels)
        assert pipeline.predict(features).shape == (60,)
        assert pipeline.predict_proba(features).shape[0] == 60
        assert clone(estimator).get_params() == estimator.get_params()


def test_regressors_work_in_a_scaling_pipeline():
    rng = np.random.default_rng(1)
    features = rng.normal(size=(60, 3))
    targets = features[:, 0]
    for name in REGRESSORS:
        params = {"max_epochs": 5, "random_state": 0} if "neural" in name else {}
        estimator = create_student_algorithm(name, **params)
        pipeline = make_pipeline(StandardScaler(), estimator)
        pipeline.fit(features, targets)
        assert pipeline.predict(features).shape == (60,)
