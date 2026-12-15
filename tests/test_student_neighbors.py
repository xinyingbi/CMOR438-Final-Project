"""Tests for the student nearest-neighbor estimators."""

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier as ReferenceClassifier
from sklearn.neighbors import KNeighborsRegressor as ReferenceRegressor

from dsm_project.algorithms.student.neighbors import (
    NearestNeighborsClassifier,
    NearestNeighborsRegressor,
)


def test_hand_checked_vote():
    # Query 0.9: nearest of {0,1,2,10,11} are 1, 0, 2 -> labels a, a, b -> a.
    features = np.array([[0.0], [1.0], [2.0], [10.0], [11.0]])
    labels = np.array(["a", "a", "b", "b", "b"])
    model = NearestNeighborsClassifier(n_neighbors=3).fit(features, labels)
    assert model.predict([[0.9]])[0] == "a"
    assert model.predict([[10.4]])[0] == "b"


def test_kneighbors_exact_distances_and_order():
    features = np.array([[0.0], [1.0], [5.0], [9.0]])
    model = NearestNeighborsClassifier(n_neighbors=2).fit(features, [0, 0, 1, 1])
    distances, positions = model.kneighbors([[4.0]])
    np.testing.assert_allclose(distances, [[1.0, 3.0]])
    np.testing.assert_array_equal(positions, [[2, 1]])
    _, wider = model.kneighbors([[4.0]], n_neighbors=3)
    assert wider.shape == (1, 3)


def test_euclidean_and_manhattan_distances():
    train = np.array([[0.0, 0.0]])
    euclid = NearestNeighborsRegressor(n_neighbors=1).fit(train, [1.0])
    manhat = NearestNeighborsRegressor(n_neighbors=1, metric="manhattan")
    manhat.fit(train, [1.0])
    np.testing.assert_allclose(euclid.kneighbors([[3.0, 4.0]])[0], [[5.0]])
    np.testing.assert_allclose(manhat.kneighbors([[3.0, 4.0]])[0], [[7.0]])


def test_regression_mean_and_distance_weights():
    features = np.array([[0.0], [2.0], [10.0]])
    targets = np.array([0.0, 4.0, 100.0])
    uniform = NearestNeighborsRegressor(n_neighbors=2).fit(features, targets)
    np.testing.assert_allclose(uniform.predict([[1.0]]), [2.0])
    # Query 0.5: distances 0.5 and 1.5, weights 2 and 2/3, so
    # (2*0 + (2/3)*4) / (2 + 2/3) = 1.0.
    weighted = NearestNeighborsRegressor(n_neighbors=2, weights="distance")
    weighted.fit(features, targets)
    np.testing.assert_allclose(weighted.predict([[0.5]]), [1.0])


def test_exact_match_with_distance_weights_is_safe():
    features = np.array([[0.0], [1.0], [2.0]])
    model = NearestNeighborsRegressor(n_neighbors=3, weights="distance")
    model.fit(features, [5.0, 6.0, 7.0])
    np.testing.assert_allclose(model.predict([[1.0]]), [6.0])


def test_tie_goes_to_earliest_class():
    features = np.array([[0.0], [2.0]])
    model = NearestNeighborsClassifier(n_neighbors=2).fit(features, ["b", "a"])
    assert model.predict([[1.0]])[0] == "a"  # tie, "a" sorts first


def test_matches_trusted_library():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(150, 4))
    labels = (features[:, 0] + features[:, 1] > 0).astype(int)
    values = features[:, 0] ** 2 + features[:, 2]
    queries = rng.normal(size=(40, 4))
    for metric in ("euclidean", "manhattan"):
        for weights in ("uniform", "distance"):
            ours = NearestNeighborsClassifier(
                n_neighbors=7, weights=weights, metric=metric
            ).fit(features, labels)
            theirs = ReferenceClassifier(
                n_neighbors=7, weights=weights, metric=metric
            ).fit(features, labels)
            np.testing.assert_array_equal(
                ours.predict(queries), theirs.predict(queries)
            )
            np.testing.assert_allclose(
                ours.predict_proba(queries), theirs.predict_proba(queries), atol=1e-12
            )
            ours_r = NearestNeighborsRegressor(
                n_neighbors=7, weights=weights, metric=metric
            ).fit(features, values)
            theirs_r = ReferenceRegressor(
                n_neighbors=7, weights=weights, metric=metric
            ).fit(features, values)
            np.testing.assert_allclose(
                ours_r.predict(queries), theirs_r.predict(queries), atol=1e-9
            )


def test_chunk_size_does_not_change_results():
    rng = np.random.default_rng(1)
    features = rng.normal(size=(60, 3))
    labels = rng.integers(0, 3, size=60)
    queries = rng.normal(size=(25, 3))
    small = NearestNeighborsClassifier(chunk_size=1).fit(features, labels)
    large = NearestNeighborsClassifier(chunk_size=1000).fit(features, labels)
    np.testing.assert_allclose(
        small.predict_proba(queries), large.predict_proba(queries)
    )


def test_output_contracts():
    rng = np.random.default_rng(2)
    features = rng.normal(size=(30, 2))
    labels = rng.integers(0, 3, size=30)
    model = NearestNeighborsClassifier(n_neighbors=4).fit(features, labels)
    assert model.predict(features[:7]).shape == (7,)
    proba = model.predict_proba(features[:7])
    assert proba.shape == (7, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert model.n_features_in_ == 2


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        NearestNeighborsClassifier().predict([[1.0]])
    with pytest.raises(RuntimeError):
        NearestNeighborsRegressor().kneighbors([[1.0]])


def test_invalid_input_raises():
    features = np.arange(10.0).reshape(5, 2)
    labels = [0, 1, 0, 1, 0]
    with pytest.raises(ValueError):
        NearestNeighborsClassifier().fit(features[:, 0], labels)
    with pytest.raises(ValueError):
        NearestNeighborsClassifier().fit(features, labels[:-1])
    with pytest.raises(ValueError):
        NearestNeighborsClassifier(n_neighbors=0).fit(features, labels)
    with pytest.raises(ValueError):
        NearestNeighborsClassifier(n_neighbors=9).fit(features, labels)
    with pytest.raises(ValueError):
        NearestNeighborsClassifier(weights="gaussian").fit(features, labels)
    with pytest.raises(ValueError):
        NearestNeighborsClassifier(metric="cosine").fit(features, labels)
    model = NearestNeighborsClassifier(n_neighbors=1).fit(features, labels)
    with pytest.raises(ValueError):
        model.predict(np.ones((2, 3)))
    with pytest.raises(ValueError):
        model.kneighbors([[1.0, 2.0]], n_neighbors=99)


def test_deterministic():
    rng = np.random.default_rng(3)
    features = rng.normal(size=(40, 3))
    labels = rng.integers(0, 2, size=40)
    first = NearestNeighborsClassifier().fit(features, labels).predict(features)
    second = NearestNeighborsClassifier().fit(features, labels).predict(features)
    np.testing.assert_array_equal(first, second)
