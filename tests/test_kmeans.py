"""Correctness and API tests for the student K-means implementation."""

from __future__ import annotations

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.cluster import KMeans as ReferenceKMeans
from sklearn.metrics import adjusted_rand_score

from dsm_project.kmeans import KMeans


class TestKMeans(unittest.TestCase):
    """Verify centroid updates, cluster assignments, and reproducibility."""

    def setUp(self) -> None:
        self.X = np.array([[0., 0.], [0., 2.], [10., 10.], [10., 12.]])

    def test_known_centers_and_inertia(self) -> None:
        model = KMeans(n_clusters=2, random_state=438).fit(self.X)
        centers = model.cluster_centers_
        order = np.argsort(centers[:, 0])
        assert_allclose(centers[order], [[0., 1.], [10., 11.]])
        self.assertAlmostEqual(model.inertia_, 4.0)
        self.assertEqual(len(np.unique(model.labels_)), 2)

    def test_single_cluster_is_sample_mean(self) -> None:
        model = KMeans(n_clusters=1, random_state=438).fit(self.X)
        assert_allclose(model.cluster_centers_[0], self.X.mean(axis=0))
        assert_array_equal(model.labels_, np.zeros(len(self.X), dtype=int))

    def test_shape_and_objective_contract(self) -> None:
        model = KMeans(n_clusters=2, random_state=438).fit(self.X)

        self.assertEqual(model.labels_.shape, (4,))
        self.assertEqual(model.cluster_centers_.shape, (2, 2))
        self.assertEqual(model.n_features_in_, 2)
        self.assertTrue(1 <= model.n_iter_ <= model.max_iter)
        self.assertTrue(np.issubdtype(model.labels_.dtype, np.integer))

        # Check that every label selects a nearest centroid.
        distances = np.sum(
            (self.X[:, None, :] - model.cluster_centers_[None, :, :]) ** 2,
            axis=2,
        )
        assert_array_equal(model.labels_, distances.argmin(axis=1))
        self.assertAlmostEqual(model.inertia_, distances.min(axis=1).sum())

    def test_predict_and_fit_predict(self) -> None:
        model = KMeans(n_clusters=2, random_state=438)
        labels = model.fit_predict(self.X)

        assert_array_equal(labels, model.labels_)
        assert_array_equal(labels, model.predict(self.X))
        predictions = model.predict([[0., 1.], [10., 11.]])
        assert_array_equal(predictions, [labels[0], labels[2]])

    def test_matches_sklearn(self) -> None:
        student = KMeans(n_clusters=2, random_state=438).fit(self.X)
        reference = ReferenceKMeans(
            n_clusters=2, random_state=438, n_init=10
        ).fit(self.X)

        # Cluster identifiers are arbitrary, so compare partitions and inertia.
        self.assertAlmostEqual(
            adjusted_rand_score(student.labels_, reference.labels_), 1.0
        )
        self.assertAlmostEqual(student.inertia_, reference.inertia_)

    def test_reproducibility(self) -> None:
        X = np.random.default_rng(438).normal(size=(80, 3))
        first = KMeans(4, n_init=3, random_state=438).fit(X)
        second = KMeans(4, n_init=3, random_state=438).fit(X)

        assert_array_equal(first.labels_, second.labels_)
        assert_allclose(first.cluster_centers_, second.cluster_centers_)
        self.assertAlmostEqual(first.inertia_, second.inertia_)

    def test_multiple_initializations_do_not_worsen_objective(self) -> None:
        X = np.random.default_rng(438).normal(size=(60, 3))
        single = KMeans(4, n_init=1, random_state=438).fit(X)
        multiple = KMeans(4, n_init=5, random_state=438).fit(X)

        self.assertLessEqual(multiple.inertia_, single.inertia_ + 1e-10)

    def test_duplicate_observations(self) -> None:
        X = np.array([[0.], [0.], [10.], [10.]])
        model = KMeans(2, random_state=438).fit(X)

        assert_allclose(np.sort(model.cluster_centers_[:, 0]), [0., 10.])
        self.assertAlmostEqual(model.inertia_, 0.0)

    def test_iteration_limit_preserves_label_contract(self) -> None:
        X = np.random.default_rng(438).normal(size=(50, 3))
        model = KMeans(3, max_iter=1, n_init=1, random_state=438).fit(X)

        self.assertEqual(model.n_iter_, 1)
        assert_array_equal(model.labels_, model.predict(X))
        expected = np.sum((X - model.cluster_centers_[model.labels_]) ** 2)
        self.assertAlmostEqual(model.inertia_, expected)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"n_clusters": 0}, {"n_clusters": True}, {"n_clusters": 1.5},
            {"max_iter": 0}, {"n_init": 0}, {"tol": -1.0},
            {"tol": np.nan}, {"random_state": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                KMeans(**kwargs)

    def test_invalid_data(self) -> None:
        for X in ([1, 2], np.empty((0, 2)), [[np.nan, 0], [1, 2]],
                  [[np.inf, 0], [1, 2]], [[0, 0], [0, 0]]):
            with self.subTest(X=X), self.assertRaises(ValueError):
                KMeans(2).fit(X)

    def test_unfitted_and_wrong_feature_count(self) -> None:
        model = KMeans(2, random_state=438)
        with self.assertRaises(RuntimeError):
            model.predict([[1, 2]])
        model.fit(self.X)
        with self.assertRaises(ValueError):
            model.predict([[1, 2, 3]])
