"""Correctness and API tests for the student DBSCAN implementation."""

from __future__ import annotations

import unittest

import numpy as np
from numpy.testing import assert_array_equal
from sklearn.cluster import DBSCAN as ReferenceDBSCAN
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

from dsm_project.dbscan import DBSCAN


class TestDBSCAN(unittest.TestCase):
    """Verify density connectivity, border points, noise, and parameters."""

    def setUp(self) -> None:
        self.X = np.array([[0.], [.1], [.2], [.3], [3.], [3.1], [3.2],
                           [3.3], [9.]])

    def test_known_core_border_and_noise_points(self) -> None:
        model = DBSCAN(eps=.15, min_samples=3).fit(self.X)

        # Each group has two core points surrounded by two border points.
        assert_array_equal(model.core_sample_indices_, [1, 2, 5, 6])
        assert_array_equal(model.labels_, [0, 0, 0, 0, 1, 1, 1, 1, -1])
        self.assertEqual(model.n_clusters_, 2)
        assert_array_equal(model.components_, self.X[[1, 2, 5, 6]])

    def test_density_connectivity_through_core_points(self) -> None:
        # The endpoints are farther apart than eps but density-connected.
        X = np.arange(8, dtype=float).reshape(-1, 1)
        labels = DBSCAN(eps=1.0, min_samples=3).fit_predict(X)

        assert_array_equal(labels, np.zeros(len(X), dtype=int))

    def test_border_points_do_not_connect_distinct_clusters(self) -> None:
        # The center at x=0 neighbors one core point on each side but is
        # not itself core; it cannot merge the two dense groups.
        X = np.array([[-1.6], [-1.6], [-1.6], [-.8], [0.],
                      [.8], [1.6], [1.6], [1.6]])
        model = DBSCAN(eps=1.0, min_samples=4).fit(X)

        self.assertEqual(model.n_clusters_, 2)
        self.assertNotEqual(model.labels_[0], model.labels_[-1])
        self.assertNotIn(4, model.core_sample_indices_)
        self.assertNotEqual(model.labels_[4], -1)

    def test_all_noise(self) -> None:
        model = DBSCAN(eps=.1, min_samples=2).fit([[0.], [1.], [2.]])

        assert_array_equal(model.labels_, [-1, -1, -1])
        self.assertEqual(model.n_clusters_, 0)
        self.assertEqual(model.core_sample_indices_.size, 0)
        self.assertEqual(model.components_.shape, (0, 1))

    def test_duplicate_points_and_self_neighbor(self) -> None:
        model = DBSCAN(eps=.1, min_samples=2).fit([[1.], [1.], [5.]])
        assert_array_equal(model.labels_, [0, 0, -1])
        assert_array_equal(model.core_sample_indices_, [0, 1])

        # With min_samples=1, even an isolated observation is a core point.
        single = DBSCAN(eps=.1, min_samples=1).fit([[9.]])
        assert_array_equal(single.labels_, [0])
        self.assertEqual(single.n_clusters_, 1)

    def test_eps_boundary_is_inclusive(self) -> None:
        X = [[0.], [1.]]
        assert_array_equal(DBSCAN(1.0, 2).fit_predict(X), [0, 0])
        assert_array_equal(DBSCAN(.99, 2).fit_predict(X), [-1, -1])

    def test_matches_sklearn_on_nonlinear_clusters(self) -> None:
        X, _ = make_moons(n_samples=160, noise=.04, random_state=438)
        student = DBSCAN(eps=.18, min_samples=4).fit(X)
        reference = ReferenceDBSCAN(eps=.18, min_samples=4).fit(X)

        self.assertAlmostEqual(
            adjusted_rand_score(student.labels_, reference.labels_), 1.0
        )
        assert_array_equal(student.labels_ == -1, reference.labels_ == -1)
        assert_array_equal(student.core_sample_indices_,
                           reference.core_sample_indices_)

    def test_shape_and_reproducibility(self) -> None:
        model = DBSCAN(.15, 3)
        labels = model.fit_predict(self.X)

        self.assertEqual(labels.shape, (len(self.X),))
        self.assertEqual(model.n_features_in_, 1)
        self.assertTrue(np.issubdtype(labels.dtype, np.integer))
        assert_array_equal(labels, DBSCAN(.15, 3).fit_predict(self.X))
        assert_array_equal(labels, model.labels_)

    def test_invalid_parameters(self) -> None:
        for kwargs in (
            {"eps": 0}, {"eps": -1}, {"eps": np.inf}, {"eps": np.nan},
            {"min_samples": 0}, {"min_samples": 2.5}, {"min_samples": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                DBSCAN(**kwargs)

    def test_invalid_data(self) -> None:
        for X in ([1, 2], np.empty((0, 2)), [[np.nan, 0]],
                  [[np.inf, 0]]):
            with self.subTest(X=X), self.assertRaises(ValueError):
                DBSCAN().fit(X)

    def test_fitted_state_exists_only_after_fit(self) -> None:
        # DBSCAN is transductive and deliberately has no predict method.
        model = DBSCAN()
        self.assertFalse(hasattr(model, "labels_"))
        self.assertFalse(hasattr(model, "predict"))
        model.fit(self.X)
        self.assertTrue(hasattr(model, "labels_"))
