"""Correctness and API tests for the student PCA implementation."""

from __future__ import annotations

import unittest

import numpy as np
from numpy.testing import assert_allclose
from sklearn.decomposition import PCA as ReferencePCA

from dsm_project.pca import PCA


class TestPCA(unittest.TestCase):
    """Verify mathematical properties, fitted state, and invalid inputs."""

    def test_known_variance(self) -> None:
        # Two points along the x-axis have sample variance 2.
        X = np.array([[0.0, 0.0], [2.0, 0.0]])
        model = PCA(n_components=1).fit(X)

        assert_allclose(model.mean_, [1.0, 0.0])
        assert_allclose(model.explained_variance_, [2.0])
        assert_allclose(model.explained_variance_ratio_, [1.0])
        assert_allclose(np.abs(model.components_), [[1.0, 0.0]])

    def test_orthogonality_and_output_shape(self) -> None:
        rng = np.random.default_rng(438)
        X = rng.normal(size=(40, 5))
        model = PCA(n_components=3)
        Z = model.fit_transform(X)

        self.assertEqual(Z.shape, (40, 3))
        self.assertEqual(model.components_.shape, (3, 5))
        self.assertEqual(model.n_features_in_, 5)
        self.assertEqual(model.n_components_, 3)
        assert_allclose(model.components_ @ model.components_.T, np.eye(3),
                        atol=1e-12)
        assert_allclose(Z.mean(axis=0), np.zeros(3), atol=1e-12)
        self.assertTrue(np.all(np.diff(model.explained_variance_) <= 0))

    def test_full_reconstruction(self) -> None:
        X = np.random.default_rng(438).normal(size=(20, 4))
        model = PCA()
        Z = model.fit_transform(X)

        assert_allclose(model.inverse_transform(Z), X, atol=1e-12)
        assert_allclose(model.explained_variance_ratio_.sum(), 1.0)

    def test_truncated_reconstruction_error(self) -> None:
        X = np.random.default_rng(438).normal(size=(25, 4))
        model = PCA(n_components=2)
        reconstructed = model.inverse_transform(model.fit_transform(X))
        error = np.sum((X - reconstructed) ** 2)

        # Discarded eigenvalues give the exact squared reconstruction error.
        full = PCA().fit(X)
        expected = (len(X) - 1) * full.explained_variance_[2:].sum()
        assert_allclose(error, expected, rtol=1e-10)

    def test_matches_sklearn(self) -> None:
        X = np.random.default_rng(438).normal(size=(70, 4))
        X = X * np.array([5.0, 3.0, 2.0, 1.0])
        student = PCA(n_components=2).fit(X)
        reference = ReferencePCA(n_components=2, svd_solver="full").fit(X)

        assert_allclose(student.explained_variance_,
                        reference.explained_variance_, rtol=1e-10)
        assert_allclose(student.explained_variance_ratio_,
                        reference.explained_variance_ratio_, rtol=1e-10)
        # Compare the projection matrices: PCA axis signs may differ.
        assert_allclose(
            student.components_.T @ student.components_,
            reference.components_.T @ reference.components_,
            atol=1e-10,
        )

    def test_transform_uses_training_mean(self) -> None:
        train = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]])
        model = PCA(n_components=1).fit(train)
        before = model.mean_.copy()
        scores = model.transform([[10.0, 0.0]])

        assert_allclose(np.abs(scores), [[8.0]])
        assert_allclose(model.mean_, before)

    def test_repeatable(self) -> None:
        X = np.random.default_rng(438).normal(size=(20, 3))
        first = PCA(2).fit_transform(X)
        second = PCA(2).fit_transform(X)
        assert_allclose(first, second)

    def test_invalid_parameters(self) -> None:
        for value in (0, -1, 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                PCA(n_components=value)
        with self.assertRaises(ValueError):
            PCA(3).fit([[1.0, 2.0], [3.0, 4.0]])

    def test_invalid_data(self) -> None:
        for X in ([1, 2], np.empty((0, 2)), [[1, 2]],
                  [[1, 1], [1, 1]], [[1, 2], [np.nan, 4]],
                  [[1, 2], [np.inf, 4]]):
            with self.subTest(X=X), self.assertRaises(ValueError):
                PCA().fit(X)

    def test_unfitted_and_wrong_feature_count(self) -> None:
        model = PCA(1)
        with self.assertRaises(RuntimeError):
            model.transform([[1, 2]])
        with self.assertRaises(RuntimeError):
            model.inverse_transform([[1]])
        model.fit([[0, 0], [1, 2], [2, 4]])
        with self.assertRaises(ValueError):
            model.transform([[1, 2, 3]])
        with self.assertRaises(ValueError):
            model.inverse_transform([[1, 2]])
