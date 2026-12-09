"""Check absorbed OLS against explicit FE dummies on an unbalanced panel."""

import importlib
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
models = importlib.import_module("03_main_models")


class MainModelTests(unittest.TestCase):
    def test_two_way_ols_and_cluster_covariance(self):
        # compare slopes and clustered errors with an explicit dummy-variable regression
        rng = np.random.default_rng(5200)
        search = np.repeat(np.arange(24), rng.integers(5, 12, size=24))
        # Two disconnected markets, with multiple hotels in each search.
        hotel = rng.integers(0, 5, size=len(search)) + (search >= 12) * 5
        user = search // 3
        x = rng.normal(size=(len(search), 2))
        search_effect = rng.normal(size=24)[search]
        hotel_effect = rng.normal(size=10)[hotel]
        user_error = rng.normal(size=8)[user]
        y = x @ np.array([.7, -.3]) + search_effect + hotel_effect + user_error + rng.normal(size=len(search))
        within, _ = models.demean(np.column_stack([y, x]), [search, hotel])
        fe_rank = models.two_way_fe_rank(search, hotel)
        self.assertEqual(fe_rank, 24 + 10 - 2)
        result, k, dropped = models.fit_ols(
            within[:, 0], within[:, 1:], ["x1", "x2"], user, fe_rank,
            np.sqrt(np.mean(x ** 2, axis=0)),
        )
        self.assertEqual(dropped, [])

        # Independent reference: full dummy matrix and its observation-level influences.
        design = np.column_stack([x, np.eye(24)[search], np.eye(10)[hotel]])
        inverse = np.linalg.lstsq(design, np.eye(len(y)), rcond=None)[0]
        beta = np.einsum("ij,j->i", inverse, y)
        residual = y - np.einsum("ij,j->i", design, beta)
        influence = (inverse * residual).T
        cluster_influence = np.zeros((8, design.shape[1]))
        np.add.at(cluster_influence, user, influence)
        full_rank = np.linalg.matrix_rank(design)
        self.assertEqual(k, full_rank)
        correction = 8 / 7 * (len(y) - 1) / (len(y) - full_rank)
        covariance = correction * np.einsum("gi,gj->ij", cluster_influence, cluster_influence)
        self.assertTrue(np.isfinite(beta).all())
        self.assertTrue(np.isfinite(covariance).all())
        np.testing.assert_allclose(result.estimate, beta[:2], atol=1e-9)
        np.testing.assert_allclose(result.cluster_se, np.sqrt(np.diag(covariance))[:2], atol=1e-9)

    def test_absorbed_and_duplicate_columns(self):
        # check that duplicate and absorbed predictors are dropped
        rng = np.random.default_rng(7)
        groups = np.repeat(np.arange(10), 6)
        x = rng.normal(size=60)
        design = np.column_stack([x, x, groups.astype(float)])
        within, _ = models.demean(np.column_stack([x + rng.normal(size=60), design]), [groups])
        result, _, dropped = models.fit_ols(
            within[:, 0], within[:, 1:], ["x", "duplicate", "absorbed"], groups, 10,
            np.sqrt(np.mean(design ** 2, axis=0)),
        )
        self.assertEqual(result.term.tolist(), ["x"])
        self.assertEqual(dropped, ["duplicate", "absorbed"])

    def test_no_silent_nonconvergence(self):
        # check that demeaning raises an error if it fails to converge
        values = np.arange(12.).reshape(6, 2)
        with self.assertRaises(RuntimeError):
            models.demean(values, [np.array([0, 0, 0, 1, 1, 1])], max_iterations=1)

    def test_recursive_singleton_removal(self):
        # check that dropping one singleton also removes any new singletons
        data = pd.DataFrame({
            models.SEARCH: [0, 0, 1, 1, 2, 2, 3, 3],
            models.HOTEL: [0, 1, 1, 2, 2, 0, 3, 0],
        })
        cleaned = models.remove_singletons(data)
        self.assertEqual(len(cleaned), 6)
        self.assertNotIn(3, cleaned[models.SEARCH].to_list())


if __name__ == "__main__":
    unittest.main()
