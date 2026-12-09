# Shared fixed-effects OLS and GUID-clustered inference.

import numpy as np
import pandas as pd
from scipy.stats import t

from config import HOTEL, SEARCH


def remove_singletons(data):
    # drop single-observation searches and hotels until none remain
    data = data.copy()
    while True:
        keep = np.ones(len(data), dtype=bool)
        for column in [SEARCH, HOTEL]:
            counts = data.groupby(column, observed=True)[column].transform("size")
            keep &= counts.to_numpy() > 1
        if keep.all():
            return data.reset_index(drop=True)
        data = data.loc[keep].copy()


def demean(values, groups, tolerance=1e-10, max_iterations=2000):
    # subtract group means until the fixed effects are removed
    values = np.array(values, dtype=float, copy=True)
    counts = [np.bincount(codes) for codes in groups]
    for iteration in range(1, max_iterations + 1):
        largest_mean = 0.
        for codes, sizes in zip(groups, counts):
            for column in range(values.shape[1]):
                means = np.bincount(codes, weights=values[:, column]) / sizes
                largest_mean = max(largest_mean, np.abs(means).max())
                values[:, column] -= means[codes]
        if largest_mean < tolerance:
            return values, iteration
    raise RuntimeError("Fixed effects did not converge; no estimates were saved.")


def two_way_fe_rank(search_codes, hotel_codes):
    # count the independent search and hotel fixed effects
    n_searches = search_codes.max() + 1
    n_hotels = hotel_codes.max() + 1
    parent = np.arange(n_hotels)
    first_hotel = np.full(n_searches, -1)

    def root(hotel):
        # find the hotel representing this connected group
        while parent[hotel] != hotel:
            parent[hotel] = parent[parent[hotel]]
            hotel = parent[hotel]
        return hotel

    for search, hotel in zip(search_codes, hotel_codes):
        if first_hotel[search] == -1:
            first_hotel[search] = hotel
        else:
            parent[root(hotel)] = root(first_hotel[search])
    components = len({root(hotel) for hotel in range(n_hotels)})
    return n_searches + n_hotels - components


def fit_ols(y, x, names, clusters, fe_rank, original_scales, return_covariance=False):
    # estimate OLS slopes and GUID-clustered standard errors
    n = len(y)
    scales = np.sqrt(np.mean(x ** 2, axis=0))
    candidates = np.flatnonzero(scales > 1e-8 * np.maximum(original_scales, 1))
    standardized = x[:, candidates] / scales[candidates]
    gram = np.dot(standardized.T, standardized) / n

    # Keep the first independent column when controls are collinear.
    independent = []
    for column in range(len(candidates)):
        trial = independent + [column]
        if np.linalg.matrix_rank(gram[np.ix_(trial, trial)], tol=1e-9) > len(independent):
            independent.append(column)
    keep = candidates[independent]
    dropped = [name for i, name in enumerate(names) if i not in keep]
    x = x[:, keep] / scales[keep]
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - np.dot(x, beta)

    n_clusters = clusters.max() + 1
    k = fe_rank + len(keep)
    if n_clusters < 2 or n <= k:
        raise ValueError("Insufficient clusters or residual degrees of freedom.")
    scores = np.column_stack([
        np.bincount(clusters, weights=x[:, j] * residual)
        for j in range(x.shape[1])
    ])
    bread = np.linalg.inv(np.dot(x.T, x))
    correction = n_clusters / (n_clusters - 1) * (n - 1) / (n - k)
    meat = np.dot(scores.T, scores)
    covariance = correction * np.dot(np.dot(bread, meat), bread)
    covariance /= np.outer(scales[keep], scales[keep])
    beta /= scales[keep]
    if not np.isfinite(beta).all() or not np.isfinite(covariance).all():
        raise RuntimeError("Nonfinite regression estimates or covariance matrix.")
    se = np.sqrt(np.maximum(np.diag(covariance), 0))
    statistic = beta / se
    critical = t.ppf(.975, n_clusters - 1)
    results = pd.DataFrame({
        "term": [names[i] for i in keep], "estimate": beta, "cluster_se": se,
        "t_statistic": statistic, "p_value": 2 * t.sf(np.abs(statistic), n_clusters - 1),
        "ci_low": beta - critical * se, "ci_high": beta + critical * se,
    })
    for column in ["estimate", "cluster_se", "ci_low", "ci_high"]:
        results[column + "_pp"] = results[column] * 100
    if return_covariance:
        labels = results.term.to_list()
        return results, pd.DataFrame(covariance, index=labels, columns=labels)
    return results, k, dropped
