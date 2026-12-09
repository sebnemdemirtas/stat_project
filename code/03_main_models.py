"""Estimate the six main LPM specifications using NumPy and GUID-clustered SEs."""

import numpy as np
import pandas as pd
from scipy.stats import t

from config import HOTEL, SEARCH, TABLES
from sample import load_cleaned_data, prepare_sample

OUTPUT = TABLES / "regressions"


def remove_singletons(data):
    """Use the same sample in every model, excluding singleton search/hotel FEs."""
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
    """Remove FE means repeatedly; one pass is not enough with two unbalanced FEs."""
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
    """Rank = searches + hotels - connected components of the search–hotel graph."""
    n_searches = search_codes.max() + 1
    n_hotels = hotel_codes.max() + 1
    parent = np.arange(n_hotels)
    first_hotel = np.full(n_searches, -1)

    def root(hotel):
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


def fit_ols(y, x, names, clusters, fe_rank, original_scales):
    """OLS on demeaned data; CR1 counts the full model rank, including absorbed FEs."""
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
    return results, k, dropped


def build_regressors(data):
    top5 = data.top5.to_numpy(float)
    near = data.near7.to_numpy(float)
    x = pd.DataFrame({
        "top5": top5, "near7": near, "top5_near7": top5 * near,
        "log_price": data.log_price.to_numpy(float),
    })
    market_terms = []
    for market in sorted(data.wcai_market.dropna().unique()):
        if market != "Budapest":
            name = "top5_market_" + market
            x[name] = top5 * data.wcai_market.eq(market).to_numpy(float)
            market_terms.append(name)
    month = data.SRCH_BEGIN_USE_DATE.dt.strftime("%Y-%m")
    month_terms = []
    for value in sorted(month.unique()):
        if value != "2009-10":
            name = "top5_checkin_" + value
            x[name] = top5 * month.eq(value).to_numpy(float)
            month_terms.append(name)

    # Center interacted controls so beta2 is evaluated at the common sample means.
    x["log_price_near7"] = (x.log_price - x.log_price.mean()) * near
    attribute_terms = ["log_price_near7"]
    controls = {
        "stars": data.stars, "review_score": data.review_score,
        "log_review_count": np.log1p(data.review_count), "promo": data.promo,
    }
    for name, values in controls.items():
        missing = values.isna().to_numpy(float)
        filled = values.fillna(0).to_numpy(float)
        x[name] = filled - filled.mean()
        x[name + "_missing"] = missing - missing.mean()
        x[name + "_near7"] = x[name] * near
        x[name + "_missing_near7"] = x[name + "_missing"] * near
        attribute_terms += [name, name + "_missing", name + "_near7", name + "_missing_near7"]

    common = ["top5", "top5_near7", "log_price"]
    models = [
        ("M1", "Pooled, market FE", "market", common + ["near7"]),
        ("M2", "Search FE", "search", common),
        ("M3", "Search and hotel FE (primary)", "two_way", common),
        ("M4", "M3 + Top5 by market", "two_way", common + market_terms),
        ("M5", "M4 + Top5 by check-in month", "two_way", common + market_terms + month_terms),
        ("M6", "M5 + hotel controls and Near interactions", "two_way",
         common + market_terms + month_terms + attribute_terms),
    ]
    return x, models


def write_latex_table(coefficients, comparison):
    lines = [
        r"\begin{tabular}{lrrrrrr}", r"\hline",
        r" & M1 & M2 & M3 & M4 & M5 & M6 \\", r"\hline",
    ]
    for term, label in [("top5", "Top5"), ("top5_near7", r"Top5 $\times$ Near"),
                        ("log_price", "Log price")]:
        rows = coefficients.loc[coefficients.term.eq(term)].set_index("model")
        lines.append(label + " & " + " & ".join(f"{rows.loc[m, 'estimate_pp']:.3f}" for m in comparison.model) + r" \\")
        lines.append(" & " + " & ".join(f"({rows.loc[m, 'cluster_se_pp']:.3f})" for m in comparison.model) + r" \\")
    for field, label in [("market_fe", "Market FE"), ("search_fe", "Search FE"),
                         ("hotel_fe", "Hotel FE"), ("market_slopes", r"Top5 $\times$ market"),
                         ("month_slopes", r"Top5 $\times$ check-in month"),
                         ("near_controls", r"Hotel controls and $X\times$ Near")]:
        lines.append(label + " & " + " & ".join("Yes" if value else "No" for value in comparison[field]) + r" \\")
    lines.append("Observations & " + " & ".join(f"{value:,}" for value in comparison.rows) + r" \\")
    lines.append("GUID clusters & " + " & ".join(f"{value:,}" for value in comparison.users) + r" \\")
    lines += [r"\hline", r"\end{tabular}",
              "% Coefficients and SEs in percentage points. GUID-clustered CR1 SEs in parentheses.",
              "% M3 is primary. M6 interactions are centered at common-sample covariate means.",
              "% Top5 main effects in M4-M6 use Budapest and, where included, October as references."]
    (OUTPUT / "main_models.tex").write_text("\n".join(lines) + "\n")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data, _ = prepare_sample(load_cleaned_data())
    before = len(data)
    data = remove_singletons(data)
    print(f"Common sample: {len(data):,} listings; {before - len(data):,} FE singletons removed.", flush=True)

    x, models = build_regressors(data)
    codes = {name: pd.factorize(data[column], sort=True)[0] for name, column in [
        ("market", "wcai_market"), ("search", SEARCH), ("hotel", HOTEL), ("user", "GUID"),
    ]}
    ranks = {"market": codes["market"].max() + 1, "search": codes["search"].max() + 1,
             "two_way": two_way_fe_rank(codes["search"], codes["hotel"])}
    matrix = np.column_stack([data.clicked.to_numpy(float), x.to_numpy(float)])
    scales = np.sqrt(np.mean(x.to_numpy(float) ** 2, axis=0))
    positions = {name: i for i, name in enumerate(x.columns)}
    coefficients = []
    comparisons = []
    # Reuse the same transformation for models sharing fixed effects.
    for fe_type, groups in [
        ("market", [codes["market"]]), ("search", [codes["search"]]),
        ("two_way", [codes["search"], codes["hotel"]]),
    ]:
        within, iterations = demean(matrix, groups)
        print(f"{fe_type} demeaning converged in {iterations} iterations.", flush=True)
        for model, description, fixed_effects, terms in models:
            if fixed_effects != fe_type:
                continue
            indices = [positions[term] for term in terms]
            result, k, dropped = fit_ols(
                within[:, 0], within[:, np.array(indices) + 1], terms,
                codes["user"], ranks[fe_type], scales[indices],
            )
            result.insert(0, "model", model)
            coefficients.append(result)
            interaction = result.loc[result.term.eq("top5_near7")].iloc[0]
            comparisons.append({
                "model": model, "description": description, "primary": model == "M3",
                "rows": len(data), "searches": data[SEARCH].nunique(), "users": data.GUID.nunique(),
                "hotels": data[HOTEL].nunique(), "click_rate": data.clicked.mean(),
                "interaction_pp": interaction.estimate_pp, "cluster_se_pp": interaction.cluster_se_pp,
                "ci_low_pp": interaction.ci_low_pp, "ci_high_pp": interaction.ci_high_pp,
                "p_value": interaction.p_value, "market_fe": fe_type == "market",
                "search_fe": fe_type != "market", "hotel_fe": fe_type == "two_way",
                "market_slopes": model in ["M4", "M5", "M6"],
                "month_slopes": model in ["M5", "M6"], "near_controls": model == "M6",
                "fe_rank": ranks[fe_type], "full_model_rank": k,
                "demeaning_iterations": iterations, "dropped_terms": "; ".join(dropped),
            })
            print(f"{model}: interaction = {interaction.estimate_pp:.3f} pp; p = {interaction.p_value:.4f}", flush=True)
        del within

    coefficients = pd.concat(coefficients, ignore_index=True)
    comparison = pd.DataFrame(comparisons)
    coefficients.to_csv(OUTPUT / "main_model_coefficients.csv", index=False)
    comparison.to_csv(OUTPUT / "main_model_comparison.csv", index=False)
    write_latex_table(coefficients, comparison)


if __name__ == "__main__":
    main()
