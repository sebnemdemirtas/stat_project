"""Estimate the six main LPM specifications using NumPy and GUID-clustered SEs."""

import numpy as np
import pandas as pd

from config import HOTEL, SEARCH, TABLES
from regression import demean, fit_ols, remove_singletons, two_way_fe_rank
from sample import load_cleaned_data, prepare_sample

OUTPUT = TABLES / "regressions"


def build_regressors(data):
    # build the predictors and specify which ones each model uses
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
    # format the six models as a LaTeX table for the report
    lines = [
        r"\begin{tabular}{lrrrrrr}", r"\hline",
        r"Term (M3 notation) & M1 & M2 & M3 & M4 & M5 & M6 \\", r"\hline",
    ]
    for term, label in [("top5", r"Top5 ($\beta_1$)"), ("top5_near7", r"Top5 $\times$ Near ($\beta_2$)"),
                        ("log_price", r"Log price ($\gamma$)")]:
        rows = coefficients.loc[coefficients.term.eq(term)].set_index("model")
        lines.append(label + " & " + " & ".join(f"{rows.loc[m, 'estimate_pp']:.3f}" for m in comparison.model) + r" \\")
        lines.append(" & " + " & ".join(f"({rows.loc[m, 'cluster_se_pp']:.3f})" for m in comparison.model) + r" \\")
    for field, label in [("market_fe", "Market FE"), ("search_fe", r"Search FE ($\alpha_s$)"),
                         ("hotel_fe", r"Hotel FE ($\mu_h$)"), ("market_slopes", r"Top5 $\times$ market"),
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
    # fit the six models on a common sample and save the results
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
