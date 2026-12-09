"""Describe the analysis sample and create report tables and Matplotlib figures."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t
import statsmodels.api as sm

from config import CLEANED, HOTEL, POSITION, ROOT, SEARCH, TABLES

OUTPUT = TABLES / "descriptive"
FIGURES = ROOT / "results" / "figures"
WINDOWS = ["0–3", "4–7", "8–14", "15–30", "31–60", "61+"]
MIN_HOTELS = 10
MIN_CLICKS = 20


def prepare_sample(data):
    data = data.copy()
    data["days"] = (data.SRCH_BEGIN_USE_DATE - data.SRCH_DATETM.dt.normalize()).dt.days
    data["stay"] = (data.SRCH_END_USE_DATE - data.SRCH_BEGIN_USE_DATE).dt.days
    names = {
        POSITION: "position", "LOWST_AVG_PRICE_AMT": "price",
        "TRVLR_REVIEW_AVG_RTG": "review_score", "TRVLR_REVIEW_CNT": "review_count",
        "IS_PROMO_FLAG": "promo", "SRCH_ADULT_CNT": "adults",
        "SRCH_CHILD_CNT": "children", "SRCH_RM_CNT": "rooms",
    }
    data = data.rename(columns=names)
    data["stars"] = data.RESP_STAR_RTG_VALUE / 10
    data["has_tuid"] = data.TUID.notna().astype(int)
    data["search_hour"] = data.SRCH_DATETM.dt.hour

    flow = []

    def record(stage):
        flow.append({
            "stage": stage, "rows": len(data), "searches": data[SEARCH].nunique(),
            "users": data.GUID.nunique(), "hotels": data[HOTEL].nunique(),
            "click_rate": data.clicked.mean(),
        })

    record("prepared_listings")
    rules = [
        ("valid_dates", data.SRCH_DATETM.notna() & data.days.notna() & data.stay.notna()),
        ("nonnegative_days", data.days.ge(0)),
        ("positive_stay", data.stay.ge(1)),
        ("positive_finite_price", data.price.gt(0) & np.isfinite(data.price)),
        ("positions_1_to_25", data.position.between(1, 25)),
        ("nonmissing_guid", data.GUID.notna()),
    ]
    # Each mask is evaluated on the original index and aligned after earlier filters.
    for stage, keep in rules:
        data = data.loc[keep.reindex(data.index).fillna(False)].copy()
        record(stage)

    data["top5"] = data.position.le(5)
    groups = data.groupby(SEARCH, observed=True)
    size = groups[SEARCH].transform("size")
    data = data.loc[size.ge(MIN_HOTELS)].copy()
    record("at_least_10_hotels")
    groups = data.groupby(SEARCH, observed=True)
    both = groups.top5.transform("any") & ~groups.top5.transform("all")
    data = data.loc[both].copy()
    record("both_rank_groups")

    data["n_hotels_in_search"] = data.groupby(SEARCH, observed=True)[SEARCH].transform("size")
    data["near7"] = data.days.le(7)
    data["window"] = pd.cut(data.days, [-1, 3, 7, 14, 30, 60, np.inf], labels=WINDOWS)
    data["log_price"] = np.log(data.price)
    assert not data.duplicated([SEARCH, HOTEL]).any()
    assert data.n_hotels_in_search.between(MIN_HOTELS, 25).all()
    return data, pd.DataFrame(flow)


def search_table(data):
    columns = ["GUID", "wcai_market", "days", "stay", "adults", "children", "rooms",
               "near7", "window", "has_tuid", "search_hour", "n_hotels_in_search"]
    groups = data.groupby(SEARCH, observed=True)
    assert groups[columns].nunique(dropna=False).le(1).all().all()
    searches = data[[SEARCH] + columns].drop_duplicates(SEARCH).set_index(SEARCH)
    searches["clicks"] = groups.clicked.sum()
    for variable in ["price", "stars", "review_score"]:
        searches["mean_" + variable] = groups[variable].mean()
    return searches


def table_sample_flow(analysis_flow):
    preparation = pd.read_csv(TABLES / "sample_preparation" / "listing_flow.csv")
    # The final preparation stage is the same data as the first analysis stage.
    flow = pd.concat([preparation, analysis_flow.iloc[1:]], ignore_index=True)
    flow["rows_removed"] = flow.rows.shift().sub(flow.rows).fillna(0).astype(int)
    flow["searches_removed"] = flow.searches.shift().sub(flow.searches).fillna(0).astype(int)
    flow.to_csv(OUTPUT / "table_01_sample_flow.csv", index=False)


def table_summary_statistics(data, searches):
    listing_variables = ["clicked", "position", "price", "stars", "review_score", "review_count", "promo"]
    search_variables = ["days", "adults", "children", "rooms", "stay"]
    summaries = []
    panels = []
    for unit, frame, variables in [
        ("listing", data, listing_variables), ("search", searches, search_variables),
    ]:
        for variable in variables:
            values = frame[variable].astype(float)
            summaries.append({
                "variable": variable, "unit": unit, "N": values.count(),
                "mean": values.mean(), "std": values.std(),
                "p10": values.quantile(.1), "p50": values.median(), "p90": values.quantile(.9),
            })
            panels.append({"panel": "missing_values", "category": variable, "unit": unit,
                           "count": values.isna().sum(), "denominator": len(frame),
                           "share": values.isna().mean()})

    categories = {
        "market": searches.wcai_market.astype("string"),
        "near7": searches.near7.map({True: "Near (0–7)", False: "Far (8+)"}),
        "clicks_per_search": searches.clicks.clip(upper=3).map({0: "0", 1: "1", 2: "2", 3: "3+"}),
    }
    for panel, values in categories.items():
        for category, count in values.value_counts(dropna=False).items():
            panels.append({"panel": panel, "category": category, "unit": "search",
                           "count": count, "denominator": len(searches), "share": count / len(searches)})
    pd.DataFrame(summaries).to_csv(OUTPUT / "table_02_summary_statistics.csv", index=False)
    pd.DataFrame(panels).to_csv(OUTPUT / "table_02_additional_panels.csv", index=False)


def position_click_rates(data):
    """Mean click rate with a GUID-clustered standard error at each position."""
    cells = data.groupby(["position", "GUID"], observed=True).clicked.agg(["sum", "size"]).reset_index()
    rows = []
    for position, group in cells.groupby("position", observed=True):
        count = group["size"].sum()
        clicks = group["sum"].sum()
        rate = clicks / count
        clusters = len(group)
        # Cluster sums of the demeaned outcome; denominator is the number of listings.
        scores = group["sum"] - rate * group["size"]
        se = np.sqrt(clusters / (clusters - 1) * scores.pow(2).sum()) / count if clusters > 1 else np.nan
        margin = t.ppf(.975, clusters - 1) * se if clusters > 1 else np.nan
        rows.append({"position": position, "rows": count, "clicks": clicks, "users": clusters,
                     "click_rate": rate, "cluster_se": se,
                     "ci_low": max(0, rate - margin) if clusters > 1 else np.nan,
                     "ci_high": min(1, rate + margin) if clusters > 1 else np.nan})
    return pd.DataFrame(rows).sort_values("position")


def save_figure(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def figure_days_distribution(searches):
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    bins = np.arange(-.5, searches.days.max() + 1.5, 1)
    ax.hist(searches.days, bins=bins)
    ax.set(title="Days to check-in", xlabel="Calendar days from search to check-in", ylabel="Searches")
    fig.supxlabel("One-day bins; each search is counted once", fontsize=10)
    save_figure(fig, "figure_01a_days_distribution")


def figure_position_counts(data):
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    counts = data.position.value_counts().sort_index()
    ax.bar(counts.index.astype(int), counts.values)
    ax.set(title="Listings by position", xlabel="Position", ylabel="Listings", xticks=[1, 5, 10, 15, 20, 25])
    save_figure(fig, "figure_01b_position_counts")


def figure_hotels_per_search(searches):
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    counts = searches.n_hotels_in_search.value_counts().sort_index()
    ax.bar(counts.index, counts.values)
    ax.set(title="Hotels per search", xlabel="Hotels in the analysis sample", ylabel="Searches")
    save_figure(fig, "figure_01c_hotels_per_search")


def figure_position_clicks(data):
    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    summaries = []
    groups = [
        ("Near: 0–7 days", data.loc[data.near7]),
        ("Far: 8+ days", data.loc[~data.near7]),
    ]
    for label, sample in groups:
        rates = position_click_rates(sample)
        rates["group"] = label
        summaries.append(rates)
        errors = np.vstack([rates.click_rate - rates.ci_low, rates.ci_high - rates.click_rate]) * 100
        ax.errorbar(rates.position.astype(int), rates.click_rate * 100,
                    yerr=errors, fmt="o-", capsize=3, label=label)
    pd.concat(summaries, ignore_index=True).to_csv(OUTPUT / "figure_02_position_click_rates.csv", index=False)
    ax.set(xlabel="Position", ylabel="Click rate (%)", title="Click rate by displayed position",
           xticks=[1, 5, 10, 15, 20, 25], ylim=(0, None))
    fig.supxlabel("95% confidence intervals clustered by GUID", fontsize=10)
    ax.legend()
    save_figure(fig, "figure_02_position_clicks")


def table_time_windows(data):
    table = data.groupby("window", observed=False).agg(
        searches=(SEARCH, "nunique"), rows=(SEARCH, "size"), users=("GUID", "nunique"),
        clicks=("clicked", "sum"), click_rate=("clicked", "mean"),
    )
    table["few_clicks"] = table.clicks.lt(MIN_CLICKS)
    table.to_csv(OUTPUT / "table_03_time_windows.csv")
    return table


def figure_window_curves(data, windows):
    rates = data.groupby(["window", "position"], observed=True).clicked.agg(["sum", "size", "mean"]).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    normalized = []
    for window in WINDOWS:
        group = rates.loc[rates.window.eq(window)].sort_values("position").copy()
        if group.empty:
            continue
        label = window + (" days*" if windows.loc[window, "few_clicks"] else " days")
        axes[0].plot(group.position.astype(int), group["mean"] * 100, marker=".", label=label)
        first = group.loc[group.position.eq(1), "mean"]
        baseline = first.iloc[0] if len(first) else np.nan
        group["relative_to_position_1"] = group["mean"] / baseline if baseline > 0 else np.nan
        axes[1].plot(group.position.astype(int), group.relative_to_position_1, marker=".", label=label)
        normalized.append(group)
    axes[0].set(title="(a) Raw click rates", ylabel="Click rate (%)")
    axes[1].set(title="(b) Relative to each window's position 1", ylabel="Click rate / rate at position 1")
    for ax in axes:
        ax.set(xlabel="Position", xticks=[1, 5, 10, 15, 20, 25], ylim=(0, None))
        ax.legend(fontsize=8, ncol=2)
    fig.supxlabel("Exploratory curves; * fewer than 20 clicks in the window. Normalization adds sampling noise.", fontsize=9)
    pd.concat(normalized).to_csv(OUTPUT / "figure_03_window_click_rates.csv", index=False)
    save_figure(fig, "figure_03_window_curves")


def table_balance(searches):
    values = searches[["adults", "children", "rooms", "stay", "has_tuid", "search_hour",
                       "mean_price", "mean_stars", "mean_review_score"]].copy()
    for market in sorted(searches.wcai_market.dropna().unique()):
        values["market_" + market] = searches.wcai_market.eq(market).astype(int)
    for lower in [0, 6, 12, 18]:
        values[f"hour_{lower:02d}_{lower + 5:02d}"] = searches.search_hour.between(lower, lower + 5).astype(int)
    rows = []
    for variable in values:
        near = values.loc[searches.near7, variable].astype(float).dropna()
        far = values.loc[~searches.near7, variable].astype(float).dropna()
        pooled_sd = np.sqrt((near.var() + far.var()) / 2)
        difference = near.mean() - far.mean()
        smd = difference / pooled_sd if pooled_sd > 0 else (0 if difference == 0 else np.nan)
        rows.append({"variable": variable, "near_N": len(near), "far_N": len(far),
                     "near_mean": near.mean(), "far_mean": far.mean(), "near_minus_far": difference,
                     "SMD": smd, "abs_SMD_gt_0_1": abs(smd) > .1})
    pd.DataFrame(rows).to_csv(OUTPUT / "table_04_search_balance.csv", index=False)


def table_ranking_composition(data, searches):
    rows = []
    for variable in ["price", "stars", "review_score", "review_count", "promo"]:
        means = data.groupby([SEARCH, "top5"], observed=True)[variable].mean().unstack("top5")
        difference = means[True] - means[False]
        frame = searches[["GUID", "near7"]].join(difference.rename("difference")).dropna()
        x = sm.add_constant(frame.near7.astype(float))
        model = sm.OLS(frame.difference.astype(float), x).fit(
            cov_type="cluster", cov_kwds={"groups": frame.GUID.astype(str)}, use_t=True,
        )
        ci = model.conf_int().loc["near7"]
        rows.append({
            "variable": variable, "near_searches": frame.near7.sum(),
            "far_searches": (~frame.near7).sum(), "users": frame.GUID.nunique(),
            "near_mean_gap": frame.loc[frame.near7, "difference"].mean(),
            "far_mean_gap": frame.loc[~frame.near7, "difference"].mean(),
            "near_minus_far": model.params["near7"], "cluster_se": model.bse["near7"],
            "ci_low": ci.iloc[0], "ci_high": ci.iloc[1], "p_value": model.pvalues["near7"],
        })
    pd.DataFrame(rows).to_csv(OUTPUT / "table_05_ranking_composition.csv", index=False)


def figure_click_heatmap(data):
    data = data.copy()
    bands = ["1–5", "6–10", "11–15", "16–20", "21–25"]
    data["band"] = pd.cut(data.position, [0, 5, 10, 15, 20, 25], labels=bands)
    cells = data.groupby(["band", "window"], observed=False).clicked.agg(["mean", "size"])
    rates = cells["mean"].unstack("window").reindex(index=bands, columns=WINDOWS)
    counts = cells["size"].unstack("window").reindex(index=bands, columns=WINDOWS)
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    mesh = ax.imshow(rates.to_numpy(dtype=float) * 100, aspect="auto", alpha=.35)
    fig.colorbar(mesh, ax=ax, label="Click rate (%)")
    ax.set(xticks=range(len(WINDOWS)), xticklabels=WINDOWS, yticks=range(len(bands)),
           yticklabels=bands, xlabel="Days to check-in", ylabel="Position band",
           title="Click rates across positions and travel windows")
    for i in range(len(bands)):
        for j in range(len(WINDOWS)):
            rate, count = rates.iloc[i, j], counts.iloc[i, j]
            label = f"{100 * rate:.2f}%\nN={count:,}" if pd.notna(rate) else "No data"
            ax.text(j, i, label, ha="center", va="center", fontsize=8)
    cells.to_csv(OUTPUT / "figure_04_heatmap_cells.csv")
    save_figure(fig, "figure_04_click_heatmap")


def figure_market_composition(searches):
    markets = searches.groupby("wcai_market", observed=True).agg(
        searches=("near7", "size"), near_searches=("near7", "sum"),
    ).sort_index()
    markets["far_searches"] = markets.searches - markets.near_searches
    markets["market_share"] = markets.searches / markets.searches.sum()
    markets["near_share"] = markets.near_searches / markets.searches
    markets["far_share"] = markets.far_searches / markets.searches
    markets.to_csv(OUTPUT / "figure_05_market_composition.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    names = markets.index.astype(str)
    bars = axes[0].bar(names, markets.searches)
    axes[0].bar_label(bars, labels=[f"{n:,}" for n in markets.searches], padding=3)
    axes[0].set(title="(a) Searches by market", ylabel="Searches")
    axes[0].margins(y=.15)

    axes[1].bar(names, markets.near_share * 100, label="Near: 0–7 days")
    axes[1].bar(names, markets.far_share * 100, bottom=markets.near_share * 100,
                label="Far: 8+ days")
    for i, row in enumerate(markets.itertuples()):
        axes[1].text(i, row.near_share * 50, f"{row.near_share:.1%}", ha="center", va="center")
        axes[1].text(i, row.near_share * 100 + row.far_share * 50,
                     f"{row.far_share:.1%}", ha="center", va="center")
    axes[1].set(title="(b) Near/Far shares within each market", ylabel="Searches (%)", ylim=(0, 100))
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.08), ncol=2, fontsize=9)
    save_figure(fig, "figure_05_market_composition")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    parquet = CLEANED / "search_trans_clean.parquet"
    cleaned = pd.read_parquet(parquet) if parquet.exists() else pd.read_pickle(CLEANED / "search_trans_clean.pkl")
    data, flow = prepare_sample(cleaned)
    searches = search_table(data)
    table_sample_flow(flow)
    table_summary_statistics(data, searches)
    windows = table_time_windows(data)
    table_balance(searches)
    table_ranking_composition(data, searches)
    figure_days_distribution(searches)
    figure_position_counts(data)
    figure_hotels_per_search(searches)
    figure_position_clicks(data)
    figure_window_curves(data, windows)
    figure_click_heatmap(data)
    figure_market_composition(searches)
    print(flow.to_string(index=False))
    print("\nTime windows:\n", windows.to_string())


if __name__ == "__main__":
    main()
