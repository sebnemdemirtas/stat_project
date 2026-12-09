# Sample restrictions and exploratory comparisons across the four markets.

import numpy as np
import pandas as pd
from scipy.stats import f

from config import HOTEL, SEARCH, TABLES
from regression import demean, fit_ols, remove_singletons, two_way_fe_rank
from sample import load_cleaned_data, prepare_sample

OUTPUT = TABLES / "regressions"


def fit_check(sample, compare_markets=False):
    # estimate the near–far difference for a sample or test it across markets
    data = remove_singletons(sample)
    top = data.top5.astype(float)
    near = data.near7.astype(float)
    x = pd.DataFrame({"top5": top, "top5_near7": top * near, "log_price": data.log_price})

    # A single-market or single-month sample naturally has no extra slopes for that group.
    month = data.SRCH_BEGIN_USE_DATE.dt.strftime("%Y-%m")
    for value in sorted(month.unique())[1:]:
        x["top5_month_" + value] = top * month.eq(value)

    market_differences = []
    for market in sorted(data.wcai_market.unique())[1:]:
        market_top = top * data.wcai_market.eq(market)
        x["top5_market_" + market] = market_top
        if compare_markets:
            term = "top5_near7_" + market
            x[term] = market_top * near
            market_differences.append(term)

    searches = pd.factorize(data[SEARCH])[0]
    hotels = pd.factorize(data[HOTEL])[0]
    users = pd.factorize(data.GUID)[0]
    values = x.to_numpy(dtype=float)
    within, _ = demean(np.column_stack([data.clicked, values]), [searches, hotels])
    estimates, covariance = fit_ols(
        within[:, 0], within[:, 1:], list(x), users,
        two_way_fe_rank(searches, hotels), np.sqrt(np.mean(values ** 2, axis=0)),
        return_covariance=True,
    )
    estimates = estimates.set_index("term")
    effect = estimates.loc["top5_near7"]
    counts = {
        "rows": len(data), "searches": data[SEARCH].nunique(), "users": data.GUID.nunique(),
        "near_searches": data.loc[data.near7, SEARCH].nunique(),
        "far_searches": data.loc[~data.near7, SEARCH].nunique(),
    }
    if compare_markets:
        # Test all three differences relative to Budapest at once, using their covariance.
        b = estimates.loc[market_differences, "estimate"].to_numpy()
        v = covariance.loc[market_differences, market_differences].to_numpy()
        df1 = len(b)
        df2 = counts["users"] - 1
        statistic = float(b @ np.linalg.solve(v, b)) / df1
        return dict(counts, F=statistic, df1=df1, df2=df2, p_value=f.sf(statistic, df1, df2))

    return dict(counts, interaction_pp=effect.estimate_pp, cluster_se_pp=effect.cluster_se_pp,
                ci_low_pp=effect.ci_low_pp, ci_high_pp=effect.ci_high_pp, p_value=effect.p_value)


def click_summary(data):
    # summarize clicks per search and the top-five share among searches with clicks
    clicks = data.assign(top5_click=data.top5 * data.clicked)
    searches = clicks.groupby(SEARCH, observed=True).agg(
        near=("near7", "first"), clicks=("clicked", "sum"), top5_clicks=("top5_click", "sum"),
    )
    searches["any_click"] = searches.clicks.gt(0)
    searches["top5_share"] = searches.top5_clicks / searches.clicks.where(searches.any_click)
    searches["group"] = searches.near.map({True: "Near", False: "Far"})
    return searches.groupby("group").agg(searches=("near", "size"), clicked_searches=("any_click", "sum"),
                                        any_click_rate=("any_click", "mean"),
                                        mean_top5_share_given_click=("top5_share", "mean"))


def main():
    # run the sample and market checks and save the comparison tables
    OUTPUT.mkdir(parents=True, exist_ok=True)
    descriptive = TABLES / "descriptive"
    descriptive.mkdir(parents=True, exist_ok=True)
    data, _ = prepare_sample(load_cleaned_data())
    october = data.SRCH_BEGIN_USE_DATE.dt.to_period("M").eq("2009-10")
    # Positions are unique within searches and range from 1 to 25 in the analysis sample.
    samples = {"Full sample (M5)": data, "October 2009 check-ins": data.loc[october],
               "Complete pages": data.loc[data.n_hotels_in_search.eq(25)]}
    for market, listings in data.groupby("wcai_market", observed=True):
        samples[market] = listings

    rows = []
    for label, listings in samples.items():
        result = fit_check(listings)
        rows.append(dict(sample=label, **result))
        print(f"{label}: {result['interaction_pp']:.3f} pp", flush=True)

    joint = fit_check(data, compare_markets=True)
    pd.DataFrame(rows).to_csv(OUTPUT / "robustness_checks.csv", index=False)
    pd.DataFrame([joint]).to_csv(OUTPUT / "market_joint_test.csv", index=False)
    click_summary(data).to_csv(descriptive / "near_far_clicks_by_search.csv")
    print(f"Equal Near–Far differences across markets: F = {joint['F']:.3f}, p = {joint['p_value']:.4f}")


if __name__ == "__main__":
    main()
