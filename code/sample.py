"""Load the cleaned data and apply the common analysis-sample rules."""

import numpy as np
import pandas as pd

from config import CLEANED, HOTEL, POSITION, SEARCH

MIN_HOTELS = 10
WINDOWS = ["0–3", "4–7", "8–14", "15–30", "31–60", "61+"]


def load_cleaned_data():
    # load the prepared listings from Parquet or pickle
    parquet = CLEANED / "search_trans_clean.parquet"
    if parquet.exists():
        return pd.read_parquet(parquet)
    return pd.read_pickle(CLEANED / "search_trans_clean.pkl")


def prepare_sample(data):
    # apply the analysis filters and define the ranking and travel groups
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
        # record the sample size and click rate after each filter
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

