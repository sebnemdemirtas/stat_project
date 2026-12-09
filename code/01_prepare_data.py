"""Read the Expedia CSV and prepare one row per first-page Expedia Picks listing."""

import argparse
import csv
import platform
import re
from datetime import datetime, timezone
from importlib.util import find_spec
from itertools import islice
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from config import (
    CHUNK_SIZE, CLEANED, DATES, DEFAULT_INPUT, EXAMPLE_LIMIT, EXPECTED_FIELDS,
    HOTEL, INTERIM, KEY, POSITION, SCHEMA, SEARCH, TABLES, USE_DATES,
)


def records(path: Path) -> Iterator[list[str]]:
    # read one CSV record at a time and strip the search key prefix
    with path.open(newline="", encoding="utf-8") as stream:
        for index, fields in enumerate(csv.reader(stream, strict=True), 1):
            if len(fields) != EXPECTED_FIELDS:
                raise ValueError(f"CSV record {index}: expected {EXPECTED_FIELDS} fields, got {len(fields)}")
            # The export includes a backslash and newline before each search key.
            fields[1] = fields[1].removeprefix("\\\n")
            yield fields


def load_raw(path: Path, columns: list[str]) -> pd.DataFrame:
    # load the raw fields in chunks so they fit in memory
    chunks = []
    reader = records(path)
    while rows := list(islice(reader, CHUNK_SIZE)):
        chunks.append(pd.DataFrame(rows, columns=columns).astype("category"))
    if not chunks:
        raise ValueError("Empty input")
    for col in columns:
        categories = pd.api.types.union_categoricals([part[col] for part in chunks]).categories
        for part in chunks:
            part[col] = part[col].cat.set_categories(categories)
    return pd.concat(chunks, ignore_index=True)


def clean(path: Path) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    # remove exact duplicates, convert field types and flag repeated listings
    sql = SCHEMA.read_text(encoding="cp1252").split("CREATE TABLE `clickstream`")[0]
    schema = dict(re.findall(r"^  `([^`]+)` (\w+)", sql, re.M))
    if len(schema) != EXPECTED_FIELDS:
        raise ValueError("Unexpected search_trans schema")
    raw = load_raw(path, list(schema))
    nraw = len(raw)
    data = raw.drop_duplicates(ignore_index=True)
    del raw
    for col, kind in schema.items():
        values = data[col]
        values = values.cat.remove_categories(values.cat.categories.intersection(["", r"\N"]))
        if col in DATES:
            # The export includes historical years outside pandas' nanosecond range.
            timestamps = [datetime.strptime(v, "%Y-%m-%d %H:%M:%S") for v in values.cat.categories]
            lookup = np.array([*timestamps, None], dtype="datetime64[s]")
            data[col] = lookup[values.cat.codes.to_numpy()]
        elif kind in {"int", "tinyint", "decimal"}:
            data[col] = pd.to_numeric(values).astype("Int64")
        elif kind == "double":
            data[col] = pd.to_numeric(values)
        elif col == "IS_PROMO_FLAG":
            if not set(values.dropna().unique()) <= {"Y", "N"}:
                raise ValueError("Unexpected promo flag")
            data[col] = values.map({"Y": 1, "N": 0}).astype("Int8")
        else:
            data[col] = values
    # Compare all source columns before replacing the dateless sentinel.
    complete_key = data[KEY].notna().all(axis=1)
    repeated = complete_key & data.duplicated(KEY, keep=False)
    group = data.loc[repeated].groupby(KEY, observed=True)
    distinct = group[[c for c in schema if c not in KEY]].nunique(dropna=False)
    differences = distinct.gt(1)
    multi_position = group[POSITION].nunique().gt(1)
    affected = multi_position[multi_position].index.get_level_values(SEARCH).unique()
    data["dup_key_conflict"] = repeated
    data["dup_hotel_in_search"] = data[SEARCH].isin(affected)
    data["n_rows_in_search"] = data.groupby(SEARCH, observed=True)[SEARCH].transform("size")
    sentinel = data[USE_DATES].eq(pd.Timestamp("1900-01-01"))
    data["dateless"] = sentinel.any(axis=1)
    data[USE_DATES] = data[USE_DATES].mask(sentinel)
    audit = {
        "raw_records": nraw,
        "exact_duplicates_dropped": nraw - len(data),
        "rows_kept": len(data),
        "searches": data[SEARCH].nunique(),
        "users": data.GUID.nunique(),
        "hotels": data[HOTEL].nunique(),
        "dateless_rows": data.dateless.sum(),
        "missing_key_rows": (~complete_key).sum(),
        "conflicting_pairs": len(distinct),
        "conflict_rows": repeated.sum(),
        "multi_position_pairs": multi_position.sum(),
        "multi_position_searches": len(affected),
        "rows_in_multi_position_searches": data.dup_hotel_in_search.sum(),
    }
    for col in USE_DATES:
        audit[f"{col}_before_1900_rows"] = data[col].dt.year.lt(1900).sum()
    counts = data.groupby(SEARCH, observed=True).size()
    audit["searches_with_25_rows"] = counts.eq(25).sum()
    audit["share_searches_with_25_rows"] = counts.eq(25).mean()
    return data, audit, differences


def prepare_listings(data, columns):
    # merge action records and keep one listing per search and hotel
    log = []

    def record(stage, frame):
        # log how many rows and searches remain at this step
        rows = len(frame)
        searches = frame[SEARCH].nunique()
        clicks = (frame.clicked if "clicked" in frame else
                  frame.CLICK_THRU_TYP_ID.astype("string").isin(["3402", "3404", "3406"]))
        log.append({
            "stage": stage,
            "rows": rows,
            "searches": searches,
            "users": frame.GUID.nunique(),
            "hotels": frame[HOTEL].nunique(),
            "click_rate": clicks.mean(),
            "rows_removed": log[-1]["rows"] - rows if log else 0,
            "searches_removed": log[-1]["searches"] - searches if log else 0,
        })

    record("clean_base", data)
    data = data.loc[data[KEY].notna().all(axis=1)].copy()
    record("nonmissing_search_hotel_keys", data)
    data = data.loc[data.LODG_RESP_PAGE_DESC.eq("1")].copy()
    record("first_page", data)
    data = data.loc[data.SRT_TYP_ID.eq("0")].copy()
    record("expedia_picks", data)

    actions = ["TRL", "CLICK_THRU_DATETM", "CLICK_THRU_TYP_ID"]
    display_columns = [c for c in columns if c not in KEY + actions]
    repeated = data.loc[data.duplicated(KEY, keep=False)]
    differences = repeated.groupby(KEY, observed=True)[display_columns].nunique(dropna=False).gt(1)

    position_price = differences[[POSITION, "LOWST_AVG_PRICE_AMT"]].any(axis=1)
    other = differences.drop(columns=[POSITION, "LOWST_AVG_PRICE_AMT"]).any(axis=1)
    excluded = []
    for reason, flag in [
        ("position_or_price_conflict", position_price),
        ("other_display_conflict", other),
    ]:
        searches = flag[flag].index.get_level_values(SEARCH).unique()
        excluded.append(pd.DataFrame({SEARCH: searches, "reason": reason}))
        data = data.loc[~data[SEARCH].isin(searches)].copy()
        record(reason, data)

    codes = data.CLICK_THRU_TYP_ID.astype("string")
    data["clicked"] = codes.isin(["3402", "3404", "3406"]).astype("int8")
    data["booked"] = codes.eq("3406").fillna(False).astype("int8")
    actions_by_pair = data.groupby(KEY, observed=True).agg(
        clicked=("clicked", "max"),
        booked=("booked", "max"),
        n_source_records=(SEARCH, "size"),
    )
    # All non-action source fields now agree within each pair.
    listings = data[KEY + display_columns].drop_duplicates(KEY)
    listings = listings.merge(actions_by_pair, on=KEY, validate="one_to_one")
    record("merge_action_records", listings)

    collisions = listings.duplicated([SEARCH, POSITION], keep=False) & listings[POSITION].notna()
    searches = listings.loc[collisions, SEARCH].unique()
    excluded.append(pd.DataFrame({SEARCH: searches, "reason": "position_collision"}))
    listings = listings.loc[~listings[SEARCH].isin(searches)].copy()
    record("position_collision", listings)
    listings["n_hotels_in_search"] = listings.groupby(SEARCH, observed=True)[SEARCH].transform("size")

    assert not listings.duplicated(KEY).any()
    assert not listings.loc[listings[POSITION].notna()].duplicated([SEARCH, POSITION]).any()
    assert listings.booked.le(listings.clicked).all()
    return listings, pd.DataFrame(log), pd.concat(excluded, ignore_index=True)


def main():
    # prepare the listings and save the cleaning summaries
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    path = parser.parse_args().input

    tag = path.stem
    private = INTERIM / tag
    tables = TABLES / "cleaning" / tag
    sample_tables = TABLES / "sample_preparation"
    for folder in [private, tables, sample_tables, CLEANED]:
        folder.mkdir(parents=True, exist_ok=True)
    data, audit, changes = clean(path)
    pd.Series(audit, name="value").rename_axis("metric").to_csv(tables / "cleaning_log.csv")
    examples = changes.head(EXAMPLE_LIMIT)
    labels = [", ".join(row.index[row]) for _, row in examples.iterrows()]
    examples = examples.index.to_frame(index=False).assign(differing_columns=labels)
    examples.to_csv(private / "dup_conflicts_examples.csv", index=False)
    listings, flow, excluded = prepare_listings(data, list(data.columns[:EXPECTED_FIELDS]))
    flow.to_csv(sample_tables / "listing_flow.csv", index=False)
    excluded.to_csv(private / "excluded_searches.csv", index=False)

    if find_spec("pyarrow"):
        output = CLEANED / f"{tag}_clean.parquet"
        listings.to_parquet(output, index=False)
        fmt = "parquet"
    else:
        output = CLEANED / f"{tag}_clean.pkl"
        listings.to_pickle(output)
        fmt = "pickle"
    log = (
        f"{datetime.now(timezone.utc).isoformat()}\n"
        f"Input: {path}\nBytes: {path.stat().st_size}\n"
        f"Python {platform.python_version()}, pandas {pd.__version__}, numpy {np.__version__}\n"
        f"Output: {output}\nFormat: {fmt}\n{pd.Series(audit).to_string()}\n\n"
        f"{flow.to_string(index=False)}\n"
    )
    (private / "run_log.txt").write_text(log)
    print(log)


if __name__ == "__main__":
    main()
