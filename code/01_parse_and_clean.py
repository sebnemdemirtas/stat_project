# 1 - Parse and clean the data

import argparse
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
    CHUNK_SIZE, DATES, DEFAULT_INPUT, EXAMPLE_LIMIT, EXPECTED_FIELDS,
    HOTEL, INTERIM, KEY, POSITION, SCHEMA, SEARCH, TABLES, USE_DATES,
)


def records(path: Path) -> Iterator[list[str]]:
    #Read the two physical lines of each record and validate their structure.
    errors = []
    with path.open(encoding="utf-8") as stream:
        for index, prefix in enumerate(stream):
            tail = next(stream, None)
            prefix = prefix.rstrip("\r\n")
            fields = [] if tail is None else (prefix[:-1] + tail.rstrip("\r\n")).split("||")
            if not prefix.endswith("||\\") or len(fields) != EXPECTED_FIELDS:
                errors.append(2 * index + 1)
                if len(errors) == 20:
                    break
                continue
            yield fields
    if errors:
        raise ValueError(f"Invalid record(s) starting on physical line(s): {errors}")


def load_raw(path: Path, columns: list[str]) -> pd.DataFrame:
    """Dictionary-encode each chunk, preserving original field values for deduplication."""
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
    #Remove identical raw rows, type fields, and flag unresolved repeated hotel listings.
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
        "physical_lines": 2 * nraw,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    path = parser.parse_args().input

    tag = path.stem
    private = INTERIM / tag
    tables = TABLES / "cleaning" / tag
    for folder in [private, tables]:
        folder.mkdir(parents=True, exist_ok=True)
    data, audit, changes = clean(path)
    pd.Series(audit, name="value").rename_axis("metric").to_csv(tables / "cleaning_log.csv")
    changes.sum().rename("pairs").rename_axis("column").to_csv(tables / "conflict_columns.csv")
    examples = changes.head(EXAMPLE_LIMIT)
    labels = [", ".join(row.index[row]) for _, row in examples.iterrows()]
    examples = examples.index.to_frame(index=False).assign(differing_columns=labels)
    examples.to_csv(private / "dup_conflicts_examples.csv", index=False)
    for col in ["LODG_RESP_PAGE_DESC", "SRT_TYP_ID"]:
        data[col].value_counts(dropna=False).rename("rows").to_csv(tables / f"{col}.csv")
    if find_spec("pyarrow"):
        data.to_parquet(private / "search_trans_clean.parquet", index=False)
        fmt = "parquet"
    else:
        data.to_pickle(private / "search_trans_clean.pkl")
        fmt = "pickle"
    log = (
        f"{datetime.now(timezone.utc).isoformat()}\n"
        f"Input: {path}\nBytes: {path.stat().st_size}\n"
        f"Python {platform.python_version()}, pandas {pd.__version__}, numpy {np.__version__}\n"
        f"Format: {fmt}\n{pd.Series(audit).to_string()}\n"
    )
    (private / "run_log.txt").write_text(log)
    print(log)


if __name__ == "__main__":
    main()
