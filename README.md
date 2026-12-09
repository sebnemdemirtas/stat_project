# STAT 5200 Project

This project examines whether the difference in click rates between the first five Expedia hotel listings and lower-ranked listings varies with the time between search and check-in.

## Repository layout

- `code/` holds the data preparation and analysis scripts.
- `report/main.tex` is the LaTeX source for the project report.
- `data/Expedia/` holds the original inputs.
- `data/cleaned/` holds the prepared dataset used for further analysis.
- `data/interim/` holds record-level diagnostics and run logs. Git ignores the entire `data/` directory.
- `results/figures/` holds figures for the report.
- `results/tables/` holds aggregate results for the report.

## Data access

The Expedia hotel-search dataset is available through Wharton's iWRDS Data Catalog. After obtaining access, place the extracted Expedia folder at `data/Expedia/` or link that path to an existing local copy.

## Prepare the data

From the repository root, run this command with Python 3, pandas, and NumPy:

```sh
python3 code/01_prepare_data.py
```

One script reads `data/Expedia/Search_Trans/search_trans.csv` and performs both basic cleaning and listing preparation. It uses the column order from the Expedia import script, validates 53 fields per record, and removes the export's backslash/newline prefix from search keys. It removes identical records and treats blank fields and the export's missing-value marker as missing. Dates marked January 1, 1900 are flagged and cleared individually.

The prepared data is saved to **`data/cleaned/search_trans_clean.pkl`**, with one row per search–hotel pair. With pyarrow installed, the script writes `search_trans_clean.parquet` instead. For example, load the pickle with:

```python
import pandas as pd
data = pd.read_pickle("data/cleaned/search_trans_clean.pkl")
```

After basic cleaning, the script applies these rules in order:

1. Remove records missing a search or hotel key.
2. Keep only page `1` and sort `0` (Expedia Picks), using exact source codes. Malformed page strings are not recoded.
3. If a repeated search–hotel pair differs in position or price, exclude the entire search.
4. Also exclude an entire search if a repeated pair differs in any other non-action source field. The remaining observed differences concern availability, reviews, and promotions; choosing one record would require an unsupported assumption. Missing versus nonmissing counts as a difference.
5. Merge the remaining repeated pairs into one listing. `clicked` equals one if any record contains action 3402, 3404, or 3406; `booked` equals one if any contains 3406. Raw action fields (`TRL`, click timestamp, action code) are replaced by these indicators. `n_source_records` counts merged records after exact deduplication.
6. Exclude entire searches with more than one hotel at the same nonmissing position.

The current run produces 625,710 listings across 30,124 searches. Position/price conflicts exclude 510 searches, other display conflicts exclude a further 35, and position collisions exclude a further 27. Merging actions reduces the row count by 2,609 without dropping searches.

Search identifiers with exclusion reasons, conflict examples, and the run log stay under `data/interim/search_trans/`. Two aggregate tables document preparation: `results/tables/cleaning/search_trans/cleaning_log.csv` summarizes basic cleaning, and `results/tables/sample_preparation/listing_flow.csv` tracks rows and searches through listing selection. The merge stage records the reduction from combining records rather than discarding listings.

This cleaned dataset precedes analysis-sample selection. The following script applies the agreed analysis rules without changing the cleaned file.

## Descriptive analysis

Install pandas, NumPy, Matplotlib, SciPy, and statsmodels, then run:

```sh
python3 code/02_descriptive_analysis.py
```

The analysis keeps nonmissing search and travel dates, nonnegative calendar days from search to check-in, stays of at least one night, positive finite prices, positions 1–25, and nonmissing GUIDs. After these filters, each search must contain at least 10 hotels and at least one listing in both positions 1–5 and 6–25. There is no upper limit on days to check-in or stay length. `Near` means 0–7 days; `Far` means 8 or more days. The hotel count is recalculated after filtering. Complete 25-hotel pages are not required.

Tables are saved under `results/tables/descriptive/`:

- Table 1 continues the preparation flow with listing, search, GUID, and hotel counts and click rates. Before action merging, a click rate uses source records; after merging it uses distinct search–hotel listings. These denominators differ.
- Table 2 reports numerical summaries, market/Near shares, clicks per search, and missing-value shares. Hotel attributes use listings as observations; travel and party characteristics use searches. Market and Near shares are search-weighted. `N` is the nonmissing count for each variable, and the standard deviation uses the sample formula. Star codes are divided by 10; recorded zero stars are retained as zero, not recoded as missing.
- Table 3 reports search, listing, GUID, and click counts and listing click rates for six travel windows. `few_clicks` flags fewer than 20 clicks as an exploratory warning, not a statistical cutoff.
- Table 4 compares Near and Far searches. SMD is (Near mean − Far mean) divided by the square root of the average of their sample variances, including for indicator variables. Absolute SMD above 0.1 is flagged. TUID presence is a recorded-login proxy, not a measure of whether the person has ever registered. Both clock-hour means and six-hour indicators are included because hour is cyclical.
- Table 5 first calculates each search's Top5 mean minus its positions 6–25 mean, then compares these gaps between Near and Far. Searches receive equal weight. A regression of the gap on an intercept and Near gives the difference, with GUID-clustered standard errors and t-based inference. Means omit missing hotel attributes; each search needs at least one nonmissing attribute in each rank group for that variable. This describes ranking composition and does not identify the algorithm or a causal effect.

Each figure has a separate function and is saved as PNG under `results/figures/`, using Matplotlib's default colors:

1. Figure 1 has four PNGs. `figure_01a_days_distribution` counts searches in one-day bins, `figure_01b_position_counts` counts listings by position, and `figure_01c_hotels_per_search` shows hotels per search. The exploratory `figure_01d_searches_with_clicks` overlays the number of searches with at least one hotel click on the same daily histogram as 1a. Day zero counts searches for same-day check-in.
2. Click rates at positions 1–25 for Near searches (0–7 days) and Far searches (8+ days), with 95% GUID-clustered confidence intervals. Each group and position uses its represented GUIDs, an intercept-only cluster variance with G/(G−1) correction, and t(G−1) critical values. Displayed bounds are clipped to [0, 1].
3. Position curves by travel window: raw rates and rates divided by that window's position-1 rate. The normalization is descriptive, can be noisy, and is undefined if the position-1 rate is zero or unavailable. It is not an adjusted estimate of a position effect.
4. A position-band × travel-window heatmap with click rates and listing counts. Color intensity uses Matplotlib's default colormap.
5. Searches by market and Near/Far shares within each market. Each search is counted once, regardless of its number of hotels. The percentage denominator is the number of searches in that market. The supporting CSV also reports each market's share of all analysis searches.

Aggregate figure data are saved with the descriptive tables. Click rates in CSVs are fractions; figures show percentages. No row-level observations or identifiers are exported to `results/`.

## Robustness checks

Run `python3 code/04_robustness_checks.py` from the repository root after data preparation.

- `results/tables/regressions/robustness_checks.csv` compares the full-sample M5 estimate with October 2009 check-ins, searches containing all 25 positions, and each of the four markets. Each row estimates Top5 × Near with search and hotel fixed effects, log price, and Top5 interactions with market and check-in month wherever these vary. Sample restrictions precede recursive singleton removal. Estimates and GUID-clustered confidence intervals are in percentage points.
- `results/tables/regressions/market_joint_test.csv` reports the pooled M5 model's Wald F-test after adding Top5 × Near × market. The three market differences relative to Budapest are jointly tested against zero. Price and month slopes follow the pooled specification. The separate market fits allow those slopes to differ by market.
- `results/tables/descriptive/near_far_clicks_by_search.csv` uses the descriptive sample before singleton removal. The share of searches with any click includes every search. The average fraction of clicked hotels in the top five gives each search with a click equal weight. Both measures are reported as fractions.
