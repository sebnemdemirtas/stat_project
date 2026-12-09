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

This is the cleaned dataset for subsequent work, before the final analysis sample is selected. Travel-date, positive-price, valid-position, and minimum/complete-page sample rules have not yet been applied.
