# Hotel Search on Expedia

This STAT 5200 project asks whether the click advantage of hotels in positions 1–5 over those in positions 6–25 differs between searches made within seven days of check-in and those made farther ahead. The [report](report/main.tex) describes the sample, models, and findings.

## Reproduce the analysis

Obtain the Expedia data through [Wharton's iWRDS Data Catalog](https://ai-analytics.wharton.upenn.edu/iwrds-data-catalog/). Place the following files from the distribution at these paths relative to the repository root. The raw data and intermediate records are kept locally.

- `data/Expedia/Search_Trans/search_trans.csv` contains the search records.
- `data/Expedia/CREATE IMPORT SCRIPTS.txt` defines the column order.

From the repository root, run the following commands in a Python 3 environment:

```sh
python3 -m pip install pandas==2.3.3 numpy scipy matplotlib statsmodels
python3 code/01_prepare_data.py
python3 code/02_descriptive_analysis.py
python3 code/03_main_models.py
python3 code/04_robustness_checks.py
```

1. Data preparation creates one row per search–hotel pair on the first page of Expedia Picks. The cleaned file is saved in `data/cleaned/` as a pickle, or as Parquet if PyArrow is installed.
2. Descriptive analysis produces the sample counts, summary tables, and PNG figures.
3. The main analysis fits models M1–M6 and generates the regression table used in the report. The common regression sample contains 530,195 listings from 21,729 searches.
4. Robustness checks repeat the analysis for October arrivals, complete results pages, and individual markets.

## Build the report

The repository includes the [figures](results/figures/) and [aggregate tables](results/tables/) needed to compile the paper. From the repository root, run `tectonic report/main.tex` with Tectonic installed. This produces `report/main.pdf` using the saved results.
