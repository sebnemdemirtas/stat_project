"""Paths and constants for the Expedia data preparation."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "Expedia"
DEFAULT_INPUT = SOURCE / "Search_Trans" / "search_trans.csv"
SCHEMA = SOURCE / "CREATE IMPORT SCRIPTS.txt"
INTERIM = ROOT / "data" / "interim"
CLEANED = ROOT / "data" / "cleaned"
TABLES = ROOT / "results" / "tables"
CHUNK_SIZE = 50_000
EXAMPLE_LIMIT = 500
EXPECTED_FIELDS = 53
SEARCH = "LODG_SRCH_REQST_KEY"
HOTEL = "RESP_LODG_PROPERTY_ID"
POSITION = "RESP_PAGE_POSITION_VALUE"
KEY = [SEARCH, HOTEL]
USE_DATES = ["SRCH_BEGIN_USE_DATE", "SRCH_END_USE_DATE"]
DATES = ["SRCH_DATETM", "CLICK_THRU_DATETM", *USE_DATES]
