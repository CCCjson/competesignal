"""Load the master workbook and assert the facts the design relies on."""

from dataclasses import dataclass

import pandas as pd

from competesignal.config import Config
from competesignal.ingest import DataError

WORKBOOK = "business_package_quote_master_data.xlsx"
EXPECTED_ROWS = {"Quotes": 15_496, "Coverages": 34_010, "Risk_Locations": 25_318}
EXPECTED_BOUND_LINES = 12_992
EXPECTED_BOUND_QUOTES = 9_188


@dataclass(frozen=True)
class Master:
    quotes: pd.DataFrame
    coverages: pd.DataFrame

    def lines(self) -> pd.DataFrame:
        """Coverage lines with their quote's columns and the label `bound`."""
        overlap = set(self.quotes) & set(self.coverages) - {"quote_id"}
        if overlap:
            raise DataError(f"Columns in both sheets: {sorted(overlap)}")
        lines = self.coverages.merge(self.quotes, on="quote_id", validate="many_to_one")
        _expect("joined coverage lines", len(lines), EXPECTED_ROWS["Coverages"])
        return lines.assign(bound=(lines["status"] == "Bound").astype(int))


def _expect(what: str, found: int, expected: int) -> None:
    if found != expected:
        raise DataError(f"{what}: expected {expected}, found {found}")


def load_master(config: Config) -> Master:
    sheets = pd.read_excel(config.paths.data / WORKBOOK, sheet_name=list(EXPECTED_ROWS))
    for name, expected in EXPECTED_ROWS.items():
        _expect(f"{name} rows", len(sheets[name]), expected)
    quotes, coverages = sheets["Quotes"], sheets["Coverages"]
    if not quotes["quote_id"].is_unique or not coverages["coverage_id"].is_unique:
        raise DataError("Duplicate quote_id or coverage_id")
    bound = coverages[coverages["status"] == "Bound"]
    _expect("bound lines", len(bound), EXPECTED_BOUND_LINES)
    _expect("quotes with a bound line", bound["quote_id"].nunique(), EXPECTED_BOUND_QUOTES)
    gap = coverages["net_premium"] + coverages["tax_amount"] - coverages["quoted_premium"]
    _expect(
        "lines where net premium plus tax is not the quoted premium", (gap.abs() > 0.01).sum(), 0
    )
    codes = quotes[["hsic_code", "piam_code", "naics_code"]].notna().sum(axis=1)
    _expect("quotes without exactly one industry code", (codes != 1).sum(), 0)
    return Master(quotes, coverages)
