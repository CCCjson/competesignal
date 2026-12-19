"""Stage 4: standardise names and match competitor offers to master data."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from competesignal.config import Config
    from competesignal.master import Master

# How source_ref starts for an offer from a numbered section.
SECTION = "Section "
_ABBREVIATIONS = {"co": "company", "ltd": "limited"}
MATCH_KEY = ["country", "insured", "industry_label"]
PRIMARY_TAX_BASES = ("pre_tax", "tax_exempt")


def standardise_name(name: str | None) -> str:
    """Remove differences of spelling convention. Legal suffixes are kept."""
    text = (name or "").lower().replace("&", " and ")
    words = re.sub(r"[^\w\s]|_", "", text).split()
    return " ".join(_ABBREVIATIONS.get(word, word) for word in words)


def insured_lookup(quotes: pd.DataFrame) -> pd.DataFrame:
    """One row per country, standardised name and industry.

    Quotes of one key can carry different size bands. Picking one would invent a fact,
    so the band is left empty and the key is flagged.
    """
    keyed = quotes.assign(insured=quotes["insured_name"].map(standardise_name))
    bands = keyed.groupby(MATCH_KEY)["sme_size_band"].agg(["first", "nunique"]).reset_index()
    ambiguous = bands["nunique"] > 1
    return bands[MATCH_KEY].assign(
        sme_size_band=bands["first"].mask(ambiguous), size_band_ambiguous=ambiguous
    )


def match_offers(rows: pd.DataFrame, quotes: pd.DataFrame) -> pd.DataFrame:
    """Attach the size band and match status. The row count cannot change."""
    lookup = insured_lookup(quotes)
    offers = rows.merge(lookup, on=MATCH_KEY, how="left", validate="many_to_one", indicator="_hit")
    if len(offers) != len(rows):
        raise AssertionError(f"The insured join changed {len(rows)} rows into {len(offers)}")
    known = set(zip(lookup["country"], lookup["insured"], strict=True))
    name_known = [pair in known for pair in zip(offers["country"], offers["insured"], strict=True)]
    offers["match_status"] = np.select(
        [offers["_hit"] == "both", name_known], ["unique", "industry_conflict"], "unmatched"
    )
    offers["size_band_ambiguous"] = offers["size_band_ambiguous"].eq(True)
    return offers.drop(columns="_hit")


def from_template(offers: pd.DataFrame) -> pd.Series:
    """Only the multi-page template numbers its sections. The document type is a model's opinion."""
    return offers["source_ref"].str.startswith(SECTION)


def run(config: Config, rows: pd.DataFrame, master: Master) -> pd.DataFrame:
    """Write and return the canonical competitor table, one row per accepted offer."""
    offers = match_offers(rows, master.quotes)
    offers["benchmark_eligible"] = offers[
        ["country", "product_line", "industry_label"]
    ].notna().all(axis=1) & (offers["premium"] > 0)
    offers["premium_set"] = np.select(
        [offers["tax_basis"].isin(PRIMARY_TAX_BASES), offers["tax_basis"] == "not_stated"],
        ["primary", "sensitivity"],
        "not_comparable",
    )
    templates = from_template(offers)
    if (stray := templates & (offers["premium_set"] != "primary")).any():
        raise AssertionError(
            f"{stray.sum()} template rows are outside the primary premium set. Every template "
            "states a pre-tax premium or is from tax-free Hong Kong."
        )
    config.paths.outputs.mkdir(parents=True, exist_ok=True)
    offers.to_parquet(config.paths.outputs / "competitor_offers.parquet", index=False)
    return offers
