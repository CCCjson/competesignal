"""Stage 7: segments, the review queue and repricing scenarios.

Everything here is an association in observational data. Scenario figures are modelled
hypotheses to be tested in a pilot, not results.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from competesignal.benchmark import CELL, BenchmarkResult, look_up
from competesignal.config import Config
from competesignal.master import Master
from competesignal.winmodel import (
    WinResult,
    at_least_one,
    model_lines,
    price_column,
    relative_price,
)

REFERENCES = ("document", "internal")
BAND_EDGES = [-1.0, -0.2, -0.1, 0.0, 0.1, 0.2, np.inf]
BAND_LABELS = [
    "20% or more below",
    "10% to 20% below",
    "0% to 10% below",
    "0% to 10% above",
    "10% to 20% above",
    "more than 20% above",
]
THRESHOLDS = (0.05, 0.10, 0.15)
HYPOTHESIS = "modelled hypothesis for a pilot, not a result"


@dataclass(frozen=True)
class SimulationResult:
    tables: dict[str, pd.DataFrame]


def premium_gap(lines: pd.DataFrame, reference: str) -> pd.Series:
    """How far a line is above its reference, as a fraction of the reference.

    Rounded, because a line exactly at a threshold must not count as over it.
    """
    return (np.exp(lines[price_column(reference)]) - 1).round(9)


def bind_rates(lines: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    table = lines.groupby(by, observed=True)["bound"].agg(lines="size", bound_lines="sum")
    return table.assign(bind_rate=table["bound_lines"] / table["lines"]).reset_index()


def headline_table(lines: pd.DataFrame) -> pd.DataFrame:
    quotes = lines.groupby("quote_id")["bound"].max()
    rows = [
        ("quotes with at least one bound line", quotes.sum(), len(quotes)),
        ("coverage lines bound", lines["bound"].sum(), len(lines)),
    ]
    table = pd.DataFrame(rows, columns=["measure", "numerator", "denominator"])
    return table.assign(rate=table["numerator"] / table["denominator"])


def premium_table(lines: pd.DataFrame) -> pd.DataFrame:
    """Net premium bound over net premium quoted. Currencies are never added together."""
    table = (
        lines.assign(bound_premium=lines["net_premium"] * lines["bound"])
        .groupby("currency")
        .agg(
            lines=("bound", "size"),
            bound_lines=("bound", "sum"),
            bound_net_premium=("bound_premium", "sum"),
            quoted_net_premium=("net_premium", "sum"),
        )
    )
    return table.assign(
        premium_conversion=table["bound_net_premium"] / table["quoted_net_premium"]
    ).reset_index()


def price_response_table(lines: pd.DataFrame) -> pd.DataFrame:
    tables = []
    for reference in REFERENCES:
        banded = lines.assign(
            price_band=pd.cut(premium_gap(lines, reference), BAND_EDGES, labels=BAND_LABELS)
        )
        overall = bind_rates(banded, ["price_band"]).assign(sme_size_band="all", channel="all")
        by_segment = bind_rates(banded, ["sme_size_band", "channel", "price_band"])
        tables += [table.assign(reference=reference) for table in (overall, by_segment)]
    columns = ["reference", "sme_size_band", "channel", "price_band"]
    table = pd.concat(tables, ignore_index=True)
    return table[columns + ["lines", "bound_lines", "bind_rate"]]


def segment_table(lines: pd.DataFrame) -> pd.DataFrame:
    tables = []
    for reference in REFERENCES:
        gap = premium_gap(lines, reference)
        at_or_below = gap <= 0
        table = (
            lines.assign(
                price=lines[price_column(reference)],
                above=gap > 0.10,
                low=at_or_below,
                low_bound=at_or_below & (lines["bound"] == 1),
            )
            .groupby(["channel", "sme_size_band"], observed=True)
            .agg(
                lines=("bound", "size"),
                bound_lines=("bound", "sum"),
                mean_log_price=("price", "mean"),
                lines_over_10pct_above=("above", "sum"),
                lines_at_or_below=("low", "sum"),
                bound_lines_at_or_below=("low_bound", "sum"),
            )
        )
        table["geometric_mean_relative_price"] = np.exp(table.pop("mean_log_price")) - 1
        table["share_over_10pct_above"] = table["lines_over_10pct_above"] / table["lines"]
        table["bind_rate"] = table["bound_lines"] / table["lines"]
        table["bind_rate_at_or_below"] = (
            table["bound_lines_at_or_below"] / table["lines_at_or_below"]
        )
        tables.append(table.reset_index().assign(reference=reference))
    return pd.concat(tables, ignore_index=True)


def review_queue_table(lines: pd.DataFrame) -> pd.DataFrame:
    """Lines and quotes over each threshold above the document reference.

    A quote can hold lines in well and weakly supported cells, so the two quote counts can add
    up to more than the total.

    A quote with many lines is more likely both to be flagged and to convert. Flagged quotes are
    therefore compared with unflagged quotes weighted to the same numbers of lines.
    """
    quotes = lines.groupby("quote_id")["bound"].agg(lines="size", converted="max")
    gap = premium_gap(lines, "document")
    rows = []
    for threshold in THRESHOLDS:
        flagged = lines[gap > threshold]
        others = quotes.drop(flagged["quote_id"].unique()).groupby("lines")["converted"].mean()
        subsets = {
            "all": flagged,
            "supported by 3 or more offers": flagged[~flagged["weakly_supported"]],
            "weakly supported": flagged[flagged["weakly_supported"]],
        }
        for name, group in subsets.items():
            held = quotes.loc[group["quote_id"].unique()]
            rows.append(
                {
                    "threshold": threshold,
                    "cell_support": name,
                    "quotes_flagged": group["quote_id"].nunique(),
                    "quotes_total": lines["quote_id"].nunique(),
                    "lines_flagged": len(group),
                    "lines_total": len(lines),
                    "share_of_lines": len(group) / len(lines),
                    "bound_lines": group["bound"].sum(),
                    "bind_rate": group["bound"].mean(),
                    "quotes_converted": held["converted"].sum(),
                    "quote_conversion": held["converted"].mean(),
                    "unflagged_quote_conversion_same_line_mix": held["lines"].map(others).mean(),
                }
            )
    return pd.DataFrame(rows)


def queue_overlap_table(lines: pd.DataFrame) -> pd.DataFrame:
    tables = []
    for threshold in THRESHOLDS:
        document = premium_gap(lines, "document") > threshold
        internal = premium_gap(lines, "internal") > threshold
        flag = np.select(
            [document & internal, internal, document],
            ["both", "internal only", "document only"],
            "neither",
        )
        for scope, frame in (("all", lines.assign(country="all")), ("country", lines)):
            table = bind_rates(frame.assign(flagged_by=flag), ["country", "flagged_by"])
            tables.append(table.assign(threshold=threshold, scope=scope))
    columns = ["threshold", "country", "flagged_by", "lines", "bound_lines", "bind_rate"]
    return pd.concat(tables, ignore_index=True)[columns]


def score(lines: pd.DataFrame, win: WinResult) -> pd.Series:
    """Bind probability at the prices in `lines`, from models that never saw the quote."""
    parts = [
        pd.Series(model.predict(group), index=group.index)
        for fold, model in win.fold_models.items()
        if len(group := lines[lines["fold"] == fold])
    ]
    return pd.concat(parts).reindex(lines.index)


def scenario_tables(lines: pd.DataFrame, win: WinResult) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flagged lines moved down to the reference, never below it, with all else unchanged."""
    gap = premium_gap(lines, "document")
    price = price_column("document")
    before = score(lines, win)
    quotes_before = at_least_one(before, lines["quote_id"])
    conversion, premium = [], []
    for threshold in THRESHOLDS:
        flagged = gap > threshold
        after = score(lines.assign(**{price: lines[price].mask(flagged, 0.0)}), win)
        net_after = lines["net_premium"].mask(flagged, lines["reference_premium"])
        quotes_after = at_least_one(after, lines["quote_id"])
        conversion.append(
            {
                "threshold": threshold,
                "lines_repriced": flagged.sum(),
                "quotes_repriced": lines.loc[flagged, "quote_id"].nunique(),
                "lines": len(lines),
                "modelled_bound_lines_before": before.sum(),
                "modelled_bound_lines_after": after.sum(),
                "modelled_change_in_bound_lines": after.sum() - before.sum(),
                "quotes": len(quotes_before),
                "modelled_converted_quotes_before": quotes_before.sum(),
                "modelled_converted_quotes_after": quotes_after.sum(),
                "modelled_quote_conversion_before": quotes_before.mean(),
                "modelled_quote_conversion_after": quotes_after.mean(),
                "reading": HYPOTHESIS,
            }
        )
        expected = pd.DataFrame(
            {
                "currency": lines["currency"],
                "lines": 1,
                "lines_repriced": flagged,
                "quoted_net_premium_repriced_before": lines["net_premium"].where(flagged, 0.0),
                "quoted_net_premium_repriced_after": net_after.where(flagged, 0.0),
                "expected_bound_net_premium_before": before * lines["net_premium"],
                "expected_bound_net_premium_after": after * net_after,
            }
        )
        table = expected.groupby("currency").sum().reset_index()
        table["relative_change"] = (
            table["expected_bound_net_premium_after"] / table["expected_bound_net_premium_before"]
            - 1
        )
        premium.append(table.assign(threshold=threshold, reading=HYPOTHESIS))
    return pd.DataFrame(conversion), pd.concat(premium, ignore_index=True)


def non_price_table(lines: pd.DataFrame) -> pd.DataFrame:
    """Bind rates among lines already at or below the reference."""
    tables = []
    for reference in REFERENCES:
        low = lines[premium_gap(lines, reference) <= 0]
        for dimension in ("channel", "product_line"):
            table = bind_rates(low, [dimension]).rename(columns={dimension: "group"})
            table["group"] = table["group"].astype(str)
            tables.append(table.assign(dimension=dimension, reference=reference))
    columns = ["reference", "dimension", "group", "lines", "bound_lines", "bind_rate"]
    return pd.concat(tables, ignore_index=True)[columns]


def adjusted_gap_table(lines: pd.DataFrame) -> pd.DataFrame:
    """Do the gaps of non_price_table remain after price, size, country and industry?"""
    low = lines[premium_gap(lines, "document") <= 0].assign(
        price=lambda d: d[price_column("document")],
        property_fire=lambda d: (d["product_line"] == "Property / Fire").astype(int),
    )
    fit = smf.logit(
        "bound ~ C(channel, Treatment('Web Self-Serve')) + property_fire + price"
        " + C(sme_size_band) + C(country) + C(industry_label)",
        low,
    ).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(low["quote_id"])[0]})
    terms = {
        "C(channel, Treatment('Web Self-Serve'))[T.Mobile App]": ("Mobile App", "Web Self-Serve"),
        "property_fire": ("Property / Fire", "all other products"),
    }
    interval = np.exp(fit.conf_int())
    return pd.DataFrame(
        {
            "group": group,
            "compared_with": base,
            "lines": len(low),
            "odds_ratio": np.exp(fit.params[term]),
            "ci_low": interval.loc[term, 0],
            "ci_high": interval.loc[term, 1],
            "p_value": fit.pvalues[term],
        }
        for term, (group, base) in terms.items()
    )


def priced_lines(master: Master, market: BenchmarkResult, win: WinResult) -> pd.DataFrame:
    """Every line with both relative prices, its cell support and its fold."""
    lines = model_lines(master)
    by_cell = market.reference.set_index(CELL)
    lines["reference_premium"] = look_up(by_cell["reference_premium"], lines)
    lines["weakly_supported"] = look_up(by_cell["weakly_supported"].astype(float), lines) == 1
    lines["relative_price_document"] = relative_price(
        lines["net_premium"], lines["reference_premium"].to_numpy()
    )
    lines["relative_price_internal"] = relative_price(
        lines["net_premium"], look_up(market.internal_reference, lines)
    )
    folds = win.predictions.set_index("coverage_id")["fold"]
    return lines.assign(fold=lines["coverage_id"].map(folds))


def run(
    config: Config, master: Master, market: BenchmarkResult, win: WinResult
) -> SimulationResult:
    lines = priced_lines(master, market, win)
    conversion, premium = scenario_tables(lines, win)
    return SimulationResult(
        tables={
            "headline_conversion": headline_table(lines),
            "premium_conversion_by_currency": premium_table(lines),
            "price_response": price_response_table(lines),
            "segments": segment_table(lines),
            "review_queue": review_queue_table(lines),
            "review_queue_overlap": queue_overlap_table(lines),
            "scenario_conversion": conversion,
            "scenario_premium_by_currency": premium,
            "non_price_gaps": non_price_table(lines),
            "non_price_gaps_adjusted": adjusted_gap_table(lines),
        }
    )
