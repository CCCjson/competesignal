"""Stage 5: a market reference premium from competitor documents, and an internal one."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import kruskal
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

from competesignal.config import Config
from competesignal.ingest import DataError
from competesignal.master import Master
from competesignal.normalise import from_template

CELL = ["country", "product_line", "industry_label"]
PENALTIES = np.logspace(-2, 2, 17)
FOLDS = 5
WEAK_SUPPORT_BELOW = 3
MIN_OFFERS_PER_INSURER = 5


@dataclass(frozen=True)
class BenchmarkResult:
    """reference has one row per cell. internal_reference uses all our lines, for tables only."""

    reference: pd.DataFrame
    internal_reference: pd.Series
    tables: dict[str, pd.DataFrame]


def internal_medians(lines: pd.DataFrame) -> pd.Series:
    """Our own median net premium per cell. In cross-validation pass training lines only."""
    return lines.groupby(CELL, observed=True)["net_premium"].median()


def look_up(reference: pd.Series, frame: pd.DataFrame) -> np.ndarray:
    """The reference premium of each row's cell, failing loudly if a cell has none."""
    values = reference.reindex(pd.MultiIndex.from_frame(frame[CELL].astype(str))).to_numpy()
    if np.isnan(values).any():
        raise DataError(f"{np.isnan(values).sum()} rows have no reference premium")
    return values


def fit_market(offers: pd.DataFrame) -> Pipeline:
    """Ridge on log premium. The penalty is chosen with all rows of an insured in one fold."""
    search = GridSearchCV(
        make_pipeline(OneHotEncoder(handle_unknown="ignore"), Ridge()),
        {"ridge__alpha": PENALTIES},
        cv=GroupKFold(FOLDS),
        scoring="neg_mean_squared_error",
    )
    search.fit(offers[CELL], np.log(offers["premium"]), groups=offers["insured"])
    return search.best_estimator_


def out_of_fold(offers: pd.DataFrame) -> pd.DataFrame:
    """Predictions for each row from models that never saw its insured, with the baseline."""
    predicted = pd.DataFrame(index=offers.index, columns=["model", "baseline"], dtype=float)
    for train, test in GroupKFold(FOLDS).split(offers, groups=offers["insured"]):
        known, held = offers.iloc[train], offers.iloc[test]
        medians = known.groupby(CELL[:2])["premium"].median()
        baseline = medians.reindex(pd.MultiIndex.from_frame(held[CELL[:2]])).to_numpy()
        predicted.iloc[test, 0] = np.exp(fit_market(known).predict(held[CELL]))
        predicted.iloc[test, 1] = baseline
    return predicted


def _accuracy_table(offers: pd.DataFrame, predicted: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, label in (
        ("model", "ridge on country, product and industry"),
        ("baseline", "country x product median"),
    ):
        error = (predicted[name] / offers["premium"] - 1).abs().dropna()
        rows.append({"predictor": label, "offers": len(error), "out_of_fold_mape": error.mean()})
    return pd.DataFrame(rows)


def _size_table(offers: pd.DataFrame) -> pd.DataFrame:
    """Do competitor prices depend on the insured's size? Errors are clustered by insured."""
    matched = offers[offers["sme_size_band"].notna()].assign(
        log_premium=lambda d: np.log(d.premium)
    )
    if matched["sme_size_band"].nunique() < 3:
        raise DataError("The size test needs matched offers in all three size bands")
    fit = smf.ols(
        "log_premium ~ C(country) + C(product_line) + C(industry_label)"
        " + C(sme_size_band, Treatment('Micro'))",
        matched,
    ).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(matched["insured"])[0]})
    return effect_table(
        fit, {f"C(sme_size_band, Treatment('Micro'))[T.{s}]": s for s in ("Small", "Medium")}
    ).assign(
        base="Micro",
        rows_in_group=lambda d: d["group"].map(matched["sme_size_band"].value_counts()),
        rows_in_base=(matched["sme_size_band"] == "Micro").sum(),
        rows_in_fit=len(matched),
    )


def effect_table(fit, terms: dict[str, str]) -> pd.DataFrame:
    """Log-scale coefficients as percentage-style effects with 95% intervals."""
    interval = np.exp(fit.conf_int()) - 1
    return pd.DataFrame(
        {
            "group": label,
            "effect": np.exp(fit.params[term]) - 1,
            "ci_low": interval.loc[term, 0],
            "ci_high": interval.loc[term, 1],
            "p_value": fit.pvalues[term],
        }
        for term, label in terms.items()
    )


def _insurer_table(offers: pd.DataFrame, predicted: pd.DataFrame) -> pd.DataFrame:
    """Do insurers differ after the model? A test per country, deliberately without a ranking.

    Sections of one document share an insurer and an insured, so the test is repeated on
    document means, where each observation is one independent quote document.
    """
    residuals = offers[["country", "insurer", "doc_id"]].assign(
        residual=np.log(offers["premium"] / predicted["model"])
    )
    means = residuals.groupby(["country", "insurer", "doc_id"], as_index=False)["residual"].mean()
    rows = []
    for unit, frame in (("offer", residuals), ("document", means)):
        for country, group in frame.groupby("country"):
            samples = [
                values.to_numpy()
                for _, values in group.groupby("insurer")["residual"]
                if len(values) >= MIN_OFFERS_PER_INSURER
            ]
            if len(samples) < 2:
                continue
            statistic, p_value = kruskal(*samples)
            rows.append(
                {
                    "country": country,
                    "unit": unit,
                    "insurers_tested": len(samples),
                    "observations": sum(map(len, samples)),
                    "smallest_insurer_sample": min(map(len, samples)),
                    "kruskal_wallis_h": statistic,
                    "p_value": p_value,
                }
            )
    return pd.DataFrame(rows)


def _reference_table(model: Pipeline, offers: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    cells = lines[CELL].drop_duplicates().sort_values(CELL).reset_index(drop=True)
    support = offers.groupby(CELL).size().rename("support_rows").reset_index()
    reference = cells.merge(support, on=CELL, how="left", validate="one_to_one")
    reference["support_rows"] = reference["support_rows"].fillna(0).astype(int)
    reference["weakly_supported"] = reference["support_rows"] < WEAK_SUPPORT_BELOW
    reference["reference_premium"] = np.exp(model.predict(reference[CELL]))
    return reference


def _basis_table(eligible: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    """Competitor premium over our median in the same cell, against our net and gross premium."""
    ours = lines.groupby(CELL)[["net_premium", "quoted_premium"]].median().reset_index()
    joined = eligible.merge(ours, on=CELL, how="left", validate="many_to_one")
    primary = joined["premium_set"] == "primary"
    subsets = {
        "template rows": from_template(joined),
        "primary set": primary,
        "primary plus tax basis not stated": primary | (joined["premium_set"] == "sensitivity"),
    }
    rows = []
    for name, mask in subsets.items():
        for country, group in joined[mask].groupby("country"):
            rows.append(
                {
                    "offers_used": name,
                    "country": country,
                    "offers": len(group),
                    "median_ratio_to_our_net": (group["premium"] / group["net_premium"]).median(),
                    "median_ratio_to_our_gross": (
                        group["premium"] / group["quoted_premium"]
                    ).median(),
                }
            )
    return pd.DataFrame(rows)


def _sensitivity_table(reference: pd.DataFrame, wider: pd.DataFrame) -> pd.DataFrame:
    """How far the reference moves when offers with an unstated tax basis are added."""
    change = (wider["reference_premium"] / reference["reference_premium"] - 1).groupby(
        reference["country"]
    )
    added = (wider["support_rows"] - reference["support_rows"]).groupby(reference["country"]).sum()
    return pd.DataFrame(
        {
            "cells": change.size(),
            "offers_added": added,
            "median_reference_change": change.median(),
            "largest_absolute_change": change.agg(lambda values: values.abs().max()),
        }
    ).reset_index()


def _coverage_table(offers: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    eligible = offers["benchmark_eligible"]
    primary = eligible & (offers["premium_set"] == "primary")
    template = from_template(offers)
    counts = {
        "competitor offers": (len(offers), len(offers)),
        "eligible for the benchmark": (eligible.sum(), len(offers)),
        "primary set": (primary.sum(), len(offers)),
        "template rows in the primary set": ((primary & template).sum(), template.sum()),
        "tax basis not stated": ((offers["premium_set"] == "sensitivity").sum(), len(offers)),
        **{
            f"insured match: {status}": ((offers["match_status"] == status).sum(), len(offers))
            for status in ("unique", "industry_conflict", "unmatched")
        },
        "insured matched but size band ambiguous": (
            offers["size_band_ambiguous"].sum(),
            len(offers),
        ),
        "cells with weak support": (reference["weakly_supported"].sum(), len(reference)),
        "cells with no support": ((reference["support_rows"] == 0).sum(), len(reference)),
    }
    return pd.DataFrame(
        [{"quantity": name, "count": n, "out_of": total} for name, (n, total) in counts.items()]
    )


def run(config: Config, offers: pd.DataFrame, master: Master) -> BenchmarkResult:
    """Fit the market price model on the primary set and compute every reported check."""
    lines = master.lines()
    eligible = offers[offers["benchmark_eligible"]].reset_index(drop=True)
    primary = eligible[eligible["premium_set"] == "primary"].reset_index(drop=True)
    wider = eligible[eligible["premium_set"] != "not_comparable"].reset_index(drop=True)
    if primary["insured"].nunique() < 2 * FOLDS:
        raise DataError("Too few competitor offers to fit a market price model")

    predicted = out_of_fold(primary)
    model = fit_market(primary)
    reference = _reference_table(model, primary, lines)
    wider_reference = _reference_table(fit_market(wider), wider, lines)
    accuracy = _accuracy_table(primary, predicted)
    accuracy["ridge_penalty"] = [model["ridge"].alpha, None]
    return BenchmarkResult(
        reference=reference,
        internal_reference=internal_medians(lines),
        tables={
            "market_reference": reference,
            "market_offer_counts": _coverage_table(offers, reference),
            "market_model_accuracy": accuracy,
            "market_size_test": _size_table(primary),
            "market_insurer_test": _insurer_table(primary, predicted),
            "market_tax_basis": _basis_table(eligible, lines),
            "market_reference_sensitivity": _sensitivity_table(reference, wider_reference),
        },
    )
