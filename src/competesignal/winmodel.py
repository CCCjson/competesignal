"""Stage 6: how the price position of a coverage line relates to binding."""

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from competesignal.benchmark import BenchmarkResult, effect_table, internal_medians, look_up
from competesignal.config import Config
from competesignal.manifest import update_manifest
from competesignal.master import Master

# The first level of each control is the base of its dummy variables.
LEVELS = {
    "country": ["AU", "HK", "MY"],
    "product_line": [
        "Property / Fire",
        "Workmen's Compensation",
        "Public Liability",
        "Business Interruption",
        "Burglary",
    ],
    "industry_label": [
        "Construction",
        "Financial Services",
        "Food & Beverage Service",
        "Food Manufacturing",
        "Healthcare Services",
        "IT & Software Services",
        "Logistics & Transport",
        "Retail Trade",
    ],
    "channel": ["Web Self-Serve", "Mobile App", "Broker-Assisted"],
    "sme_size_band": ["Micro", "Small", "Medium"],
    "renewal_flag": ["New Business", "Renewal"],
}
CONTROLS = [*LEVELS, "number_of_coverages"]
TREE_ONLY = [
    "coverage_limit",
    "deductible",
    "loading_pct",
    "discount_pct",
    "commission_pct",
    "claims_count_prior_3yrs",
    "loss_ratio_pct_prior",
    "client_tenure_years",
    "lead_source",
    "payment_term",
    "discount_scheme",
]
# Known only after the outcome, so never a feature.
OUTCOME_COLUMNS = {"status", "days_in_funnel", "policy_number", "quote_status_overall", "bound"}
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "controls only": (),
    "controls + internal price": ("internal",),
    "controls + document price": ("document",),
    "controls + both prices": ("internal", "document"),
}
KNOT_GRID = np.arange(-15, 16) / 100
FOLDS = 5
CALIBRATION_BINS = 10


def price_column(reference: str) -> str:
    return f"relative_price_{reference}"


def relative_price(net_premium: pd.Series, reference: np.ndarray) -> np.ndarray:
    """Log ratio of our net premium to the reference. Zero means priced at the reference."""
    return np.log(net_premium.to_numpy() / reference)


def model_lines(master: Master) -> pd.DataFrame:
    """Coverage lines with fixed category levels, so that every fold has the same columns."""
    lines = master.lines()
    for name, levels in LEVELS.items():
        if unknown := set(lines[name]) - set(levels):
            raise ValueError(f"Unexpected {name}: {sorted(unknown)}")
        lines[name] = pd.Categorical(lines[name], categories=levels)
    lines["discount_scheme"] = lines["discount_scheme"].fillna("None")
    for name in ("lead_source", "payment_term", "discount_scheme"):
        lines[name] = lines[name].astype("category")
    return lines


def assign_folds(quote_ids: pd.Series, seed: int) -> np.ndarray:
    """Fold number per line. All lines of a quote share a fold."""
    folds = np.empty(len(quote_ids), dtype=int)
    splits = GroupKFold(FOLDS, shuffle=True, random_state=seed).split(quote_ids, groups=quote_ids)
    for fold, (_, test) in enumerate(splits):
        folds[test] = fold
    return folds


def design(
    lines: pd.DataFrame, references: tuple[str, ...], knots: dict[str, dict[str, float]]
) -> pd.DataFrame:
    """Columns of the logistic model: controls, then hinge terms for each reference."""
    dummies = pd.get_dummies(lines[list(LEVELS)], drop_first=True, dtype=float)
    columns = {"const": np.ones(len(lines))}
    columns |= {name: dummies[name].to_numpy() for name in dummies}
    columns["number_of_coverages"] = lines["number_of_coverages"].to_numpy(float)
    for reference in references:
        knot = lines["country"].astype(str).map(knots[reference]).to_numpy(float)
        gap = lines[price_column(reference)].to_numpy() - knot
        above = np.maximum(0, gap)
        columns[f"below_{reference}"] = np.minimum(0, gap)
        columns[f"above_{reference}"] = above
        for name in ("sme_size_band", "channel"):
            for level in LEVELS[name][1:]:
                group = columns[f"{name}_{level}"]
                columns[f"above_{reference}:{name}_{level}"] = above * group
    return pd.DataFrame(columns, index=lines.index)


def choose_knots(train: pd.DataFrame, reference: str) -> dict[str, float]:
    """Per country, the knot with the highest likelihood on the training lines."""
    knots = {}
    for country, lines in train.groupby("country", observed=True):
        best, start = None, None
        for knot in KNOT_GRID:
            terms = design(lines, (reference,), {reference: {country: knot}})
            # Within one country the country dummies duplicate the constant.
            terms = terms.loc[:, ~terms.columns.str.startswith("country_")]
            fit = sm.Logit(lines["bound"], terms).fit(start_params=start, disp=0)
            start = fit.params
            if best is None or fit.llf > best:
                best, knots[str(country)] = fit.llf, float(knot)
    return knots


@dataclass(frozen=True)
class LogisticModel:
    references: tuple[str, ...]
    knots: dict[str, dict[str, float]]
    coefficients: pd.Series

    @classmethod
    def fit(
        cls, train: pd.DataFrame, references: tuple[str, ...], knots: dict[str, dict[str, float]]
    ) -> "LogisticModel":
        result = sm.Logit(train["bound"], design(train, references, knots)).fit(disp=0)
        return cls(references, knots, result.params)

    def predict(self, lines: pd.DataFrame) -> np.ndarray:
        score = design(lines, self.references, self.knots) @ self.coefficients
        return (1 / (1 + np.exp(-score))).to_numpy()


def tree_features(references: tuple[str, ...]) -> list[str]:
    return CONTROLS + TREE_ONLY + [price_column(reference) for reference in references]


def _predict_trees(
    train: pd.DataFrame, test: pd.DataFrame, references: tuple[str, ...], seed: int
) -> np.ndarray:
    features = tree_features(references)
    # Early stopping is off because its internal split would not respect quotes.
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=150,
        max_leaf_nodes=15,
        min_samples_leaf=100,
        early_stopping=False,
        categorical_features="from_dtype",
        random_state=seed,
    )
    return model.fit(train[features], train["bound"]).predict_proba(test[features])[:, 1]


@dataclass(frozen=True)
class WinResult:
    """predictions are out of fold, one row per line.

    fold_models[f] was trained without fold f, so it can score a changed price for the lines of
    fold f without having seen their outcome.
    """

    predictions: pd.DataFrame
    fold_models: dict[int, LogisticModel]
    tables: dict[str, pd.DataFrame]


def at_least_one(probabilities: pd.Series, quote_ids: pd.Series) -> pd.Series:
    """Per quote, the probability that at least one line binds."""
    return 1 - (1 - probabilities).groupby(quote_ids).prod()


def cross_validate(
    lines: pd.DataFrame, seed: int
) -> tuple[dict[tuple[str, str], np.ndarray], dict[int, LogisticModel], list[dict]]:
    """Out-of-fold predictions per (model, feature set), the document-price models and knots."""
    predictions = {
        (kind, name): np.empty(len(lines))
        for kind in ("logistic", "trees")
        for name in FEATURE_SETS
    }
    fold_models, knot_rows = {}, []
    for fold in range(FOLDS):
        held = (lines["fold"] == fold).to_numpy()
        medians = internal_medians(lines[~held])
        scored = lines.assign(
            relative_price_internal=relative_price(lines["net_premium"], look_up(medians, lines))
        )
        train, test = scored[~held], scored[held]
        knots = {
            reference: choose_knots(train, reference) for reference in ("internal", "document")
        }
        knot_rows += _knot_rows(f"fold {fold}", knots)
        for name, references in FEATURE_SETS.items():
            model = LogisticModel.fit(train, references, knots)
            predictions["logistic", name][held] = model.predict(test)
            predictions["trees", name][held] = _predict_trees(train, test, references, seed)
            if references == ("document",):
                fold_models[fold] = model
    return predictions, fold_models, knot_rows


def _knot_rows(sample: str, knots: dict[str, dict[str, float]]) -> list[dict]:
    return [
        {"fitted_on": sample, "reference": reference, "country": country, "knot_log": knot}
        for reference, by_country in knots.items()
        for country, knot in by_country.items()
    ]


def _metrics_table(bound: pd.Series, predictions: dict[tuple[str, str], np.ndarray]):
    return pd.DataFrame(
        {
            "model": kind,
            "features": name,
            "lines": len(bound),
            "bound_lines": bound.sum(),
            "auc": roc_auc_score(bound, values),
            "log_loss": log_loss(bound, values),
            "brier": brier_score_loss(bound, values),
        }
        for (kind, name), values in predictions.items()
    )


def _calibration_table(bound: pd.Series, predictions: dict[tuple[str, str], np.ndarray]):
    tables = []
    for (kind, name), values in predictions.items():
        frame = pd.DataFrame({"predicted": values, "bound": bound.to_numpy()})
        bins = pd.qcut(frame["predicted"], CALIBRATION_BINS, labels=False, duplicates="drop") + 1
        table = frame.groupby(bins.rename("bin")).agg(
            lines=("bound", "size"),
            predicted_bound_lines=("predicted", "sum"),
            observed_bound_lines=("bound", "sum"),
            predicted_rate=("predicted", "mean"),
            observed_rate=("bound", "mean"),
        )
        tables.append(table.reset_index().assign(model=kind, features=name))
    return pd.concat(tables, ignore_index=True)


def _rollup_table(lines: pd.DataFrame, predictions: dict[tuple[str, str], np.ndarray]):
    """Predicted against observed quotes with at least one bound line."""
    by_quote = lines.groupby("quote_id")
    observed = by_quote["bound"].max()
    coverages = by_quote["number_of_coverages"].first().astype(str)
    tables = []
    for (kind, name), values in predictions.items():
        predicted = at_least_one(pd.Series(values, index=lines.index), lines["quote_id"])
        quotes = pd.DataFrame({"predicted": predicted, "observed": observed})
        for groups in (pd.Series("all", index=quotes.index), coverages):
            table = quotes.groupby(groups.rename("number_of_coverages")).agg(
                quotes=("observed", "size"),
                predicted_converted_quotes=("predicted", "sum"),
                observed_converted_quotes=("observed", "sum"),
            )
            table["predicted_rate"] = table["predicted_converted_quotes"] / table["quotes"]
            table["observed_rate"] = table["observed_converted_quotes"] / table["quotes"]
            tables.append(table.reset_index().assign(model=kind, features=name))
    return pd.concat(tables, ignore_index=True)


def loadings_table(lines: pd.DataFrame) -> pd.DataFrame:
    """How much more we charge by size and channel for the same cell."""
    frame = lines.assign(
        log_premium=np.log(lines["net_premium"]),
        cell=lines["country"].astype(str)
        + "|"
        + lines["product_line"].astype(str)
        + "|"
        + lines["industry_label"].astype(str),
    )
    fit = smf.ols("log_premium ~ C(cell) + C(sme_size_band) + C(channel)", frame).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(frame["quote_id"])[0]}
    )
    tables = []
    for name in ("sme_size_band", "channel"):
        base, *others = LEVELS[name]
        counts = frame[name].value_counts()
        table = effect_table(fit, {f"C({name})[T.{level}]": level for level in others})
        tables.append(
            table.assign(
                dimension=name,
                base=base,
                lines_in_group=table["group"].map(counts),
                lines_in_base=counts[base],
            )
        )
    return pd.concat(tables, ignore_index=True)


def additive_size_table(lines: pd.DataFrame) -> pd.DataFrame:
    """Our size loading in the same model form as the size test on competitor offers."""
    frame = lines.assign(log_premium=np.log(lines["net_premium"]))
    fit = smf.ols(
        "log_premium ~ C(country) + C(product_line) + C(industry_label) + C(sme_size_band)", frame
    ).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(frame["quote_id"])[0]})
    base, *others = LEVELS["sme_size_band"]
    terms = {f"C(sme_size_band)[T.{level}]": level for level in others}
    return effect_table(fit, terms).assign(base=base, rows_in_fit=len(frame))


def _clustered_fit(lines: pd.DataFrame, reference: str, knots: dict[str, dict[str, float]]):
    return sm.Logit(lines["bound"], design(lines, (reference,), knots)).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(lines["quote_id"])[0]}
    )


def _slope(fit, weights: dict[str, float]) -> dict[str, float]:
    """A weighted sum of coefficients, as the change in log odds for a 10% higher price."""
    vector = pd.Series(weights).reindex(fit.params.index, fill_value=0.0)
    test = fit.t_test(vector.to_numpy())
    low, high = test.conf_int()[0]
    step = np.log(1.1)
    return {
        "log_odds_per_10pct": test.effect[0] * step,
        "ci_low": low * step,
        "ci_high": high * step,
        "p_value": float(test.pvalue),
    }


def _robustness_table(lines: pd.DataFrame, knots: dict[str, dict[str, float]]) -> pd.DataFrame:
    """The price slopes under other definitions of a line that did not bind."""
    samples = {
        "Bound vs all other statuses (main)": lines,
        "Bound vs Lapsed and Quoted": lines[lines["status"] != "Submitted"],
        "Bound vs Lapsed": lines[lines["status"].isin(["Bound", "Lapsed"])],
    }
    rows = []
    for reference in ("document", "internal"):
        for name, sample in samples.items():
            fit = _clustered_fit(sample, reference, knots)
            above = f"above_{reference}"
            # The slope above the knot differs by group, so it is averaged over one fixed mix.
            mix = {above: 1.0}
            for term in fit.params.index:
                if term.startswith(f"{above}:"):
                    column, level = term.removeprefix(f"{above}:").rsplit("_", 1)
                    mix[term] = (lines[column] == level).mean()
            for part, weights in (("below knot", {f"below_{reference}": 1.0}), ("above knot", mix)):
                rows.append(
                    {
                        "reference": reference,
                        "sample": name,
                        "price_range": part,
                        "lines": len(sample),
                        "bound_lines": sample["bound"].sum(),
                        **_slope(fit, weights),
                    }
                )
    return pd.DataFrame(rows)


def _group_slopes(lines: pd.DataFrame, knots: dict[str, dict[str, float]]) -> pd.DataFrame:
    """The slope above the knot for each size band and channel."""
    fit = _clustered_fit(lines, "document", knots)
    knot = lines["country"].astype(str).map(knots["document"]).astype(float)
    above = lines[price_column("document")] > knot
    rows = []
    for channel in LEVELS["channel"]:
        for size in LEVELS["sme_size_band"]:
            weights = {
                "above_document": 1.0,
                f"above_document:sme_size_band_{size}": 1.0,
                f"above_document:channel_{channel}": 1.0,
            }
            members = (lines["channel"] == channel) & (lines["sme_size_band"] == size)
            present = {term: weight for term, weight in weights.items() if term in fit.params}
            rows.append(
                {
                    "channel": channel,
                    "sme_size_band": size,
                    "lines": members.sum(),
                    "lines_above_knot": (members & above).sum(),
                    **_slope(fit, present),
                }
            )
    return pd.DataFrame(rows)


def _record_folds(config: Config, lines: pd.DataFrame) -> None:
    folder = config.paths.outputs / "winmodel"
    folder.mkdir(parents=True, exist_ok=True)
    assignment = lines[["quote_id", "fold"]].drop_duplicates().sort_values("quote_id")
    text = assignment.to_csv(index=False)
    (folder / "fold_assignment.csv").write_text(text, encoding="utf-8")
    update_manifest(
        config,
        winmodel={
            "seed": config.seed,
            "folds": FOLDS,
            "grouped_by": "quote_id",
            "fold_assignment_sha256": hashlib.sha256(text.encode()).hexdigest(),
        },
    )


def run(config: Config, master: Master, market: BenchmarkResult) -> WinResult:
    """Cross-validate all feature sets, then fit once on all lines to report price slopes."""
    lines = model_lines(master)
    lines["fold"] = assign_folds(lines["quote_id"], config.seed)
    document = market.reference.set_index(["country", "product_line", "industry_label"])[
        "reference_premium"
    ]
    lines["relative_price_document"] = relative_price(
        lines["net_premium"], look_up(document, lines)
    )
    _record_folds(config, lines)

    predictions, fold_models, knot_rows = cross_validate(lines, config.seed)

    # Slopes describe the whole data set, so here the internal medians may use every line.
    lines["relative_price_internal"] = relative_price(
        lines["net_premium"], look_up(market.internal_reference, lines)
    )
    knots = {reference: choose_knots(lines, reference) for reference in ("internal", "document")}
    out_of_fold = lines[["coverage_id", "quote_id", "fold", "bound"]].copy()
    for (kind, name), values in predictions.items():
        out_of_fold[f"{kind}: {name}"] = values
    return WinResult(
        predictions=out_of_fold,
        fold_models=fold_models,
        tables={
            "win_model_metrics": _metrics_table(lines["bound"], predictions),
            "win_model_calibration": _calibration_table(lines["bound"], predictions),
            "win_model_quote_rollup": _rollup_table(lines, predictions),
            "win_model_knots": pd.DataFrame(knot_rows + _knot_rows("all lines", knots)),
            "win_model_robustness": _robustness_table(lines, knots),
            "win_model_group_slopes": _group_slopes(lines, knots),
            "our_price_loadings": loadings_table(lines),
            "our_size_loading_competitor_form": additive_size_table(lines),
        },
    )
