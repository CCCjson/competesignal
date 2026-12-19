import json

import numpy as np
import pandas as pd
import pytest

from competesignal import benchmark, normalise, report, simulate, winmodel
from competesignal.master import Master, load_master

RNG = np.random.default_rng(7)
TAX_BASIS = {"AU": "pre_tax", "HK": "tax_exempt", "MY": "pre_tax"}


def make_offer(**changes):
    return {
        "doc_id": "d1",
        "doc_type": "policy_schedule",
        "source_ref": "Section 1",
        "insurer": "x insurance",
        "insured": "acme trading limited",
        "country": "AU",
        "product_line": "Burglary",
        "industry_label": "Retail Trade",
        "premium": 1000.0,
        "tax_basis": "pre_tax",
        **changes,
    }


def make_quotes(*rows):
    columns = ["country", "insured_name", "industry_label", "sme_size_band"]
    return pd.DataFrame(rows, columns=columns)


def test_join_keeps_row_count_when_an_insured_has_many_quotes():
    quotes = make_quotes(*[("AU", "Acme Trading Ltd", "Retail Trade", "Small")] * 3)
    offers = normalise.match_offers(pd.DataFrame([make_offer(), make_offer()]), quotes)
    assert len(offers) == 2
    assert set(offers["sme_size_band"]) == {"Small"}
    assert set(offers["match_status"]) == {"unique"}


def test_two_size_bands_for_one_key_leave_the_band_empty_and_are_flagged():
    quotes = make_quotes(
        ("AU", "Acme Trading Ltd", "Retail Trade", "Small"),
        ("AU", "Acme Trading Limited", "Retail Trade", "Medium"),
    )
    assert len(normalise.insured_lookup(quotes)) == 1
    offer = normalise.match_offers(pd.DataFrame([make_offer()]), quotes).iloc[0]
    assert pd.isna(offer["sme_size_band"]) and offer["size_band_ambiguous"]


def test_industry_conflict_and_unknown_name_get_no_size_band():
    quotes = make_quotes(("AU", "Acme Trading Ltd", "Construction", "Small"))
    rows = [make_offer(), make_offer(insured="nobody"), make_offer(country="HK")]
    offers = normalise.match_offers(pd.DataFrame(rows), quotes)
    assert list(offers["match_status"]) == ["industry_conflict", "unmatched", "unmatched"]
    assert offers["sme_size_band"].isna().all()
    assert offers["industry_label"].iloc[0] == "Retail Trade"


def test_template_outside_the_primary_set_is_an_error(config):
    quotes = make_quotes(("AU", "Acme Trading Ltd", "Retail Trade", "Small"))
    rows = pd.DataFrame([make_offer(tax_basis="not_stated")])
    with pytest.raises(AssertionError, match="primary premium set"):
        normalise.run(config, rows, Master(quotes, pd.DataFrame()))


def test_no_outcome_column_is_a_feature():
    references = ("internal", "document")
    trees = winmodel.tree_features(references)
    lines = synthetic_lines(60)
    knots = {name: {"AU": 0.0, "HK": 0.0, "MY": 0.0} for name in references}
    logistic = list(winmodel.design(lines, references, knots))
    for outcome in ("status", "days_in_funnel", "policy_number", "quote_status_overall", "bound"):
        assert outcome in winmodel.OUTCOME_COLUMNS
        assert outcome not in trees
        assert not any(outcome in column for column in logistic)


def synthetic_lines(count):
    """Lines whose bind rate is flat below the reference and falls above it."""
    choose = {
        name: RNG.choice(levels, count)
        for name, levels in winmodel.LEVELS.items()
        if name != "renewal_flag"
    }
    price = RNG.uniform(-0.3, 0.3, count)
    score = -0.2 - 8 * np.maximum(0, price - 0.05)
    lines = pd.DataFrame(
        {
            **choose,
            "renewal_flag": RNG.choice(winmodel.LEVELS["renewal_flag"], count),
            "quote_id": [f"Q{i // 3}" for i in range(count)],
            "number_of_coverages": 1 + np.arange(count) // 3 % 5,
            "relative_price_internal": price,
            "relative_price_document": price,
            "bound": (RNG.random(count) < 1 / (1 + np.exp(-score))).astype(int),
        }
    )
    for name, levels in winmodel.LEVELS.items():
        lines[name] = pd.Categorical(lines[name], categories=levels)
    return lines


def test_folds_never_split_a_quote_and_are_reproducible():
    quote_ids = pd.Series([f"Q{i // 3}" for i in range(300)])
    folds = winmodel.assign_folds(quote_ids, seed=1)
    assert pd.Series(folds).groupby(quote_ids).nunique().max() == 1
    assert set(folds) == set(range(winmodel.FOLDS))
    assert (folds == winmodel.assign_folds(quote_ids, seed=1)).all()


def test_internal_medians_of_a_fold_ignore_its_own_prices(monkeypatch):
    """Changing the held-out premiums must not move the medians a fold is scored with."""
    seen = []
    original = winmodel.internal_medians
    monkeypatch.setattr(
        winmodel, "internal_medians", lambda lines: seen.append(lines) or original(lines)
    )
    monkeypatch.setattr(winmodel, "choose_knots", lambda *_: {"AU": 0.0, "HK": 0.0, "MY": 0.0})
    monkeypatch.setattr(winmodel, "_predict_trees", lambda train, test, *_: np.zeros(len(test)))
    lines = synthetic_lines(6000).assign(net_premium=lambda d: 1000 * np.exp(RNG.normal(size=6000)))
    lines["fold"] = winmodel.assign_folds(lines["quote_id"], seed=1)
    winmodel.cross_validate(lines, seed=1)
    assert len(seen) == winmodel.FOLDS
    for fold, train in enumerate(seen):
        assert fold not in set(train["fold"])


def test_knot_is_recovered_per_country():
    knots = winmodel.choose_knots(synthetic_lines(20_000), "document")
    assert set(knots) == {"AU", "HK", "MY"}
    assert all(abs(knot - 0.05) <= 0.04 for knot in knots.values())


def test_quote_probability_combines_its_lines():
    combined = winmodel.at_least_one(pd.Series([0.5, 0.5, 0.2]), pd.Series(["a", "a", "b"]))
    assert combined.to_dict() == pytest.approx({"a": 0.75, "b": 0.2})


def test_scenario_lowers_flagged_lines_to_the_reference_and_no_further():
    lines = synthetic_lines(3000).assign(currency="AUD", reference_premium=1000.0)
    lines["net_premium"] = 1000 * np.exp(lines["relative_price_document"])
    lines["fold"] = winmodel.assign_folds(lines["quote_id"], seed=1)
    knots = {"document": {"AU": 0.05, "HK": 0.05, "MY": 0.05}}
    model = winmodel.LogisticModel.fit(lines, ("document",), knots)
    win = winmodel.WinResult(pd.DataFrame(), {fold: model for fold in range(5)}, {})
    conversion, premium = simulate.scenario_tables(lines, win)
    flagged = lines["net_premium"] > 1100
    ten = premium[premium["threshold"] == 0.10].iloc[0]
    assert ten["lines_repriced"] == flagged.sum()
    assert ten["quoted_net_premium_repriced_after"] == pytest.approx(1000 * flagged.sum())
    assert (conversion["modelled_change_in_bound_lines"] > 0).all()
    assert conversion["reading"].str.contains("hypothesis").all()


def test_premium_conversion_is_per_currency():
    lines = pd.DataFrame(
        {"currency": ["AUD", "AUD", "HKD"], "net_premium": [100.0, 300.0, 50.0], "bound": [1, 0, 1]}
    )
    table = simulate.premium_table(lines).set_index("currency")["premium_conversion"]
    assert table.to_dict() == {"AUD": 0.25, "HKD": 1.0}


def ledger_row(key, phase, outcome="ok", cost=1.0, at="2026-01-01"):
    tokens = None if cost is None else 10
    return {
        "cache_key": key,
        "at": at,
        "phase": phase,
        "vendor": "openai",
        "model": "m",
        "outcome": outcome,
        **dict.fromkeys(report.TOKENS, tokens),
        "cost_usd": cost,
    }


@pytest.fixture
def ledger(tmp_path):
    rows = [
        ledger_row("shared", "bakeoff", cost=2.0),
        ledger_row("bakeoff only", "bakeoff", cost=5.0),
        ledger_row("new", "production", outcome="error_timeout", cost=None),
        ledger_row("new", "production", cost=0.5),
    ]
    (tmp_path / report.LEDGER).write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    return report.read_ledger(tmp_path)


def test_cost_report_counts_unknown_costs(ledger):
    table = report.cost_by_phase(ledger).set_index("phase")
    assert table.loc["production", "attempts"] == 2
    assert table.loc["production", "attempts_with_unknown_cost"] == 1
    assert table.loc["production", "known_cost_usd"] == 0.5


def test_production_cost_includes_answers_first_paid_in_another_phase(ledger):
    table = report.production_cost(ledger, {"shared", "new"}).set_index("quantity")["value"]
    assert table["estimated cost of a fresh production run, USD"] == 2.5
    assert table["requests missing from the ledger"] == 0
    unknown = report.production_cost(ledger, None)["value"]
    assert report.NOT_AVAILABLE in set(unknown)


def test_real_workbook_end_to_end_with_synthetic_offers(config, tmp_path, monkeypatch):
    """The stages fit together on the real workbook and mark provisional output."""
    paths = config.paths.model_copy(
        update={"outputs": tmp_path / "outputs", "cache": tmp_path / "cache"}
    )
    config = config.model_copy(update={"paths": paths})
    master = load_master(config)
    # A coarse grid and a stub for the trees keep this test short.
    monkeypatch.setattr(winmodel, "KNOT_GRID", np.array([-0.05, 0.05]))
    monkeypatch.setattr(winmodel, "_predict_trees", lambda train, test, *_: np.full(len(test), 0.4))
    sample = master.lines().sample(400, random_state=1)
    rows = pd.DataFrame(
        make_offer(
            doc_id=line.quote_id,
            insurer=f"insurer {number % 3}",
            insured=normalise.standardise_name(line.insured_name),
            country=line.country,
            product_line=line.product_line,
            industry_label=line.industry_label,
            premium=line.net_premium,
            tax_basis=TAX_BASIS[line.country],
        )
        for number, line in enumerate(sample.itertuples())
    )
    offers = normalise.run(config, rows, master)
    assert len(offers) == len(rows)
    market = benchmark.run(config, offers, master)
    assert len(market.reference) == 120
    win = winmodel.run(config, master, market)
    assert len(win.predictions) == 34_010
    scenarios = simulate.run(config, master, market, win)
    headline = scenarios.tables["headline_conversion"]
    assert list(headline["numerator"]) == [9_188, 12_992]
    assert list(headline["denominator"]) == [15_496, 34_010]
    report.run(config, market, win, scenarios, provisional=True)
    queue = scenarios.tables["review_queue"]
    assert (queue["quotes_converted"] <= queue["quotes_flagged"]).all()
    table = pd.read_csv(paths.outputs / "tables" / "segments.csv")
    assert set(table["basis"]) == {"provisional"}
    assert len(list((paths.outputs / "figures").glob("*.png"))) == 7


def test_line_exactly_at_a_threshold_is_not_over_it():
    prices = pd.Series([15_400.0, 15_401.0])
    lines = pd.DataFrame(
        {"relative_price_internal": winmodel.relative_price(prices, np.array([14_000.0] * 2))}
    )
    assert list(simulate.premium_gap(lines, "internal") > 0.10) == [False, True]


def test_price_exactly_20_percent_below_is_in_the_lowest_band():
    prices = winmodel.relative_price(pd.Series([8_000.0, 8_001.0]), np.array([10_000.0] * 2))
    lines = pd.DataFrame(
        {
            "relative_price_document": prices,
            "relative_price_internal": prices,
            "bound": [1, 0],
            "sme_size_band": "Micro",
            "channel": "Mobile App",
        }
    )
    table = simulate.price_response_table(lines).query(
        "reference == 'document' and channel == 'all' and lines > 0"
    )
    assert list(table["price_band"]) == ["20% or more below", "10% to 20% below"]


def test_flagged_quotes_are_compared_at_the_same_number_of_lines():
    # Quote: (number of lines, flagged, converted)
    quotes = {"a": (1, True, 0), "b": (1, False, 1), "c": (2, True, 1), "d": (2, False, 0)}
    lines = pd.DataFrame(
        {
            "quote_id": name,
            "bound": converted,
            "relative_price_document": np.log(1.5) if flagged and line == 0 else 0.0,
            "weakly_supported": False,
        }
        for name, (size, flagged, converted) in quotes.items()
        for line in range(size)
    )
    row = simulate.review_queue_table(lines).query("cell_support == 'all'").iloc[0]
    assert (row["quotes_flagged"], row["quotes_converted"]) == (2, 1)
    assert row["unflagged_quote_conversion_same_line_mix"] == 0.5


def test_partial_ledger_gives_no_production_cost(ledger):
    keys = {"never paid for"}
    table = report.production_cost(ledger, keys).set_index("quantity")["value"]
    assert table["requests missing from the ledger"] == 1
    assert table["estimated cost of a fresh production run, USD"] == report.NOT_AVAILABLE
