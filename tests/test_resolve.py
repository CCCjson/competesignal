import copy
from dataclasses import replace
from datetime import date

import pytest
from conftest import WIRE_DOCUMENT, WIRE_ROW

from competesignal.normalise import standardise_name
from competesignal.resolve import (
    AuditCase,
    apply_audit,
    audit_choices,
    audit_request,
    canonical_ref,
    matches_truth,
    parse_date,
    read_document,
    refs_only_auditor_saw,
    resolve_readings,
    shuffled_candidates,
    text_value,
)
from competesignal.schema import AuditAnswer, DocumentObject

ROW = {**WIRE_ROW, "deductible": 10000}


def reading(*rows, **document):
    refs = [row["source_ref"] for row in rows]
    data = {**copy.deepcopy(WIRE_DOCUMENT), "visible_refs": refs, "rows": list(rows), **document}
    return read_document(DocumentObject.model_validate(data))


def test_dates_are_day_first():
    assert parse_date("06/09/2026") == date(2026, 9, 6)
    assert parse_date("2026-10-26") == date(2026, 10, 26)
    assert parse_date("30 Jun 2026") == date(2026, 6, 30)
    assert parse_date("soon") is None and parse_date(None) is None


def test_names_keep_suffixes_and_other_scripts():
    assert standardise_name("Smith & Co. Ltd.") == standardise_name("Smith and Company Limited")
    assert standardise_name("X Holdings Ltd") != standardise_name("X Ltd")
    assert standardise_name("旋風集團保險") == "旋風集團保險"


def test_references_have_one_spelling():
    assert canonical_ref("section 2") == canonical_ref("2") == "Section 2"
    assert canonical_ref("rq-10023") == "RQ-10023"
    assert list(reading({**ROW, "source_ref": "Q-77"}).offers) == ["row_1"]
    assert list(reading({**ROW, "source_ref": "RQ-10023"}).offers) == ["RQ-10023"]


def test_one_row_does_not_hide_other_references():
    for visible in (["other"], ["Q-1", "Q-2", "Q-3"], []):
        result = reading({**ROW, "source_ref": "Q-1"}, visible_refs=visible)
        assert result.document_failures == ("refs_not_complete",)


def test_country_and_tax_basis_are_derived():
    row = {
        **ROW,
        "country_printed": "not_printed",
        "currency": "HKD",
        "tax_basis_printed": "pre_tax",
    }
    offer = reading(row).offers["row_1"]
    assert (offer.country, offer.country_source, offer.tax_basis) == (
        "HK",
        "currency_derived",
        "tax_exempt",
    )
    absent = reading({**ROW, "tax_basis_printed": "not_printed"}).offers["row_1"]
    assert absent.tax_basis == "not_stated"


@pytest.mark.parametrize(
    ("change", "gate"),
    [
        ({"premium": 0}, "premium"),
        ({"limit": None}, "limit"),
        ({"deductible": 5000000}, "deductible"),
        ({"currency": "HKD"}, "currency_country"),
        ({"date_raw": "soon"}, "effective_date"),
        ({"industry_label": "not_printed"}, "industry_label"),
    ],
)
def test_hard_gates(change, gate):
    result = reading({**ROW, **change})
    assert gate in result.row_failures["row_1"] and not result.passes


def section(number, premium, **changes):
    row = {**ROW, "source_ref": f"Section {number}", "tax_basis_printed": "pre_tax"}
    return {**row, "premium": premium, **changes}


def test_template_sections_must_sum_to_base_premium():
    rows = [section(1, 100), section(2, 200)]
    good = reading(*rows, doc_type="policy_schedule", total_base_premium=300)
    assert good.passes
    for total in (330, None):
        bad = reading(*rows, doc_type="policy_schedule", total_base_premium=total)
        assert bad.document_failures == ("section_sum",)
    assert reading(rows[0], visible_refs=["Section 1", "Section 2"]).document_failures
    # Numbered sections need the check whatever type the model reports.
    mistyped = reading(*rows, doc_type="quotation", total_base_premium=1)
    assert mistyped.document_failures == ("section_sum",)
    untaxed = reading(section(1, 100, tax_basis_printed="not_stated"), total_base_premium=100)
    assert untaxed.row_failures == {"Section 1": ("template_tax_basis",)}


def statuses(*readings, **options):
    decisions = resolve_readings(readings, **options)
    return {decision.source_ref: decision.status for decision in decisions}


def test_resolution_table():
    base = reading(ROW)
    other = reading({**ROW, "premium": 18900})
    third = reading({**ROW, "premium": 19000})
    assert statuses(base, base, base) == {"row_1": "accepted_unanimous"}
    assert statuses(base, other, base) == {"row_1": "needs_audit"}
    assert statuses(base, other, third) == {"row_1": "excluded_no_majority"}
    assert statuses(base, base, None) == {"row_1": "excluded_alignment"}
    bad = reading({**ROW, "premium": 0})
    assert statuses(bad, bad, bad) == {"row_1": "excluded_hard_gate"}
    assert statuses(bad, bad, base) == {"row_1": "excluded_hard_gate"}


def test_votes_do_not_override_hard_gates():
    rows = [{**ROW, "source_ref": f"RQ-1000{n}"} for n in (1, 2)]
    # Every reader lists an offer that none of them returned.
    short = reading(*rows, visible_refs=["RQ-10001", "RQ-10002", "RQ-10003"])
    assert statuses(short, short, short)["RQ-10003"] == "excluded_alignment"
    twice = reading(*rows, rows[0])
    assert statuses(twice, twice, twice) == {
        "RQ-10001": "excluded_hard_gate",
        "RQ-10002": "accepted_unanimous",
    }
    # Each reading lacks another value, so no reading was valid.
    partial = [reading({**ROW, name: None}) for name in ("limit", "deductible", "premium")]
    assert statuses(*partial) == {"row_1": "excluded_hard_gate"}


def test_invented_section_does_not_remove_the_real_ones():
    two = [section(1, 100), section(2, 200)]
    good = reading(*two, total_base_premium=300)
    extra = reading(*two, section(3, 50), total_base_premium=300)
    assert statuses(good, good, extra) == {
        "Section 1": "accepted_unanimous",
        "Section 2": "accepted_unanimous",
        "Section 3": "excluded_alignment",
    }
    lost = reading(two[0], total_base_premium=300)
    assert statuses(good, good, lost)["Section 1"] == "excluded_hard_gate"


def test_raw_text_comes_from_a_reader_of_the_majority_value():
    odd_name = reading({**ROW, "insurer_name_raw": "Other"})
    odd_premium = reading({**ROW, "premium": 18900})
    odd_limit = reading({**ROW, "limit": 1000000})
    (decision,) = resolve_readings([odd_name, odd_premium, odd_limit])
    assert decision.offer.insurer == standardise_name(decision.offer.insurer_name_raw)
    assert decision.offer.insurer_name_raw == ROW["insurer_name_raw"]


def test_auditor_reports_offers_that_no_reader_saw():
    decisions = resolve_readings([reading({**ROW, "source_ref": "RQ-10001"})] * 3)
    answer = AuditAnswer(visible_refs=["RQ-10001", "RQ-10002", "Quotation"], fields=[])
    (found,) = refs_only_auditor_saw(decisions, answer)
    assert (found.source_ref, found.status) == ("RQ-10002", "excluded_alignment")


def test_missing_row_does_not_shift_the_others():
    rows = [{**ROW, "source_ref": f"RQ-1000{n}", "premium": 100 * n} for n in (1, 2, 3)]
    full = reading(*rows)
    short = reading(rows[0], rows[2])
    result = resolve_readings([full, short, full])
    assert [decision.status for decision in result] == [
        "accepted_unanimous",
        "excluded_alignment",
        "accepted_unanimous",
    ]
    assert result[2].offer.premium == 300


def test_auditor_can_only_confirm_the_majority():
    base, other = reading(ROW), reading({**ROW, "premium": 18900})
    (decision,) = resolve_readings([base, other, base])
    assert decision.disputed == {"premium": ("18800", "18900")}
    assert apply_audit(decision, {"premium": "18800"}).status == "accepted_majority_audited"
    for choice in ("18900", "neither", "cannot_tell"):
        vetoed = apply_audit(decision, {"premium": choice})
        assert vetoed.status == "excluded_audit_veto" and vetoed.offer is None


def test_audit_request_and_answer_round_trip():
    case = AuditCase("d1", "au/secret.png", "text", "row_1", {"premium": ("18800", "18900")})
    request = audit_request(case, "openai", "m", "test", 7)
    assert "secret" not in request.instructions and "row_1" in request.instructions
    letters = {value: "AB"[i] for i, value in enumerate(shuffled_candidates(case, 7)["premium"])}

    def answer(choice, name="premium"):
        item = {"field": name, "choice": choice, "evidence": "x"}
        return AuditAnswer(visible_refs=["row_1"], fields=[item])

    assert audit_choices(case, answer(letters["18900"]), 7) == {"premium": "18900"}
    assert audit_choices(case, answer("neither"), 7) == {"premium": "neither"}
    twice = AuditAnswer(visible_refs=[], fields=answer("A").fields + answer("B").fields)
    for unusable in (answer("C"), answer("A", "limit"), twice, None):
        assert audit_choices(case, unusable, 7) == {"premium": "cannot_tell"}


def test_truth_comparison_skips_unscored_industry():
    base = reading(ROW)
    offer = replace(base.offers["row_1"], industry_label=None)
    assert matches_truth(base, replace(base, offers={"row_1": offer}))
    wrong = replace(base.offers["row_1"], premium=1.0)
    assert not matches_truth(base, replace(base, offers={"row_1": wrong}))


def test_amounts_are_written_without_rounding():
    assert text_value(1234567.0) == "1234567" and text_value(None) == "not printed"


def test_returned_offer_must_also_be_listed_as_visible():
    rows = [{**ROW, "source_ref": f"RQ-1000{n}"} for n in (1, 2)]
    full, short = reading(*rows), reading(*rows, visible_refs=["RQ-10001"])
    assert statuses(short, short, full)["RQ-10002"] == "excluded_hard_gate"
    assert statuses(short, full, full) == {
        "RQ-10001": "accepted_unanimous",
        "RQ-10002": "accepted_unanimous",
    }
    assert "refs_not_complete" in reading(ROW, visible_refs=[""]).document_failures


def test_invented_section_does_not_turn_a_quotation_into_a_template():
    plain = reading(ROW)
    extra = reading(ROW, section(1, 9), total_base_premium=9)
    assert statuses(plain, plain, extra) == {
        "row_1": "accepted_unanimous",
        "Section 1": "excluded_alignment",
    }


def test_template_needs_numbered_sections():
    unnumbered = reading(ROW, total_base_premium=1)
    assert statuses(*[unnumbered] * 3, template=True) == {"row_1": "excluded_hard_gate"}
    sections = reading(section(1, 100), total_base_premium=100)
    assert statuses(*[sections] * 3, template=True) == {"Section 1": "accepted_unanimous"}
