import json
import random
import re
from collections import Counter
from dataclasses import replace

import pytest

from competesignal.config import VENDORS, ConfigError
from competesignal.extract import extraction_request
from competesignal.ingest import DataError, Document, _check_image
from competesignal.llm import CacheMiss, Image, LLMClient, VendorError
from competesignal.llm.types import Usage, VendorReply
from competesignal.manifest import load_manifest, load_roles, update_manifest
from competesignal.prompts import EXTRACT_PROMPT
from competesignal.resolve import audit_request, read_document, shuffled_candidates
from competesignal.schema import AuditAnswer, AuditField, DocumentObject, OfferRow
from eval import bakeoff, calibrate, render
from eval.bakeoff import Answer, Candidate, Item, RealChecks, Score, score

LOW = [Candidate(vendor, "low_cost", f"{vendor}-low_cost") for vendor in VENDORS]
HIGH = [Candidate(vendor, "flagship", f"{vendor}-flagship") for vendor in VENDORS]
MARKETS = {"AU": "AUD", "HK": "HKD", "MY": "MYR"}


def offer(n, country, **changes):
    values = dict(
        source_ref="row_1",
        insurer_name_raw=f"{country} Insurer {n % 4}",
        insurer_name_en=None,
        insured_name_raw=f"Number {n} Builders Ltd",
        country_printed=country,
        currency=MARKETS[country],
        product_line=("Burglary", "Public Liability", "Property / Fire")[n % 3],
        premium=float(10_100 + 1_100 * n),
        tax_basis_printed="not_stated",
        limit=1_000_000.0,
        deductible=5_000.0,
        date_raw=("2026-08-07", "05 Jun 2026")[n % 2],
        date_type="effective",
        raw_industry_text="operates restaurants",
        industry_code_printed=None,
        industry_label="Food & Beverage Service",
        broker_name=None,
        uncertain_fields=[],
    )
    return OfferRow(**{**values, **changes})


def document(*rows, doc_type="quotation"):
    return DocumentObject(
        doc_type=doc_type,
        total_base_premium=None,
        tax_amount_printed=None,
        previous_policy_number=None,
        visible_refs=[row.source_ref for row in rows],
        rows=list(rows),
    )


@pytest.fixture
def truth():
    """Seventeen single quotes with the market mix of the supplied ones."""
    countries = ["HK"] * 3 + ["MY"] * 3 + ["AU"] * 11
    rows = [offer(n, country) for n, country in enumerate(countries)]
    rows[3] = rows[3].model_copy(update={"country_printed": None, "date_raw": "17/07/2026"})
    rows[6] = rows[6].model_copy(update={"date_raw": "13/06/2026"})
    return {f"doc{n:02}": document(row) for n, row in enumerate(rows)}


@pytest.fixture
def images(config, truth):
    found = render.render_benchmark(config, truth)
    if {image.variant for image in found} != {*render.VARIANTS, render.COMPARISON}:
        pytest.skip("this machine has no fonts for the rendered variants")
    return found


def table(**changes):
    rows = [offer(n, "AU", source_ref=f"RQ-1000{n}") for n in range(3)]
    return document(*(row.model_copy(update=changes) for row in rows), doc_type="broker_comparison")


def scored(expected, found):
    item = Item("d", "d", "text", expected, ("d",))
    return score([Answer(item, "ok" if found else "refused", found, None)])


def result_with(field_errors=0, row_errors=0, possible=100):
    return Score(
        expected_rows=10,
        missing_rows=row_errors,
        possible=Counter(premium=possible),
        scored=Counter(premium=possible),
        correct=Counter(premium=possible - field_errors),
    )


# Rendering


def test_benchmark_has_the_planned_images(images, truth):
    clean = [image for image in images if image.degradation == render.CLEAN]
    assert (len(clean), len(images) - len(clean)) == (20, 16)
    strips = [image for image in clean if image.variant == render.COMPARISON]
    assert sorted(len(image.truth.rows) for image in strips) == [3, 3, 5]
    insurers = [[row.insurer_name_raw for row in image.truth.rows] for image in strips]
    assert any(len(set(names)) < len(names) for names in insurers)
    for image in images:
        width, _ = _check_image(image.content.data)
        assert image.variant != render.COMPARISON or width >= render.STRIP_WIDTH
        assert read_document(image.truth).passes
        assert len(image.source_ids) == len(image.truth.rows)


def test_truth_is_what_is_drawn(truth):
    malay = truth["doc03"].rows[0]
    lines, drawn = render.quote_lines(malay, render.layout_of(malay))
    assert drawn.country_printed is None and not any("Territory" in line for line in lines)
    terse = truth["doc06"].rows[0]
    lines, drawn = render.quote_lines(terse, render.layout_of(terse))
    assert lines[0] == drawn.insurer_name_raw == terse.insurer_name_raw.upper()
    lines, drawn = render.quote_lines(terse, "chinese")
    assert drawn.raw_industry_text in lines[3] and terse.raw_industry_text not in "".join(lines)


def test_rendering_is_deterministic_and_stored_images_win(config, truth, images, tmp_path):
    other = config.paths.model_copy(update={"outputs": tmp_path / "other"})
    assert render.render_benchmark(config.model_copy(update={"paths": other}), truth) == images

    # A machine without the fonts replays the stored images.
    fonts = dict.fromkeys(("printed", "handwriting", "chinese"), tmp_path / "missing.ttf")
    evaluation = config.evaluation.model_copy(
        update={"fonts": config.evaluation.fonts.model_copy(update=fonts)}
    )
    bare = config.model_copy(update={"evaluation": evaluation})
    assert render.render_benchmark(bare, truth) == images
    with pytest.raises(DataError, match="other source values"):
        render.render_benchmark(config.model_copy(update={"seed": 1}), truth)


def test_missing_font_skips_only_its_variant(config, truth, images, tmp_path, caplog):
    fonts = config.evaluation.fonts.model_copy(update={"chinese": tmp_path / "missing.ttf"})
    bare = config.model_copy(
        update={
            "evaluation": config.evaluation.model_copy(update={"fonts": fonts}),
            "paths": config.paths.model_copy(update={"outputs": tmp_path / "other"}),
        }
    )
    variants = {image.variant for image in render.render_benchmark(bare, truth)}
    assert variants == {"handwriting", "email", "printed", "comparison"}
    assert "chinese_form" in caplog.text


# Scoring


def test_rows_are_aligned_by_reference():
    expected = table()
    assert scored(expected, expected).passes
    first, second, third = expected.rows
    extra = third.model_copy(update={"source_ref": "RQ-99999"})
    result = scored(expected, document(third, first, first, extra, doc_type="broker_comparison"))
    assert (result.missing_rows, result.extra_rows, result.duplicate_rows) == (1, 1, 1)
    assert result.field_errors == 0 and not result.passes
    correct, possible = result.accuracy
    # ten fields for each of three rows, one shared description, and two surplus rows
    assert (correct, possible) == (2 * 10 + 1, 3 * 10 + 1 + 2 * 11)


def test_no_usable_answer_is_a_failure_of_every_row():
    result = scored(table(), None)
    assert result.missing_rows == 3 and not result.passes and result.accuracy[0] == 0


@pytest.mark.parametrize(
    "change",
    [
        {"premium": 10_101.0},
        {"insurer_name_raw": "Other"},
        {"date_raw": "2026-07-08"},
        {"tax_basis_printed": "pre_tax"},
    ],
)
def test_one_wrong_critical_field_fails_the_gate(change):
    expected = table()
    wrong = expected.rows[0].model_copy(update=change)
    result = scored(expected, document(wrong, *expected.rows[1:], doc_type="broker_comparison"))
    assert result.field_errors == 1 and not result.passes
    assert result.errors[0]["source_ref"] == "RQ-10000"


def test_industry_is_scored_once_per_description_and_not_without_truth():
    wrong = table(industry_label="Construction")
    assert scored(table(), wrong).field_errors == 1
    result = scored(table(industry_label=None), wrong)
    assert result.passes and "industry_label" not in result.scored


# Selection


def test_text_reader_is_the_cheapest_that_passes():
    scores = {LOW[0]: result_with(1), LOW[1]: result_with(), LOW[2]: result_with()}
    chosen = bakeoff.select_text(scores, {LOW[0]: 1, LOW[1]: 3, LOW[2]: 2})
    assert chosen == bakeoff.Choice(LOW[2], True)
    tie = bakeoff.select_text(scores, {LOW[0]: 1, LOW[1]: 2, LOW[2]: 2})
    assert tie.candidate == LOW[1]
    scores = {LOW[0]: result_with(1, 1), LOW[1]: result_with(9), LOW[2]: result_with(8)}
    failed = bakeoff.select_text(scores, {LOW[0]: 1, LOW[1]: 1, LOW[2]: 2})
    assert failed == bakeoff.Choice(LOW[2], False)


def checks(passed):
    return RealChecks(29, 29, 29, 43, 43, Counter(unusual_limit=passed))


def test_vision_readers_follow_the_order_of_the_rules():
    everyone = [c for pair in zip(LOW, HIGH, strict=True) for c in pair]
    clean = {c: result_with() for c in everyone}
    degraded = {c: result_with(5) for c in everyone}
    real = {c: checks(40) for c in everyone}
    costs = {c: 1 if c.tier == "low_cost" else 2 for c in everyone}

    degraded[HIGH[0]] = result_with(4)  # decided by degraded accuracy despite the cost
    real[HIGH[1]] = checks(41)  # decided by the diagnostics
    readers, auditor = bakeoff.select_vision(clean, degraded, real, costs)
    assert [readers[v].candidate for v in VENDORS] == [HIGH[0], HIGH[1], LOW[2]]
    assert auditor == HIGH[0]

    # A model that fails the gate loses to one that passes, however well it does later.
    clean[HIGH[0]] = result_with(1)
    readers, _ = bakeoff.select_vision(clean, degraded, real, costs)
    assert readers["anthropic"] == bakeoff.Choice(LOW[0], True)

    # If a vendor has no model that passes, its best is used and marked as failed.
    clean[LOW[0]] = result_with(2)
    readers, auditor = bakeoff.select_vision(clean, degraded, real, costs)
    assert readers["anthropic"] == bakeoff.Choice(HIGH[0], False)
    assert auditor == HIGH[1]


def test_templates_meet_the_coverage_rule():
    documents, parsed = [], {}
    for n in range(60):
        country = "AU HK MY".split()[n % 3]
        rows = [offer(n, country, source_ref=f"Section {i + 1}") for i in range(5 if n < 9 else 2)]
        kind = "renewal_notice" if n % 2 else "policy_schedule"
        parsed[f"t{n:02}"] = document(*rows, doc_type=kind)
        path = f"x/{n}.{'docx' if n % 5 < 2 else 'pdf'}"
        documents.append(Document(f"t{n:02}", path, "text", 99, 2, None, ""))
    chosen = bakeoff.choose_templates(documents, parsed, 7)
    assert chosen == bakeoff.choose_templates(documents[::-1], parsed, 7)
    objects = [parsed[d.doc_id] for d in chosen]
    assert len(chosen) == 8
    assert min(Counter(o.rows[0].currency for o in objects).values()) >= 2
    assert sum(len(o.rows) == 5 for o in objects) >= 2
    assert sum(d.relative_path.endswith("docx") for d in chosen) >= 3
    assert len({o.rows[0].currency for o in objects if o.doc_type == "renewal_notice"}) == 3


# Agreement


def test_agreement_counts_rows_and_fields():
    def answer(parsed):
        return [Answer(Item("d", "d", "x", None, ("d",)), "ok" if parsed else "x", parsed, None)]

    full = table()
    rows = full.rows
    partial = document(rows[0].model_copy(update={"premium": 1.0}), rows[1])
    assert bakeoff.agreement_between(answer(full), answer(partial)) == {
        "rows_seen_by_both": 2,
        "rows_seen_by_one": 1,
        "rows_agreeing_on_every_field": 1,
        "fields_agreeing": 21,
        "fields_compared": 22,
    }
    assert bakeoff.agreement_between(answer(full), answer(None))["rows_seen_by_one"] == 3
    by_field = bakeoff.agreement_of_readers([answer(full), answer(full), answer(partial)])
    premium = next(row for row in by_field if row["field"] == "premium")
    assert (premium["all_three_agree"], premium["two_agree"]) == (1, 1)


# Full runs against fake vendors


class Reader:
    """Answers extraction from a key of contents, with chosen mistakes per model."""

    def __init__(self, key, broken=(), wrong=()):
        self.key, self.broken, self.wrong, self.seen = key, broken, wrong, []

    def send(self, request, settings):
        self.seen.append(request)
        if request.model in self.broken:
            raise VendorError("down", kind="http_500", transient=False)
        answer = self.key[request.content]
        if request.model in self.wrong:
            row = answer.rows[0].model_copy(update={"premium": 1.0})
            answer = answer.model_copy(update={"rows": [row, *answer.rows[1:]]})
        wire = answer.model_dump()
        for holder in (wire, *wire["rows"]):
            for name, value in holder.items():
                number = name in ("premium", "limit", "deductible") or name.startswith("t")
                if value is None and not (number and name != "tax_basis_printed"):
                    absent = ("doc_type", "country_printed", "currency", "product_line")
                    absent += ("tax_basis_printed", "date_type", "industry_label")
                    holder[name] = "not_printed" if name in absent else ""
        return VendorReply("ok", json.dumps(wire), {}, Usage(1000, 0, 100))


@pytest.fixture
def slices(monkeypatch):
    """Two documents per slice, with the key of right answers."""

    def items(name, answers, known=True):
        return [
            Item(f"{name}{n}", f"secret/{name}{n}.pdf", content, answer if known else None, (name,))
            for n, (content, answer) in enumerate(answers.items())
        ]

    groups = {
        name: {
            (f"{name} one" if name == "text" else Image(name.encode(), "image/png")): table(),
            (f"{name} two" if name == "text" else Image(name.encode() + b"2", "image/png")): (
                document(offer(1, "HK"))
            ),
        }
        for name in (
            bakeoff.TEXT,
            bakeoff.RENDERED_CLEAN,
            bakeoff.REAL,
            bakeoff.RENDERED_DEGRADED,
        )
    }
    built = {name: items(name, answers, name != bakeoff.REAL) for name, answers in groups.items()}
    monkeypatch.setattr(bakeoff, "build_slices", lambda config, documents: built)
    monkeypatch.setattr(bakeoff, "known_insureds", lambda config: set())
    return {content: answer for answers in groups.values() for content, answer in answers.items()}


def outputs(config):
    folder = config.paths.outputs / "eval"
    return {path.name: path.read_text() for path in folder.iterdir() if path.is_file()}


def test_failed_model_does_not_stop_the_others_and_replays(config, slices):
    reader = Reader(slices, broken={"openai-low_cost"}, wrong={"google-low_cost"})
    client = LLMClient(config, live=True, adapters=dict.fromkeys(VENDORS, reader))
    bakeoff.run(config, client, [])
    assert load_manifest(config)["roles"] == {
        "text_reader": {"vendor": "anthropic", "model": "anthropic-low_cost"},
        "vision_readers": {
            "anthropic": "anthropic-low_cost",
            "openai": "openai-flagship",
            "google": "google-flagship",
        },
    }
    # Production waits for the calibration.
    with pytest.raises(ConfigError, match="not calibrated"):
        load_roles(config)
    written = outputs(config)
    assert "openai-low_cost was not evaluated on text" in written["selection.md"]
    failures = re.findall(r"openai-low_cost,\w+,error_http_500", written["document_outcomes.csv"])
    assert len(failures) == 4  # text and clean; never a finalist
    # A flagship reads only if its vendor's low-cost model fails, and then replaces it.
    degraded = {r.model for r in reader.seen if r.role == "candidate_rendered_degraded"}
    assert degraded == {
        "anthropic-low_cost",
        "openai-flagship",
        "google-flagship",
    }
    assert degraded == {r.model for r in reader.seen if r.role == "candidate_real_images"}
    assert not any(r.model.endswith("flagship") for r in reader.seen if r.role.endswith("_text"))

    bakeoff.run(config, LLMClient(config), [])
    assert outputs(config) == written


def test_flagships_read_text_only_if_no_low_cost_model_passes(config, slices):
    reader = Reader(slices, wrong={c.model for c in LOW})
    bakeoff.run(config, LLMClient(config, live=True, adapters=dict.fromkeys(VENDORS, reader)), [])
    assert load_manifest(config)["roles"]["text_reader"]["model"] == "anthropic-flagship"
    assert "flagship models read text too" in outputs(config)["selection.md"]


def test_rules_are_written_before_the_first_call(config, slices):
    with pytest.raises(CacheMiss):
        bakeoff.run(config, LLMClient(config), [])
    report = outputs(config)["selection.md"]
    assert "Remaining ties" in report and "Selected roles" not in report


def test_agreement_is_never_called_accuracy(config, slices):
    reader = Reader(slices)
    bakeoff.run(config, LLMClient(config, live=True, adapters=dict.fromkeys(VENDORS, reader)), [])
    written = outputs(config)
    for name in ("blind_agreement_pairs.csv", "blind_agreement_readers.csv"):
        assert "accura" not in written[name] and "correct" not in written[name]
    assert bakeoff.REAL not in written["scores_by_model.csv"]


def test_estimate_makes_no_call_and_counts_every_slice(config, slices):
    rows = {row["model"]: row for row in bakeoff.estimate(config, [])}
    assert {rows[c.model]["planned_calls"] for c in LOW} == {8 + bakeoff.CALIBRATION_CASES}
    assert {rows[c.model]["planned_calls"] for c in HIGH} == {0}
    assert {rows[c.model]["most_calls"] for c in LOW} == {8}
    assert {rows[c.model]["most_calls"] for c in HIGH} == {8 + bakeoff.CALIBRATION_CASES}
    assert rows["total"]["planned_usd"] < rows["total"]["most_usd"] < rows["total"]["ceiling_usd"]


def test_extraction_request_holds_neither_truth_nor_path(images):
    for image in images:
        request = extraction_request(
            image.content,
            doc_id=image.id,
            doc_label=f"rendered/{image.id}",
            vendor="openai",
            model="openai-low_cost",
            phase="bakeoff",
            role="candidate",
        )
        assert request.instructions == EXTRACT_PROMPT
        assert isinstance(request.content, Image)
        for row in image.truth.rows:
            for value in (row.insurer_name_raw, row.insured_name_raw, f"{row.premium:.0f}"):
                assert value not in request.instructions


# Calibration


def test_cases_are_balanced_and_planted_errors_differ_from_truth(config, images):
    cases = calibrate.build_cases(images, config.seed)
    assert cases == calibrate.build_cases(images, config.seed)
    assert len(cases) == 20 and sum(case.kind is not None for case in cases) == 10
    assert {case.kind for case in cases if case.kind} == set(calibrate.PLANTED_KINDS)
    by_id = {image.id: image for image in images}
    for case in cases:
        image = by_id[case.audit.doc_id.split("_", 2)[2]]
        assert case.audit.content == image.content
        assert case.planted_field is None or case.planted_field in case.audit.candidates
        for field, values in case.audit.candidates.items():
            assert values[0] == case.truth[field] and len(set(values)) == 2
        if case.kind == calibrate.DROPPED_ROW:
            refs = [row.source_ref for row in image.truth.rows]
            assert case.missing_ref in refs and case.missing_ref != case.audit.source_ref


@pytest.mark.parametrize("kind", calibrate.WRONG_VALUES)
def test_wrong_values_never_equal_the_truth(kind):
    offers = list(read_document(table()).offers.values())
    other = replace(offers[1], product_line="Burglary", insurer="other")
    target = offers[0]
    field = calibrate.WRONG_VALUES[kind]
    for seed in range(50):
        values = calibrate.wrong_values(
            kind, target, offers[1:], [*offers, other], random.Random(seed)
        )
        assert values and getattr(target, field) not in values


def test_audit_request_does_not_reveal_the_case(config, images):
    for case in calibrate.build_cases(images, config.seed):
        request = audit_request(case.audit, "openai", "m", "calibration", config.seed)
        assert "rendered/" not in request.instructions
        assert case.source_id not in request.instructions
        assert case.missing_ref is None or case.missing_ref not in request.instructions


def answer_for(case, seed, pick, refs=()):
    letters = {
        field: chr(65 + options.index(pick(case, field)))
        for field, options in shuffled_candidates(case.audit, seed).items()
    }
    return AuditAnswer(
        visible_refs=list(refs),
        fields=[AuditField(field=f, choice=c, evidence="") for f, c in letters.items()],
    )


def right(case, field):
    return case.truth[field]


def wrong(case, field):
    return case.audit.candidates[field][1]


def test_judging_follows_the_rules(config, images):
    cases = calibrate.build_cases(images, config.seed)
    planted = next(case for case in cases if case.planted_field)
    n_fields = len(planted.truth)

    good = calibrate.judge(planted, answer_for(planted, config.seed, right), config.seed)
    assert (good["planted"], good["caught"], good["wrong_picks"]) == (1, 1, 0)
    bad = calibrate.judge(planted, answer_for(planted, config.seed, wrong), config.seed)
    assert (bad["caught"], bad["wrong_picks"]) == (0, n_fields)
    assert bad["false_contradictions"] == n_fields - 1
    silent = calibrate.judge(planted, None, config.seed)
    assert (silent["caught"], silent["abstentions"]) == (0, n_fields)

    dropped = next(case for case in cases if case.missing_ref)
    unseen = answer_for(dropped, config.seed, right, [dropped.audit.source_ref])
    assert calibrate.judge(dropped, unseen, config.seed)["caught"] == 0
    seen = answer_for(dropped, config.seed, right, [dropped.missing_ref])
    assert calibrate.judge(dropped, seen, config.seed)["caught"] == 1


def test_calibration_sets_the_auditor(config, truth, images, monkeypatch):
    monkeypatch.setattr(calibrate, "build_truth", lambda documents: truth)
    readers = {vendor: f"{vendor}-flagship" for vendor in VENDORS}
    update_manifest(
        config,
        roles={
            "text_reader": {"vendor": "openai", "model": "openai-low_cost"},
            "vision_readers": readers,
            "auditor": {"vendor": "anthropic", "model": "anthropic-flagship"},
        },
        provisional_auditor={"vendor": "anthropic", "model": "anthropic-flagship"},
    )
    cases = {case.audit.doc_id: case for case in calibrate.build_cases(images, config.seed)}

    class Auditor:
        def send(self, request, settings):
            if request.vendor == "openai":
                raise VendorError("down", kind="http_500", transient=False)
            case = cases[request.doc_id]
            pick = right if request.vendor == "google" else wrong
            refs = [case.missing_ref] if case.missing_ref and pick is right else []
            answer = answer_for(case, config.seed, pick, refs)
            return VendorReply("ok", answer.model_dump_json(), {}, Usage(10, 0, 10))

    client = LLMClient(config, live=True, adapters=dict.fromkeys(VENDORS, Auditor()))
    calibrate.run(config, client, [])
    roles = load_roles(config)
    assert roles["auditor"] == {"vendor": "google", "model": "google-flagship"}
    assert roles["vision_readers"] == readers
    written = outputs(config)
    assert "google-flagship | 10 / 10 | 31 / 31 | 0 /" in written["calibration.md"]
    assert "openai-flagship | 0 / 10 | 0 / 31 | 0 /" in written["calibration.md"]
    calibrate.run(config, LLMClient(config), [])
    assert outputs(config) == written


def test_calibration_without_answers_chooses_no_auditor(config, truth, images, monkeypatch):
    monkeypatch.setattr(calibrate, "build_truth", lambda documents: truth)
    readers = {vendor: f"{vendor}-flagship" for vendor in VENDORS}
    roles = {"text_reader": {"vendor": "openai", "model": "x"}, "vision_readers": readers}
    update_manifest(
        config,
        roles=roles,
        provisional_auditor={"vendor": "anthropic", "model": "anthropic-flagship"},
    )

    class Down:
        def send(self, request, settings):
            raise VendorError("down", kind="http_429", transient=False)

    client = LLMClient(config, live=True, adapters=dict.fromkeys(VENDORS, Down()))
    with pytest.raises(ConfigError, match="no auditor was chosen"):
        calibrate.run(config, client, [])
    with pytest.raises(ConfigError):
        load_roles(config)


def test_auditor_ties_keep_the_provisional_choice():
    equal = dict(
        planted=10, caught=9, clean_fields=31, clean_confirmed=30, wrong_picks=1, abstentions=0
    )
    assert calibrate.select_auditor(dict.fromkeys(VENDORS, equal), "google") == "google"
    better = {**dict.fromkeys(VENDORS, equal), "openai": {**equal, "clean_confirmed": 31}}
    assert calibrate.select_auditor(better, "google") == "openai"


def test_auditor_that_rejects_everything_loses(config, images):
    cases = calibrate.build_cases(images, config.seed)

    def total(choose):
        counts = Counter()
        for number, case in enumerate(cases):
            counts.update(calibrate.judge(case, choose(number, case), config.seed))
        return counts

    def reject(number, case):
        fields = [AuditField(field=f, choice="neither", evidence="") for f in case.truth]
        return AuditAnswer(visible_refs=[case.missing_ref or ""], fields=fields)

    def answer_most(number, case):
        return None if number < 3 else answer_for(case, config.seed, right)

    counts = {"anthropic": total(reject), "openai": total(answer_most)}
    assert calibrate.select_auditor(counts, "anthropic") == "openai"
    positions = {list(case.truth).index(case.planted_field) for case in cases if case.planted_field}
    assert positions == {0, 1}


def test_surplus_and_invalid_rows_earn_no_diagnostics():
    def rate(*rows):
        found = document(*rows, doc_type="broker_comparison")
        insureds = {o.insured for o in read_document(found).offers.values()}
        return bakeoff.check_real(
            [Answer(Item("d", "d", "x", None, ("d",)), "ok", found, None)], insureds
        ).diagnostic_rate

    rows = [offer(0, "AU", source_ref=f"RQ-{10_000 + n}") for n in range(53)]
    odd = rows[0].model_copy(update={"limit": 999_999.0})
    assert rate(odd, *rows[1:43]) == (43 * 5 - 1, 43 * 5)
    assert rate(*rows) == (33 * 5, 53 * 5)
    assert rate(rows[0], *rows[:43]) == (0, 44 * 5)
    invalid = rows[0].model_copy(update={"premium": -1000.0})
    assert rate(invalid, *rows[1:43]) == (42 * 5, 43 * 5)
    # An invented row does not make up for the invalid one.
    assert rate(invalid, *rows[1:44]) == (42 * 5, 44 * 5)


def test_answer_that_production_rejects_fails_the_gate():
    blind = table().model_copy(update={"visible_refs": []})
    result = scored(table(), blind)
    assert (result.row_errors, result.field_errors, result.rejected_documents) == (0, 0, 1)
    assert not result.passes


def test_recorded_failure_does_not_outlive_its_settings(config, images):
    def request(client):
        return extraction_request(
            images[0].content,
            doc_id="d",
            doc_label="d",
            vendor="openai",
            model="openai-low_cost",
            phase="bakeoff",
            role="candidate",
        )

    live = LLMClient(config, live=True, adapters={"openai": Reader({}, {"openai-low_cost"})})
    assert bakeoff.ask(config, live, [request(live)]) == ["error_http_500"]
    assert bakeoff.ask(config, LLMClient(config), [request(live)]) == ["error_http_500"]
    settings = config.request.model_copy(update={"max_output_tokens": 1})
    changed = config.model_copy(update={"request": settings})
    with pytest.raises(CacheMiss):
        bakeoff.ask(changed, LLMClient(changed), [request(live)])


def test_chinese_forms_include_chinese_only_insurers(images):
    forms = [
        i.truth.rows[0] for i in images if (i.variant, i.degradation) == ("chinese_form", "none")
    ]
    names = {row.insurer_name_raw for row in forms if row.insurer_name_en is None}
    assert names == set(render.CHINESE_INSURERS)
