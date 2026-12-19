"""Model bake-off: run every candidate, score it against known truth and assign the roles."""

import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd

from competesignal.config import TIERS, VENDORS, Config, Tier, Vendor
from competesignal.extract import EXPECTED_OFFERS, extraction_request
from competesignal.ingest import DataError, Document
from competesignal.llm import CacheMiss, CallResult, Image, LLMClient, Request, VendorError
from competesignal.llm.client import cost_usd
from competesignal.llm.store import canonical_json, write_atomic
from competesignal.llm.types import Usage
from competesignal.manifest import update_manifest
from competesignal.master import load_master
from competesignal.normalise import standardise_name
from competesignal.prompts import AUDIT_PROMPT, EXTRACT_PROMPT
from competesignal.resolve import (
    CRITICAL_FIELDS,
    Reading,
    differing_fields,
    read_document,
    warnings,
)
from competesignal.schema import AuditAnswer, DocumentObject, wire_schema
from eval.render import CLEAN, render_benchmark
from eval.truth import build_truth

PHASE = "bakeoff"
TEXT = "text"
RENDERED_CLEAN = "rendered_clean"
RENDERED_DEGRADED = "rendered_degraded"
REAL = "real_images"
TEMPLATE_SAMPLE = 8
EXPECTED_SINGLES = 17
EXPECTED_REAL = 29
CALIBRATION_CASES = 20
DIAGNOSTICS = (
    "unusual_limit",
    "unusual_deductible",
    "premium_not_multiple_of_100",
    "premium_to_limit_ratio",
    "insured_not_in_master",
)

RULES = """\
## Rules, fixed before any run

Counting

- Rows are aligned by `source_ref` only. Missing, extra and duplicate rows are row errors. A
  document without a usable answer (vendor error, refusal, truncation, invalid output) counts
  all its rows as missing.
- Critical fields are compared on aligned rows after the derivations of production code. A
  field that the truth leaves empty is not scored.
- `industry_label` is scored once per distinct business description per document.
- Accuracy on degraded renders is correct critical fields over all scoreable fields of the
  expected rows. A missing row scores nothing, and an extra or duplicate row adds a full row of
  fields to the denominator, so a model cannot gain by dropping or inventing rows.
- The diagnostic pass rate on real images is passed checks over five checks for each of the 43
  expected offers, or for each row returned if there are more. Only rows that pass the hard gates
  earn checks, and at most 43 rows do.
- Cost is the billed usage of a model's answers on the slice at the prices in `config.yaml`.

Text reader

1. Gate: zero row errors and zero critical-field errors on the 25 text documents, and no document
   that production would reject for its references or section sum.
2. Low-cost models run first. Flagship models run only if no low-cost model passes.
3. Among models that pass: lowest cost on the slice.
4. If none of the six passes: fewest row errors, then fewest field errors, then lowest cost. The
   failure is reported. Production compares every text document with the parser in any case.

Vision readers, one per vendor

1. Gate: the same on the clean rendered images.
2. The low-cost model is tried first. Only if it fails does the vendor's flagship model read the
   clean images, so a flagship is not compared with a low-cost model that passes.
3. A model that passes goes on to the degraded renders. If neither passes, the one with the fewest
   row errors, then the fewest field errors, goes on (both, if they tie) and the failure is
   reported.
4. Among those: highest accuracy on degraded renders, then highest diagnostic pass rate on the
   real images, then lowest cost on the clean rendered images.
5. The real images are read only by the models still in the lead after the degraded renders.

Auditor

1. Provisional: the best of the three vision readers by fewest row errors and then fewest field
   errors on clean renders, then as in step 4 above.
2. Final: decided by the planted-error calibration, which has its own report.

Remaining ties: vendor in the order anthropic, openai, google, then low-cost before flagship.
Agreement between vendors on the real images is reported and never used to select a model.
"""


@dataclass(frozen=True)
class Candidate:
    vendor: Vendor
    tier: Tier
    model: str


@dataclass(frozen=True)
class Item:
    """One document of a slice. truth is None for real images and never enters a request."""

    doc_id: str
    label: str
    content: str | Image
    truth: DocumentObject | None
    source_ids: tuple[str, ...]


@dataclass(frozen=True)
class Answer:
    """A candidate's outcome on one document. parsed is None if there is no usable answer."""

    item: Item
    outcome: str
    parsed: DocumentObject | None
    usage: Usage | None

    @cached_property
    def reading(self) -> Reading | None:
        return read_document(self.parsed) if self.parsed else None


Slices = dict[str, list[Item]]
Answers = dict[tuple[str, Candidate], list[Answer]]


def candidates(config: Config, tiers: Sequence[Tier] = TIERS) -> list[Candidate]:
    """All models in the order that breaks remaining ties."""
    return [
        Candidate(vendor, tier, config.model(vendor, tier).id)
        for vendor in VENDORS
        for tier in tiers
    ]


# Slices


def choose_templates(
    documents: Sequence[Document], truth: Mapping[str, DocumentObject], seed: int
) -> list[Document]:
    """Draw seeded samples until one covers markets, section counts and file types."""
    templates = sorted(
        (d for d in documents if d.doc_id in truth and truth[d.doc_id].doc_type != "quotation"),
        key=lambda document: document.doc_id,
    )
    if len(templates) < TEMPLATE_SAMPLE:
        raise DataError("The bake-off needs all documents. Run it without --limit.")

    def covers(sample: list[Document]) -> bool:
        objects = [truth[document.doc_id] for document in sample]
        markets = Counter(document.rows[0].currency for document in objects)
        renewals = {d.rows[0].currency for d in objects if d.doc_type == "renewal_notice"}
        return (
            len(markets) == 3
            and min(markets.values()) >= 2
            and len(renewals) == 3
            and sum(len(document.rows) == 5 for document in objects) >= 2
            and sum(document.relative_path.endswith(".docx") for document in sample) >= 3
        )

    rng = random.Random(f"{seed}|templates")
    for _ in range(100_000):
        sample = rng.sample(templates, TEMPLATE_SAMPLE)
        if covers(sample):
            return sample
    raise DataError("No sample of templates meets the coverage rule")


def build_slices(config: Config, documents: list[Document]) -> Slices:
    truth = build_truth(documents)
    singles = [
        d for d in documents if d.doc_id in truth and truth[d.doc_id].doc_type == "quotation"
    ]
    real = [document for document in documents if document.route == "vision"]
    if (len(singles), len(real)) != (EXPECTED_SINGLES, EXPECTED_REAL):
        raise DataError("The bake-off needs all documents. Run it without --limit.")

    def item(document: Document) -> Item:
        return Item(
            document.doc_id,
            document.relative_path,
            document.content,
            truth.get(document.doc_id),
            (document.doc_id,),
        )

    rendered = render_benchmark(config, truth)

    def drawn(clean: bool) -> list[Item]:
        return [
            Item(image.id, f"rendered/{image.id}", image.content, image.truth, image.source_ids)
            for image in rendered
            if (image.degradation == CLEAN) == clean
        ]

    return {
        TEXT: [
            item(document) for document in singles + choose_templates(documents, truth, config.seed)
        ],
        RENDERED_CLEAN: drawn(True),
        REAL: [item(document) for document in real],
        RENDERED_DEGRADED: drawn(False),
    }


# Calls


def ask(config: Config, client: LLMClient, requests: Sequence[Request]) -> list[CallResult | str]:
    """Run requests, returning the error name for one that the vendor never answered.

    Errors are not cached, so a later live run tries again. They are recorded in a file of
    their own, so that a replay reports the same failures instead of stopping.
    """
    path = config.paths.outputs / "eval" / "vendor_failures.json"
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def one(request: Request) -> CallResult | str:
        try:
            return client.call(request)
        except VendorError as error:
            return f"error_{error.kind}"
        except CacheMiss:
            if client.live or (failure := known.get(client.key(request))) is None:
                raise
            return failure

    with ThreadPoolExecutor(max_workers=config.request.concurrency) as pool:
        results = list(pool.map(one, requests))
    if client.live:
        for request, result in zip(requests, results, strict=True):
            known.pop(client.key(request), None)
            if isinstance(result, str):
                known[client.key(request)] = result
        write_atomic(path, json.dumps(known, indent=1, sort_keys=True) + "\n")
    return results


def read_slices(
    config: Config, client: LLMClient, jobs: Sequence[tuple[str, list[Item], list[Candidate]]]
) -> Answers:
    """Let each job's candidates read each of its documents with the production request."""
    plan = [
        (name, candidate, item)
        for name, items, models in jobs
        for candidate in models
        for item in items
    ]
    results = ask(
        config,
        client,
        [
            extraction_request(
                item.content,
                doc_id=item.doc_id,
                doc_label=item.label,
                vendor=candidate.vendor,
                model=candidate.model,
                phase=PHASE,
                role=f"candidate_{name}",
            )
            for name, candidate, item in plan
        ],
    )
    answers = defaultdict(list)
    for (name, candidate, item), result in zip(plan, results, strict=True):
        answer = (
            Answer(item, result, None, None)
            if isinstance(result, str)
            else Answer(item, result.outcome, result.parsed, result.usage)
        )
        answers[name, candidate].append(answer)
    return dict(answers)


# Scoring


@dataclass
class Score:
    """Counts over documents with known truth.

    possible counts every scoreable field of every expected row. scored counts those on
    aligned rows, and correct those that match.
    """

    expected_rows: int = 0
    missing_rows: int = 0
    extra_rows: int = 0
    duplicate_rows: int = 0
    rejected_documents: int = 0
    possible: Counter = field(default_factory=Counter)
    scored: Counter = field(default_factory=Counter)
    correct: Counter = field(default_factory=Counter)
    errors: list[dict[str, Any]] = field(default_factory=list)

    @property
    def row_errors(self) -> int:
        return self.missing_rows + self.extra_rows + self.duplicate_rows

    @property
    def field_errors(self) -> int:
        return self.scored.total() - self.correct.total()

    @property
    def passes(self) -> bool:
        errors = self.row_errors + self.field_errors + self.rejected_documents
        return self.expected_rows > 0 and not errors

    @property
    def accuracy(self) -> tuple[int, int]:
        """Correct fields and the denominator, which surplus rows increase."""
        surplus = (self.extra_rows + self.duplicate_rows) * len(CRITICAL_FIELDS)
        return self.correct.total(), self.possible.total() + surplus


def score(answers: Sequence[Answer]) -> Score:
    total = Score()
    for answer in answers:
        _score_document(total, answer)
    return total


def _score_document(total: Score, answer: Answer) -> None:
    truth = read_document(answer.item.truth).offers
    reading = answer.reading
    offers = reading.offers if reading else {}
    total.rejected_documents += bool(reading and reading.document_failures)
    total.expected_rows += len(truth)
    total.missing_rows += len(truth.keys() - offers.keys())
    total.extra_rows += len(offers.keys() - truth.keys())
    total.duplicate_rows += len(answer.parsed.rows) - len(offers) if answer.parsed else 0

    def error(ref: str, name: str, expected: Any, found: Any) -> None:
        total.errors.append(
            {
                "doc_id": answer.item.doc_id,
                "source_ref": ref,
                "field": name,
                "expected": expected,
                "found": found,
            }
        )

    by_description = defaultdict(list)
    for ref, expected in truth.items():
        found = offers.get(ref)
        if expected.industry_label is not None:
            by_description[expected.raw_industry_text].append((expected, found))
        if found is None:
            error(ref, "source_ref", ref, None)
        for name in CRITICAL_FIELDS:
            value = getattr(expected, name)
            if value is None or name == "industry_label":
                continue
            total.possible[name] += 1
            if found is not None:
                total.scored[name] += 1
                if getattr(found, name) == value:
                    total.correct[name] += 1
                else:
                    error(ref, name, value, getattr(found, name))
    for ref in offers.keys() - truth.keys():
        error(ref, "source_ref", None, ref)
    for pairs in by_description.values():
        total.possible["industry_label"] += 1
        aligned = [(expected, found) for expected, found in pairs if found is not None]
        if aligned:
            total.scored["industry_label"] += 1
            wrong = [pair for pair in aligned if pair[0].industry_label != pair[1].industry_label]
            total.correct["industry_label"] += not wrong
            for expected, found in wrong:
                error(
                    expected.source_ref,
                    "industry_label",
                    expected.industry_label,
                    found.industry_label,
                )


def cost(config: Config, candidate: Candidate, answers: Sequence[Answer]) -> float:
    prices = config.model(candidate.vendor, candidate.tier)
    return sum(cost_usd(answer.usage, prices) for answer in answers if answer.usage)


@dataclass(frozen=True)
class RealChecks:
    """Validity of a model's answers on the real images. There is no truth for them."""

    documents: int
    documents_answered: int
    documents_passing_gates: int
    rows_returned: int
    rows_passing_gates: int
    diagnostics_passed: Counter

    @property
    def diagnostic_rate(self) -> tuple[int, int]:
        rows = max(EXPECTED_OFFERS["vision"], self.rows_returned)
        return self.diagnostics_passed.total(), rows * len(DIAGNOSTICS)


def check_real(answers: Sequence[Answer], known_insureds: set[str]) -> RealChecks:
    readings = [answer.reading for answer in answers]
    answered = [reading for reading in readings if reading]
    valid = [
        offer
        for reading in answered
        if not reading.document_failures
        for ref, offer in reading.offers.items()
        if ref not in reading.row_failures
    ]
    by_row = [set(DIAGNOSTICS) - set(warnings(offer, known_insureds)) for offer in valid]
    # Every surplus row costs the credit of a valid one, so an invented row can never help.
    expected = EXPECTED_OFFERS["vision"]
    returned = sum(len(answer.parsed.rows) for answer in answers if answer.parsed)
    credited = sorted(by_row, key=len, reverse=True)[
        : max(0, 2 * expected - max(returned, expected))
    ]
    return RealChecks(
        documents=len(answers),
        documents_answered=len(answered),
        documents_passing_gates=sum(reading.passes for reading in answered),
        rows_returned=returned,
        rows_passing_gates=len(valid),
        diagnostics_passed=Counter(name for names in credited for name in names),
    )


# Selection


@dataclass(frozen=True)
class Choice:
    candidate: Candidate
    passed_gate: bool


def _share(part: int, whole: int) -> Fraction:
    return Fraction(part, whole) if whole else Fraction(0)


def select_text(scores: Mapping[Candidate, Score], costs: Mapping[Candidate, float]) -> Choice:
    """Pick the cheapest model that passes, or the one closest to passing.

    min() keeps the first of equals, so mappings must be in the order of candidates().
    """
    passing = [candidate for candidate in scores if scores[candidate].passes]
    if passing:
        return Choice(min(passing, key=costs.__getitem__), True)
    best = min(scores, key=lambda c: (scores[c].row_errors, scores[c].field_errors, costs[c]))
    return Choice(best, False)


def vision_finalists(clean: Mapping[Candidate, Score], vendor: Vendor) -> list[Candidate]:
    """Return the vendor's models that pass the gate, or else its best on clean renders."""
    own = {candidate: result for candidate, result in clean.items() if candidate.vendor == vendor}
    if passing := [candidate for candidate, result in own.items() if result.passes]:
        return passing
    errors = {c: (result.row_errors, result.field_errors) for c, result in own.items()}
    return [candidate for candidate in own if errors[candidate] == min(errors.values())]


def degraded_leaders(degraded: Mapping[Candidate, Score]) -> list[Candidate]:
    """Each vendor's finalists with its highest accuracy on degraded renders."""
    share = {candidate: _share(*result.accuracy) for candidate, result in degraded.items()}
    best = {
        vendor: max(value for c, value in share.items() if c.vendor == vendor)
        for vendor in {c.vendor for c in share}
    }
    return [candidate for candidate in degraded if share[candidate] == best[candidate.vendor]]


def vision_rank(
    degraded: Mapping[Candidate, Score],
    real: Mapping[Candidate, RealChecks],
    costs: Mapping[Candidate, float],
) -> Callable[[Candidate], tuple]:
    """Sort key after the gate. Smaller is better."""

    def key(candidate: Candidate) -> tuple:
        return (
            -_share(*degraded[candidate].accuracy),
            # Models that were already behind did not read the real images.
            -_share(*real[candidate].diagnostic_rate) if candidate in real else 0,
            costs[candidate],
        )

    return key


def select_vision(
    clean: Mapping[Candidate, Score],
    degraded: Mapping[Candidate, Score],
    real: Mapping[Candidate, RealChecks],
    costs: Mapping[Candidate, float],
) -> tuple[dict[Vendor, Choice], Candidate]:
    """Return one reader per vendor and the provisional auditor."""
    rank = vision_rank(degraded, real, costs)
    readers = {}
    for vendor in VENDORS:
        best = min(vision_finalists(clean, vendor), key=rank)
        readers[vendor] = Choice(best, clean[best].passes)
    auditor = min(
        (choice.candidate for choice in readers.values()),
        key=lambda c: (clean[c].row_errors, clean[c].field_errors, *rank(c)),
    )
    return readers, auditor


# Blind agreement


def agreement_between(first: Sequence[Answer], second: Sequence[Answer]) -> dict[str, int]:
    """Compare two models' blind readings of the same documents, field by field."""
    counts = Counter(
        rows_seen_by_both=0,
        rows_seen_by_one=0,
        rows_agreeing_on_every_field=0,
        fields_agreeing=0,
        fields_compared=0,
    )
    for left, right in zip(first, second, strict=True):
        a = left.reading.offers if left.parsed else {}
        b = right.reading.offers if right.parsed else {}
        shared = a.keys() & b.keys()
        counts["rows_seen_by_both"] += len(shared)
        counts["rows_seen_by_one"] += len(a.keys() ^ b.keys())
        for ref in shared:
            differing = len(differing_fields(a[ref], b[ref]))
            counts["rows_agreeing_on_every_field"] += not differing
            counts["fields_agreeing"] += len(CRITICAL_FIELDS) - differing
            counts["fields_compared"] += len(CRITICAL_FIELDS)
    return dict(counts)


def agreement_of_readers(answers: Sequence[Sequence[Answer]]) -> list[dict[str, Any]]:
    """Count, per field, the rows on which all three, two or none of the readers agree."""
    votes = {name: Counter() for name in CRITICAL_FIELDS}
    for group in zip(*answers, strict=True):
        views = [answer.reading.offers if answer.parsed else {} for answer in group]
        for ref in set.intersection(*(set(view) for view in views)):
            for name in CRITICAL_FIELDS:
                values = Counter(getattr(view[ref], name) for view in views)
                votes[name][max(values.values())] += 1
    return [
        {
            "field": name,
            "rows_seen_by_all_three": counts.total(),
            "all_three_agree": counts[3],
            "two_agree": counts[2],
            "none_agree": counts[1],
        }
        for name, counts in votes.items()
    ]


# Run and report


def write_table(config: Config, name: str, rows: list[dict[str, Any]]) -> None:
    table = pd.DataFrame(rows)
    write_atomic(config.paths.outputs / "eval" / f"{name}.csv", table.to_csv(index=False))


def write_rules_first(path: Path, title: str, rules: str) -> None:
    """Put the rules on disk before the first call. An existing report is left for the rerun."""
    if not path.exists():
        write_atomic(path, f"# {title}\n\n{rules}")


def known_insureds(config: Config) -> set[str]:
    return {standardise_name(name) for name in load_master(config).quotes["insured_name"]}


def run(config: Config, client: LLMClient, documents: list[Document]) -> None:
    """Run the bake-off, write its tables and store the selected roles in the manifest."""
    report = config.paths.outputs / "eval" / "selection.md"
    write_rules_first(report, "Model selection", RULES)
    slices = build_slices(config, documents)
    everyone = candidates(config)

    answers = read_slices(
        config,
        client,
        [
            (TEXT, slices[TEXT], candidates(config, ("low_cost",))),
            (RENDERED_CLEAN, slices[RENDERED_CLEAN], candidates(config, ("low_cost",))),
        ],
    )
    if not any(score(found).passes for (name, _), found in answers.items() if name == TEXT):
        flagships = candidates(config, ("flagship",))
        answers |= read_slices(config, client, [(TEXT, slices[TEXT], flagships)])

    def scores(name: str) -> dict[Candidate, Score]:
        return {c: score(answers[name, c]) for c in everyone if (name, c) in answers}

    def costs(name: str) -> dict[Candidate, float]:
        return {c: cost(config, c, answers[name, c]) for c in everyone if (name, c) in answers}

    passed = {c.vendor for c, result in scores(RENDERED_CLEAN).items() if result.passes}
    second = [c for c in candidates(config, ("flagship",)) if c.vendor not in passed]
    answers |= read_slices(config, client, [(RENDERED_CLEAN, slices[RENDERED_CLEAN], second)])
    clean = scores(RENDERED_CLEAN)
    finalists = [c for vendor in VENDORS for c in vision_finalists(clean, vendor)]
    answers |= read_slices(
        config, client, [(RENDERED_DEGRADED, slices[RENDERED_DEGRADED], finalists)]
    )
    degraded = scores(RENDERED_DEGRADED)
    leaders = degraded_leaders(degraded)
    answers |= read_slices(config, client, [(REAL, slices[REAL], leaders)])
    insureds = known_insureds(config)
    real = {candidate: check_real(answers[REAL, candidate], insureds) for candidate in leaders}

    text = select_text(scores(TEXT), costs(TEXT))
    readers, auditor = select_vision(clean, degraded, real, costs(RENDERED_CLEAN))

    _write_tables(config, slices, answers, real, readers)
    write_atomic(report, _selection_report(config, answers, real, text, readers, auditor))
    update_manifest(
        config,
        roles={
            "text_reader": {"vendor": text.candidate.vendor, "model": text.candidate.model},
            "vision_readers": {v: choice.candidate.model for v, choice in readers.items()},
        },
        # Calibration adds the auditor to the roles. Until then production refuses to start.
        provisional_auditor={"vendor": auditor.vendor, "model": auditor.model},
    )
    print(f"Text reader: {text.candidate.model} (gate passed: {text.passed_gate})")
    for choice in readers.values():
        print(f"Vision reader: {choice.candidate.model} (gate passed: {choice.passed_gate})")
    print(f"Provisional auditor: {auditor.model}. See {report}")


def _identity(name: str, candidate: Candidate) -> dict[str, Any]:
    return {
        "slice": name,
        "vendor": candidate.vendor,
        "tier": candidate.tier,
        "model": candidate.model,
    }


def _distinct_sources(items: Sequence[Item]) -> int:
    return len({source for item in items for source in item.source_ids})


def _write_tables(
    config: Config,
    slices: Slices,
    answers: Answers,
    real: Mapping[Candidate, RealChecks],
    readers: Mapping[Vendor, Choice],
) -> None:
    write_table(
        config,
        "slices",
        [
            {
                "slice": name,
                "doc_id": item.doc_id,
                "document": item.label,
                "source_ids": " ".join(item.source_ids),
            }
            for name, items in slices.items()
            for item in items
        ],
    )
    outcomes, by_model, by_field, errors = [], [], [], []
    for (name, candidate), found in answers.items():
        identity = _identity(name, candidate)
        for answer in found:
            reading = answer.reading
            outcomes.append(
                {
                    **identity,
                    "doc_id": answer.item.doc_id,
                    "outcome": answer.outcome,
                    "rows": len(answer.parsed.rows) if answer.parsed else None,
                    "document_gate_failures": " ".join(reading.document_failures)
                    if reading
                    else None,
                    "row_gate_failures": json.dumps(reading.row_failures) if reading else None,
                }
            )
        if name == REAL:
            continue
        result = score(found)
        correct, possible = result.accuracy
        by_model.append(
            {
                **identity,
                "documents": len(found),
                "distinct_source_documents": _distinct_sources([a.item for a in found]),
                "documents_without_usable_answer": sum(a.parsed is None for a in found),
                "documents_passing_hard_gates": sum(
                    bool(a.reading and a.reading.passes) for a in found
                ),
                "expected_rows": result.expected_rows,
                "missing_rows": result.missing_rows,
                "extra_rows": result.extra_rows,
                "duplicate_rows": result.duplicate_rows,
                "documents_production_would_reject": result.rejected_documents,
                "field_errors_on_aligned_rows": result.field_errors,
                "fields_scored_on_aligned_rows": result.scored.total(),
                "correct_fields": correct,
                "fields_with_row_penalty": possible,
                "gate_passed": result.passes,
                "cost_usd": round(cost(config, candidate, found), 6),
            }
        )
        by_field += [
            {
                **identity,
                "field": field_name,
                "correct": result.correct[field_name],
                "scored_on_aligned_rows": result.scored[field_name],
                "scoreable_in_expected_rows": result.possible[field_name],
            }
            for field_name in CRITICAL_FIELDS
        ]
        errors += [{**identity, **error} for error in result.errors]
    write_table(config, "document_outcomes", outcomes)
    write_table(config, "scores_by_model", by_model)
    write_table(config, "scores_by_field", by_field)
    columns = ["slice", "vendor", "tier", "model", "doc_id", "source_ref", "field"]
    write_atomic(
        config.paths.outputs / "eval" / "score_errors.csv",
        pd.DataFrame(errors, columns=[*columns, "expected", "found"]).to_csv(index=False),
    )

    expected = EXPECTED_OFFERS["vision"]
    write_table(
        config,
        "real_image_checks",
        [
            {
                **_identity(REAL, candidate),
                "documents": checks.documents,
                "documents_answered": checks.documents_answered,
                "documents_passing_hard_gates": checks.documents_passing_gates,
                "expected_rows": expected,
                "rows_returned": checks.rows_returned,
                "rows_passing_hard_gates": checks.rows_passing_gates,
                **{f"rows_without_{name}": checks.diagnostics_passed[name] for name in DIAGNOSTICS},
                "diagnostics_passed": checks.diagnostic_rate[0],
                "diagnostics_possible": checks.diagnostic_rate[1],
                "cost_usd": round(cost(config, candidate, answers[REAL, candidate]), 6),
            }
            for candidate, checks in real.items()
        ],
    )
    write_table(
        config,
        "blind_agreement_pairs",
        [
            {
                "model_a": first.model,
                "model_b": second.model,
                "documents": len(answers[REAL, first]),
                **agreement_between(answers[REAL, first], answers[REAL, second]),
            }
            for first, second in combinations(real, 2)
            if first.vendor != second.vendor
        ],
    )
    write_table(
        config,
        "blind_agreement_readers",
        agreement_of_readers([answers[REAL, choice.candidate] for choice in readers.values()]),
    )


def _markdown_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def _gate(passed: bool) -> str:
    return "passed" if passed else "**failed**"


def _selection_report(
    config: Config,
    answers: Answers,
    real: Mapping[Candidate, RealChecks],
    text: Choice,
    readers: Mapping[Vendor, Choice],
    auditor: Candidate,
) -> str:
    roles = [("Text reader", text.candidate, _gate(text.passed_gate))]
    roles += [
        (f"Vision reader, {vendor}", choice.candidate, _gate(choice.passed_gate))
        for vendor, choice in readers.items()
    ]
    roles.append(("Auditor, provisional", auditor, "see calibration"))
    parts = [
        "# Model selection",
        RULES.strip(),
        "## Selected roles",
        _markdown_table(
            ("Role", "Model", "Gate"), [(role, c.model, gate) for role, c, gate in roles]
        ),
    ]
    failures = [role for role, _, gate in roles if "failed" in gate]
    if failures:
        parts.append(
            "No model passed the gate for: "
            + "; ".join(failures)
            + ". The least bad model is used and its errors are listed in `score_errors.csv`."
        )
    for (name, candidate), found in answers.items():
        if all(answer.outcome.startswith("error_") for answer in found):
            kinds = ", ".join(sorted({answer.outcome for answer in found}))
            parts.append(
                f"{candidate.model} was not evaluated on {name}: the vendor answered none of the "
                f"{len(found)} requests ({kinds}). Its row errors there do not measure accuracy."
            )
    if any(name == TEXT and candidate.tier == "flagship" for name, candidate in answers):
        parts.append("No low-cost model passed the text gate, so flagship models read text too.")
    for name in (TEXT, RENDERED_CLEAN, RENDERED_DEGRADED):
        rows = []
        for (slice_name, candidate), found in answers.items():
            if slice_name != name:
                continue
            result = score(found)
            correct, possible = result.accuracy
            rows.append(
                (
                    candidate.model,
                    f"{sum(a.parsed is not None for a in found)} / {len(found)}",
                    f"{result.row_errors} / {result.expected_rows}",
                    f"{result.field_errors} / {result.scored.total()}",
                    f"{correct} / {possible}",
                    f"{cost(config, candidate, found):.4f}",
                )
            )
        items = next(found for (slice_name, _), found in answers.items() if slice_name == name)
        parts += [
            f"## {name}: {len(items)} documents from "
            f"{_distinct_sources([answer.item for answer in items])} distinct sources",
            _markdown_table(
                (
                    "Model",
                    "Usable answers",
                    "Row errors / expected rows",
                    "Field errors / fields on aligned rows",
                    "Correct fields / possible, with row penalty",
                    "Cost (USD)",
                ),
                rows,
            ),
        ]
    parts += [
        f"## {REAL}: validity checks, not accuracy",
        "No truth exists for these images. A value misread identically by two vendors passes "
        "every check here.",
        _markdown_table(
            (
                "Model",
                "Usable answers",
                "Documents passing hard gates",
                "Rows returned / expected",
                "Diagnostics passed",
            ),
            [
                (
                    candidate.model,
                    f"{checks.documents_answered} / {checks.documents}",
                    f"{checks.documents_passing_gates} / {checks.documents}",
                    f"{checks.rows_returned} / {EXPECTED_OFFERS['vision']}",
                    "{} / {}".format(*checks.diagnostic_rate),
                )
                for candidate, checks in real.items()
            ],
        ),
        "Blind agreement between vendors on these images is in `blind_agreement_pairs.csv` and "
        "`blind_agreement_readers.csv`.",
    ]
    return "\n\n".join(parts) + "\n"


# Estimate

# Generous allowances for the rough estimate. One smoke-test image took about 1,000 tokens.
IMAGE_TOKENS = 5_000
CHARACTERS_PER_TOKEN = 3
OUTPUT_TOKENS_PER_DOCUMENT = 2_000
OUTPUT_TOKENS_PER_ROW = 500


def estimate(config: Config, documents: list[Document]) -> list[dict[str, Any]]:
    """Print calls and cost per model before a live run. Nothing is sent.

    "planned" is the run in which every low-cost model passes its gates. "most" is the run in
    which every one fails, so flagship models read everything too. The ceiling prices every call
    of that run at the output limit. Retries are not included.
    """
    slices = build_slices(config, documents)

    def tokens(name: str) -> tuple[int, int, int]:
        items = slices[name]
        prompt = (len(EXTRACT_PROMPT) + len(canonical_json(wire_schema(DocumentObject)))) // (
            CHARACTERS_PER_TOKEN
        )
        read = sum(
            IMAGE_TOKENS
            if isinstance(item.content, Image)
            else len(item.content) // CHARACTERS_PER_TOKEN
            for item in items
        )
        rows = sum(len(item.truth.rows) for item in items if item.truth)
        if name == REAL:
            rows = EXPECTED_OFFERS["vision"]
        written = len(items) * OUTPUT_TOKENS_PER_DOCUMENT + rows * OUTPUT_TOKENS_PER_ROW
        return len(items), read + len(items) * prompt, written

    audit_prompt = (len(AUDIT_PROMPT) + len(canonical_json(wire_schema(AuditAnswer)))) // (
        CHARACTERS_PER_TOKEN
    )
    audit = (
        CALIBRATION_CASES,
        CALIBRATION_CASES * (IMAGE_TOKENS + audit_prompt + 200),
        CALIBRATION_CASES * OUTPUT_TOKENS_PER_DOCUMENT,
    )
    rows = []
    for candidate in candidates(config):
        reading = [tokens(name) for name in (TEXT, RENDERED_CLEAN, RENDERED_DEGRADED, REAL)]
        low_cost = candidate.tier == "low_cost"
        planned = [*reading, audit] if low_cost else []
        # One finalist per vendor is calibrated, and the flagship model is the dearer one.
        most = reading if low_cost else [*reading, audit]
        prices = config.model(candidate.vendor, candidate.tier)

        def price(
            work: list[tuple[int, int, int]], prices=prices, output_limit: int | None = None
        ) -> float:
            # Cache writes can cost more than plain input, so the dearer price applies.
            dearest = max(prices.input_usd_per_mtok, prices.cache_write_usd_per_mtok or 0)
            written = sum(
                calls * output_limit if output_limit else output for calls, _, output in work
            )
            read = sum(sent for _, sent, _ in work)
            return (read * dearest + written * prices.output_usd_per_mtok) / 1_000_000

        rows.append(
            {
                "model": candidate.model,
                "planned_calls": sum(calls for calls, _, _ in planned),
                "planned_usd": price(planned),
                "most_calls": sum(calls for calls, _, _ in most),
                "most_usd": price(most),
                "ceiling_usd": price(most, output_limit=config.request.max_output_tokens),
            }
        )
    amounts = [name for name in rows[0] if name != "model"]
    rows.append({"model": "total", **{name: sum(row[name] for row in rows) for name in amounts}})
    print(f"{'model':24}" + "".join(f"{name:>16}" for name in amounts))
    for row in rows:
        cells = (f"{row[n]:.2f}" if n.endswith("usd") else str(row[n]) for n in amounts)
        print(f"{row['model']:24}" + "".join(f"{cell:>16}" for cell in cells))
    return rows
