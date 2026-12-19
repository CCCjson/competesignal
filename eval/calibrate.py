"""Auditor calibration: how often each finalist catches an error planted in known truth."""

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from competesignal.config import VENDORS, Config, ConfigError, Vendor
from competesignal.ingest import DataError, Document
from competesignal.llm import LLMClient
from competesignal.llm.store import write_atomic
from competesignal.manifest import load_manifest, update_manifest
from competesignal.resolve import (
    CRITICAL_FIELDS,
    KNOWN_DEDUCTIBLES,
    KNOWN_LIMITS,
    AuditCase,
    Offer,
    audit_choices,
    audit_request,
    canonical_ref,
    read_document,
    text_value,
)
from competesignal.schema import AuditAnswer
from eval.bakeoff import CALIBRATION_CASES, ask, write_rules_first, write_table
from eval.render import COMPARISON, RenderedImage, render_benchmark
from eval.truth import build_truth

PHASE = "calibration"
DROPPED_ROW = "dropped_row"
# Kind of error and the field it changes. Each kind is planted once.
WRONG_VALUES = {
    "premium_digit": "premium",
    "premium_swapped_between_rows": "premium",
    "limit_replaced": "limit",
    "deductible_replaced": "deductible",
    "day_month_swapped": "effective_date",
    "insurer_replaced": "insurer",
    "product_replaced": "product_line",
    "industry_from_company_name": "industry_label",
}
# Digits are the most damaging misreading, so that kind fills the tenth place.
PLANTED_KINDS = (*WRONG_VALUES, DROPPED_ROW, "premium_digit")
# Words in insured names that point to another industry than the business description.
NAME_HINTS = {
    "agro": "Food Manufacturing",
    "apparel": "Retail Trade",
    "builders": "Construction",
    "contractors": "Construction",
    "hardware": "Retail Trade",
    "marine": "Logistics & Transport",
    "motors": "Logistics & Transport",
    "produce": "Food Manufacturing",
}

RULES = """\
## Rules, fixed before any run

- Every finalist gets the same cases on rendered images. In half of them one error is planted.
- Every case asks about fields with two candidates. On a planted field the wrong value stands for
  the majority and the true value for the minority. On a clean field it is the other way round.
  The auditor is not told which is which.
- A planted value is caught when the auditor chooses the true value, which is always among the
  candidates. A clean field is confirmed when it does the same. A dropped row is caught only when
  the missing reference is in the list of references the auditor sees.
- A false contradiction is a clean field on which the auditor chooses the wrong value or
  `neither`. A wrong pick is any field on which it chooses the wrong value. `cannot_tell`, or no
  usable answer, is an abstention: it is neither a catch nor a contradiction.
- There is no pass mark. The auditor is the finalist with the highest sum of two shares: planted
  errors caught, and clean fields confirmed. Rejecting everything therefore earns no more than
  accepting everything. Ties go to the fewest wrong picks, then the fewest abstentions. A
  remaining tie keeps the provisional auditor, then the vendor order anthropic, openai, google.

This is a screening exercise on a few sources. It does not guarantee reliability.
"""


@dataclass(frozen=True)
class PlantedCase:
    """An audit case and what is true about it."""

    audit: AuditCase
    kind: str | None
    planted_field: str | None
    truth: dict[str, str]
    missing_ref: str | None
    source_id: str


def _change_digit(premium: float, rng: random.Random) -> float:
    digits = list(f"{premium:.0f}")
    # Premiums are whole hundreds, so a change in the last two digits would stand out.
    position = rng.randrange(max(1, len(digits) - 2))
    options = [d for d in "123456789" + "0" * (position > 0) if d != digits[position]]
    digits[position] = rng.choice(options)
    return float("".join(digits))


def wrong_values(
    kind: str, offer: Offer, siblings: Sequence[Offer], market: Sequence[Offer], rng: random.Random
) -> list[Any]:
    """Return plausible wrong values of one kind for a row. Empty if the kind does not apply."""
    field = WRONG_VALUES[kind]
    if kind == "premium_digit":
        options = {_change_digit(offer.premium, rng)}
    elif kind == "premium_swapped_between_rows":
        options = {other.premium for other in siblings}
    elif kind == "limit_replaced":
        options = {float(value) for value in KNOWN_LIMITS}
    elif kind == "deductible_replaced":
        options = {float(value) for value in KNOWN_DEDUCTIBLES}
    elif kind == "day_month_swapped":
        date = offer.effective_date
        options = {date.replace(month=date.day, day=date.month)} if date.day <= 12 else set()
    elif kind == "industry_from_company_name":
        options = {NAME_HINTS[word] for word in offer.insured.split() if word in NAME_HINTS}
    else:
        options = {getattr(other, field) for other in market}
    return sorted(options - {getattr(offer, field)})


def build_cases(
    images: Sequence[RenderedImage], seed: int, total: int = CALIBRATION_CASES
) -> list[PlantedCase]:
    """Build the cases, each on the applicable row whose source has been used least."""
    rng = random.Random(f"{seed}|calibration")
    rows = [
        (image, offers, offer, source)
        for image in images
        for offers in [list(read_document(image.truth).offers.values())]
        for offer, source in zip(offers, image.source_ids, strict=True)
    ]
    markets: dict[str, list[Offer]] = {}
    for _, _, offer, _ in rows:
        markets.setdefault(offer.country, []).append(offer)
    used: Counter = Counter()

    def false_values(image_offers: list[Offer], offer: Offer) -> dict[str, list[Any]]:
        siblings = [other for other in image_offers if other is not offer]
        return {
            kind: values
            for kind in WRONG_VALUES
            if (values := wrong_values(kind, offer, siblings, markets[offer.country], rng))
        }

    def pick(applies) -> tuple:
        options = [row for row in rows if applies(row)]
        if not options:
            raise DataError("No rendered image suits one of the planted errors")
        least = min(used[source] for *_, source in options)
        chosen = rng.choice([row for row in options if used[row[-1]] == least])
        used[chosen[-1]] += 1
        return chosen

    def build(number: int, kind: str | None) -> PlantedCase:
        if kind == DROPPED_ROW:
            image, offers, offer, source = pick(lambda row: row[0].variant == COMPARISON)
        else:
            image, offers, offer, source = pick(
                lambda row: kind is None or kind in false_values(row[1], row[2])
            )
        wrong = false_values(offers, offer)
        planted = WRONG_VALUES.get(kind)
        # A planted case also asks about one clean field, as disputed rows in production may.
        clean = [k for k in wrong if WRONG_VALUES[k] != planted]
        chosen = {} if planted is None else {planted: kind}
        for other in rng.sample(clean, len(clean)):
            if len(chosen) == 2:
                break
            chosen.setdefault(WRONG_VALUES[other], other)
        # A fixed order, so that the position of a field does not reveal the planted one.
        chosen = {field: chosen[field] for field in CRITICAL_FIELDS if field in chosen}
        truth = {field: text_value(getattr(offer, field)) for field in chosen}
        missing = None
        if kind == DROPPED_ROW:
            missing = rng.choice([other.source_ref for other in offers if other is not offer])
        return PlantedCase(
            audit=AuditCase(
                doc_id=f"case_{number:02}_{image.id}",
                doc_label=f"rendered/{image.id}",
                content=image.content,
                source_ref=offer.source_ref,
                candidates={
                    field: (truth[field], text_value(rng.choice(wrong[source_kind])))
                    for field, source_kind in chosen.items()
                },
            ),
            kind=kind,
            planted_field=planted,
            truth=truth,
            missing_ref=missing,
            source_id=source,
        )

    planted_total = total // 2
    kinds = [PLANTED_KINDS[i % len(PLANTED_KINDS)] for i in range(planted_total)]
    kinds += [None] * (total - planted_total)
    return [build(number, kind) for number, kind in enumerate(kinds, start=1)]


def judge(case: PlantedCase, answer: AuditAnswer | None, seed: int) -> dict[str, int]:
    """Count one answer under the rules above."""
    choices = audit_choices(case.audit, answer, seed)
    counts = Counter(
        planted=0,
        caught=0,
        clean_fields=0,
        clean_confirmed=0,
        false_contradictions=0,
        fields_asked=len(choices),
        wrong_picks=0,
        abstentions=0,
    )
    if case.missing_ref is not None:
        seen = [canonical_ref(ref) for ref in answer.visible_refs] if answer else []
        counts["planted"] += 1
        counts["caught"] += case.missing_ref in seen
    for field, choice in choices.items():
        contradicts_truth = choice not in (case.truth[field], "cannot_tell")
        counts["wrong_picks"] += contradicts_truth and choice != "neither"
        counts["abstentions"] += choice == "cannot_tell"
        if field == case.planted_field:
            counts["planted"] += 1
            counts["caught"] += choice == case.truth[field]
        else:
            counts["clean_fields"] += 1
            counts["clean_confirmed"] += choice == case.truth[field]
            counts["false_contradictions"] += contradicts_truth
    return dict(counts)


def select_auditor(counts: Mapping[Vendor, Mapping[str, int]], provisional: Vendor) -> Vendor:
    return min(
        counts,
        key=lambda vendor: (
            -Fraction(counts[vendor]["caught"], counts[vendor]["planted"])
            - Fraction(counts[vendor]["clean_confirmed"], counts[vendor]["clean_fields"]),
            counts[vendor]["wrong_picks"],
            counts[vendor]["abstentions"],
            vendor != provisional,
            VENDORS.index(vendor),
        ),
    )


def run(config: Config, client: LLMClient, documents: list[Document]) -> None:
    """Calibrate the three vision readers as auditors and finalise the auditor role."""
    report = config.paths.outputs / "eval" / "calibration.md"
    write_rules_first(report, "Auditor calibration", RULES)
    manifest = load_manifest(config)
    if "roles" not in manifest:
        raise ConfigError("Calibration needs the bake-off first. Run: competesignal eval bakeoff")
    roles = manifest["roles"]
    finalists = roles["vision_readers"]
    provisional = manifest["provisional_auditor"]
    cases = build_cases(render_benchmark(config, build_truth(documents)), config.seed)
    plan = [(vendor, case) for vendor in finalists for case in cases]
    results = ask(
        config,
        client,
        [
            audit_request(case.audit, vendor, finalists[vendor], PHASE, config.seed)
            for vendor, case in plan
        ],
    )
    details, totals, answered = [], {vendor: Counter() for vendor in finalists}, set()
    for (vendor, case), result in zip(plan, results, strict=True):
        answer = None if isinstance(result, str) else result.parsed
        if answer:
            answered.add(vendor)
        counts = judge(case, answer, config.seed)
        totals[vendor].update(counts)
        choices = audit_choices(case.audit, answer, config.seed)
        details.append(
            {
                "vendor": vendor,
                "model": finalists[vendor],
                "case": case.audit.doc_id,
                "source_document": case.source_id,
                "source_ref": case.audit.source_ref,
                "planted_error": case.kind or "none",
                "planted_field": case.planted_field or "",
                "dropped_ref": case.missing_ref or "",
                "outcome": result if isinstance(result, str) else result.outcome,
                "truth": "; ".join(f"{k}={v}" for k, v in case.truth.items()),
                "chosen": "; ".join(f"{k}={v}" for k, v in choices.items()),
                **counts,
            }
        )
    sources = len({case.source_id for case in cases})
    if not answered:
        raise ConfigError(
            "No finalist gave a usable answer in the calibration, so no auditor was chosen. "
            "Run it again when the vendors respond."
        )
    auditor = select_auditor(
        {vendor: counts for vendor, counts in totals.items() if vendor in answered},
        provisional["vendor"],
    )
    table = [
        {
            "vendor": vendor,
            "model": finalists[vendor],
            "cases": len(cases),
            "distinct_source_documents": sources,
            **counts,
        }
        for vendor, counts in totals.items()
    ]
    write_table(config, "calibration_cases", details)
    write_table(config, "calibration_counts", table)
    lines = [
        "# Auditor calibration",
        RULES.strip(),
        "## Result",
        f"{len(cases)} cases per finalist, built from {sources} distinct source quotes.",
        "\n".join(
            [
                "| Model | Caught / planted | Confirmed / clean fields "
                "| False contradictions / clean fields "
                "| Wrong picks / fields | Abstentions / fields |",
                "| --- | --- | --- | --- | --- | --- |",
                *(
                    f"| {row['model']} | {row['caught']} / {row['planted']} "
                    f"| {row['clean_confirmed']} / {row['clean_fields']} "
                    f"| {row['false_contradictions']} / {row['clean_fields']} "
                    f"| {row['wrong_picks']} / {row['fields_asked']} "
                    f"| {row['abstentions']} / {row['fields_asked']} |"
                    for row in table
                ),
            ]
        ),
        f"Auditor: {finalists[auditor]}. Provisional choice: {provisional['model']}.",
    ]
    write_atomic(report, "\n\n".join(lines) + "\n")
    update_manifest(
        config, roles={**roles, "auditor": {"vendor": auditor, "model": finalists[auditor]}}
    )
    print(f"Auditor: {finalists[auditor]}. See {report}")
