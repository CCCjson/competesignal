"""Stage 3: derive fields, apply hard gates, and resolve readings of the same document."""

import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime

from competesignal.config import Vendor
from competesignal.llm import Image, Request
from competesignal.normalise import SECTION, standardise_name
from competesignal.prompts import AUDIT_PROMPT, AUDIT_PROMPT_ID, AUDIT_PROMPT_VERSION
from competesignal.schema import SCHEMA_VERSION, AuditAnswer, DocumentObject, OfferRow

CURRENCY_COUNTRY = {"HKD": "HK", "MYR": "MY", "AUD": "AU"}
TEMPLATE_TAX_BASES = {"pre_tax", "tax_exempt"}
# Text that supports a critical field and must come from a reader who read that field so.
SUPPORTING_FIELDS = {
    "insurer": ("insurer_name_raw", "insurer_name_en"),
    "insured": ("insured_name_raw",),
    "country": ("country_source",),
    "effective_date": ("date_type",),
    "industry_label": ("raw_industry_text", "industry_code_printed"),
}
# source_ref is compared first and is used to align rows.
CRITICAL_FIELDS = (
    "insurer",
    "insured",
    "product_line",
    "currency",
    "country",
    "premium",
    "limit",
    "deductible",
    "effective_date",
    "industry_label",
    "tax_basis",
)
KNOWN_LIMITS = {500_000, 1_000_000, 2_000_000, 5_000_000}
KNOWN_DEDUCTIBLES = {1_000, 2_500, 5_000, 10_000}


@dataclass(frozen=True)
class Offer:
    """One offer row after derivation. Field names are the columns of every later table."""

    source_ref: str
    insurer: str
    insured: str
    country: str | None
    country_source: str | None
    currency: str | None
    product_line: str | None
    premium: float | None
    tax_basis: str
    limit: float | None
    deductible: float | None
    effective_date: date | None
    date_type: str | None
    industry_label: str | None
    raw_industry_text: str | None
    industry_code_printed: str | None
    insurer_name_raw: str | None
    insurer_name_en: str | None
    insured_name_raw: str | None
    broker_name: str | None
    uncertain_fields: tuple[str, ...]


@dataclass(frozen=True)
class Reading:
    """One reader's view of a document after derivation and hard gates.

    document_failures exclude every row. row_failures exclude single rows.
    """

    doc_type: str | None
    offers: dict[str, Offer]
    total_base_premium: float | None = None
    document_failures: tuple[str, ...] = ()
    row_failures: dict[str, tuple[str, ...]] = field(default_factory=dict)
    visible_refs: tuple[str, ...] = ()
    duplicate_refs: frozenset[str] = frozenset()

    @property
    def passes(self) -> bool:
        return bool(self.offers) and not self.document_failures and not self.row_failures


def parse_date(text: str | None) -> date | None:
    """Parse the three printed forms. Slash dates are day/month/year."""
    for pattern in ("%Y-%m-%d", "%d/%m/%Y", "%d %b %Y", "%d %B %Y"):
        try:
            return datetime.strptime((text or "").strip(), pattern).date()
        except ValueError:
            continue
    return None


def canonical_ref(ref: str | None) -> str:
    """Give a section or quote reference one spelling. Other text is returned as it is."""
    text = " ".join((ref or "").split())
    if match := re.fullmatch(r"(?:section\s*)?(\d{1,2})", text, re.IGNORECASE):
        return f"{SECTION}{int(match[1])}"
    if match := re.fullmatch(r"RQ\s*-?\s*(\d+)", text, re.IGNORECASE):
        return f"RQ-{match[1]}"
    return text


def is_numbered(ref: str) -> bool:
    return ref.startswith((SECTION, "RQ-"))


def _document_refs(document: DocumentObject) -> tuple[list[str], list[str]]:
    """Return the row and visible references. One offer without a number is row_1."""
    refs = [canonical_ref(row.source_ref) for row in document.rows]
    visible = [canonical_ref(ref) for ref in document.visible_refs]
    if len(refs) == len(visible) == 1 and visible[0]:
        names = {ref for ref in refs + visible if ref and ref != "row_1"}
        if len(names) <= 1 and not any(map(is_numbered, names)):
            return ["row_1"], ["row_1"]
    return refs, visible


def derive(row: OfferRow, source_ref: str) -> Offer:
    """Compute the fields that code, not a model, is responsible for."""
    country, country_source = row.country_printed, "printed"
    if country is None:
        country = CURRENCY_COUNTRY.get(row.currency or "")
        country_source = "currency_derived" if country else None
    return Offer(
        source_ref=source_ref,
        insurer=standardise_name(row.insurer_name_raw),
        insured=standardise_name(row.insured_name_raw),
        country=country,
        country_source=country_source,
        currency=row.currency,
        product_line=row.product_line,
        premium=row.premium,
        tax_basis="tax_exempt" if country == "HK" else row.tax_basis_printed or "not_stated",
        limit=row.limit,
        deductible=row.deductible,
        effective_date=parse_date(row.date_raw),
        date_type=row.date_type,
        industry_label=row.industry_label,
        raw_industry_text=row.raw_industry_text,
        industry_code_printed=row.industry_code_printed,
        insurer_name_raw=row.insurer_name_raw,
        insurer_name_en=row.insurer_name_en,
        insured_name_raw=row.insured_name_raw,
        broker_name=row.broker_name,
        uncertain_fields=tuple(row.uncertain_fields),
    )


def row_gates(offer: Offer) -> tuple[str, ...]:
    """Return the hard gates a row fails."""
    checks = {
        "premium": offer.premium is not None and offer.premium > 0,
        "limit": offer.limit is not None and offer.limit > 0,
        "deductible": offer.deductible is not None
        and offer.limit is not None
        and 0 <= offer.deductible < offer.limit,
        "currency_country": offer.currency is not None
        and CURRENCY_COUNTRY[offer.currency] == offer.country,
        "product_line": offer.product_line is not None,
        "industry_label": offer.industry_label is not None,
        "effective_date": offer.effective_date is not None,
        "template_tax_basis": not offer.source_ref.startswith(SECTION)
        or offer.tax_basis in TEMPLATE_TAX_BASES,
    }
    return tuple(name for name, passed in checks.items() if not passed)


def warnings(offer: Offer, known_insureds: set[str]) -> tuple[str, ...]:
    """Return patterns of this dataset that a row breaks. They never exclude a row."""
    ratio = offer.premium / offer.limit if offer.premium and offer.limit else 0
    checks = {
        "unusual_limit": offer.limit in KNOWN_LIMITS,
        "unusual_deductible": offer.deductible in KNOWN_DEDUCTIBLES,
        "premium_not_multiple_of_100": bool(offer.premium) and offer.premium % 100 == 0,
        "premium_to_limit_ratio": 0.0005 <= ratio <= 0.20,
        "insured_not_in_master": offer.insured in known_insureds,
    }
    return tuple(name for name, normal in checks.items() if not normal)


def read_document(document: DocumentObject) -> Reading:
    """Derive every row of one model answer and apply the hard gates."""
    refs, visible = _document_refs(document)
    failures = []
    if not refs:
        failures.append("no_rows")
    if len(set(refs)) != len(refs):
        failures.append("duplicate_refs")
    if set(refs) != set(visible):
        failures.append("refs_not_complete")
    if any(ref.startswith(SECTION) for ref in refs):
        premiums = [row.premium or 0 for row in document.rows]
        total = document.total_base_premium
        if total is None or abs(sum(premiums) - total) > 0.01:
            failures.append("section_sum")
    offers = {ref: derive(row, ref) for ref, row in zip(refs, document.rows, strict=True)}
    row_failures = {ref: failed for ref, offer in offers.items() if (failed := row_gates(offer))}
    return Reading(
        document.doc_type,
        offers,
        document.total_base_premium,
        tuple(failures),
        row_failures,
        tuple(dict.fromkeys(visible)),
        frozenset(ref for ref, count in Counter(refs).items() if count > 1),
    )


def differing_fields(first: Offer, second: Offer) -> tuple[str, ...]:
    """Return the critical fields on which two offers with the same reference differ."""
    return tuple(name for name in CRITICAL_FIELDS if getattr(first, name) != getattr(second, name))


@dataclass(frozen=True)
class AuditCase:
    """One disputed row. candidates maps each disputed field to its distinct values."""

    doc_id: str
    doc_label: str
    content: str | Image
    source_ref: str
    candidates: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class Decision:
    """What happens to one row. offer is set when the row is accepted or awaits an audit."""

    source_ref: str
    status: str
    offer: Offer | None = None
    disputed: dict[str, tuple[str, ...]] = field(default_factory=dict)
    reason: str = ""


def shuffled_candidates(case: AuditCase, seed: int) -> dict[str, list[str]]:
    """Order candidates at random but reproducibly, so position says nothing about support."""
    result = {}
    for name, values in case.candidates.items():
        order = sorted(values)
        random.Random(f"{seed}|{case.doc_id}|{case.source_ref}|{name}").shuffle(order)
        result[name] = order
    return result


def audit_request(case: AuditCase, vendor: Vendor, model: str, phase: str, seed: int) -> Request:
    lines = [f"Reference: {case.source_ref}", "Disputed fields:"]
    for name, values in shuffled_candidates(case, seed).items():
        options = "; ".join(f"{chr(65 + i)} = {value}" for i, value in enumerate(values))
        lines.append(f"- {name}: {options}")
    return Request(
        vendor=vendor,
        model=model,
        prompt_id=AUDIT_PROMPT_ID,
        prompt_version=AUDIT_PROMPT_VERSION,
        instructions=AUDIT_PROMPT + "\n" + "\n".join(lines),
        content=case.content,
        schema=AuditAnswer,
        schema_version=SCHEMA_VERSION,
        phase=phase,
        role="auditor",
        doc_id=case.doc_id,
        doc_label=f"{case.doc_label} [{case.source_ref}]",
    )


def audit_choices(case: AuditCase, answer: AuditAnswer | None, seed: int) -> dict[str, str]:
    """Map the auditor's letters to values.

    An answer that is missing, unknown or given twice for a field is "cannot_tell".
    """
    items = answer.fields if answer else []
    times = Counter(item.field.strip() for item in items)
    given = {
        item.field.strip(): item.choice.strip() for item in items if times[item.field.strip()] == 1
    }
    choices = {}
    for name, values in shuffled_candidates(case, seed).items():
        choice = given.get(name, "")
        index = ord(choice.upper()) - 65 if len(choice) == 1 else -1
        if 0 <= index < len(values):
            choices[name] = values[index]
        else:
            choices[name] = "neither" if choice.lower() == "neither" else "cannot_tell"
    return choices


def text_value(value: object) -> str:
    """Write a field value the way an auditor sees it."""
    if value is None:
        return "not printed"
    return f"{value:.15g}" if isinstance(value, float) else str(value)


def resolve_readings(
    readings: Sequence[Reading | None], *, template: bool = False
) -> list[Decision]:
    """Apply the three-reader rules. Rows with status "needs_audit" wait for the auditor.

    Every reference that any reader saw gets a decision, so an omitted row is reported.
    template marks a document that is known to consist of numbered sections.
    """
    if len(readings) != 3:
        raise ValueError("Three independent readings are required")
    present = [reading for reading in readings if reading]
    refs = [ref for reading in present for ref in reading.offers]
    refs += [ref for reading in present for ref in reading.visible_refs]
    decisions = [_resolve_ref(ref, present) for ref in dict.fromkeys(refs)]
    if template:
        decisions = [
            decision
            if decision.offer is None or decision.source_ref.startswith(SECTION)
            else _exclude(decision, "not_a_template_section")
            for decision in decisions
        ]
    return _check_section_sum(present, decisions)


def _exclude(decision: Decision, reason: str) -> Decision:
    return replace(decision, status="excluded_hard_gate", offer=None, reason=reason)


def _resolve_ref(ref: str, readings: list[Reading]) -> Decision:
    if any(ref in reading.duplicate_refs for reading in readings):
        return Decision(ref, "excluded_hard_gate", reason="duplicate_refs")
    holders = [reading for reading in readings if ref in reading.offers]
    if len(holders) < 3:
        return Decision(ref, "excluded_alignment", reason=f"read by {len(holders)} of 3 readers")
    failed = []
    for reading in holders:
        names = reading.row_failures.get(ref, ())
        if ref not in reading.visible_refs:
            names += ("refs_not_complete",)
        if names:
            failed.append(names)
    # Votes may not assemble a valid row out of readings that were invalid themselves.
    if len(failed) > 1:
        names = dict.fromkeys(name for names in failed for name in names)
        return Decision(ref, "excluded_hard_gate", reason=", ".join(names))
    return _resolve_row(ref, [reading.offers[ref] for reading in holders])


def _resolve_row(ref: str, offers: list[Offer]) -> Decision:
    majority, disputed, tied = {}, {}, []
    for name in CRITICAL_FIELDS:
        counts = Counter(getattr(offer, name) for offer in offers)
        value, votes = counts.most_common(1)[0]
        majority[name] = value
        if votes < 3:
            disputed[name] = tuple(text_value(option) for option in counts)
        if votes < 2:
            tied.append(name)
    if tied:
        return Decision(ref, "excluded_no_majority", None, disputed, ", ".join(tied))
    closest = max(
        offers, key=lambda offer: sum(getattr(offer, name) == majority[name] for name in majority)
    )
    supporting = {}
    for name, texts in SUPPORTING_FIELDS.items():
        source = next(o for o in (closest, *offers) if getattr(o, name) == majority[name])
        supporting |= {text: getattr(source, text) for text in texts}
    offer = replace(closest, **majority, **supporting)
    if failed := row_gates(offer):
        return Decision(ref, "excluded_hard_gate", None, disputed, ", ".join(failed))
    return Decision(ref, "needs_audit" if disputed else "accepted_unanimous", offer, disputed)


def _check_section_sum(readings: list[Reading], decisions: list[Decision]) -> list[Decision]:
    """Check that the resolved sections of a template add up to its printed total.

    A missing section makes the sum fail. A section that only one reader reports neither makes
    it fail nor turns an ordinary quotation into a template.
    """
    seen = Counter(
        ref
        for reading in readings
        for ref in {*reading.offers, *reading.visible_refs}
        if ref.startswith(SECTION)
    )
    if not any(votes >= 2 for votes in seen.values()):
        return decisions
    total, votes = Counter(reading.total_base_premium for reading in readings).most_common(1)[0]
    resolved = sum(decision.offer.premium for decision in decisions if decision.offer)
    if votes >= 2 and total is not None and abs(resolved - total) <= 0.01:
        return decisions
    return [
        _exclude(decision, "section_sum") if decision.offer else decision for decision in decisions
    ]


def refs_only_auditor_saw(decisions: Sequence[Decision], answer: AuditAnswer) -> list[Decision]:
    """Report numbered offers that no reader returned or listed."""
    known = {decision.source_ref for decision in decisions}
    seen = dict.fromkeys(canonical_ref(ref) for ref in answer.visible_refs)
    return [
        Decision(ref, "excluded_alignment", reason="seen only by the auditor")
        for ref in seen
        if is_numbered(ref) and ref not in known
    ]


def apply_audit(decision: Decision, choices: dict[str, str]) -> Decision:
    """Accept a disputed row only if the auditor confirms the majority value of every field."""
    vetoed = [
        f"{name}={choices[name]}"
        for name in decision.disputed
        if choices[name] != text_value(getattr(decision.offer, name))
    ]
    if vetoed:
        return replace(decision, status="excluded_audit_veto", offer=None, reason="; ".join(vetoed))
    return replace(decision, status="accepted_majority_audited")


def matches_truth(reading: Reading, truth: Reading) -> bool:
    """Compare with a parser reading. A field the parser leaves empty is not compared."""
    if reading.offers.keys() != truth.offers.keys():
        return False
    return not any(
        getattr(truth.offers[ref], name) is not None
        for ref, offer in reading.offers.items()
        for name in differing_fields(offer, truth.offers[ref])
    )
