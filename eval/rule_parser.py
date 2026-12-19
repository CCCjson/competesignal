"""Deterministic parser for the multi-page template (renewal notices and policy schedules).

Its output is the answer key for the text route. Every schedule entry is checked against the
section block that repeats it, so the parser either agrees with itself or raises ParseError.
"""

import re
from dataclasses import dataclass
from typing import get_args

from competesignal.schema import Country, Currency, DocumentObject, OfferRow, ProductLine

PRODUCTS = {name.lower(): name for name in get_args(ProductLine)}
DOC_TYPES = {"RENEWAL NOTICE": "renewal_notice", "POLICY SCHEDULE": "policy_schedule"}
SCHEDULE_COLUMNS = ["Section", "Class of Business", "Sum Insured / Limit", "Excess", "Premium"]
INDUSTRY_LABELS = (
    "Business",
    "Industry",
    "Industri / Industry",
    "Perihal Perniagaan / Nature of Business",
)
MONEY = rf"(?:{'|'.join(get_args(Currency))}) ?\d{{1,3}}(?:,\d{{3}})*"
# Which line of a section block repeats the sum insured or limit depends on the product.
BLOCK_LIMIT = {
    "Property / Fire": rf"\s*Total +({MONEY})",
    "Burglary": rf"\s*Total +({MONEY})",
    "Workmen's Compensation": rf"Policy Limit of Liability: ({MONEY}) .*",
    "Public Liability": rf"Limit of Liability: ({MONEY}) .*",
    "Business Interruption": rf"Limit of Liability: ({MONEY}) .*",
}


class ParseError(Exception):
    """The text does not have the structure a parser expects."""


@dataclass(frozen=True)
class Money:
    currency: str
    amount: float


@dataclass(frozen=True)
class Section:
    """One insured section, as printed in the schedule table or in its own block."""

    product_line: str
    limit: Money
    deductible: Money
    premium: Money


def parse_money(text: str) -> Money:
    """Parse "AUD 1,000" or "AUD1,000"."""
    if not re.fullmatch(MONEY, text):
        raise ParseError(f"Not an amount: {text!r}")
    return Money(text[:3], float(text[3:].replace(",", "")))


def parse_product(text: str) -> str:
    if product := PRODUCTS.get(text.strip().lower()):
        return product
    raise ParseError(f"Unknown product line: {text!r}")


def split_code(industry: str) -> tuple[str, str | None]:
    """Separate an industry line from the PIAM code that can follow it in brackets."""
    match = re.fullmatch(r"(.+) \((\d{4})\)", industry)
    return (match[1], match[2]) if match else (industry, None)


def is_template(text: str) -> bool:
    return "Schedule of Cover" in text and "Premium Summary" in text


def _only(pattern: str, text: str, required: bool = True) -> str | None:
    """Return the first group of the one line that matches, refusing repeated lines."""
    found = re.findall(rf"^{pattern}$", text, re.MULTILINE)
    if len(found) > 1 or (required and not found):
        raise ParseError(f"{len(found)} lines match {pattern!r}")
    return found[0] if found else None


def _between(text: str, start: str, end: str) -> tuple[str, str, str]:
    """Split text at the first line equal to start and the next line equal to end."""
    parts = re.split(rf"^{start}$", text, maxsplit=1, flags=re.MULTILINE)
    rest = re.split(rf"^{end}", parts[-1], maxsplit=1, flags=re.MULTILINE)
    if len(parts) != 2 or len(rest) != 2:
        raise ParseError(f"No text between {start!r} and {end!r}")
    return parts[0], rest[0], rest[1]


def _schedule(text: str) -> dict[int, Section]:
    """Read the schedule table. Cells are separated by line breaks (PDF) or bars (DOCX)."""
    cells = [cell.strip() for cell in re.split(r"\n| \| ", text) if cell.strip()]
    width = len(SCHEDULE_COLUMNS)
    if cells[:width] != SCHEDULE_COLUMNS or len(cells) % width:
        raise ParseError("Unexpected schedule table")
    entries = {}
    for start in range(width, len(cells), width):
        name, business, limit, excess, premium = cells[start : start + width]
        number = len(entries) + 1
        if name != f"Section {number}":
            raise ParseError(f"Expected Section {number}, found {name!r}")
        entries[number] = Section(
            parse_product(business.split(" - ")[0]),
            parse_money(limit),
            parse_money(excess),
            parse_money(premium),
        )
    return entries


def _blocks(text: str) -> dict[int, Section]:
    """Read the section blocks, which repeat the figures of the schedule table."""
    _, *parts = re.split(r"^SECTION (\d+) - (.+)$", text, flags=re.MULTILINE)
    blocks = {}
    for number, name, body in zip(parts[::3], parts[1::3], parts[2::3], strict=True):
        if int(number) in blocks:
            raise ParseError(f"Section {number} has two blocks")
        product = parse_product(name)
        blocks[int(number)] = Section(
            product,
            parse_money(_only(BLOCK_LIMIT[product], body)),
            parse_money(_only(rf"Excess: ({MONEY}) .*", body)),
            parse_money(_only(rf"Premium: ({MONEY})", body)),
        )
    return blocks


def parse_template(text: str) -> DocumentObject:
    """Read a template. Text after the premium summary repeats totals and is ignored."""
    header, schedule_text, rest = _between(text, "Schedule of Cover", "(?=SECTION 1 - )")
    block_text, _, after = rest.partition("\nPremium Summary\n")
    summary, signed, _ = after.partition("\nSigned for and on behalf of the Company")
    if not signed:
        raise ParseError("The premium summary is incomplete")

    schedule, blocks = _schedule(schedule_text), _blocks(block_text)
    if schedule != blocks:
        raise ParseError(f"Schedule and section blocks differ: {schedule} / {blocks}")
    lines = [line.strip() for line in header.splitlines() if line.strip()]
    if len(lines) < 2 or lines[1] not in DOC_TYPES:
        raise ParseError("No document type under the insurer name")
    doc_type = DOC_TYPES[lines[1]]
    # The industry line is the last of the header, and a PDF can wrap it.
    labels = "|".join(re.escape(label) for label in INDUSTRY_LABELS)
    industry = re.search(rf"^(?:{labels}): (.+)\Z", header, re.MULTILINE | re.DOTALL)
    if not industry:
        raise ParseError("No industry line at the end of the header")
    industry_text, industry_code = split_code(" ".join(industry[1].split()))

    base = parse_money(_only(rf"Total Base Premium: ({MONEY})", summary))
    tax = _only(rf"(?:GST|SST) \(\d+%\): ({MONEY})", summary, required=False)
    amounts = [base, *([parse_money(tax)] if tax else [])]
    amounts += [m for s in schedule.values() for m in (s.limit, s.deductible, s.premium)]
    if len({money.currency for money in amounts}) != 1:
        raise ParseError("More than one currency")

    shared = {
        "insurer_name_raw": lines[0],
        "insurer_name_en": lines[0],
        "insured_name_raw": _only(r"Insured: (.+)", header),
        "country_printed": _only(rf"Address: .+, ({'|'.join(get_args(Country))})", header),
        "currency": base.currency,
        "tax_basis_printed": "pre_tax",
        "date_raw": _only(r"Period of Insurance: (\S+) to \S+ \(both dates inclusive\)", header),
        "date_type": "coverage_start",
        "raw_industry_text": industry_text,
        "industry_code_printed": industry_code,
        "industry_label": None,
        "broker_name": _only(r"Produced by: (.+)", summary),
        "uncertain_fields": [],
    }
    rows = [
        OfferRow(
            source_ref=f"Section {number}",
            product_line=section.product_line,
            premium=section.premium.amount,
            limit=section.limit.amount,
            deductible=section.deductible.amount,
            **shared,
        )
        for number, section in schedule.items()
    ]
    return DocumentObject(
        doc_type=doc_type,
        total_base_premium=base.amount,
        tax_amount_printed=parse_money(tax).amount if tax else None,
        previous_policy_number=_only(
            r"Previous Policy No\.: (.+)", header, required=doc_type == "renewal_notice"
        ),
        visible_refs=[row.source_ref for row in rows],
        rows=rows,
    )
