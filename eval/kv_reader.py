"""Deterministic reader for the single-page text quotes.

Five layouts are known. Each must match completely: an unknown label, a missing field or
unexpected text raises ParseError, because a guess would corrupt the answer key.
"""

import re
from dataclasses import dataclass

from competesignal.schema import DocumentObject, OfferRow
from eval.rule_parser import MONEY, ParseError, parse_money, parse_product, split_code

FIELDS = {"insurer", "insured", "product", "industry", "premium", "limit", "deductible", "date"}


@dataclass(frozen=True)
class LabelledLayout:
    """A layout of "label, separator, value" lines. title captures the insurer, if it is there."""

    title: str
    separator: str
    labels: dict[str, str]
    date_type: str


LABELLED = (
    LabelledLayout(
        title=r"(?P<insurer>.+) - Commercial Insurance Quotation",
        separator=": ",
        labels={
            "Insured": "insured",
            "Line of Business": "product",
            "Nature of Business": "industry",
            "Territory": "country",
            "Annual Premium": "premium",
            "Limit of Liability": "limit",
            "Deductible": "deductible",
            "Quotation Valid From": "date",
        },
        date_type="valid_from",
    ),
    LabelledLayout(
        title=r"(?P<insurer>.+) - Sebut Harga Insurans Perniagaan \(Commercial Quotation\)",
        separator=": ",
        labels={
            "Nama Syarikat Diinsuranskan / Insured Company Name": "insured",
            "Produk / Product": "product",
            "Industri / Industry": "industry",
            "Perihal Perniagaan / Nature of Business": "industry",
            "Premium Tahunan / Annual Premium": "premium",
            "Had Perlindungan / Coverage Limit": "limit",
            "Potongan / Deductible": "deductible",
            "Tarikh Kuat Kuasa / Effective Date": "date",
        },
        date_type="effective",
    ),
    LabelledLayout(
        title=r"Field \| Value",
        separator=" | ",
        labels={
            "Underwriter": "insurer",
            "Insured": "insured",
            "Product": "product",
            "Nature of Business": "industry",
            "Industry": "industry",
            "Territory": "country",
            "Annual Premium": "premium",
            "Limit of Liability": "limit",
            "Excess": "deductible",
            "Effective From": "date",
        },
        date_type="effective",
    ),
)
PROSE = re.compile(
    r"QUOTE SUMMARY\n"
    r"Underwriter: (?P<insurer>.+)\n"
    r"Insured: (?P<insured>.+)\n"
    r"Product: (?P<product>.+) cover for a client based in (?P<country>[A-Z]{2})"
    r" \((?P<industry>.+)\)\.\n"
    rf"We are pleased to confirm a premium of (?P<premium>{MONEY}) per annum, "
    rf"subject to a limit of (?P<limit>{MONEY}) and an excess of (?P<deductible>{MONEY})\. "
    r"This quote is effective from (?P<date>[\d-]+)\."
)
TERSE = re.compile(
    r"(?P<insurer>.+)\n"
    r"insured: (?P<insured>.+)\n"
    r"product : (?P<product>.+)\n"
    r"business: (?P<industry>.+?) +ctry: (?P<country>[A-Z]{2})\n"
    rf"premium\(annual\) ~ (?P<premium>{MONEY}) +limit (?P<limit>{MONEY})\n"
    rf"ded\. (?P<deductible>{MONEY}) \| eff (?P<date>[\d/]+)\n"
    r"\*scanned copy - formatting may be imperfect\*"
)


def _labelled(lines: list[str], layout: LabelledLayout, title: re.Match) -> dict[str, str]:
    values = title.groupdict()
    for line in lines:
        label, _, value = line.partition(layout.separator)
        name = layout.labels.get(label)
        if not name or name in values:
            raise ParseError(f"Unexpected line: {line!r}")
        values[name] = value.strip()
    return values


def _fields(text: str) -> tuple[dict[str, str], str]:
    """Return the printed values by field name, and the kind of date the layout prints."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ParseError("Empty document")
    for layout in LABELLED:
        if title := re.fullmatch(layout.title, lines[0]):
            return _labelled(lines[1:], layout, title), layout.date_type
    for pattern in (PROSE, TERSE):
        if match := pattern.fullmatch("\n".join(lines)):
            return match.groupdict(), "effective"
    raise ParseError(f"Unrecognised layout starting {lines[0]!r}")


def read_single(text: str) -> DocumentObject:
    """Read a one-offer quotation."""
    values, date_type = _fields(text)
    if missing := {name for name in FIELDS if not values.get(name)}:
        raise ParseError(f"Missing: {sorted(missing)}")
    premium, limit, deductible = (
        parse_money(values[name]) for name in ("premium", "limit", "deductible")
    )
    if len({premium.currency, limit.currency, deductible.currency}) != 1:
        raise ParseError("More than one currency")
    industry, code = split_code(values["industry"])
    row = OfferRow(
        source_ref="row_1",
        insurer_name_raw=values["insurer"],
        insurer_name_en=values["insurer"],
        insured_name_raw=values["insured"],
        country_printed=values.get("country"),
        currency=premium.currency,
        product_line=parse_product(values["product"]),
        premium=premium.amount,
        tax_basis_printed="not_stated",
        limit=limit.amount,
        deductible=deductible.amount,
        date_raw=values["date"],
        date_type=date_type,
        raw_industry_text=industry,
        industry_code_printed=code,
        industry_label=None,
        broker_name=None,
        uncertain_fields=[],
    )
    return DocumentObject(
        doc_type="quotation",
        total_base_premium=None,
        tax_amount_printed=None,
        previous_policy_number=None,
        visible_refs=["row_1"],
        rows=[row],
    )
