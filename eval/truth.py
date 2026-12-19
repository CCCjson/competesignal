"""Parser answers for every text document: the answer key and the provisional offer table."""

import json
from collections import Counter
from typing import Any, get_args

import pandas as pd

from competesignal.config import Config
from competesignal.extract import offer_record
from competesignal.ingest import DataError, Document, ingest
from competesignal.llm.store import write_atomic
from competesignal.resolve import Reading, read_document
from competesignal.schema import DocumentObject, IndustryLabel
from eval.kv_reader import read_single
from eval.rule_parser import ParseError, is_template, parse_template

PROVISIONAL = "parser_provisional"
EXPECTED = {
    "templates": 154,
    "template_rows": 350,
    "five_section_templates": 8,
    "templates_where_sections_sum_to_base_premium": 154,
    "single_documents": 17,
    "single_rows": 17,
    "single_rows_with_every_field": 17,
    "rows_with_parsed_date": 367,
    "documents_without_document_failures": 171,
}
REQUIRED = (
    "insurer_name_raw",
    "insured_name_raw",
    "product_line",
    "currency",
    "premium",
    "limit",
    "deductible",
    "date_raw",
)
# Every business description printed in the text documents, read and labelled one by one.
INDUSTRY_PHRASES = {
    "general contractor for building construction works": "Construction",
    "undertakes residential and commercial building construction projects": "Construction",
    "kontraktor pembinaan bangunan kediaman dan komersial / "
    "residential & commercial building contractor": "Construction",
    "offers financial advisory and wealth management services": "Financial Services",
    "provides corporate financial and advisory services": "Financial Services",
    "menyediakan perkhidmatan penasihat kewangan / "
    "provides financial advisory services": "Financial Services",
    "operates a group of casual dining restaurants and cafes": "Food & Beverage Service",
    "runs several restaurant and food-outlet locations": "Food & Beverage Service",
    "mengendalikan rangkaian restoran / operates a chain of restaurants": "Food & Beverage Service",
    "manufactures packaged food products for wholesale distribution": "Food Manufacturing",
    "produces and packages food items for retail chains": "Food Manufacturing",
    "mengeluarkan dan membungkus produk makanan / "
    "manufactures and packages food products": "Food Manufacturing",
    "operates outpatient clinics and allied health services": "Healthcare Services",
    "runs a network of private medical clinics": "Healthcare Services",
    "builds and maintains enterprise software systems": "IT & Software Services",
    "provides custom software development and it consulting services": "IT & Software Services",
    "menyediakan perkhidmatan pembangunan perisian dan it / "
    "provides software development and it services": "IT & Software Services",
    "operates a logistics and distribution network": "Logistics & Transport",
    "provides freight forwarding and warehousing services": "Logistics & Transport",
    "menyediakan perkhidmatan logistik dan pergudangan / "
    "provides logistics and warehousing services": "Logistics & Transport",
    "operates a multi-outlet retail trading business": "Retail Trade",
    "runs a chain of general merchandise retail stores": "Retail Trade",
    "menjalankan perniagaan runcit pelbagai cawangan / "
    "operates a multi-outlet retail business": "Retail Trade",
}
_LABELS = {label.lower(): label for label in get_args(IndustryLabel)}


def industry_label(text: str | None) -> str | None:
    """Label a printed industry name or a known description. Anything else stays unscored."""
    key = " ".join((text or "").lower().split())
    return _LABELS.get(key) or INDUSTRY_PHRASES.get(key)


def truth_document(document: Document) -> DocumentObject:
    """Parse one text document and add the industry label where it is unambiguous."""
    if document.route != "text":
        raise ValueError(f"{document.relative_path} has no text to parse")
    parse = parse_template if is_template(document.content) else read_single
    try:
        parsed = parse(document.content)
    except ParseError as error:
        raise ParseError(f"{document.relative_path}: {error}") from error
    rows = [
        row.model_copy(update={"industry_label": industry_label(row.raw_industry_text)})
        for row in parsed.rows
    ]
    return parsed.model_copy(update={"rows": rows})


def build_truth(documents: list[Document]) -> dict[str, DocumentObject]:
    """Parse every text document, keyed by doc_id. Vision documents are skipped."""
    return {
        document.doc_id: truth_document(document)
        for document in documents
        if document.route == "text"
    }


def truth_readings(documents: list[Document]) -> dict[str, Reading]:
    return {doc_id: read_document(truth) for doc_id, truth in build_truth(documents).items()}


def provisional_rows(
    documents: list[Document], known_insureds: set[str] | None = None
) -> pd.DataFrame:
    """Return parser offers with the columns of accepted_rows.parquet.

    Modelling is developed on these rows before any model has read a document.
    """
    by_id = {document.doc_id: document for document in documents}
    return pd.DataFrame(
        [
            offer_record(
                by_id[doc_id], reading.doc_type, offer, PROVISIONAL, known_insureds or set()
            )
            for doc_id, reading in truth_readings(documents).items()
            for offer in reading.offers.values()
        ]
    )


def _counts(truth: dict[str, DocumentObject]) -> dict[str, int]:
    templates = [document for document in truth.values() if document.doc_type != "quotation"]
    singles = [document for document in truth.values() if document.doc_type == "quotation"]
    single_rows = [row for document in singles for row in document.rows]
    readings = [read_document(document) for document in truth.values()]
    return {
        "templates": len(templates),
        "template_rows": sum(len(document.rows) for document in templates),
        "five_section_templates": sum(len(document.rows) == 5 for document in templates),
        "templates_where_sections_sum_to_base_premium": sum(
            sum(row.premium for row in document.rows) == document.total_base_premium
            for document in templates
        ),
        "single_documents": len(singles),
        "single_rows": len(single_rows),
        "single_rows_with_every_field": sum(
            all(getattr(row, name) is not None for name in REQUIRED) for row in single_rows
        ),
        "rows_with_parsed_date": sum(
            offer.effective_date is not None
            for reading in readings
            for offer in reading.offers.values()
        ),
        "documents_without_document_failures": sum(
            not reading.document_failures for reading in readings
        ),
    }


def run(config: Config) -> None:
    """Parse all text documents, check the expected counts and record them."""
    truth = build_truth(ingest(config))
    counts = _counts(truth)
    if counts != EXPECTED:
        raise DataError(f"Expected parser counts {EXPECTED}, found {counts}")
    labels = Counter(row.industry_label for document in truth.values() for row in document.rows)
    unlabelled = labels.pop(None, 0)
    summary: dict[str, Any] = {
        **counts,
        "rows_with_industry_label": labels.total(),
        "rows_without_industry_label": unlabelled,
        "rows_by_industry_label": dict(sorted(labels.items())),
    }
    write_atomic(
        config.paths.outputs / "eval" / "parsers.json", json.dumps(summary, indent=2) + "\n"
    )
    print(
        f"Parsers: {counts['templates']} templates with {counts['template_rows']} rows, "
        f"{counts['single_documents']} single quotes; industry label on {labels.total()} "
        f"of {labels.total() + unlabelled} rows"
    )
