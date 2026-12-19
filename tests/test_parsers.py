import io
import json
import struct
import zlib

import pytest
from PIL import Image as PillowImage

from competesignal.extract import offer_record
from competesignal.ingest import DataError, _check_image, ingest
from competesignal.resolve import read_document
from eval.kv_reader import read_single
from eval.rule_parser import ParseError, is_template, parse_template
from eval.truth import EXPECTED, industry_label, provisional_rows, run, truth_readings

TEMPLATE_PDF = """Example Assurance
RENEWAL NOTICE
Policy No.: POL-1
Previous Policy No.: POL-1-PY
Renewal Due Date: 2027-11-14
Period of Insurance: 2026-12-14 to 2027-12-14 (both dates inclusive)
Insured: Sample Trading Sdn Bhd
Address: Ipoh, MY
Perihal Perniagaan / Nature of Business: Contoh / Makes
sample goods
Schedule of Cover
Section
Class of Business
Sum Insured / Limit
Excess
Premium
Section 1
Property / Fire - Buildings
MYR 2,000,000
MYR 5,000
MYR 17,700
Section 2
Workmen's Compensation - Employees
MYR 1,000,000
MYR 1,000
MYR 9,300

SECTION 1 - PROPERTY / FIRE
Building MYR 1,500,000
Contents MYR 500,000
Total MYR 2,000,000
Excess: MYR 5,000 Each and Every Loss
Net Rate: 0.372%
Premium: MYR 17,700
Subject to: Clause (Sub-Limit: 25,000)

SECTION 2 - WORKMEN'S COMPENSATION
Clerk 8 MYR 400,000
Total 8 MYR 400,000
Policy Limit of Liability: MYR 1,000,000 Any One Event
Excess: MYR 1,000 Per Event
Premium: MYR 9,300

Premium Summary
Total Base Premium: MYR 27,000
SST (6%): MYR 1,620
Total Premium Due: MYR 28,635
Produced by: Sample Brokers
Signed for and on behalf of the Company
Tax Invoice
Gross Premium
27,000
"""
SCHEDULE_PDF = TEMPLATE_PDF[
    TEMPLATE_PDF.index("Section\nClass") : TEMPLATE_PDF.index("\nSECTION 1 -")
]
SCHEDULE_DOCX = """Section | Class of Business | Sum Insured / Limit | Excess | Premium
Section 1 | Property / Fire - Buildings | MYR 2,000,000 | MYR 5,000 | MYR 17,700
Section 2 | Workmen's Compensation - Employees | MYR 1,000,000 | MYR 1,000 | MYR 9,300
"""

ENGLISH = """Example Assurance - Commercial Insurance Quotation
Insured: Sample Pty Ltd
Line of Business: Burglary
Nature of Business: sells samples
Territory: AU
Annual Premium: AUD 18,200
Limit of Liability: AUD 1,000,000
Deductible: AUD 5,000
Quotation Valid From: 30 Jun 2026"""
MALAY = """Example Assurance - Sebut Harga Insurans Perniagaan (Commercial Quotation)
Nama Syarikat Diinsuranskan / Insured Company Name: Sample Sdn Bhd
Produk / Product: Burglary
Industri / Industry: Logistics & Transport (3106)
Premium Tahunan / Annual Premium: MYR 18,200
Had Perlindungan / Coverage Limit: MYR 1,000,000
Potongan / Deductible: MYR 5,000
Tarikh Kuat Kuasa / Effective Date: 30/06/2026"""
PROSE = (
    "QUOTE SUMMARY\nUnderwriter: Example Assurance\nInsured: Sample Pty Ltd\n"
    "Product: Burglary cover for a client based in AU (sells samples).\n"
    "We are pleased to confirm a premium of AUD18,200 per annum, subject to a limit of "
    "AUD1,000,000 and an excess of AUD5,000. This quote is effective from 2026-06-30."
)
TERSE = """EXAMPLE ASSURANCE
insured: Sample Pty Ltd
product : Burglary
business: sells samples  ctry: AU
premium(annual) ~ AUD 18,200  limit AUD1,000,000
ded. AUD 5,000 | eff 30/06/2026
*scanned copy - formatting may be imperfect*"""
SHEET = """Field | Value
Underwriter | Example Assurance
Insured | Sample Pty Ltd
Product | Burglary
Nature of Business | sells samples
Territory | AU
Annual Premium | AUD 18,200
Limit of Liability | AUD 1,000,000
Excess | AUD 5,000
Effective From | 2026-06-30"""
LAYOUTS = [ENGLISH, MALAY, PROSE, TERSE, SHEET]


@pytest.mark.parametrize("schedule", [SCHEDULE_PDF, SCHEDULE_DOCX])
def test_template(schedule):
    text = TEMPLATE_PDF.replace(SCHEDULE_PDF, schedule)
    assert is_template(text)
    document = parse_template(text)
    assert (document.doc_type, document.previous_policy_number) == ("renewal_notice", "POL-1-PY")
    assert (document.total_base_premium, document.tax_amount_printed) == (27_000, 1_620)
    assert document.visible_refs == ["Section 1", "Section 2"]
    figures = [(row.product_line, row.limit, row.deductible, row.premium) for row in document.rows]
    assert figures == [
        ("Property / Fire", 2_000_000, 5_000, 17_700),
        ("Workmen's Compensation", 1_000_000, 1_000, 9_300),
    ]
    row = document.rows[0]
    assert (row.date_raw, row.country_printed) == ("2026-12-14", "MY")
    assert (row.raw_industry_text, row.broker_name) == (
        "Contoh / Makes sample goods",
        "Sample Brokers",
    )
    assert not read_document(document).document_failures


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("Premium: MYR 9,300", "Premium: MYR 9,400"),
        ("Excess: MYR 1,000 Per", "Excess: MYR 2,500 Per"),
        ("Total MYR 2,000,000", "Total MYR 1,000,000"),
        ("SECTION 2 - WORKMEN'S COMPENSATION", "SECTION 3 - WORKMEN'S COMPENSATION"),
        ("Section 2\nWorkmen's Compensation", "Section 2\nMarine"),
        ("RENEWAL NOTICE", "ENDORSEMENT"),
        ("MYR 1,000\nMYR 9,300", "MYR 9,300"),
        ("Total Base Premium: MYR 27,000\n", ""),
    ],
)
def test_template_refuses_contradictions(old, new):
    assert old in TEMPLATE_PDF
    with pytest.raises(ParseError):
        parse_template(TEMPLATE_PDF.replace(old, new, 1))


@pytest.mark.parametrize("text", LAYOUTS)
def test_single_layouts(text):
    assert not is_template(text)
    document = read_single(text)
    offer = read_document(document).offers["row_1"]
    assert (offer.insurer, offer.product_line) == ("example assurance", "Burglary")
    assert (offer.premium, offer.limit, offer.deductible) == (18_200, 1_000_000, 5_000)
    assert offer.effective_date.isoformat() == "2026-06-30"
    assert offer.date_type == ("valid_from" if text == ENGLISH else "effective")
    assert offer.country_source == ("currency_derived" if text == MALAY else "printed")
    assert offer.industry_code_printed == ("3106" if text == MALAY else None)
    assert offer.raw_industry_text == (
        "Logistics & Transport" if text == MALAY else "sells samples"
    )


@pytest.mark.parametrize("text", [*LAYOUTS, "", "Dear client, our premium is AUD 100."])
def test_single_refuses_what_it_does_not_know(text):
    for broken in (text + "\nDiscount: 10%", text.replace("5,000", "n/a")):
        with pytest.raises(ParseError):
            read_single(broken)


def test_industry_label_needs_a_known_phrase():
    assert industry_label("Logistics & Transport") == "Logistics & Transport"
    assert industry_label("Runs a network of  private medical clinics") == "Healthcare Services"
    assert industry_label("sells samples") is None
    assert industry_label(None) is None


def test_supplied_documents(config, capsys):
    run(config)
    written = json.loads((config.paths.outputs / "eval" / "parsers.json").read_text())
    assert EXPECTED.items() <= written.items()
    assert written["rows_with_industry_label"] == 367
    assert "154 templates with 350 rows" in capsys.readouterr().out

    documents = ingest(config)
    readings = truth_readings(documents)
    assert all(reading.passes for reading in readings.values())
    same_name = [
        len(readings[document.doc_id].offers)
        for document in documents
        if document.relative_path.endswith(
            "/ironbark_textiles_holdings_sdn_bhd_policy_schedule_2026.docx"
        )
    ]
    assert sorted(same_name) == [3, 5]

    table = provisional_rows(documents)
    document = next(document for document in documents if document.doc_id in readings)
    offer = next(iter(readings[document.doc_id].offers.values()))
    assert list(table) == list(offer_record(document, None, offer, "any", set()))
    assert len(table) == 367


def test_metadata_after_the_pixels_is_rejected():
    buffer = io.BytesIO()
    PillowImage.new("RGB", (9, 9)).save(buffer, "PNG")
    data = buffer.getvalue()
    _check_image(data)
    body = b"tEXtFilename\0au/secret.png"
    chunk = struct.pack(">I", len(body) - 4) + body + struct.pack(">I", zlib.crc32(body))
    end = data.rfind(b"IEND") - 4
    with pytest.raises(DataError, match="metadata"):
        _check_image(data[:end] + chunk + data[end:])
