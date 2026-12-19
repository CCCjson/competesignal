import pandas as pd
from conftest import WIRE_DOCUMENT, WIRE_ROW

from competesignal.extract import write_results
from competesignal.ingest import Document
from competesignal.resolve import Decision, read_document
from competesignal.schema import DocumentObject


def test_missing_and_surplus_text_offers_are_reported(config, tmp_path):
    paths = config.paths.model_copy(update={"outputs": tmp_path / "outputs"})
    config = config.model_copy(update={"paths": paths})
    refs = ["RQ-10001", "RQ-10002"]
    rows = [{**WIRE_ROW, "deductible": 10000, "source_ref": ref} for ref in refs]
    rows[0]["uncertain_fields"] = ["premium"]
    truth = read_document(
        DocumentObject.model_validate({**WIRE_DOCUMENT, "visible_refs": refs, "rows": rows})
    )
    values = dict.fromkeys(Document.__dataclass_fields__)
    document = Document(**{**values, "doc_id": "d", "relative_path": "x.txt", "route": "text"})
    decisions = [
        Decision("RQ-10001", "accepted_text_validated", truth.offers["RQ-10001"]),
        Decision("RQ-10009", "excluded_alignment"),
    ]
    summary = write_results(config, [document], {"d": (None, decisions)}, set(), {"d": truth})
    text = summary["text"]
    # The totals agree, so only the references show the problem.
    assert text["expected_offers"] == text["rows_seen"] == 2
    assert text["missing_refs"] == ["x.txt [RQ-10002]"]
    assert text["surplus_refs"] == ["x.txt [RQ-10009]"]
    folder = paths.outputs / "extract"
    excluded = pd.read_csv(folder / "low_confidence_report.csv")
    assert set(excluded["status"]) == {"missing", "excluded_alignment"}
    uncertain = pd.read_csv(folder / "accepted_with_uncertainty.csv")
    assert list(uncertain["source_ref"]) == ["RQ-10001"]
