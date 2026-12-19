import copy
import json

import pytest
from conftest import WIRE_DOCUMENT
from pydantic import ValidationError

from competesignal.schema import DocumentObject, wire_schema


def walk(schema):
    yield schema
    for child in schema.get("properties", {}).values():
        yield from walk(child)
    if "items" in schema:
        yield from walk(schema["items"])


def test_schema_is_portable_across_vendors():
    nodes = list(walk(wire_schema(DocumentObject)))
    unions = [node for node in nodes if isinstance(node["type"], list)]
    assert len(unions) <= 16  # Claude API limit on union-typed fields
    for node in nodes:
        assert not {"anyOf", "oneOf", "$ref", "$defs"} & node.keys()
        if node["type"] == "object":  # required by strict mode on all vendors
            assert node["required"] == list(node["properties"])
            assert node["additionalProperties"] is False


def test_absent_markers_become_none_and_enum_case_is_restored():
    document = DocumentObject.model_validate(WIRE_DOCUMENT)
    row = document.rows[0]
    assert document.doc_type is None and document.previous_policy_number is None
    assert row.insurer_name_en is None and row.broker_name is None and row.deductible is None
    assert row.industry_label == "Construction"
    assert row.tax_basis_printed == "not_stated"


@pytest.mark.parametrize("change", ["missing", "extra", "bad_enum"])
def test_invalid_rows_are_rejected(change):
    document = copy.deepcopy(WIRE_DOCUMENT)
    row = document["rows"][0]
    if change == "missing":
        del row["premium"]
    elif change == "extra":
        row["net_rate"] = 0.1
    else:
        row["product_line"] = "Marine Cargo"
    with pytest.raises(ValidationError):
        DocumentObject.model_validate(document)


@pytest.mark.parametrize("literal", ["true", '"NaN"', "NaN", "1e999", '"18800"'])
def test_amounts_must_be_finite_json_numbers(literal):
    text = json.dumps(WIRE_DOCUMENT).replace('"premium": 18800', f'"premium": {literal}')
    assert literal in text
    with pytest.raises(ValidationError):
        DocumentObject.model_validate_json(text)
