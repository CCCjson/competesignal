"""The document object that models return, and its vendor-portable JSON schema.

Every field may be null in the validated object. On the wire, only numbers use a
null union. Absent text is "" and an absent enum value is "not_printed"; both are
turned into None here. This keeps the schema within the Claude API limit of 16
union-typed fields while one schema still serves all three vendors.
"""

import types
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

SCHEMA_VERSION = "1"
NOT_PRINTED = "not_printed"

DocType = Literal["renewal_notice", "policy_schedule", "quotation", "broker_comparison"]
Country = Literal["HK", "MY", "AU"]
Currency = Literal["HKD", "MYR", "AUD"]
ProductLine = Literal[
    "Property / Fire",
    "Workmen's Compensation",
    "Public Liability",
    "Business Interruption",
    "Burglary",
]
TaxBasis = Literal["pre_tax", "tax_inclusive", "not_stated"]
DateType = Literal["coverage_start", "effective", "valid_from"]
IndustryLabel = Literal[
    "Construction",
    "Financial Services",
    "Food & Beverage Service",
    "Food Manufacturing",
    "Healthcare Services",
    "IT & Software Services",
    "Logistics & Transport",
    "Retail Trade",
]


def _text(value: Any) -> Any:
    """Treat blank text as absent."""
    return None if isinstance(value, str) and not value.strip() else value


def _choice(allowed: Any) -> BeforeValidator:
    """Map the absent marker to None and undo changes of letter case.

    Vendors document that an enum value can come back with different capitalisation.
    """
    by_lower = {option.lower(): option for option in get_args(allowed)}

    def convert(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        lowered = value.strip().lower()
        return None if lowered in ("", NOT_PRINTED) else by_lower.get(lowered, value)

    return BeforeValidator(convert)


Text = Annotated[str | None, BeforeValidator(_text)]
# Strict: booleans, numeric strings, NaN and infinity are not amounts.
Amount = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class WireModel(BaseModel):
    """Base for objects returned by a model. Every key must be present."""

    model_config = ConfigDict(extra="forbid")


class OfferRow(WireModel):
    source_ref: Text
    insurer_name_raw: Text
    insurer_name_en: Text
    insured_name_raw: Text
    country_printed: Annotated[Country | None, _choice(Country)]
    currency: Annotated[Currency | None, _choice(Currency)]
    product_line: Annotated[ProductLine | None, _choice(ProductLine)]
    premium: Amount | None
    tax_basis_printed: Annotated[TaxBasis | None, _choice(TaxBasis)]
    limit: Amount | None
    deductible: Amount | None
    date_raw: Text
    date_type: Annotated[DateType | None, _choice(DateType)]
    raw_industry_text: Text
    industry_code_printed: Text
    industry_label: Annotated[IndustryLabel | None, _choice(IndustryLabel)]
    broker_name: Text
    uncertain_fields: list[str]


class DocumentObject(WireModel):
    doc_type: Annotated[DocType | None, _choice(DocType)]
    total_base_premium: Amount | None
    tax_amount_printed: Amount | None
    previous_policy_number: Text
    visible_refs: list[str]
    rows: list[OfferRow]


class AuditField(WireModel):
    field: str
    choice: str
    evidence: str


class AuditAnswer(WireModel):
    """An auditor's view of one disputed row."""

    visible_refs: list[str]
    fields: list[AuditField]


def wire_schema(model: type[WireModel]) -> dict[str, Any]:
    """Build the flat JSON schema sent to every vendor for a wire model."""
    return {
        "type": "object",
        "properties": {
            name: _wire_type(field.annotation) for name, field in model.model_fields.items()
        },
        "required": list(model.model_fields),
        "additionalProperties": False,
    }


def _wire_type(annotation: Any) -> dict[str, Any]:
    nullable = False
    if get_origin(annotation) in (Union, types.UnionType):
        options = [option for option in get_args(annotation) if option is not type(None)]
        if len(options) != 1:
            raise TypeError(f"Only unions with None are supported, not {annotation}")
        annotation, nullable = options[0], True
    if get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]

    if get_origin(annotation) is Literal:
        values = list(get_args(annotation))
        return {"type": "string", "enum": values + [NOT_PRINTED] if nullable else values}
    if get_origin(annotation) is list:
        return {"type": "array", "items": _wire_type(get_args(annotation)[0])}
    if isinstance(annotation, type) and issubclass(annotation, WireModel):
        return wire_schema(annotation)
    if annotation is str:
        return {"type": "string"}
    if annotation is float:
        return {"type": ["number", "null"] if nullable else "number"}
    raise TypeError(f"Unsupported wire type: {annotation}")
