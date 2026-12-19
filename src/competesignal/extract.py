"""Stages 2 and 3 in production: read every document, resolve rows and write the tables."""

import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from competesignal.config import VENDORS, Config, Vendor
from competesignal.ingest import Document
from competesignal.llm import CallResult, Image, LLMClient, Request
from competesignal.llm.store import write_atomic
from competesignal.manifest import load_roles, update_manifest
from competesignal.master import WORKBOOK
from competesignal.normalise import SECTION, standardise_name
from competesignal.prompts import (
    AUDIT_PROMPT_VERSION,
    EXTRACT_PROMPT,
    EXTRACT_PROMPT_ID,
    EXTRACT_PROMPT_VERSION,
)
from competesignal.resolve import (
    AuditCase,
    Decision,
    Offer,
    Reading,
    apply_audit,
    audit_choices,
    audit_request,
    matches_truth,
    read_document,
    refs_only_auditor_saw,
    resolve_readings,
    warnings,
)
from competesignal.schema import SCHEMA_VERSION, DocumentObject

EXPECTED_OFFERS = {"text": 367, "vision": 43}
VISION_DOCUMENTS = 29
ACCEPTED_TEXT = "accepted_text_validated"


def extraction_request(
    content: str | Image,
    *,
    doc_id: str,
    doc_label: str,
    vendor: Vendor,
    model: str,
    phase: str,
    role: str,
) -> Request:
    """Build the one extraction request used by every phase, so that answers are shared."""
    return Request(
        vendor=vendor,
        model=model,
        prompt_id=EXTRACT_PROMPT_ID,
        prompt_version=EXTRACT_PROMPT_VERSION,
        instructions=EXTRACT_PROMPT,
        content=content,
        schema=DocumentObject,
        schema_version=SCHEMA_VERSION,
        phase=phase,
        role=role,
        doc_id=doc_id,
        doc_label=doc_label,
    )


def reading_of(result: CallResult) -> Reading | None:
    """Return the derived reading, or None if the model gave no usable answer."""
    return read_document(result.parsed) if result.parsed else None


def offer_record(
    document: Document, doc_type: str | None, offer: Offer, status: str, known_insureds: set[str]
) -> dict[str, Any]:
    """One row of accepted_rows.parquet."""
    return {
        "doc_id": document.doc_id,
        "relative_path": document.relative_path,
        "route": document.route,
        "doc_type": doc_type,
        "status": status,
        **asdict(offer),
        "uncertain_fields": ", ".join(offer.uncertain_fields),
        "warnings": ", ".join(warnings(offer, known_insureds)),
    }


class Extraction:
    """Runs the readers and the auditor over a set of documents."""

    def __init__(
        self, config: Config, client: LLMClient, roles: dict[str, Any], phase: str = "production"
    ):
        self.config, self.client, self.roles, self.phase = config, client, roles, phase

    def _read(self, jobs: list[tuple[Document, Vendor, str, str]]) -> list[Reading | None]:
        requests = [
            extraction_request(
                document.content,
                doc_id=document.doc_id,
                doc_label=document.relative_path,
                vendor=vendor,
                model=model,
                phase=self.phase,
                role=role,
            )
            for document, vendor, model, role in jobs
        ]
        return [reading_of(result) for result in self.client.call_many(requests)]

    def run(
        self, documents: list[Document], truth: Mapping[str, Reading]
    ) -> dict[str, tuple[str | None, list[Decision]]]:
        """Return each document's type and the decision on each of its rows.

        truth holds parser readings. They can send a document to more readers and tell that it
        is a template. They never supply a value.
        """
        text = [document for document in documents if document.route == "text"]
        reader = self.roles["text_reader"]
        first = self._read([(d, reader["vendor"], reader["model"], "text_reader") for d in text])
        outcomes, contested, known = {}, [], {}
        for document, reading in zip(text, first, strict=True):
            expected = truth.get(document.doc_id)
            if reading and reading.passes and (not expected or matches_truth(reading, expected)):
                rows = [
                    Decision(ref, ACCEPTED_TEXT, offer) for ref, offer in reading.offers.items()
                ]
                outcomes[document.doc_id] = (reading.doc_type, rows)
            else:
                contested.append(document)
                spare = self.roles["vision_readers"][reader["vendor"]]
                # Three answers are needed, so another model stands in for one that gave none.
                if reading or spare == reader["model"]:
                    known[document.doc_id] = {reader["vendor"]: reading}
        contested += [document for document in documents if document.route == "vision"]
        templates = {
            doc_id
            for doc_id, reading in truth.items()
            if any(ref.startswith(SECTION) for ref in reading.offers)
        }
        outcomes.update(self._three_readers(contested, known, templates))
        return {document.doc_id: outcomes[document.doc_id] for document in documents}

    def _three_readers(
        self,
        documents: list[Document],
        known: dict[str, dict[Vendor, Reading | None]],
        templates: set[str],
    ) -> dict[str, tuple[str | None, list[Decision]]]:
        models = self.roles["vision_readers"]
        jobs = [
            (document, vendor, models[vendor], "blind_reader")
            for document in documents
            for vendor in VENDORS
            if vendor not in known.get(document.doc_id, {})
        ]
        readings = {document.doc_id: dict(known.get(document.doc_id, {})) for document in documents}
        for (document, vendor, _, _), reading in zip(jobs, self._read(jobs), strict=True):
            readings[document.doc_id][vendor] = reading

        resolved = {
            document.doc_id: resolve_readings(
                [readings[document.doc_id][vendor] for vendor in VENDORS],
                template=document.doc_id in templates,
            )
            for document in documents
        }
        self._audit(documents, resolved)
        result = {}
        for document in documents:
            types = Counter(
                reading.doc_type for reading in readings[document.doc_id].values() if reading
            )
            doc_type = next((kind for kind, votes in types.items() if votes >= 2), None)
            result[document.doc_id] = (doc_type, resolved[document.doc_id])
        return result

    def _audit(self, documents: list[Document], resolved: dict[str, list[Decision]]) -> None:
        auditor, seed = self.roles["auditor"], self.config.seed
        places, cases = [], []
        for document in documents:
            for index, decision in enumerate(resolved[document.doc_id]):
                if decision.status == "needs_audit":
                    places.append((document.doc_id, index))
                    cases.append(
                        AuditCase(
                            document.doc_id,
                            document.relative_path,
                            document.content,
                            decision.source_ref,
                            decision.disputed,
                        )
                    )
        answers = self.client.call_many(
            [
                audit_request(case, auditor["vendor"], auditor["model"], self.phase, seed)
                for case in cases
            ]
        )
        for (doc_id, index), case, answer in zip(places, cases, answers, strict=True):
            rows = resolved[doc_id]
            rows[index] = apply_audit(rows[index], audit_choices(case, answer.parsed, seed))
            if answer.parsed:
                rows += refs_only_auditor_saw(rows, answer.parsed)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_results(
    config: Config,
    documents: list[Document],
    outcomes: dict[str, tuple[str | None, list[Decision]]],
    known_insureds: set[str],
    truth: Mapping[str, Reading],
) -> dict[str, Any]:
    """Write accepted rows, the excluded and uncertain rows and the reconciliation.

    Text offers are reconciled by reference with the parser's list. Nothing lists the offers in
    the images, so there a missing and an invented row in the same run would cancel out.
    """
    accepted, excluded, counts = [], [], {"text": Counter(), "vision": Counter()}
    missing, surplus = [], []
    for document in documents:
        doc_type, decisions = outcomes[document.doc_id]
        if document.doc_id in truth:
            listed = truth[document.doc_id].offers.keys()
            seen = {decision.source_ref for decision in decisions}
            surplus += [f"{document.relative_path} [{ref}]" for ref in sorted(seen - listed)]
            for ref in sorted(listed - seen):
                missing.append(f"{document.relative_path} [{ref}]")
                excluded.append(
                    {
                        "doc_id": document.doc_id,
                        "relative_path": document.relative_path,
                        "source_ref": ref,
                        "status": "missing",
                        "reason": "found by the parser, returned by no reader",
                    }
                )
        for decision in decisions:
            counts[document.route][decision.status] += 1
            if decision.offer:
                accepted.append(
                    offer_record(
                        document, doc_type, decision.offer, decision.status, known_insureds
                    )
                )
            else:
                excluded.append(
                    {
                        "doc_id": document.doc_id,
                        "relative_path": document.relative_path,
                        "source_ref": decision.source_ref,
                        "status": decision.status,
                        "reason": decision.reason,
                        "differing_values": json.dumps(decision.disputed, ensure_ascii=False),
                    }
                )
        if not decisions:
            excluded.append(
                {
                    "doc_id": document.doc_id,
                    "relative_path": document.relative_path,
                    "status": "no_rows_read",
                }
            )
    folder = config.paths.outputs / "extract"
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(accepted).to_parquet(folder / "accepted_rows.parquet", index=False)
    uncertain = [row for row in accepted if row["uncertain_fields"]]
    columns = ["doc_id", "relative_path", "source_ref", "status", "uncertain_fields"]
    pd.DataFrame(uncertain, columns=columns).to_csv(
        folder / "accepted_with_uncertainty.csv", index=False
    )
    columns = ["doc_id", "relative_path", "source_ref", "status", "reason", "differing_values"]
    pd.DataFrame(excluded, columns=columns).to_csv(
        folder / "low_confidence_report.csv", index=False
    )
    summary = {}
    for route, statuses in counts.items():
        number = sum(document.route == route for document in documents)
        rows = sum(statuses.values())
        taken = sum(n for name, n in statuses.items() if name.startswith("accepted"))
        if route == "text":
            expected = sum(len(truth[d.doc_id].offers) for d in documents if d.doc_id in truth)
            absent, extra = len(missing), len(surplus)
        elif number == VISION_DOCUMENTS:
            expected = EXPECTED_OFFERS[route]
            absent, extra = max(0, expected - rows), max(0, rows - expected)
        else:  # A limited run. How many offers these images hold is not known.
            expected = absent = extra = None
        summary[route] = {
            "documents": number,
            "expected_offers": expected,
            "rows_seen": rows,
            "accepted": taken,
            "excluded": rows - taken,
            "missing": absent,
            "surplus": extra,
            "by_status": dict(sorted(statuses.items())),
        }
    summary["text"] |= {"missing_refs": missing, "surplus_refs": surplus}
    write_atomic(folder / "resolution_summary.json", json.dumps(summary, indent=2) + "\n")
    return summary


def run(
    config: Config,
    client: LLMClient,
    documents: list[Document],
    truth: Mapping[str, Reading],
    quotes: pd.DataFrame,
) -> dict[str, Any]:
    """Production extraction over all documents."""
    outcomes = Extraction(config, client, load_roles(config)).run(documents, truth)
    known = {standardise_name(name) for name in quotes["insured_name"]}
    summary = write_results(config, documents, outcomes, known, truth)
    for route, counts in summary.items():
        if counts["missing"] or counts["surplus"]:
            print(
                f"WARNING: {route} offers do not reconcile: {counts['missing']} missing, "
                f"{counts['surplus']} surplus. See outputs/extract/resolution_summary.json"
            )
    update_manifest(
        config,
        extraction={
            "extract_prompt_version": EXTRACT_PROMPT_VERSION,
            "audit_prompt_version": AUDIT_PROMPT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "request": config.request.model_dump(),
            "seed": config.seed,
            "input_sha256": {
                "documents_manifest": _sha256(config.paths.outputs / "ingest" / "manifest.jsonl"),
                "workbook": _sha256(config.paths.data / WORKBOOK),
            },
        },
    )
    return summary
