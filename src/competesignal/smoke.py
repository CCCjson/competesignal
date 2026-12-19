"""Smoke test: one text and one image document through all three vendors."""

import hashlib
import json
from pathlib import Path

from competesignal.config import VENDORS, Config
from competesignal.ingest import image_media_type
from competesignal.llm import Image, LLMClient, Request
from competesignal.llm.store import write_atomic
from competesignal.schema import SCHEMA_VERSION, DocumentObject

PROMPT_ID = "smoke"
PROMPT_VERSION = "1"
# Connectivity and schema check only. The production prompt is separate.
PROMPT = (
    "Extract the insurance offer in this document into the given schema. "
    "Copy values as printed and do not compute anything. Return amounts as plain numbers. "
    'For anything not printed, return "" for text, "not_printed" for a choice and null for '
    "a number. Return one row per offer. If a single offer has no reference, use row_1 for "
    "source_ref and in visible_refs. Choose industry_label from the business description."
)


def _first(folder: Path, suffixes: set[str]) -> Path:
    paths = sorted(path for path in folder.rglob("*") if path.suffix.lower() in suffixes)
    if not paths:
        raise FileNotFoundError(f"No {'/'.join(sorted(suffixes))} file under {folder}")
    return paths[0]


def build_requests(config: Config) -> list[Request]:
    folder = config.paths.data / "competitor_docs"
    requests = []
    for role, suffixes in (
        ("smoke_text", {".txt"}),
        ("smoke_vision", {".jpg", ".jpeg", ".png"}),
    ):
        path = _first(folder, suffixes)
        data = path.read_bytes()
        content = (
            data.decode("utf-8") if role == "smoke_text" else Image(data, image_media_type(data))
        )
        requests += [
            Request(
                vendor=vendor,
                model=config.model(vendor, "low_cost").id,
                prompt_id=PROMPT_ID,
                prompt_version=PROMPT_VERSION,
                instructions=PROMPT,
                content=content,
                schema=DocumentObject,
                schema_version=SCHEMA_VERSION,
                phase="smoke",
                role=role,
                doc_id=hashlib.sha256(data).hexdigest()[:12],
                doc_label=path.relative_to(folder).as_posix(),
            )
            for vendor in VENDORS
        ]
    return requests


def run(config: Config, *, live: bool) -> bool:
    """Print one line per call, save the parsed objects and report whether all passed."""
    # Created first so that live mode reports every missing setting at once.
    client = LLMClient(config, live=live)
    requests = build_requests(config)
    results = client.call_many(requests)
    report = []
    for request, result in zip(requests, results, strict=True):
        rows = result.parsed.rows if result.parsed else []
        source = "replay" if result.replayed else "live"
        print(
            f"{request.role:13} {request.vendor:10} {request.model:28} {result.outcome:15} "
            f"{source:7} rows={len(rows)} in={result.usage.input_tokens} "
            f"out={result.usage.output_tokens}"
        )
        if result.outcome != "ok":
            print(f"  {result.detail}")
        report.append(
            {
                "document": request.doc_label,
                "role": request.role,
                "vendor": request.vendor,
                "model": request.model,
                "outcome": result.outcome,
                "parsed": result.parsed.model_dump() if result.parsed else None,
            }
        )
    path = config.paths.outputs / "smoke" / "results.json"
    write_atomic(path, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return all(result.outcome == "ok" and result.parsed.rows for result in results)
