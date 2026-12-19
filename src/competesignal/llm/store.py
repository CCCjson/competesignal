"""On-disk response cache and usage ledger."""

import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from competesignal.llm.types import Image, Request
from competesignal.schema import wire_schema


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def payload_hash(request: Request) -> str:
    """Hash everything the model sees: instructions, schema and document content."""
    content = request.content
    if isinstance(content, Image):
        described = {
            "image_sha256": hashlib.sha256(content.data).hexdigest(),
            "media_type": content.media_type,
        }
    else:
        described = {"text": content}
    payload = {
        "instructions": request.instructions,
        "schema": wire_schema(request.schema),
        "content": described,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def key_fields(request: Request, settings: dict[str, Any]) -> dict[str, Any]:
    """Return the fields that identify a request. The same fields are stored in the entry."""
    return {
        "vendor": request.vendor,
        "model": request.model,
        "prompt_id": request.prompt_id,
        "prompt_version": request.prompt_version,
        "schema_name": request.schema.__name__,
        "schema_version": request.schema_version,
        "settings": settings,
        "payload_sha256": payload_hash(request),
    }


def cache_key(fields: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(fields).encode("utf-8")).hexdigest()


def write_atomic(path: Path, text: str) -> None:
    """Write a file so that readers see either the old content or the new, never a part."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(text)
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


class ResponseCache:
    def __init__(self, folder: Path):
        self.folder = folder / "responses"

    def path(self, key: str) -> Path:
        return self.folder / f"{key}.json"

    def read(self, key: str) -> dict[str, Any] | None:
        try:
            return json.loads(self.path(key).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def write(self, key: str, entry: dict[str, Any]) -> None:
        write_atomic(self.path(key), json.dumps(entry, ensure_ascii=False, indent=1) + "\n")


class UsageLedger:
    """Append-only record with one line per live attempt."""

    def __init__(self, folder: Path):
        self.path = folder / "usage_ledger.jsonl"
        self._lock = threading.Lock()

    def rows(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def append(self, row: dict[str, Any]) -> None:
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(line)
