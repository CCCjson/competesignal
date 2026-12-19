"""Types shared by the client, the cache and the vendor adapters."""

from dataclasses import asdict, dataclass
from typing import Any, Literal

from competesignal.config import Vendor
from competesignal.schema import WireModel

# ok: complete answer, though it may still fail schema validation
# refused: the vendor declined or blocked the request
# truncated: the answer hit the output limit
# invalid_output: complete answer that does not match the schema
Outcome = Literal["ok", "refused", "truncated", "invalid_output"]


@dataclass(frozen=True)
class Image:
    data: bytes
    media_type: str


@dataclass(frozen=True)
class Request:
    """One model request.

    phase, role, doc_id and doc_label are bookkeeping. They are never sent to a
    vendor and never enter the cache key.
    """

    vendor: Vendor
    model: str
    prompt_id: str
    prompt_version: str
    instructions: str
    content: str | Image
    schema: type[WireModel]
    schema_version: str
    phase: str
    role: str
    doc_id: str
    doc_label: str


@dataclass(frozen=True)
class Usage:
    """Token counts as billed.

    input_tokens includes cached and cache-write tokens. Output includes reasoning tokens.
    """

    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cache_write_tokens: int = 0

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class VendorReply:
    """One vendor answer in a common shape."""

    outcome: Outcome
    text: str | None
    raw: dict[str, Any]
    usage: Usage
    detail: str | None = None


@dataclass(frozen=True)
class CallResult:
    """What a caller receives. parsed is None unless outcome is "ok"."""

    outcome: Outcome
    parsed: WireModel | None
    raw: dict[str, Any]
    usage: Usage
    cache_key: str
    replayed: bool
    detail: str | None = None


class VendorError(Exception):
    """A request failed without producing an answer.

    usage is None when the vendor did not report it.
    """

    def __init__(self, message: str, *, kind: str, transient: bool, usage: Usage | None = None):
        super().__init__(message)
        self.kind = kind
        self.transient = transient
        self.usage = usage


class BudgetExceeded(Exception):
    """The next live call could take total spending over the budget."""


class CacheMiss(Exception):
    """Replay mode needed a response that is not in the cache, or no longer matches it."""
