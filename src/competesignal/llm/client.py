"""The single entry point for model calls: replay by default, live only on request."""

import random
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError

from competesignal.config import TIERS, VENDORS, Config, ModelConfig, Vendor, load_api_keys
from competesignal.llm.store import ResponseCache, UsageLedger, cache_key, key_fields
from competesignal.llm.types import (
    BudgetExceeded,
    CacheMiss,
    CallResult,
    Image,
    Request,
    Usage,
    VendorError,
    VendorReply,
)


def cost_usd(usage: Usage, model: ModelConfig) -> float:
    """Cost of one attempt at the configured prices."""
    input_price = model.input_usd_per_mtok
    cached_price = model.cached_input_usd_per_mtok
    write_price = model.cache_write_usd_per_mtok
    fresh = usage.input_tokens - usage.cached_input_tokens - usage.cache_write_tokens
    return (
        fresh * input_price
        + usage.cached_input_tokens * (input_price if cached_price is None else cached_price)
        + usage.cache_write_tokens * (input_price if write_price is None else write_price)
        + usage.output_tokens * model.output_usd_per_mtok
    ) / 1_000_000


# Upper estimates used only to reserve budget before a call.
CHARACTERS_PER_TOKEN = 2
IMAGE_TOKENS = 10_000
FIXED_INPUT_TOKENS = 5_000


def most_cost_usd(request: Request, model: ModelConfig, max_output_tokens: int) -> float:
    """What one attempt could cost if the answer used the whole output limit."""
    content = request.content
    tokens = IMAGE_TOKENS if isinstance(content, Image) else len(content) // CHARACTERS_PER_TOKEN
    tokens += FIXED_INPUT_TOKENS + len(request.instructions) // CHARACTERS_PER_TOKEN
    input_price = max(model.input_usd_per_mtok, model.cache_write_usd_per_mtok or 0)
    return (tokens * input_price + max_output_tokens * model.output_usd_per_mtok) / 1_000_000


class LLMClient:
    """Calls any configured model through one method.

    In replay mode no adapter is created, so no key is read and nothing is sent.
    """

    def __init__(
        self, config: Config, *, live: bool = False, adapters: dict[Vendor, Any] | None = None
    ):
        self.config = config
        self.live = live
        self.cache = ResponseCache(config.paths.cache)
        self.ledger = UsageLedger(config.paths.cache)
        self.adapters: dict[Vendor, Any] = {}
        # Every answer this client returned, so that a run can be costed from the ledger.
        self.used_keys: set[str] = set()
        self._lock_file = self._lock_out_other_runs() if live else None
        # A request that was lost without usage counts at the most it could have cost.
        self._spent = sum(
            row["cost_usd"] or row.get("possible_cost_usd") or 0 for row in self.ledger.rows()
        )
        self._reserved = 0.0
        self._budget_guard = threading.Lock()
        self._locks_guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        if live:
            self.adapters = adapters if adapters is not None else self._connect()

    def _lock_out_other_runs(self) -> Any:
        """Allow one live run at a time, because each run tracks the budget in memory."""
        try:
            import fcntl
        except ImportError:  # Windows has no fcntl, so there only the user can prevent this.
            return None
        self.config.paths.cache.mkdir(parents=True, exist_ok=True)
        handle = (self.config.paths.cache / ".live.lock").open("w")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            raise BudgetExceeded(
                "Another live run is using this cache. Wait for it to finish."
            ) from None
        return handle

    def close(self) -> None:
        """Let another live run start. The end of the process does the same."""
        if self._lock_file:
            self._lock_file.close()

    def _connect(self) -> dict[Vendor, Any]:
        keys = load_api_keys(self.config)
        # Imported here so that replay runs never load the vendor SDKs.
        from competesignal.llm.vendors import ADAPTERS

        timeout = self.config.request.timeout_seconds
        return {vendor: ADAPTERS[vendor](keys[vendor], timeout) for vendor in VENDORS}

    def key(self, request: Request) -> str:
        """The cache key of a request under the current settings."""
        return cache_key(key_fields(request, self._settings(request, self._model(request))))

    def call(self, request: Request) -> CallResult:
        """Return the cached answer, or in live mode ask the vendor and cache the answer."""
        model = self._model(request)
        settings = self._settings(request, model)
        fields = key_fields(request, settings)
        key = cache_key(fields)
        with self._locks_guard:
            lock = self._locks[key]
            self.used_keys.add(key)
        # Identical concurrent requests wait here, so only the first one is sent.
        with lock:
            return self._replay_or_send(request, settings, model, fields, key)

    def _replay_or_send(
        self,
        request: Request,
        settings: dict[str, Any],
        model: ModelConfig,
        fields: dict[str, Any],
        key: str,
    ) -> CallResult:
        if (entry := self.cache.read(key)) is not None:
            reply = VendorReply(
                entry["outcome"],
                entry["text"],
                entry["raw"],
                Usage(**entry["usage"]),
                entry["detail"],
            )
            result = self._result(request, reply, key, replayed=True)
            if _dump(result) != entry["parsed"]:
                raise CacheMiss(
                    f"The cached response {key[:12]} for document {request.doc_label} now parses "
                    "differently. The schema changed without a new SCHEMA_VERSION."
                )
            return result
        if not self.live:
            raise CacheMiss(
                f"No cached response for document {request.doc_label} "
                f"(role {request.role}, {request.vendor} {request.model}, "
                f"prompt {request.prompt_id} v{request.prompt_version}). "
                "Run with --live to call the model."
            )

        reply = self._send(request, settings, model, key)
        result = self._result(request, reply, key, replayed=False)
        self.cache.write(
            key,
            {
                "key": key,
                "request": {
                    **fields,
                    "phase": request.phase,
                    "role": request.role,
                    "doc_id": request.doc_id,
                },
                "created_at": _now(),
                "outcome": reply.outcome,
                "detail": reply.detail,
                "text": reply.text,
                "parsed": _dump(result),
                "usage": reply.usage.as_dict(),
                "raw": reply.raw,
            },
        )
        return result

    def call_many(self, requests: Sequence[Request]) -> list[CallResult]:
        """Run requests with bounded concurrency and return results in request order.

        If any request fails, the others still finish and are cached before the
        first error is raised, so a rerun repeats only what is missing.
        """
        with ThreadPoolExecutor(max_workers=self.config.request.concurrency) as pool:
            futures = [pool.submit(self.call, request) for request in requests]
        return [future.result() for future in futures]

    def _model(self, request: Request) -> ModelConfig:
        for tier in TIERS:
            model = self.config.model(request.vendor, tier)
            if model.id == request.model:
                return model
        raise ValueError(f"{request.vendor} model {request.model} is not in config.yaml")

    def _settings(self, request: Request, model: ModelConfig) -> dict[str, Any]:
        """Settings that can change the answer. They are part of the cache key."""
        options = self.config.request
        settings: dict[str, Any] = {
            "max_output_tokens": options.max_output_tokens,
            "reasoning_effort": model.reasoning_effort,
        }
        if isinstance(request.content, Image):
            if request.vendor == "openai":
                settings["image_detail"] = options.openai_image_detail
            elif request.vendor == "google":
                settings["image_resolution"] = options.google_image_resolution
        return settings

    @contextmanager
    def _within_budget(self, most: float) -> Iterator[None]:
        """Set aside the most one attempt could cost while it runs, or refuse to send it."""
        options = self.config.request
        with self._budget_guard:
            committed = self._spent + self._reserved
            if committed + most > options.budget_usd:
                raise BudgetExceeded(
                    f"USD {committed:.2f} is spent or reserved and this call could cost "
                    f"{most:.2f}, over the budget of {options.budget_usd:.2f} in config.yaml."
                )
            self._reserved += most
        try:
            yield
        finally:
            with self._budget_guard:
                self._reserved -= most

    def _send(
        self, request: Request, settings: dict[str, Any], model: ModelConfig, key: str
    ) -> VendorReply:
        """Send with retries. Every attempt must fit the budget on its own."""
        options = self.config.request
        most = most_cost_usd(request, model, options.max_output_tokens)
        request_id = uuid.uuid4().hex
        for attempt in range(1, options.max_attempts + 1):
            started = time.monotonic()
            try:
                with self._within_budget(most):
                    try:
                        reply = self.adapters[request.vendor].send(request, settings)
                    except VendorError as error:
                        # A lost connection may still be billed. An HTTP error is not.
                        lost = error.usage is None and not error.kind.startswith("http_")
                        self._log(
                            request,
                            request_id,
                            key,
                            attempt,
                            started,
                            f"error_{error.kind}",
                            error.usage,
                            model,
                            possible_cost=most if lost else None,
                        )
                        raise
                    reply = _check_schema(request, reply)
                    self._log(
                        request,
                        request_id,
                        key,
                        attempt,
                        started,
                        reply.outcome,
                        reply.usage,
                        model,
                    )
                    return reply
            except VendorError as error:
                if not error.transient or attempt == options.max_attempts:
                    raise
                delay = min(
                    options.backoff_base_seconds * 2 ** (attempt - 1), options.backoff_max_seconds
                )
                time.sleep(delay * random.uniform(0.5, 1.0))
        raise AssertionError("unreachable: the loop returns or raises")

    def _add_spending(self, amount: float) -> None:
        with self._budget_guard:
            self._spent += amount

    def _log(
        self,
        request: Request,
        request_id: str,
        key: str,
        attempt: int,
        started: float,
        outcome: str,
        usage: Usage | None,
        model: ModelConfig,
        possible_cost: float | None = None,
    ) -> None:
        # Unknown usage is logged as null, never as zero.
        counts = usage.as_dict() if usage else dict.fromkeys(Usage.__dataclass_fields__)
        cost = cost_usd(usage, model) if usage else None
        self._add_spending(cost or possible_cost or 0)
        self.ledger.append(
            {
                "request_id": request_id,
                "cache_key": key,
                "at": _now(),
                "phase": request.phase,
                "role": request.role,
                "doc_id": request.doc_id,
                "vendor": request.vendor,
                "model": request.model,
                "attempt": attempt,
                "outcome": outcome,
                "latency_seconds": round(time.monotonic() - started, 3),
                **counts,
                "input_usd_per_mtok": model.input_usd_per_mtok,
                "cached_input_usd_per_mtok": model.cached_input_usd_per_mtok,
                "cache_write_usd_per_mtok": model.cache_write_usd_per_mtok,
                "output_usd_per_mtok": model.output_usd_per_mtok,
                "price_read_on": str(model.price_read_on),
                "cost_usd": cost,
                "possible_cost_usd": possible_cost,
            }
        )

    @staticmethod
    def _result(request: Request, reply: VendorReply, key: str, *, replayed: bool) -> CallResult:
        parsed = (
            request.schema.model_validate_json(reply.text or "") if reply.outcome == "ok" else None
        )
        return CallResult(
            reply.outcome, parsed, reply.raw, reply.usage, key, replayed, reply.detail
        )


def _check_schema(request: Request, reply: VendorReply) -> VendorReply:
    """Downgrade a complete answer that does not match the schema."""
    if reply.outcome != "ok":
        return reply
    try:
        request.schema.model_validate_json(reply.text or "")
    except ValidationError as error:
        return VendorReply("invalid_output", reply.text, reply.raw, reply.usage, str(error))
    return reply


def _dump(result: CallResult) -> dict[str, Any] | None:
    return result.parsed.model_dump(mode="json") if result.parsed else None


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
