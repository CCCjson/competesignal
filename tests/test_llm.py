import json
import os
import socket
import time

import pytest
from conftest import WIRE_DOCUMENT

from competesignal.llm import BudgetExceeded, CacheMiss, Image, LLMClient, VendorError
from competesignal.llm.store import cache_key, key_fields, write_atomic
from competesignal.llm.types import Usage, VendorReply
from competesignal.schema import OfferRow

WIRE_TEXT = json.dumps(WIRE_DOCUMENT)
SETTINGS = {"max_output_tokens": 100, "reasoning_effort": None}


class FakeAdapter:
    """Plays back a list of replies or errors."""

    def __init__(self, *steps):
        self.steps = list(steps)

    def send(self, request, settings):
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def reply(outcome="ok", text=WIRE_TEXT):
    return VendorReply(outcome, text, {"id": "r1"}, Usage(1000, 400, 50, 100))


def ledger_rows(client):
    path = client.ledger.path
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_cache_key_is_stable_and_sensitive(make_request):
    def key(settings=SETTINGS, **changes):
        return cache_key(key_fields(make_request(**changes), settings))

    base = key()
    assert base == key()
    # bookkeeping does not enter the key, so identical requests are shared between phases
    assert base == key(phase="production", role="other", doc_id="x", doc_label="y")
    changed = [
        key(vendor="google"),
        key(model="other"),
        key(prompt_id="other"),
        key(prompt_version="2"),
        key(schema_version="2"),
        key(schema=OfferRow),
        key(instructions="Extract!"),
        key(content="Other text"),
        key(content=Image(b"a", "image/png")),
        key(content=Image(b"b", "image/png")),
        key(settings={**SETTINGS, "max_output_tokens": 200}),
        key(settings={**SETTINGS, "reasoning_effort": "low"}),
    ]
    assert len({base, *changed}) == len(changed) + 1


def test_atomic_write_keeps_old_content_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "entry.json"
    write_atomic(path, "old")

    def fail(*args):
        raise OSError("disk error")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        write_atomic(path, "new")
    assert path.read_text() == "old"
    assert list(tmp_path.iterdir()) == [path]


def test_live_call_is_cached_logged_and_replayed_offline(config, make_request, monkeypatch):
    request = make_request()
    live = LLMClient(config, live=True, adapters={"openai": FakeAdapter(reply())})
    first = live.call(request)
    assert not first.replayed and first.parsed.rows[0].premium == 18800
    rows = ledger_rows(live)
    assert len(rows) == 1
    assert rows[0]["cost_usd"] == pytest.approx((500 * 1 + 400 * 0.1 + 100 * 2 + 50 * 10) / 1e6)

    def no_network(*args, **kwargs):
        raise AssertionError("replay must not use the network")

    monkeypatch.setattr(socket, "socket", no_network)
    second = LLMClient(config).call(request)
    assert second.replayed
    assert (second.parsed, second.raw, second.usage) == (first.parsed, first.raw, first.usage)
    assert live.call(request).replayed  # live mode also reuses the cache
    assert len(ledger_rows(live)) == 1


def test_replay_miss_names_document_and_role(config, make_request):
    with pytest.raises(CacheMiss, match=r"au/example\.txt.*role reader"):
        LLMClient(config).call(make_request())


def test_transient_errors_are_retried_and_each_attempt_logged(config, make_request):
    busy = VendorError("busy", kind="http_429", transient=True)
    client = LLMClient(config, live=True, adapters={"openai": FakeAdapter(busy, busy, reply())})
    assert client.call(make_request()).outcome == "ok"
    rows = ledger_rows(client)
    assert [row["outcome"] for row in rows] == ["error_http_429", "error_http_429", "ok"]
    assert [row["attempt"] for row in rows] == [1, 2, 3]
    assert len({row["request_id"] for row in rows}) == 1


@pytest.mark.parametrize(("transient", "attempts"), [(True, 3), (False, 1)])
def test_failed_requests_stop_and_are_not_cached(config, make_request, transient, attempts):
    errors = [VendorError("x", kind="http_x", transient=transient) for _ in range(5)]
    client = LLMClient(config, live=True, adapters={"openai": FakeAdapter(*errors)})
    with pytest.raises(VendorError):
        client.call(make_request())
    assert len(ledger_rows(client)) == attempts
    with pytest.raises(CacheMiss):
        LLMClient(config).call(make_request())


@pytest.mark.parametrize(
    ("answer", "outcome"),
    [
        (reply("truncated", "{"), "truncated"),
        (reply("refused", None), "refused"),
        (reply("ok", "{}"), "invalid_output"),
    ],
)
def test_unusable_answers_are_recorded_and_replayed(config, make_request, answer, outcome):
    client = LLMClient(config, live=True, adapters={"openai": FakeAdapter(answer)})
    for result in (client.call(make_request()), LLMClient(config).call(make_request())):
        assert result.outcome == outcome and result.parsed is None
    assert ledger_rows(client)[0]["outcome"] == outcome


def test_call_many_keeps_order_and_finishes_before_raising(config, make_request):
    requests = [make_request(content=f"text {n}") for n in range(6)]

    class OneBad:
        def send(self, request, settings):
            if request.content == "text 2":
                raise VendorError("bad", kind="http_400", transient=False)
            return reply()

    client = LLMClient(config, live=True, adapters={"openai": OneBad()})
    with pytest.raises(VendorError):
        client.call_many(requests)
    del requests[2]
    results = LLMClient(config).call_many(requests)
    assert [result.cache_key for result in results] == [
        client.call(request).cache_key for request in requests
    ]


def test_identical_concurrent_requests_are_sent_once(config, make_request):
    class Slow:
        calls = 0

        def send(self, request, settings):
            Slow.calls += 1
            time.sleep(0.05)
            return reply()

    client = LLMClient(config, live=True, adapters={"openai": Slow()})
    results = client.call_many([make_request(role=role) for role in "abcd"])
    assert Slow.calls == 1 and len(ledger_rows(client)) == 1
    assert sorted(result.replayed for result in results) == [False, True, True, True]


def test_failed_attempts_keep_reported_usage(config, make_request):
    known = VendorError("x", kind="a", transient=True, usage=Usage(1000, 0, 50))
    unknown = VendorError("x", kind="b", transient=True)
    client = LLMClient(config, live=True, adapters={"openai": FakeAdapter(known, unknown, reply())})
    client.call(make_request())
    first, second, _ = ledger_rows(client)
    assert first["input_tokens"] == 1000 and first["cost_usd"] == pytest.approx(0.0015)
    assert second["input_tokens"] is None and second["cost_usd"] is None


def test_replay_stops_when_parsing_changed(config, make_request):
    client = LLMClient(config, live=True, adapters={"openai": FakeAdapter(reply())})
    path = client.cache.path(client.call(make_request()).cache_key)
    entry = json.loads(path.read_text())
    assert entry["parsed"]["rows"][0]["premium"] == 18800
    entry["parsed"]["rows"][0]["premium"] = 1
    path.write_text(json.dumps(entry))
    with pytest.raises(CacheMiss, match="SCHEMA_VERSION"):
        LLMClient(config).call(make_request())


def test_live_calls_stop_before_the_budget_is_passed(config, make_request):
    """One call could cost about USD 0.18 here: 16,000 output tokens at 10 per million."""
    settings = config.request.model_copy(update={"budget_usd": 0.2})
    config = config.model_copy(update={"request": settings})
    adapter = FakeAdapter(VendorReply("ok", WIRE_TEXT, {}, Usage(0, 0, 5000)), reply())
    client = LLMClient(config, live=True, adapters={"openai": adapter})
    first = make_request(vendor="openai", model="openai-low_cost")
    client.call(first)
    client.close()
    second = make_request(vendor="openai", model="openai-low_cost", content="Another")
    for limited in (client, LLMClient(config, live=True, adapters={"openai": adapter})):
        with pytest.raises(BudgetExceeded):
            limited.call(second)
        assert limited.call(first).replayed
    assert len(adapter.steps) == 1


@pytest.mark.parametrize("usage", [Usage(0, 0, 5000), None])
def test_retries_stop_before_the_budget_is_passed(config, make_request, usage):
    """The first attempt is billed, or lost and perhaps billed. Another one would not fit."""
    settings = config.request.model_copy(update={"budget_usd": 0.2})
    config = config.model_copy(update={"request": settings})
    failure = VendorError("x", kind="timeout", transient=True, usage=usage)
    adapter = FakeAdapter(failure, reply())
    client = LLMClient(config, live=True, adapters={"openai": adapter})
    request = make_request(vendor="openai", model="openai-low_cost")
    with pytest.raises(BudgetExceeded):
        client.call(request)
    client.close()
    # A new run still counts the request that may have been billed.
    with pytest.raises(BudgetExceeded):
        LLMClient(config, live=True, adapters={"openai": adapter}).call(request)
    assert len(adapter.steps) == 1


def test_only_one_live_run_at_a_time(config):
    pytest.importorskip("fcntl")
    first = LLMClient(config, live=True, adapters={})
    with pytest.raises(BudgetExceeded, match="Another live run"):
        LLMClient(config, live=True, adapters={})
    LLMClient(config)  # replay is always possible
    first.close()
    LLMClient(config, live=True, adapters={})
