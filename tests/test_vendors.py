"""Check what each adapter sends and how it reads replies, against a local server."""

import json

import pytest
from conftest import WIRE_DOCUMENT

from competesignal.llm import Image, VendorError
from competesignal.llm.types import Usage
from competesignal.llm.vendors import ADAPTERS
from competesignal.schema import DocumentObject, wire_schema

TEXT = json.dumps(WIRE_DOCUMENT)
SCHEMA = wire_schema(DocumentObject)
SETTINGS = {
    "max_output_tokens": 100,
    "reasoning_effort": "low",
    "image_detail": "original",
    "image_resolution": "high",
}
TIME = "2026-12-19T00:00:00Z"


def anthropic_body(text=TEXT, stop="end_turn"):
    usage = {
        "input_tokens": 50,
        "cache_read_input_tokens": 40,
        "cache_creation_input_tokens": 10,
        "output_tokens": 7,
    }
    return {
        "id": "m", "type": "message", "role": "assistant", "model": "m", "stop_reason": stop,
        "stop_sequence": None, "usage": usage, "content": [{"type": "text", "text": text}],
    }  # fmt: skip


def openai_body(text=TEXT, status="completed", reason=None, kind="output_text"):
    part = {"type": kind, "text": text, "annotations": []}
    if kind == "refusal":
        part = {"type": kind, "refusal": "no"}
    message = {
        "id": "o",
        "type": "message",
        "role": "assistant",
        "status": status,
        "content": [part],
    }
    usage = {
        "input_tokens": 100, "output_tokens": 7, "total_tokens": 107,
        "input_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 10},
        "output_tokens_details": {"reasoning_tokens": 3},
    }  # fmt: skip
    return {
        "id": "r", "object": "response", "created_at": 0, "model": "m", "status": status,
        "output": [message], "usage": usage, "tools": [], "tool_choice": "auto",
        "parallel_tool_calls": False, "incomplete_details": {"reason": reason} if reason else None,
    }  # fmt: skip


def google_body(text=TEXT, status="completed"):
    steps = [{"type": "model_output", "content": [{"type": "text", "text": text}]}] if text else []
    usage = {
        "total_input_tokens": 100, "total_cached_tokens": 40,
        "total_output_tokens": 4, "total_thought_tokens": 3, "total_tokens": 107,
    }  # fmt: skip
    return {
        "id": "i", "object": "interaction", "model": "m", "status": status,
        "created": TIME, "updated": TIME, "steps": steps, "usage": usage,
    }  # fmt: skip


BODIES = {"anthropic": anthropic_body, "openai": openai_body, "google": google_body}


@pytest.fixture(params=list(ADAPTERS))
def vendor(request):
    return request.param


def send(vendor, server, request):
    return ADAPTERS[vendor]("test-key", 10, server.url).send(request, SETTINGS)


@pytest.mark.parametrize("content", ["Document text", Image(b"pixels", "image/png")])
def test_request_and_reply(vendor, vendor_server, make_request, content):
    vendor_server.replies = [(200, BODIES[vendor]())]
    answer = send(vendor, vendor_server, make_request(vendor=vendor, content=content))
    assert answer.outcome == "ok"
    assert DocumentObject.model_validate_json(answer.text).rows[0].premium == 18800
    written = 0 if vendor == "google" else 10  # Google reports no cache writes
    assert answer.usage == Usage(100, 40, 7, written)
    json.dumps(answer.raw)

    (_, body), sent = vendor_server.seen[0], json.dumps(vendor_server.seen[0][1])
    format_ = {
        "anthropic": lambda: body["output_config"]["format"],
        "openai": lambda: body["text"]["format"],
        "google": lambda: body["response_format"],
    }[vendor]()
    assert format_["schema"] == SCHEMA
    assert "Extract." in sent and '"low"' in sent
    assert ("cGl4ZWxz" if isinstance(content, Image) else content) in sent
    # bookkeeping must never reach a model
    assert "example.txt" not in sent and "abc123" not in sent and "reader" not in sent


@pytest.mark.parametrize(
    ("vendor_name", "body", "outcome"),
    [
        ("anthropic", anthropic_body("{", "max_tokens"), "truncated"),
        ("anthropic", anthropic_body("{", "model_context_window_exceeded"), "truncated"),
        ("anthropic", anthropic_body("", "refusal"), "refused"),
        ("openai", openai_body("{", "incomplete", "max_output_tokens"), "truncated"),
        ("openai", openai_body("", "incomplete", "content_filter"), "refused"),
        ("openai", openai_body(kind="refusal"), "refused"),
        ("google", google_body("{", "incomplete"), "truncated"),
        ("google", google_body(""), "refused"),
    ],
)
def test_unusable_replies(vendor_server, make_request, vendor_name, body, outcome):
    vendor_server.replies = [(200, body)]
    assert send(vendor_name, vendor_server, make_request(vendor=vendor_name)).outcome == outcome


@pytest.mark.parametrize(
    ("status", "transient"), [(429, True), (503, True), (400, False), (401, False)]
)
def test_http_errors(vendor, vendor_server, make_request, status, transient):
    error = {"type": "x", "code": status, "message": "x", "status": "X"}
    vendor_server.replies = [(status, {"type": "error", "error": error})]
    with pytest.raises(VendorError) as caught:
        send(vendor, vendor_server, make_request(vendor=vendor))
    assert caught.value.transient is transient and caught.value.kind == f"http_{status}"
    assert len(vendor_server.seen) == 1  # the SDK itself must not retry


def test_connection_errors_are_transient(vendor, make_request):
    adapter = ADAPTERS[vendor]("test-key", 2, "http://127.0.0.1:9")
    with pytest.raises(VendorError) as caught:
        adapter.send(make_request(vendor=vendor), SETTINGS)
    assert caught.value.transient


def test_malformed_replies_become_errors(vendor, vendor_server, make_request):
    vendor_server.replies = [(200, {})]
    with pytest.raises(VendorError) as caught:
        send(vendor, vendor_server, make_request(vendor=vendor))
    assert caught.value.transient and caught.value.usage is None


@pytest.mark.parametrize("vendor_name", ["openai", "google"])
def test_failed_replies_keep_usage_and_are_retried(vendor_server, make_request, vendor_name):
    body = BODIES[vendor_name](status="failed")
    if vendor_name == "openai":
        body["error"] = {"code": "server_error", "message": "x"}
    vendor_server.replies = [(200, body)]
    with pytest.raises(VendorError) as caught:
        send(vendor_name, vendor_server, make_request(vendor=vendor_name))
    assert caught.value.transient and caught.value.usage.input_tokens == 100


def test_google_does_not_continue_automatically(vendor_server, make_request):
    body = {**google_body(status="requires_continuation"), "continuation_token": "t"}
    vendor_server.replies = [(200, body)]
    with pytest.raises(VendorError) as caught:
        send("google", vendor_server, make_request(vendor="google"))
    assert len(vendor_server.seen) == 1 and caught.value.usage.input_tokens == 100
