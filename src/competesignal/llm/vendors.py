"""One adapter per vendor. Each uses that vendor's own structured-output mechanism.

SDK retries are switched off because the client retries itself, so that the usage
ledger holds one line for every attempt.
"""

import base64
from collections.abc import Callable
from typing import Any, Protocol

import anthropic
import openai
from google import genai
from google.genai import types as genai_types

from competesignal.config import Vendor
from competesignal.llm.types import Image, Request, Usage, VendorError, VendorReply
from competesignal.schema import wire_schema

TRANSIENT_STATUS = {408, 409, 429}


class Adapter(Protocol):
    def send(self, request: Request, settings: dict[str, Any]) -> VendorReply: ...


def _status_error(error: Exception, status: int) -> VendorError:
    return VendorError(
        str(error),
        kind=f"http_{status}",
        transient=status in TRANSIENT_STATUS or status >= 500,
    )


def _connection_error(error: Exception) -> VendorError:
    return VendorError(str(error), kind=type(error).__name__, transient=True)


def _unreadable(error: Exception) -> VendorError:
    return VendorError(
        f"Unreadable response: {type(error).__name__}: {error}",
        kind="unreadable_response",
        transient=True,
    )


def _require(usage: Usage | None) -> Usage:
    """A finished answer without token counts cannot be costed, so it is not accepted."""
    if usage is None:
        raise ValueError("no usage reported")
    return usage


def _read(reader: Callable[[Any], VendorReply], response: Any) -> VendorReply:
    """Read a response, turning a malformed one into an error the ledger can record."""
    try:
        return reader(response)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise _unreadable(error) from error


def _base64(image: Image) -> str:
    return base64.standard_b64encode(image.data).decode("ascii")


class AnthropicAdapter:
    """Messages API with output_config.format."""

    def __init__(self, api_key: str, timeout: float, base_url: str | None = None):
        self.client = anthropic.Anthropic(
            api_key=api_key, timeout=timeout, max_retries=0, base_url=base_url
        )

    def send(self, request: Request, settings: dict[str, Any]) -> VendorReply:
        if isinstance(request.content, Image):
            block: dict[str, Any] = {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": request.content.media_type,
                    "data": _base64(request.content),
                },
            }
        else:
            block = {"type": "text", "text": request.content}
        output_config: dict[str, Any] = {
            "format": {"type": "json_schema", "schema": wire_schema(request.schema)}
        }
        if effort := settings.get("reasoning_effort"):
            output_config["effort"] = effort
        try:
            message = self.client.messages.create(
                model=request.model,
                max_tokens=settings["max_output_tokens"],
                system=request.instructions,
                messages=[{"role": "user", "content": [block]}],
                output_config=output_config,
            )
        except anthropic.APIStatusError as error:
            raise _status_error(error, error.status_code) from error
        except anthropic.APIConnectionError as error:
            raise _connection_error(error) from error
        except anthropic.APIError as error:
            raise _unreadable(error) from error
        return _read(self._reply, message)

    @staticmethod
    def _reply(message: Any) -> VendorReply:
        used = message.usage
        cached = used.cache_read_input_tokens or 0
        written = used.cache_creation_input_tokens or 0
        usage = Usage(
            # input_tokens excludes cached tokens on this API
            input_tokens=used.input_tokens + cached + written,
            cached_input_tokens=cached,
            output_tokens=used.output_tokens,
            cache_write_tokens=written,
        )
        outcome = {
            "end_turn": "ok",
            "refusal": "refused",
            "max_tokens": "truncated",
            "model_context_window_exceeded": "truncated",
        }.get(message.stop_reason or "", "invalid_output")
        text = "".join(part.text for part in message.content if part.type == "text")
        return VendorReply(
            outcome,
            text,
            message.model_dump(mode="json"),
            usage,
            f"stop_reason={message.stop_reason}",
        )


class OpenAIAdapter:
    """Responses API with text.format."""

    def __init__(self, api_key: str, timeout: float, base_url: str | None = None):
        self.client = openai.OpenAI(
            api_key=api_key, timeout=timeout, max_retries=0, base_url=base_url
        )

    def send(self, request: Request, settings: dict[str, Any]) -> VendorReply:
        if isinstance(request.content, Image):
            image = request.content
            block: dict[str, Any] = {
                "type": "input_image",
                "image_url": f"data:{image.media_type};base64,{_base64(image)}",
                "detail": settings["image_detail"],
            }
        else:
            block = {"type": "input_text", "text": request.content}
        extra: dict[str, Any] = {}
        if effort := settings.get("reasoning_effort"):
            extra["reasoning"] = {"effort": effort}
        try:
            response = self.client.responses.create(
                model=request.model,
                instructions=request.instructions,
                input=[{"role": "user", "content": [block]}],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": request.schema.__name__,
                        "schema": wire_schema(request.schema),
                        "strict": True,
                    }
                },
                max_output_tokens=settings["max_output_tokens"],
                store=False,
                **extra,
            )
        except openai.APIStatusError as error:
            raise _status_error(error, error.status_code) from error
        except openai.APIConnectionError as error:
            raise _connection_error(error) from error
        except openai.APIError as error:
            raise _unreadable(error) from error
        return _read(self._reply, response)

    @staticmethod
    def _reply(response: Any) -> VendorReply:
        used = response.usage
        usage = used and Usage(
            input_tokens=used.input_tokens,
            cached_input_tokens=used.input_tokens_details.cached_tokens,
            output_tokens=used.output_tokens,
            cache_write_tokens=used.input_tokens_details.cache_write_tokens or 0,
        )
        if response.status == "failed":
            code = response.error.code if response.error else "unknown"
            raise VendorError(
                f"Response failed: {code}",
                kind=f"failed_{code}",
                transient=code in ("server_error", "rate_limit_exceeded"),
                usage=usage,
            )
        refused = any(
            part.type == "refusal"
            for item in response.output
            if item.type == "message"
            for part in item.content
        )
        reason = response.incomplete_details.reason if response.incomplete_details else None
        if refused or reason == "content_filter":
            outcome = "refused"
        elif response.status == "completed":
            outcome = "ok"
        else:
            outcome = "truncated" if reason == "max_output_tokens" else "invalid_output"
        return VendorReply(
            outcome,
            response.output_text,
            response.model_dump(mode="json"),
            _require(usage),
            f"status={response.status} reason={reason}",
        )


class GoogleAdapter:
    """Interactions API with response_format."""

    def __init__(self, api_key: str, timeout: float, base_url: str | None = None):
        self.client = genai.Client(
            api_key=api_key,
            http_options=genai_types.HttpOptions(
                base_url=base_url,
                timeout=int(timeout * 1000),
                retry_options=genai_types.HttpRetryOptions(attempts=1),
            ),
        )

    def send(self, request: Request, settings: dict[str, Any]) -> VendorReply:
        if isinstance(request.content, Image):
            block: dict[str, Any] = {
                "type": "image",
                "data": _base64(request.content),
                "mime_type": request.content.media_type,
                "resolution": settings["image_resolution"],
            }
        else:
            block = {"type": "text", "text": request.content}
        generation: dict[str, Any] = {"max_output_tokens": settings["max_output_tokens"]}
        if effort := settings.get("reasoning_effort"):
            generation["thinking_level"] = effort
        try:
            interaction = self.client.interactions.create(
                model=request.model,
                system_instruction=request.instructions,
                input=[block],
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": wire_schema(request.schema),
                },
                generation_config=generation,
                store=False,
                # One call is one request, so that every request reaches the ledger.
                automatic_continuation=False,
            )
        except Exception as error:
            # The SDK keeps the error classes of this API in a private module, so they
            # are recognised by status code and by name. Anything else is a real bug.
            status = getattr(error, "status_code", None)
            if isinstance(status, int):
                raise _status_error(error, status) from error
            if type(error).__name__ in ("APIConnectionError", "APITimeoutError"):
                raise _connection_error(error) from error
            if type(error).__name__ == "APIResponseValidationError":
                raise _unreadable(error) from error
            raise
        return _read(self._reply, interaction)

    @staticmethod
    def _reply(interaction: Any) -> VendorReply:
        used = interaction.usage
        usage = used and Usage(
            input_tokens=used.total_input_tokens or 0,
            cached_input_tokens=used.total_cached_tokens or 0,
            # thinking tokens are counted separately on this API and billed as output
            output_tokens=(used.total_output_tokens or 0) + (used.total_thought_tokens or 0),
        )
        raw = interaction.model_dump(mode="json")
        status = interaction.status
        if status not in ("completed", "incomplete"):
            raise VendorError(
                f"Interaction ended as {status}: {raw.get('errors')}",
                kind=f"status_{status}",
                transient=status in ("failed", None),
                usage=usage,
            )
        text = interaction.output_text
        if status == "incomplete":
            outcome = "truncated"
        else:
            # a completed interaction without text means the answer was withheld
            outcome = "ok" if text else "refused"
        return VendorReply(outcome, text, raw, _require(usage), f"status={status}")


ADAPTERS: dict[Vendor, type] = {
    "anthropic": AnthropicAdapter,
    "openai": OpenAIAdapter,
    "google": GoogleAdapter,
}
