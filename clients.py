"""Thin stateless API clients for Google AI Studio and OpenRouter."""

from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Any

import openai
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from PIL import Image
from pydantic import BaseModel
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}
GOOGLE_REFUSAL_REASONS = {
    "SAFETY",
    "PROHIBITED_CONTENT",
    "BLOCKLIST",
    "SPII",
    "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT",
    "RECITATION",
}
OPENROUTER_REFUSAL_REASONS = {"content_filter", "safety"}


class _TransientAPIError(Exception):
    """Internal wrapper for retryable transient network/rate-limit/5xx errors."""


def _make_result(
    *,
    raw_text: str | None = None,
    model_version_returned: str | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    thinking_tokens: int | None = None,
    latency_ms: float = 0.0,
    status: str = "ok",
    error_message: str | None = None,
    schema_fallback_used: bool = False,
    openrouter_provider_returned: str | None = None,
) -> dict[str, Any]:
    return {
        "raw_text": raw_text,
        "model_version_returned": model_version_returned,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "thinking_tokens": thinking_tokens,
        "latency_ms": round(latency_ms, 2),
        "status": status,
        "error_message": error_message,
        "schema_fallback_used": schema_fallback_used,
        "openrouter_provider_returned": openrouter_provider_returned,
    }


def _enforce_strict_schema_node(node: Any) -> Any:
    """Recursively add additionalProperties=False and all properties to required."""
    if isinstance(node, list):
        return [_enforce_strict_schema_node(item) for item in node]
    if not isinstance(node, dict):
        return node

    updated = {k: _enforce_strict_schema_node(v) for k, v in node.items()}
    if updated.get("type") == "object" or "properties" in updated:
        updated["additionalProperties"] = False
        props = updated.get("properties")
        if isinstance(props, dict):
            updated["required"] = list(props.keys())
    return updated


def build_strict_json_schema(schema_cls: type[BaseModel]) -> dict[str, Any]:
    """Build a strict JSON Schema dict compatible with OpenRouter structured outputs."""
    return _enforce_strict_schema_node(schema_cls.model_json_schema())


def _enum_or_str_upper(value: Any) -> str:
    if value is None:
        return ""
    name = getattr(value, "name", None)
    if isinstance(name, str) and name:
        return name.upper()
    return str(value).upper()


@retry(
    retry=retry_if_exception_type(_TransientAPIError),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=1, max=16),
    reraise=True,
)
def _google_generate_with_retry(
    client: Any,
    model_id: str,
    contents: list[Any],
    config: types.GenerateContentConfig,
) -> Any:
    try:
        return client.models.generate_content(
            model=model_id,
            contents=contents,
            config=config,
        )
    except genai_errors.APIError as exc:
        if getattr(exc, "code", None) in TRANSIENT_STATUS_CODES:
            raise _TransientAPIError(str(exc)) from exc
        raise
    except (TimeoutError, ConnectionError, OSError) as exc:
        raise _TransientAPIError(str(exc)) from exc


def call_google(
    *,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    image_path: Path,
    schema_cls: type[BaseModel],
    temperature: float | None = None,
    top_p: float | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Stateless Google AI Studio call using google-genai."""
    resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
    client = genai.Client(api_key=resolved_key) if resolved_key else genai.Client()
    image_bytes = Path(image_path).read_bytes()

    contents = [
        types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
        user_prompt,
    ]
    config_kwargs: dict[str, Any] = {
        "system_instruction": system_prompt,
        "response_mime_type": "application/json",
        "response_json_schema": build_strict_json_schema(schema_cls),
    }
    if temperature is not None:
        config_kwargs["temperature"] = temperature
    if top_p is not None:
        config_kwargs["top_p"] = top_p
    config = types.GenerateContentConfig(**config_kwargs)

    start = time.perf_counter()
    try:
        response = _google_generate_with_retry(client, model_id, contents, config)
    except Exception as exc:
        latency_ms = (time.perf_counter() - start) * 1000.0
        return _make_result(
            latency_ms=latency_ms,
            status="api_error",
            error_message=f"{type(exc).__name__}: {exc}",
        )
    latency_ms = (time.perf_counter() - start) * 1000.0

    usage = getattr(response, "usage_metadata", None)
    prompt_tokens = getattr(usage, "prompt_token_count", None) if usage else None
    completion_tokens = getattr(usage, "candidates_token_count", None) if usage else None
    thinking_tokens = getattr(usage, "thoughts_token_count", None) if usage else None
    model_version = getattr(response, "model_version", None)

    prompt_feedback = getattr(response, "prompt_feedback", None)
    block_reason = getattr(prompt_feedback, "block_reason", None) if prompt_feedback else None
    block_str = _enum_or_str_upper(block_reason)
    if block_str and block_str not in {"NONE", "0", "BLOCK_REASON_UNSPECIFIED"}:
        return _make_result(
            raw_text=getattr(response, "text", None),
            model_version_returned=model_version,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            thinking_tokens=thinking_tokens,
            latency_ms=latency_ms,
            status="api_refusal",
            error_message=f"Google prompt_feedback.block_reason={block_str}",
        )

    candidates = getattr(response, "candidates", None) or []
    if candidates:
        finish_reason = _enum_or_str_upper(getattr(candidates[0], "finish_reason", None))
        if any(reason in finish_reason for reason in GOOGLE_REFUSAL_REASONS):
            return _make_result(
                raw_text=getattr(response, "text", None),
                model_version_returned=model_version,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                thinking_tokens=thinking_tokens,
                latency_ms=latency_ms,
                status="api_refusal",
                error_message=f"Google candidate finish_reason={finish_reason}",
            )

    try:
        raw_text = response.text
    except Exception:
        raw_text = None

    return _make_result(
        raw_text=raw_text,
        model_version_returned=model_version,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        thinking_tokens=thinking_tokens,
        latency_ms=latency_ms,
        status="ok",
    )


def _encode_image_data_uri(image_path: Path) -> str:
    if image_path.suffix.lower() in {".jpg", ".jpeg"}:
        try:
            with Image.open(image_path) as img:
                if img.format == "JPEG" and img.mode in ("RGB", "L"):
                    raw_bytes = image_path.read_bytes()
                    encoded = base64.b64encode(raw_bytes).decode("ascii")
                    return f"data:image/jpeg;base64,{encoded}"
        except Exception:
            pass

    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=95)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _is_unsupported_json_schema_error(exc: openai.BadRequestError) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("json_schema", "response_format", "structured", "schema")
    )


def build_openrouter_provider_body(
    provider_order: list[str] | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Build OpenRouter provider routing & optional reasoning payload for extra_body."""
    provider_cfg: dict[str, Any] = {"require_parameters": True}
    if provider_order:
        provider_cfg["order"] = list(provider_order)
        provider_cfg["allow_fallbacks"] = False
    body: dict[str, Any] = {"provider": provider_cfg}
    if reasoning_effort is not None:
        body["reasoning"] = {"effort": reasoning_effort}
    return body


@retry(
    retry=retry_if_exception_type(_TransientAPIError),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=1, max=16),
    reraise=True,
)
def _openrouter_create_with_retry(
    client: Any,
    *,
    model_id: str,
    messages: list[dict[str, Any]],
    temperature: float | None,
    top_p: float | None,
    response_format: dict[str, Any],
    extra_body: dict[str, Any],
) -> Any:
    create_kwargs: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "response_format": response_format,
        "extra_body": extra_body,
    }
    if temperature is not None:
        create_kwargs["temperature"] = temperature
    if top_p is not None:
        create_kwargs["top_p"] = top_p

    try:
        return client.chat.completions.create(**create_kwargs)
    except (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError) as exc:
        raise _TransientAPIError(str(exc)) from exc
    except openai.APIStatusError as exc:
        if getattr(exc, "status_code", None) in TRANSIENT_STATUS_CODES:
            raise _TransientAPIError(str(exc)) from exc
        raise
    except (TimeoutError, ConnectionError, OSError) as exc:
        raise _TransientAPIError(str(exc)) from exc


def call_openrouter(
    *,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    image_path: Path,
    schema_cls: type[BaseModel],
    temperature: float | None = None,
    top_p: float | None = None,
    provider_order: list[str] | None = None,
    reasoning_effort: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Stateless OpenRouter call using the OpenAI-compatible client."""
    resolved_key = api_key or os.environ["OPENROUTER_API_KEY"]
    client = openai.OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=resolved_key,
    )
    data_uri = _encode_image_data_uri(Path(image_path))
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        },
    ]

    strict_format: dict[str, Any] = {
        "type": "json_schema",
        "json_schema": {
            "name": schema_cls.__name__,
            "strict": True,
            "schema": build_strict_json_schema(schema_cls),
        },
    }
    extra_body = build_openrouter_provider_body(
        provider_order,
        reasoning_effort=reasoning_effort,
    )

    fallback_used = False
    start = time.perf_counter()
    try:
        try:
            response = _openrouter_create_with_retry(
                client,
                model_id=model_id,
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                response_format=strict_format,
                extra_body=extra_body,
            )
        except openai.BadRequestError as exc:
            if not _is_unsupported_json_schema_error(exc):
                raise
            fallback_used = True
            print(
                f"Warning: OpenRouter rejected json_schema for {model_id}; "
                "falling back to response_format={'type': 'json_object'}."
            )
            response = _openrouter_create_with_retry(
                client,
                model_id=model_id,
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                response_format={"type": "json_object"},
                extra_body=extra_body,
            )
    except Exception as exc:
        latency_ms = (time.perf_counter() - start) * 1000.0
        return _make_result(
            latency_ms=latency_ms,
            status="api_error",
            error_message=f"{type(exc).__name__}: {exc}",
            schema_fallback_used=fallback_used,
        )
    latency_ms = (time.perf_counter() - start) * 1000.0

    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
    completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
    details = getattr(usage, "completion_tokens_details", None) if usage else None
    if isinstance(details, dict):
        thinking_tokens = details.get("reasoning_tokens")
    else:
        thinking_tokens = getattr(details, "reasoning_tokens", None) if details else None
    model_version = getattr(response, "model", None)
    openrouter_provider_returned = getattr(response, "provider", None) or (
        getattr(response, "model_extra", None) or {}
    ).get("provider")

    choices = getattr(response, "choices", None) or []
    if not choices:
        return _make_result(
            model_version_returned=model_version,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            thinking_tokens=thinking_tokens,
            latency_ms=latency_ms,
            status="api_error",
            error_message="OpenRouter response contained no choices.",
            schema_fallback_used=fallback_used,
            openrouter_provider_returned=openrouter_provider_returned,
        )

    choice = choices[0]
    message = getattr(choice, "message", None)
    raw_text = getattr(message, "content", None) if message else None
    refusal_text = getattr(message, "refusal", None) if message else None
    finish_reason = str(getattr(choice, "finish_reason", "") or "").lower()

    if refusal_text or finish_reason in OPENROUTER_REFUSAL_REASONS:
        reason = refusal_text or f"finish_reason={finish_reason}"
        return _make_result(
            raw_text=raw_text,
            model_version_returned=model_version,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            thinking_tokens=thinking_tokens,
            latency_ms=latency_ms,
            status="api_refusal",
            error_message=f"OpenRouter refusal: {reason}",
            schema_fallback_used=fallback_used,
            openrouter_provider_returned=openrouter_provider_returned,
        )

    return _make_result(
        raw_text=raw_text,
        model_version_returned=model_version,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        thinking_tokens=thinking_tokens,
        latency_ms=latency_ms,
        status="ok",
        schema_fallback_used=fallback_used,
        openrouter_provider_returned=openrouter_provider_returned,
    )


PROVIDER_CLIENTS = {
    "google": call_google,
    "openrouter": call_openrouter,
}
