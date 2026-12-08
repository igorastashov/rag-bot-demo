from typing import Iterable
import logging
import re
from time import monotonic
from contextlib import contextmanager
from contextvars import ContextVar

import httpx
from openai import APIError, OpenAI
from pydantic_core import from_json

from .config import ANALYSIS_CODE_CHARS, get_settings


logger = logging.getLogger(__name__)
_deadline = ContextVar("document_model_deadline", default=None)


@contextmanager
def model_budget(seconds):
    token = _deadline.set(monotonic()+seconds)
    try:
        yield
    finally:
        _deadline.reset(token)


def _timeout(value):
    end = _deadline.get()
    if end is None:
        return value
    left = end-monotonic()
    if left <= 0:
        raise httpx.ReadTimeout("Истёк бюджет времени исследования.")
    return min(value if value is not None else 100, left)


_settings = get_settings()
_client = OpenAI(
    base_url=_settings.llm_base_url,
    api_key=_settings.llm_api_key,
)


class IncompleteStructuredOutput(ValueError):
    """The provider ran out of generated tokens while producing the requested JSON."""


def structured(messages, schema, max_tokens=3000, *, on_code=None, timeout=None):
    started = monotonic()
    for limit in (max_tokens, min(7500,max_tokens*2+128)):
        remaining = _timeout(None if timeout is None else timeout - (monotonic()-started))
        if remaining is not None and remaining <= 0:
            break
        try:
            return _structured(messages,schema,limit,on_code=on_code,timeout=remaining)
        except APIError as exc:
            body = exc.body or {}
            error = body.get("error",body) if isinstance(body,dict) else {}
            exhausted = (isinstance(error,dict) and error.get("code")=="structured_output_failed"
                         and "length" in str(error.get("message","")))
            # vLLM may report the same truncation inside an HTTP 200 SSE stream.
            if not exhausted and not ("structured output" in str(exc).lower() and "finish_reason=length" in str(exc)):
                raise
        except IncompleteStructuredOutput:
            pass
        on_code = None
    raise IncompleteStructuredOutput("Модель не завершила ответ по схеме. Сократите формулировку.")


def _structured(messages, schema, max_tokens, *, on_code, timeout):
    request = dict(
        model=_settings.llm_model_name, messages=messages, temperature=0, max_tokens=max_tokens,
        response_format={"type": "json_schema", "json_schema": {
            "name": schema.__name__, "strict": True, "schema": schema.model_json_schema()}},
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    if on_code is None:
        response = _client.with_options(timeout=100 if timeout is None else timeout,
                                        max_retries=1 if timeout is None else 0).chat.completions.create(**request)
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise IncompleteStructuredOutput("Исчерпан лимит вывода.")
        return schema.model_validate_json(choice.message.content or "")
    content, shown, last = "", "", 0
    wait = min(timeout,40) if timeout is not None else 40
    stream = _client.with_options(timeout=httpx.Timeout(wait, connect=min(8,wait)), max_retries=0).chat.completions.create(
        **request, stream=True)
    with stream as chunks:
        for chunk in chunks:
            _timeout(None)
            if not chunk.choices:
                continue
            content += chunk.choices[0].delta.content or ""
            if chunk.choices[0].finish_reason == "length":
                raise IncompleteStructuredOutput("Исчерпан лимит вывода.")
            if chunk.choices[0].finish_reason:
                break
            if '"code"' not in content or monotonic() - last < .12:
                continue
            last = monotonic()
            try:
                partial = from_json(content, allow_partial="trailing-strings")
            except ValueError:
                continue
            action = partial.get("function",partial) if isinstance(partial, dict) else None
            code = action.get("code") if isinstance(action, dict) else None
            if isinstance(code, str) and 0 < len(code) <= ANALYSIS_CODE_CHARS and code != shown:
                shown = code
                on_code(code)
    return schema.model_validate_json(content)


def chat(
    messages: Iterable[dict],
    max_tokens: int | None = None,
    temperature: float = 0.2,
    *,
    enable_thinking: bool | None = None,
    timeout: float | None = None,
) -> str:
    """
    Call the local Qwen (vLLM) endpoint using OpenAI-compatible API.

    Parameters
    ----------
    messages : iterable of dict
        List of messages in OpenAI format, e.g.
        [{"role": "user", "content": "Hello"}]
    max_tokens : int | None
        Maximum number of tokens to generate. If None, the value from
        settings.llm_max_output_tokens is used.
    temperature : float
        Sampling temperature.
    """
    messages_list = list(messages)
    logger.info("Sending %d message(s) to LLM", len(messages_list))

    effective_max_tokens = max_tokens or _settings.llm_max_output_tokens
    logger.info(
        "Calling LLM with max_tokens=%d, temperature=%.2f",
        effective_max_tokens,
        temperature,
    )

    timeout = _timeout(timeout)
    client = _client if timeout is None else _client.with_options(timeout=timeout, max_retries=0)
    response = client.chat.completions.create(
        model=_settings.llm_model_name,
        messages=messages_list,
        max_tokens=effective_max_tokens,
        temperature=temperature,
        extra_body=(
            {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
            if enable_thinking is not None
            else None
        ),
    )
    content = response.choices[0].message.content
    if content:
        content = re.sub(r"<think\b[^>]*>.*?(?:</think>|$)", "", content, flags=re.S | re.I).strip()
    if not content or not content.strip():
        raise RuntimeError("The language model returned an empty answer")
    logger.info("Received LLM response (length=%d chars)", len(content))
    return content


__all__ = ["chat"]


