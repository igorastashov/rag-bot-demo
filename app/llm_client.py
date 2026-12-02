from typing import Iterable
import logging
import re

from openai import OpenAI

from .config import get_settings


logger = logging.getLogger(__name__)
_settings = get_settings()
_client = OpenAI(
    base_url=_settings.llm_base_url,
    api_key=_settings.llm_api_key,
)


def structured(messages, schema, max_tokens=3000):
    response = _client.with_options(timeout=100, max_retries=1).chat.completions.create(
        model=_settings.llm_model_name, messages=messages, temperature=0, max_tokens=max_tokens,
        response_format={"type": "json_schema", "json_schema": {
            "name": schema.__name__, "strict": True, "schema": schema.model_json_schema()}},
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return schema.model_validate_json(response.choices[0].message.content or "")


def chat(
    messages: Iterable[dict],
    max_tokens: int | None = None,
    temperature: float = 0.2,
    *,
    enable_thinking: bool | None = None,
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

    response = _client.chat.completions.create(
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


