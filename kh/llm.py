"""Unified OpenAI-compatible chat client plus robust JSON extraction."""

from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAI

from .config import Settings
from .errors import LLMError, LLMResponseError
from .privacy import assert_endpoint_allowed


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract one JSON object from model output, tolerating code fences."""

    if not text or not text.strip():
        raise LLMResponseError("模型返回了空内容。")

    candidates: list[str] = []
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        candidates.append(fence.group(1))
    candidates.append(text)

    for candidate in candidates:
        decoder = json.JSONDecoder()
        position = candidate.find("{")
        while position != -1:
            try:
                parsed, _ = decoder.raw_decode(candidate[position:])
            except json.JSONDecodeError:
                position = candidate.find("{", position + 1)
                continue
            if isinstance(parsed, dict):
                return parsed
            position = candidate.find("{", position + 1)

    # A common failure mode is a trailing comma before a closing brace.
    repaired = re.sub(r",\s*([}\]])", r"\1", text)
    try:
        parsed = json.loads(repaired)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    preview = text.strip().replace("\n", " ")[:240]
    raise LLMResponseError(f"模型返回内容不是可解析的 JSON 对象：{preview!r}")


class LLMClient:
    """Chat client for Ollama, vLLM, OpenAI-compatible gateways and cloud APIs.

    Credentials are read from the environment variable named by
    ``llm.api_key_env``.  The privacy gate is checked before the underlying
    client is constructed.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        config = settings.llm
        if not config.calls_llm:
            raise ValueError("llm.provider='mock' does not create a network client")
        endpoint = settings.llm_endpoint
        assert_endpoint_allowed(
            endpoint,
            allow_remote=settings.privacy.allow_remote_llm,
            purpose="大模型",
            allow_flag="allow_remote_llm",
        )
        api_key = settings.api_key(config.api_key_env) or "not-needed"
        try:
            self.client = OpenAI(
                api_key=api_key,
                base_url=config.base_url,
                timeout=config.timeout_seconds or None,
                max_retries=config.max_retries,
            )
        except Exception as exc:  # pragma: no cover - construction rarely fails
            raise LLMError(f"无法初始化大模型客户端：{exc}") from exc

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        config = self.settings.llm
        try:
            response = self.client.chat.completions.create(
                model=config.model,
                messages=messages,
                temperature=config.temperature if temperature is None else temperature,
                max_tokens=config.max_output_tokens if max_tokens is None else max_tokens,
            )
        except Exception as exc:
            raise LLMError(f"大模型调用失败（{self.settings.llm_endpoint.url or config.provider}）：{exc}") from exc

        try:
            message = response.choices[0].message
            content = message.content
        except (AttributeError, IndexError, TypeError) as exc:
            raise LLMError("大模型返回了无法识别的响应结构。") from exc

        if isinstance(content, list):
            content = "".join(
                str(item.get("text", "")) if isinstance(item, dict) else str(item) for item in content
            )
        if content is None:
            content = getattr(message, "reasoning_content", None)
        if not content or not str(content).strip():
            raise LLMError("大模型返回了空响应。")
        return str(content)

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        config = self.settings.llm
        working = [dict(message) for message in messages]
        last_error: LLMResponseError | None = None
        for _ in range(config.json_retries + 1):
            content = self.chat(working, temperature=temperature, max_tokens=max_tokens)
            try:
                return parse_json_object(content)
            except LLMResponseError as exc:
                last_error = exc
                working = [
                    *working,
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": (
                            "上一条回复无法解析为 JSON。请只重新输出一个合法的 JSON 对象，"
                            "不要代码围栏、不要额外解释，并确保字符串中的换行正确转义。"
                        ),
                    },
                ]
        raise last_error or LLMResponseError("模型返回内容不是可解析的 JSON 对象。")
