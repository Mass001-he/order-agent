"""LLM provider 抽象与 OpenAI 兼容协议实现。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import httpx

from .errors import LLMError


@dataclass(slots=True)
class ChatResponse:
    """一次对话的结果。"""

    content: str
    """助手回复的正文。"""

    model: str = ""
    """服务端实际使用的模型名。"""

    raw: dict[str, Any] = field(default_factory=dict)
    """服务端返回的原始响应体。"""

    def __str__(self) -> str:
        return self.content


@runtime_checkable
class LLMProvider(Protocol):
    """LLM provider 协议。"""

    @property
    def model(self) -> str:
        """当前使用的模型名。"""
        ...

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> ChatResponse:
        """发起一轮对话，返回助手的回复。"""
        ...

    def close(self) -> None:
        """释放底层资源（HTTP 连接等）。"""
        ...


class OpenAICompatibleProvider:
    """OpenAI 兼容协议的 provider。

    deepseek / openai / qwen / ollama 都提供 OpenAI 兼容的
    ``POST {base_url}/chat/completions`` 接口，因此共用本实现。
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._client = httpx.Client(
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )

    @property
    def chat_url(self) -> str:
        """对话接口地址。"""
        return f"{self.base_url}/chat/completions"

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """发起一轮对话，返回助手的回复。

        Args:
            messages: OpenAI 格式的消息列表，形如
                ``[{"role": "user", "content": "你好"}]``。
            temperature: 采样温度。
            max_tokens: 最大生成 token 数。
            **kwargs: 其余透传给服务端的请求字段。

        Raises:
            LLMError: 网络异常、HTTP 错误状态码或响应结构异常。
        """
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        payload.update(kwargs)

        try:
            response = self._client.post(self.chat_url, json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip()
            if len(detail) > 300:
                detail = detail[:300] + "..."
            raise LLMError(
                f"HTTP {exc.response.status_code} {self.chat_url}: {detail}"
            ) from exc
        except httpx.RequestError as exc:
            raise LLMError(f"请求 {self.chat_url} 失败: {exc}") from exc
        except ValueError as exc:
            raise LLMError(f"{self.chat_url} 返回的不是合法 JSON: {exc}") from exc

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(
                f"{self.chat_url} 响应结构异常，缺少 choices[0].message.content"
            ) from exc

        return ChatResponse(
            content=content or "",
            model=str(data.get("model") or self.model),
            raw=data,
        )

    def close(self) -> None:
        """关闭底层 HTTP 连接。"""
        self._client.close()

    def __enter__(self) -> "OpenAICompatibleProvider":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
