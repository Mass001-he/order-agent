"""Provider 适配层。

在 provider 的 tool_call 结构与内部契约之间做翻译：
- provider 的 assistant message -> list[ToolCall] + 解析失败的回执
- 内部 ToolResultMessage -> provider 的 tool 消息
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from ..runtime.contracts import ToolCall, ToolResultMessage


def _invalid_arguments_receipt(tool_call_id: str, message: str) -> dict[str, Any]:
    """构造一条"参数非法"的回执消息。"""
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": json.dumps(
            {"code": "INVALID_ARGUMENT", "message": message},
            ensure_ascii=False,
        ),
    }


def parse_tool_calls(message: Any) -> tuple[list[ToolCall], list[dict[str, Any]]]:
    """解析 provider 返回的 tool_calls。

    Args:
        message: provider 的 assistant message，需含 tool_calls 字段
            （OpenAI 兼容结构：每项有 id 与 function.name / function.arguments）。

    Returns:
        (解析成功的 ToolCall 列表, 解析失败的回执消息列表)。
        解析失败时不会抛异常，而是回一条 tool 消息让模型自行纠正。
    """
    calls: list[ToolCall] = []
    invalid: list[dict[str, Any]] = []

    for raw in getattr(message, "tool_calls", None) or []:
        arguments = getattr(raw.function, "arguments", None)
        try:
            parsed = json.loads(arguments or "{}")
        except (TypeError, ValueError):
            parsed = None

        if not isinstance(parsed, dict):
            invalid.append(
                _invalid_arguments_receipt(raw.id, "工具参数不是合法 JSON 对象")
            )
            continue

        try:
            calls.append(
                ToolCall(id=raw.id, name=raw.function.name, arguments=parsed)
            )
        except ValidationError:
            # provider 给出了空的 id / name，无法构成合法 ToolCall
            invalid.append(
                _invalid_arguments_receipt(raw.id, "工具调用缺少合法的 id 或 name")
            )

    return calls, invalid


def to_provider_tool_message(result: ToolResultMessage) -> dict[str, Any]:
    """把内部工具结果转成 provider 的 tool 消息。

    Args:
        result: 工具执行结果。

    Returns:
        ``{"role": "tool", "tool_call_id": ..., "content": ...}``。
    """
    return {
        "role": "tool",
        "tool_call_id": result.tool_call_id,
        "content": result.content,
    }