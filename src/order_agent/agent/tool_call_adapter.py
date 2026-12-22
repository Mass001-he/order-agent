"""工具调用适配层。

在模型的工具调用结构与内部契约之间做翻译：
- ToolCallRequest -> list[ToolCall] + 解析失败的回执
- 内部 ToolResultMessage -> provider 的 tool 消息

命名说明：本模块处理的是"模型侧（LLM 提供商）的消息协议"，
不是 MCP 侧的工具来源，后者由 mcp/normalize.py 负责。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from pydantic import ValidationError

from ..llm.contracts import ToolCallRequest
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


def parse_tool_calls(
    tool_calls: Sequence[ToolCallRequest],
) -> tuple[list[ToolCall], list[dict[str, Any]]]:
    """解析模型请求的工具调用。

    Args:
        tool_calls: 模型请求的工具调用列表。

    Returns:
        (解析成功的 ToolCall 列表, 解析失败的回执消息列表)。
        解析失败时不会抛异常，而是回一条 tool 消息让模型自行纠正。
    """
    calls: list[ToolCall] = []
    invalid: list[dict[str, Any]] = []

    for call in tool_calls:
        try:
            parsed = json.loads(call.arguments or "{}")
        except (TypeError, ValueError):
            parsed = None

        if not isinstance(parsed, dict):
            invalid.append(
                _invalid_arguments_receipt(call.id, "工具参数不是合法 JSON 对象")
            )
            continue

        try:
            calls.append(ToolCall(id=call.id, name=call.name, arguments=parsed))
        except ValidationError:
            # 模型给出了空的 id / name，无法构成合法 ToolCall
            invalid.append(
                _invalid_arguments_receipt(call.id, "工具调用缺少合法的 id 或 name")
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