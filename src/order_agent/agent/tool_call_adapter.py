"""工具调用适配层。

在模型的工具调用结构与内部契约之间做翻译：
- ToolCallRequest -> list[ToolCall] + 解析失败的 RawToolResult 原始结果
  （参数非法回执同样必须经 ResultGovernor 治理后才能进入模型 Context）；
- 内部 ControlledToolResult（受控结果）-> provider 的 tool 消息。

命名说明：本模块处理的是"模型侧（LLM 提供商）的消息协议"，
不是 MCP 侧的工具来源，后者由 mcp/normalize.py 负责。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from pydantic import ValidationError

from ..llm.contracts import ToolCallRequest
from ..runtime.contracts import ToolCall
from ..runtime.results import ControlledToolResult, RawToolResult, invalid_arguments_result


def parse_tool_calls(
    tool_calls: Sequence[ToolCallRequest],
) -> tuple[list[ToolCall], list[RawToolResult]]:
    """解析模型请求的工具调用。

    Args:
        tool_calls: 模型请求的工具调用列表。

    Returns:
        (解析成功的 ToolCall 列表, 解析失败的原始结果列表)。
        解析失败时不会抛异常，而是产出一条 INVALID_ARGUMENT 的 RawToolResult
        （后续经 ResultGovernor 治理为受控回执消息，让模型自行纠正）。
    """
    calls: list[ToolCall] = []
    invalid: list[RawToolResult] = []

    for call in tool_calls:
        try:
            parsed = json.loads(call.arguments or "{}")
        except (TypeError, ValueError):
            parsed = None

        if not isinstance(parsed, dict):
            invalid.append(
                invalid_arguments_result(
                    call.id, call.name, "工具参数不是合法 JSON 对象"
                )
            )
            continue

        try:
            calls.append(ToolCall(id=call.id, name=call.name, arguments=parsed))
        except ValidationError:
            # 模型给出了空的 id / name，无法构成合法 ToolCall
            invalid.append(
                invalid_arguments_result(
                    call.id, call.name, "工具调用缺少合法的 id 或 name"
                )
            )

    return calls, invalid


def to_provider_tool_message(result: ControlledToolResult) -> dict[str, Any]:
    """把内部受控工具结果（ControlledToolResult）转成 provider 的 tool 消息。

    功能点：模型 Context 里只可能出现受控信封（content 由 ResultGovernor
    生成），本函数是受控结果写入 messages 的唯一转换入口。

    Args:
        result: 受控工具结果。

    Returns:
        ``{"role": "tool", "tool_call_id": ..., "content": ...}``。
    """
    return {
        "role": "tool",
        "tool_call_id": result.tool_call_id,
        "content": result.content,
    }
