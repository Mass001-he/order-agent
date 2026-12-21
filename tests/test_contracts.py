"""runtime/contracts.py 的数据契约测试。"""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Any

import pytest
from pydantic import ValidationError

from order_agent.runtime.contracts import (
    ArgumentValidationError,
    DrinkPreferenceOutput,
    EmptyInput,
    ExecutionContext,
    Handler,
    InputModel,
    McpToolOutput,
    StrictModel,
    ToolBusinessError,
    ToolCall,
    ToolError,
    ToolResultMessage,
    ToolSchema,
    UserLocationOutput,
)


def _context() -> ExecutionContext:
    return ExecutionContext(
        user_id="u-1",
        tenant_id="t-1",
        permissions=frozenset({"menu:read", "order:create"}),
    )


def test_tool_call_rejects_empty_id() -> None:
    """id 为空字符串时违反 min_length 约束。"""
    with pytest.raises(ValidationError):
        ToolCall(id="", name="x", arguments={})


def test_tool_call_rejects_empty_name() -> None:
    """name 为空字符串时违反 min_length 约束。"""
    with pytest.raises(ValidationError):
        ToolCall(id="call-1", name="", arguments={})


def test_strict_model_forbids_extra_fields() -> None:
    """StrictModel 子类多传字段时抛 ValidationError。"""

    class Sample(StrictModel):
        a: int

    assert Sample(a=1).a == 1
    with pytest.raises(ValidationError):
        Sample(a=1, b=2)


def test_tool_result_message_details_are_independent() -> None:
    """details 默认值是每个实例独立的 dict，不是共享的可变对象。"""
    first = ToolResultMessage(
        tool_call_id="call-1",
        tool_name="menu",
        content="ok",
        is_error=False,
    )
    second = ToolResultMessage(
        tool_call_id="call-2",
        tool_name="menu",
        content="ok",
        is_error=False,
    )

    assert first.details == {}
    assert first.details is not second.details

    first.details["x"] = 1
    assert second.details == {}


def test_execution_context_is_frozen() -> None:
    """ExecutionContext 冻结，修改属性抛 FrozenInstanceError。"""
    context = _context()

    with pytest.raises(dataclasses.FrozenInstanceError):
        context.user_id = "u-2"  # type: ignore[misc]


def test_execution_context_defaults() -> None:
    """approved_call_ids 默认为空集合。"""
    context = _context()

    assert context.approved_call_ids == frozenset()
    assert context.permissions == frozenset({"menu:read", "order:create"})


def test_tool_business_error_fields() -> None:
    """ToolBusinessError 保存 code / message / retry_scope。"""
    error = ToolBusinessError("OUT_OF_STOCK", "冰美式售罄")

    assert isinstance(error, Exception)
    assert error.code == "OUT_OF_STOCK"
    assert error.message == "冰美式售罄"
    assert error.retry_scope == "never"
    assert error.retryable is False
    assert str(error) == "冰美式售罄"

    retryable = ToolBusinessError("TIMEOUT", "门店响应超时", retry_scope="same_args")
    assert retryable.retryable is True
    assert retryable.retry_scope == "same_args"


def test_argument_validation_error_is_value_error() -> None:
    """ArgumentValidationError 属于 ValueError。"""
    assert issubclass(ArgumentValidationError, ValueError)


def test_tool_schema_to_provider_tool() -> None:
    """ToolSchema 转成 OpenAI function calling 格式。"""
    schema = ToolSchema(
        name="get_menu",
        description="查询门店菜单",
        parameters={"type": "object", "properties": {}},
    )

    assert schema.to_provider_tool() == {
        "type": "function",
        "function": {
            "name": "get_menu",
            "description": "查询门店菜单",
            "parameters": {"type": "object", "properties": {}},
        },
    }


def test_mcp_tool_output_defaults() -> None:
    """McpToolOutput 默认 ok=True、data=None，且 ok 只接受 True。"""
    output = McpToolOutput()
    assert output.ok is True
    assert output.data is None

    with pytest.raises(ValidationError):
        McpToolOutput(ok=False)


def test_output_models_reject_extra_fields() -> None:
    """所有契约模型都禁止未声明字段。"""
    with pytest.raises(ValidationError):
        UserLocationOutput(
            city="北京",
            area="海淀",
            longitude=116.4,
            latitude=39.9,
            extra="nope",
        )

    with pytest.raises(ValidationError):
        DrinkPreferenceOutput(
            favorite_product="冰美式",
            cup_size="大杯",
            temperature="温",
            sweetness="半糖",
        )


def test_tool_error_and_result_message() -> None:
    """ToolError 与 ToolResultMessage 的字段与默认值。"""
    error = ToolError(code="E1", message="boom")
    assert error.retryable is False

    message = ToolResultMessage(
        tool_call_id="call-1",
        tool_name="get_menu",
        content="失败",
        is_error=True,
        error=error,
    )
    assert message.error is not None
    assert message.error.code == "E1"


def test_empty_input_schema() -> None:
    """EmptyInput 无字段，schema 中 properties 为空且禁止额外字段。"""
    schema = EmptyInput.model_json_schema()

    assert schema["properties"] == {}
    assert schema["additionalProperties"] is False
    assert EmptyInput.model_validate({}).model_dump() == {}


def test_input_model_protocol_matches_pydantic_model() -> None:
    """pydantic 模型满足 InputModel 协议。"""
    assert isinstance(EmptyInput, InputModel)
    assert isinstance(UserLocationOutput, InputModel)


def test_handler_protocol_accepts_async_callable() -> None:
    """async 函数满足 Handler 协议，可被 await。"""
    async def handler(
        params: Any,
        context: ExecutionContext,
    ) -> dict[str, Any]:
        return {"params": dict(params), "user_id": context.user_id}

    assert isinstance(handler, Handler)

    result = asyncio.run(handler({"store": "A"}, _context()))
    assert result == {"params": {"store": "A"}, "user_id": "u-1"}