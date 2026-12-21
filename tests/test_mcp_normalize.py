"""MCP 结果归一化的测试。"""

from __future__ import annotations

import json

import pytest
from mcp.types import CallToolResult, TextContent

from order_agent.mcp.config import ServerSpec
from order_agent.mcp.normalize import normalize_mcp_result, provider_tool_name
from order_agent.runtime.contracts import ToolBusinessError


def make_spec(
    name: str = "my-coffee",
    prefix: str = "coffee",
    api: str = "luckin",
    max_chars: int = 8000,
) -> ServerSpec:
    """构造一个测试用的 ServerSpec。"""
    return ServerSpec(
        name=name,
        url="https://example.test/mcp",
        headers={},
        prefix=prefix,
        api=api,
        dependency="luckin-mcp",
        max_chars=max_chars,
    )


def make_result(
    payload: dict | None = None,
    text: str | None = None,
    is_error: bool = False,
) -> CallToolResult:
    """构造一个测试用的 CallToolResult。"""
    content = [TextContent(type="text", text=text)] if text is not None else []
    return CallToolResult(
        content=content,
        structured_content=payload,
        is_error=is_error,
    )


# ---------------------------------------------------------------- 工具名


def test_provider_tool_name_uses_prefix_and_cleans_characters() -> None:
    assert provider_tool_name("coffee", "query-menu") == "coffee_query_menu"


def test_provider_tool_name_replaces_all_illegal_characters() -> None:
    assert provider_tool_name("mcd", "query meals/items.v2") == "mcd_query_meals_items_v2"


def test_provider_tool_name_is_truncated_to_64_chars() -> None:
    name = provider_tool_name("coffee", "a" * 200)
    assert len(name) == 64
    assert name.startswith("coffee_")


# ---------------------------------------------------------------- 瑞幸口径


def test_luckin_code_zero_is_success() -> None:
    spec = make_spec(api="luckin")
    result = make_result({"code": 0, "msg": "ok", "data": {"items": ["拿铁"]}})

    assert normalize_mcp_result(spec, result) == {
        "ok": True,
        "data": {"items": ["拿铁"]},
    }


def test_luckin_code_one_is_failure() -> None:
    spec = make_spec(api="luckin")
    result = make_result({"code": 1, "msg": "门店已打烊", "data": None})

    with pytest.raises(ToolBusinessError) as excinfo:
        normalize_mcp_result(spec, result)

    assert excinfo.value.code == "LUCKIN_API_ERROR"
    assert excinfo.value.retryable is False


def test_luckin_success_false_is_failure() -> None:
    spec = make_spec(api="luckin")
    result = make_result({"success": False, "msg": "库存不足"})

    with pytest.raises(ToolBusinessError) as excinfo:
        normalize_mcp_result(spec, result)

    assert excinfo.value.code == "LUCKIN_API_ERROR"


# ---------------------------------------------------------------- 麦当劳口径


def test_mcd_success_true_and_code_200_is_success() -> None:
    spec = make_spec(name="mcd-mcp", prefix="mcd", api="mcd")
    result = make_result({"success": True, "code": 200, "msg": "ok", "data": {"meals": []}})

    assert normalize_mcp_result(spec, result) == {"ok": True, "data": {"meals": []}}


def test_mcd_success_false_is_failure_even_when_is_error_is_false() -> None:
    spec = make_spec(name="mcd-mcp", prefix="mcd", api="mcd")
    result = make_result({"success": False, "code": 200, "msg": "缺货"}, is_error=False)

    with pytest.raises(ToolBusinessError) as excinfo:
        normalize_mcp_result(spec, result)

    assert excinfo.value.code == "MCD_API_ERROR"


def test_mcd_code_not_200_is_failure() -> None:
    spec = make_spec(name="mcd-mcp", prefix="mcd", api="mcd")
    result = make_result({"success": True, "code": 500, "msg": "server error"})

    with pytest.raises(ToolBusinessError) as excinfo:
        normalize_mcp_result(spec, result)

    assert excinfo.value.code == "MCD_API_ERROR"


# ---------------------------------------------------------------- 通用口径


def test_generic_api_accepts_code_zero_and_200() -> None:
    spec = make_spec(name="other", prefix="other", api="generic")

    assert normalize_mcp_result(spec, make_result({"code": 0, "data": 1})) == {
        "ok": True,
        "data": 1,
    }
    assert normalize_mcp_result(spec, make_result({"code": 200, "data": 2})) == {
        "ok": True,
        "data": 2,
    }


def test_generic_api_rejects_other_codes() -> None:
    spec = make_spec(name="other", prefix="other", api="generic")

    with pytest.raises(ToolBusinessError) as excinfo:
        normalize_mcp_result(spec, make_result({"code": 500}))

    assert excinfo.value.code == "MCP_API_ERROR"


# ---------------------------------------------------------------- 其它步骤


def test_is_error_result_raises_mcp_tool_error() -> None:
    spec = make_spec()
    result = make_result(text="远端说炸了", is_error=True)

    with pytest.raises(ToolBusinessError) as excinfo:
        normalize_mcp_result(spec, result)

    assert excinfo.value.code == "MCP_TOOL_ERROR"
    assert "远端说炸了" in excinfo.value.message


def test_too_large_result_raises_retryable_result_too_large() -> None:
    spec = make_spec(max_chars=10)
    result = make_result({"data": "x" * 100})

    with pytest.raises(ToolBusinessError) as excinfo:
        normalize_mcp_result(spec, result)

    assert excinfo.value.code == "RESULT_TOO_LARGE"
    assert excinfo.value.retryable is True
    assert "请缩小查询范围" in excinfo.value.message


def test_success_result_strips_code_msg_and_success() -> None:
    spec = make_spec()
    result = make_result({"code": 0, "msg": "ok", "success": True, "data": {"x": 1}})

    normalized = normalize_mcp_result(spec, result)

    assert normalized == {"ok": True, "data": {"x": 1}}
    assert set(normalized["data"]) == {"x"}


def test_non_json_text_degrades_to_text_key() -> None:
    spec = make_spec()
    result = make_result(text="今天推荐生椰拿铁")

    assert normalize_mcp_result(spec, result) == {
        "ok": True,
        "data": {"text": "今天推荐生椰拿铁"},
    }


def test_json_text_is_parsed_when_no_structured_content() -> None:
    spec = make_spec()
    result = make_result(text=json.dumps({"code": 0, "data": {"y": 2}}))

    assert normalize_mcp_result(spec, result) == {"ok": True, "data": {"y": 2}}


def test_empty_text_becomes_empty_dict() -> None:
    spec = make_spec()
    result = make_result(text="")

    assert normalize_mcp_result(spec, result) == {"ok": True, "data": {}}