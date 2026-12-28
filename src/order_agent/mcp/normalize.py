"""MCP 返回结果的归一化：把各家协议的响应压成统一的 ``{"ok": True, "data": ...}``。

不同 MCP Server 的返回体差别很大：
- 有的走 ``structured_content``，有的只在 ``content`` 里放一段 JSON 文本；
- 有的带业务码（瑞幸 code=0 成功，麦当劳 code=200 成功），有的只有 ``success``；
- 有的直接把业务数据放在 ``data`` 键里，有的把整个响应体当数据。

本模块按固定顺序把这些差异抹平，**顺序不可调整**：
1. 取业务负载（structured_content / content 文本）
2. 业务码判定（**必须先于 is_error**：远端常把"缺货"包在 is_error 里，
   先判 is_error 会把业务错误误归成工具层错误）
3. 远端自己标记的失败（is_error）
4. 只保留 data
5. 产出统一结构

注意（功能点：治理职责上收）：本模块**不做体积闸门**——结果体积预算、
截断/拒收、脱敏与信任标记统一由 :class:`runtime.governor.ResultGovernor`
在结果进入模型 Context 前完成（MCP 配置的 ``max_chars`` 通过
ToolPolicy.max_result_chars 映射给治理关卡）。
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from ..runtime.contracts import ToolBusinessError
from .config import ServerSpec

# provider 侧工具名只允许字母、数字、下划线
_NAME_SAFE = re.compile(r"[^0-9A-Za-z_]")

# provider 侧工具名长度上限（OpenAI function name 限制）
MAX_TOOL_NAME_LENGTH = 64

# 各业务协议族对应的失败错误码
_API_ERROR_CODES: dict[str, str] = {
    "luckin": "LUCKIN_API_ERROR",
    "mcd": "MCD_API_ERROR",
    "generic": "MCP_API_ERROR",
}


def provider_tool_name(prefix: str, remote_name: str) -> str:
    """生成 provider 侧可见的工具名。

    Args:
        prefix: Server 的工具名前缀（如 coffee / mcd）。
        remote_name: 远端 MCP 的原始工具名。

    Returns:
        ``{prefix}_{清洗后的远端名}``，非法字符（含 -）统一换成下划线，
        长度截断到 64。
    """
    safe_prefix = _NAME_SAFE.sub("_", prefix.strip())
    safe_remote = _NAME_SAFE.sub("_", remote_name.strip())
    return f"{safe_prefix}_{safe_remote}"[:MAX_TOOL_NAME_LENGTH]


def _is_int(value: Any) -> bool:
    """是否是整数（bool 不算整数）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _blocks(result: Any) -> list[Any]:
    """取结果里的内容块列表。"""
    content = getattr(result, "content", None)
    if isinstance(content, (list, tuple)):
        return list(content)
    return []


def _first_text(result: Any) -> str:
    """取第一个文本块的内容。"""
    for block in _blocks(result):
        text = getattr(block, "text", None)
        if isinstance(text, str):
            return text
    return ""


def _result_text(result: Any) -> str:
    """拼接所有文本块的内容。"""
    texts: list[str] = []
    for block in _blocks(result):
        text = getattr(block, "text", None)
        if isinstance(text, str):
            texts.append(text)
    return "\n".join(texts)


def _extract_payload(result: Any) -> Any:
    """从结果里取出业务负载。

    优先用 ``structured_content``；没有就用第一个文本块尝试解析 JSON，
    解析不了就退化成 ``{"text": 原文}``，文本为空则返回空字典。
    """
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        return structured

    text = _first_text(result)
    if not text.strip():
        return {}
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return {"text": text}


def _business_failure(api: str, payload: Any) -> tuple[str, str] | None:
    """按业务协议判定失败；成功返回 None，失败返回 (错误码, 描述)。"""
    if not isinstance(payload, Mapping):
        return None

    code = payload.get("code")
    success = payload.get("success")

    if api == "luckin":
        failed = (_is_int(code) and code != 0) or success is False
    elif api == "mcd":
        failed = success is False or (_is_int(code) and code != 200)
    else:
        failed = success is False or (_is_int(code) and code not in (0, 200))

    if not failed:
        return None

    error_code = _API_ERROR_CODES.get(api, _API_ERROR_CODES["generic"])
    message = f"{api} 接口返回业务错误: code={code!r}, success={success!r}"
    return error_code, message


def normalize_mcp_result(spec: ServerSpec, result: Any) -> dict[str, Any]:
    """把 MCP 调用结果归一化成统一结构。

    Args:
        spec: 结果所属 Server 的配置，决定业务码口径（体积上限改由
            结果治理关卡按 ToolPolicy.max_result_chars 统一处理）。
        result: MCP SDK 返回的调用结果。

    Returns:
        ``{"ok": True, "data": 业务数据}``。

    Raises:
        ToolBusinessError: 业务码判定失败（业务层）或远端标记失败（工具层）。
    """
    # 1) 取业务负载
    payload = _extract_payload(result)

    # 2) 业务码判定：必须先于 is_error
    failure = _business_failure(spec.api, payload)
    if failure is not None:
        error_code, message = failure
        raise ToolBusinessError(error_code, message, retry_scope="never")

    # 3) 远端自己标记的失败（工具层）
    # 功能点：错误文案取全文，不再按 max_chars 切片——体积截断统一由
    # ResultGovernor（按 ToolPolicy.max_result_chars）完成，口径只有一处
    if bool(getattr(result, "is_error", False)):
        raise ToolBusinessError(
            "MCP_TOOL_ERROR",
            _result_text(result),
            retry_scope="never",
        )

    # 4) 成功且带 data 键时只保留 data
    if isinstance(payload, Mapping) and "data" in payload:
        payload = payload["data"]

    # 5) 统一结构（体积治理已上收 ResultGovernor，这里不再做本地闸门）
    return {"ok": True, "data": payload}