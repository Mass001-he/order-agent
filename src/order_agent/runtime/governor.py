"""结果治理关卡：把原始工具结果统一治理为受控结果（唯一关卡）。

功能点（Tool Result 必须先治理才能进入模型 Context）：
所有 :class:`RawToolResult` 必须经过 :class:`ResultGovernor` 治理，
产出 :class:`GovernedResult` 三件套（raw 控制面 / controlled 数据面 /
record 审计事实源）。治理顺序固定，不可调整：

1. **契约归一**：校验原始结果自洽（is_error 与 error 必须同时出现）；
2. **ANSI/控制字符清洗**：去掉终端转义序列与不可见控制字符（保留 \\t\\n\\r）；
3. **可插拔脱敏**：密钥模式（sk-xxx / Bearer / key=value 等）+ 敏感字段名
   （password / token / authorization / cookie ...）替换为占位符；
4. **体积预算**：默认 8000 字符（按工具可覆盖），超限执行 truncate
   （保留前缀 + ``...[truncated]`` 标记）或 reject（改为 RESULT_TOO_LARGE
   可重试错误）；
5. **trust/source 标记**：本地可信工具 trusted；MCP / shell / 文件工具 untrusted；
6. **治理异常兜底**：治理关卡本身任何异常一律 fail-closed，模型只看到
   固定错误 ``RESULT_GOVERNANCE_FAILED``（绝不暴露未经治理的原文）；
7. **落证与观测**：产出 :class:`ResultGovernanceRecord`，写入决策审计
   （decision_point="result_governance"）并打 result_governance trace span。

统一受控信封：
- 成功：``{"status": "ok", "data": <负载>, "meta": {...}}``
- 失败：``{"status": "error", "error": {"code", "message", "retry_scope"}, "meta": {...}}``
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any

from ..audit.decision import DecisionAuditor
from ..trace.contracts import SPAN_RESULT_GOVERNANCE, TraceSink
from .contracts import ToolError
from .policy import (
    DEFAULT_MAX_RESULT_CHARS,
    MIN_RESULT_CHARS,
    ResultOverflow,
    ResultTrust,
    ToolPolicy,
)
from .results import (
    RESULT_GOVERNANCE_FAILED,
    ControlledToolResult,
    GovernedResult,
    GovernanceAction,
    RawToolResult,
    ResultGovernanceRecord,
    governance_failed_result,
)

logger = logging.getLogger(__name__)

# 截断标记（功能点：模型可见的截断信号，meta.truncated 同步为 True）
TRUNCATION_MARKER = "...[truncated]"

# 体积超限拒收时的错误码与提示
RESULT_TOO_LARGE = "RESULT_TOO_LARGE"

# ------------------------------------------------------------ 清洗/脱敏规则

# ANSI 转义序列：CSI（\x1b[...m 等）与 OSC（\x1b]...BEL/ST）
_ANSI_RE = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"
)

# 控制字符（保留 \t \n \r）：\x00-\x08 \x0b \x0c \x0e-\x1f \x7f
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# 默认敏感字段名（小写比较）：命中即整值替换为 ***
SENSITIVE_FIELDS: frozenset[str] = frozenset(
    {
        "password",
        "passwd",
        "token",
        "access_token",
        "refresh_token",
        "api_key",
        "apikey",
        "secret",
        "client_secret",
        "authorization",
        "cookie",
        "set-cookie",
    }
)

# 密钥模式（功能点：文本级别兜底脱敏，防止密钥藏在自由文本里）
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # OpenAI 风格 sk-xxx
    (re.compile(r"sk-[A-Za-z0-9_\-]{8,}"), "[REDACTED]"),
    # Bearer token
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{8,}"), "Bearer [REDACTED]"),
    # key=value / key: value 形式的敏感赋值
    (
        re.compile(
            r"(?i)((?:api[_-]?key|token|secret|password|authorization)\s*[:=]\s*)"
            r"([^\s,;\"']+)"
        ),
        r"\1[REDACTED]",
    ),
)


class DefaultRedactor:
    """默认可插拔清洗/脱敏器（功能点：治理关卡第 2/3 步的实现，可替换）。

    清洗：
    - :meth:`sanitize_text`：去掉 ANSI 转义序列与控制字符；
    - :meth:`sanitize_value`：递归清洗 dict / list / str。

    脱敏：
    - :meth:`redact_text`：按密钥模式替换自由文本中的密钥；
    - :meth:`redact_value`：递归脱敏，敏感字段整值替换为 ``***``，
      其余字符串走 :meth:`redact_text`。
    """

    def sanitize_text(self, text: str) -> tuple[str, bool]:
        """清洗一段文本的 ANSI/控制字符（功能点：治理第 2 步）。

        Args:
            text: 原始文本。

        Returns:
            (清洗后的文本, 是否发生变化)。
        """
        cleaned = _ANSI_RE.sub("", text)
        cleaned = _CONTROL_RE.sub("", cleaned)
        return cleaned, cleaned != text

    def sanitize_value(self, value: Any) -> tuple[Any, bool]:
        """递归清洗 dict / list / str 中的 ANSI 与控制字符。"""
        if isinstance(value, str):
            return self.sanitize_text(value)
        if isinstance(value, dict):
            changed = False
            result: dict[Any, Any] = {}
            for key, item in value.items():
                new_item, item_changed = self.sanitize_value(item)
                result[key] = new_item
                changed = changed or item_changed
            return result, changed
        if isinstance(value, (list, tuple)):
            changed = False
            items: list[Any] = []
            for item in value:
                new_item, item_changed = self.sanitize_value(item)
                items.append(new_item)
                changed = changed or item_changed
            return items, changed
        return value, False

    def redact_text(self, text: str) -> tuple[str, bool]:
        """按密钥模式脱敏一段自由文本（功能点：治理第 3 步文本兜底）。"""
        result = text
        changed = False
        for pattern, replacement in _SECRET_PATTERNS:
            replaced = pattern.sub(replacement, result)
            if replaced != result:
                changed = True
                result = replaced
        return result, changed

    def redact_value(
        self,
        value: Any,
        *,
        fields: tuple[str, ...] | frozenset[str] = (),
        redact_enabled: bool = True,
    ) -> tuple[Any, bool]:
        """递归脱敏 dict / list / str（功能点：治理第 3 步结构化脱敏）。

        Args:
            value: 已清洗的值。
            fields: 额外需要整值脱敏的字段名（在默认敏感字段集合之上追加）。
            redact_enabled: 是否启用脱敏；False 时原样返回。

        Returns:
            (脱敏后的值, 是否发生变化)。
        """
        if not redact_enabled:
            return value, False
        targets = SENSITIVE_FIELDS | {str(f).lower() for f in fields}
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, dict):
            changed = False
            result: dict[Any, Any] = {}
            for key, item in value.items():
                if isinstance(key, str) and key.lower() in targets:
                    result[key] = "***"
                    changed = changed or item != "***"
                    continue
                new_item, item_changed = self.redact_value(
                    item, fields=fields, redact_enabled=True
                )
                result[key] = new_item
                changed = changed or item_changed
            return result, changed
        if isinstance(value, (list, tuple)):
            changed = False
            items: list[Any] = []
            for item in value:
                new_item, item_changed = self.redact_value(
                    item, fields=fields, redact_enabled=True
                )
                items.append(new_item)
                changed = changed or item_changed
            return items, changed
        return value, False


def _sha256(text: str) -> str:
    """计算文本的 sha256 十六进制摘要（功能点：治理前后摘要核对）。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_dumps(value: Any, *, sort_keys: bool = False) -> str:
    """统一的 JSON 序列化口径（保留非 ASCII，default=str 兜底）。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=sort_keys, default=str)


class ResultGovernor:
    """结果治理唯一关卡（功能点：Raw -> Controlled 的唯一治理入口）。"""

    def __init__(
        self,
        *,
        default_max_result_chars: int = DEFAULT_MAX_RESULT_CHARS,
        default_overflow: ResultOverflow = "truncate",
        redact_enabled: bool = True,
        redactor: DefaultRedactor | None = None,
        decision_auditor: DecisionAuditor | None = None,
        trace_sink: TraceSink | None = None,
    ) -> None:
        """初始化治理关卡。

        Args:
            default_max_result_chars: 全局默认体积上限（字符），必须 >= 512。
            default_overflow: 全局默认超限策略（truncate / reject）。
            redact_enabled: 全局脱敏开关（按工具策略可再收窄）。
            redactor: 可插拔脱敏器；None 时用 :class:`DefaultRedactor`。
            decision_auditor: 决策审计器；每次治理写一条 result_governance 决策。
            trace_sink: trace 落点；每次治理打一条 result_governance span。

        Raises:
            ValueError: 默认体积上限过小或超限策略非法。
        """
        if default_max_result_chars < MIN_RESULT_CHARS:
            raise ValueError(
                f"default_max_result_chars must be >= {MIN_RESULT_CHARS}, "
                f"got {default_max_result_chars}"
            )
        if default_overflow not in ("truncate", "reject"):
            raise ValueError(
                "default_overflow must be 'truncate' or 'reject', "
                f"got {default_overflow!r}"
            )
        self._default_max_result_chars = default_max_result_chars
        self._default_overflow: ResultOverflow = default_overflow
        self._redact_enabled = redact_enabled
        self._redactor = redactor or DefaultRedactor()
        self._decision_auditor = decision_auditor
        self._trace_sink = trace_sink

    # ------------------------------------------------------------ 公共入口

    def govern(
        self,
        raw: RawToolResult,
        *,
        policy: ToolPolicy | None = None,
        trace_id: str = "",
        user_id: str = "",
        tenant_id: str = "",
        round_no: int | None = None,
    ) -> GovernedResult:
        """治理一条原始结果（功能点：结果进入模型 Context 的唯一入口）。

        Args:
            raw: 原始工具结果（唯一合法输入）。
            policy: 对应工具的策略（提供体积/超限/脱敏/信任级别覆盖）；可空。
            trace_id: 追踪 ID。
            user_id: 会话用户标识。
            tenant_id: 会话租户标识。
            round_no: 所属轮次编号。

        Returns:
            GovernedResult（raw / controlled / record 三件套）。
            治理过程中任何异常都会 fail-closed 为 RESULT_GOVERNANCE_FAILED。
        """
        try:
            return self._govern_inner(
                raw,
                policy=policy,
                trace_id=trace_id,
                user_id=user_id,
                tenant_id=tenant_id,
                round_no=round_no,
            )
        except Exception as exc:  # noqa: BLE001 - 治理异常一律 fail-closed
            logger.exception(
                "result_governance_failed tool=%s call_id=%s",
                raw.tool_name,
                raw.tool_call_id,
            )
            return self._governance_failed(
                raw,
                exc,
                policy=policy,
                trace_id=trace_id,
                user_id=user_id,
                tenant_id=tenant_id,
                round_no=round_no,
            )

    # ------------------------------------------------------------ 内部实现

    def _resolve_settings(
        self, raw: RawToolResult, policy: ToolPolicy | None
    ) -> tuple[ResultTrust, int, ResultOverflow, bool, tuple[str, ...]]:
        """推导本次治理的有效设置（功能点：工具策略覆盖全局默认）。"""
        if policy is not None:
            trust: ResultTrust = policy.result_trust
            limit = (
                policy.max_result_chars
                if policy.max_result_chars is not None
                else self._default_max_result_chars
            )
            overflow: ResultOverflow = (
                policy.result_overflow
                if policy.result_overflow is not None
                else self._default_overflow
            )
            if policy.redact_sensitive is None:
                redact_on = self._redact_enabled
            else:
                redact_on = self._redact_enabled and policy.redact_sensitive
            extra_fields = tuple(policy.redact_fields)
        else:
            trust = "untrusted" if raw.source == "mcp" else "trusted"
            limit = self._default_max_result_chars
            overflow = self._default_overflow
            redact_on = self._redact_enabled
            extra_fields = ()
        return trust, limit, overflow, redact_on, extra_fields

    def _meta(
        self,
        raw: RawToolResult,
        *,
        truncated: bool,
        redacted: bool,
        sanitized: bool,
        raw_size: int,
        controlled_size: int,
        trust: ResultTrust,
    ) -> dict[str, Any]:
        """构造受控信封的 meta 字段（功能点：模型可见的治理元数据）。"""
        return {
            "truncated": truncated,
            "redacted": redacted,
            "sanitized": sanitized,
            "sizes": {"raw": raw_size, "controlled": controlled_size},
            "trust": trust,
            "tool": raw.tool_name,
            "source": raw.source,
        }

    @staticmethod
    def _ok_content(data: Any, meta: dict[str, Any]) -> str:
        """序列化成功形态的受控信封。"""
        return _json_dumps({"status": "ok", "data": data, "meta": meta})

    @staticmethod
    def _error_content(error: dict[str, Any], meta: dict[str, Any]) -> str:
        """序列化失败形态的受控信封。"""
        return _json_dumps({"status": "error", "error": error, "meta": meta})

    def _govern_inner(
        self,
        raw: RawToolResult,
        *,
        policy: ToolPolicy | None,
        trace_id: str,
        user_id: str,
        tenant_id: str,
        round_no: int | None,
    ) -> GovernedResult:
        """治理主流程（功能点：清洗 → 脱敏 → 体积 → 信封 → 落证 → trace）。"""
        # 1) 契约归一：原始结果必须自洽，不自洽视为治理失败
        if raw.is_error and raw.error is None:
            raise ValueError("raw.is_error=True 但缺少 error")
        if not raw.is_error and raw.error is not None:
            raise ValueError("raw.is_error=False 但携带 error")

        trust, limit, overflow, redact_on, extra_fields = self._resolve_settings(
            raw, policy
        )

        # 原始负载序列化与摘要（治理前口径）
        raw_source: Any = raw.payload if not raw.is_error else raw.error.model_dump()
        raw_text = _json_dumps(raw_source, sort_keys=True)
        raw_size = len(raw_text)
        raw_digest = _sha256(raw_text)

        # 2/3) 清洗与脱敏
        applied: list[str] = []
        sanitized = False
        redacted = False
        cleaned_payload: Any = None
        clean_message = ""
        if not raw.is_error:
            cleaned_payload, sanitized = self._redactor.sanitize_value(raw.payload)
            if redact_on:
                cleaned_payload, redacted = self._redactor.redact_value(
                    cleaned_payload, fields=extra_fields, redact_enabled=True
                )
        else:
            assert raw.error is not None
            clean_message, sanitized = self._redactor.sanitize_text(raw.error.message)
            if redact_on:
                clean_message, redacted = self._redactor.redact_text(clean_message)
        if sanitized:
            applied.append("sanitize")
        if redacted:
            applied.append("redact")

        truncated = False
        rejected = False
        final_error: ToolError | None = None
        controlled_body: str
        content: str

        if not raw.is_error:
            data_text = _json_dumps(cleaned_payload)
            controlled_size = len(data_text)
            meta = self._meta(
                raw,
                truncated=False,
                redacted=redacted,
                sanitized=sanitized,
                raw_size=raw_size,
                controlled_size=controlled_size,
                trust=trust,
            )
            content = self._ok_content(cleaned_payload, meta)
            controlled_body = data_text
            if len(content) > limit:
                if overflow == "reject":
                    rejected = True
                else:
                    preview = self._truncate_data_preview(
                        raw,
                        data_text,
                        limit=limit,
                        redacted=redacted,
                        sanitized=sanitized,
                        raw_size=raw_size,
                        trust=trust,
                    )
                    if preview is None:
                        # 连标记都放不下：回退为拒收（fail-closed）
                        rejected = True
                    else:
                        (
                            preview_data,
                            preview_meta,
                            preview_body,
                            preview_size,
                            preview_content,
                        ) = preview
                        truncated = True
                        cleaned_payload = preview_data
                        controlled_size = preview_size
                        content = preview_content
                        controlled_body = preview_body
        else:
            assert raw.error is not None
            error_dict = {
                "code": raw.error.code,
                "message": clean_message,
                "retry_scope": raw.error.retry_scope,
            }
            error_text = _json_dumps(error_dict)
            controlled_size = len(error_text)
            meta = self._meta(
                raw,
                truncated=False,
                redacted=redacted,
                sanitized=sanitized,
                raw_size=raw_size,
                controlled_size=controlled_size,
                trust=trust,
            )
            content = self._error_content(error_dict, meta)
            controlled_body = error_text
            final_error = raw.error.model_copy(update={"message": clean_message})
            if len(content) > limit:
                if overflow == "reject":
                    rejected = True
                else:
                    truncated_message = self._truncate_error_message(
                        clean_message,
                        limit=limit,
                        code=raw.error.code,
                        retry_scope=raw.error.retry_scope,
                        raw=raw,
                        redacted=redacted,
                        sanitized=sanitized,
                        raw_size=raw_size,
                        trust=trust,
                    )
                    if truncated_message is None:
                        rejected = True
                    else:
                        (
                            preview_message,
                            preview_meta,
                            preview_body,
                            preview_size,
                            preview_content,
                        ) = truncated_message
                        truncated = True
                        error_dict = {
                            "code": raw.error.code,
                            "message": preview_message,
                            "retry_scope": raw.error.retry_scope,
                        }
                        controlled_size = preview_size
                        content = preview_content
                        controlled_body = preview_body
                        final_error = raw.error.model_copy(
                            update={"message": preview_message}
                        )

        if rejected:
            # 体积拒收：改为固定错误信封（可重试：缩小查询范围后换参重来）
            truncated = False
            redacted = False
            sanitized = False
            rejected_error = ToolError(
                code=RESULT_TOO_LARGE,
                message=(
                    f"结果体积 {raw_size} 字符超过上限 {limit}，请缩小查询范围。"
                ),
                retry_scope="new_args",
            )
            error_dict = rejected_error.model_dump()
            error_text = _json_dumps(error_dict)
            controlled_size = len(error_text)
            meta = self._meta(
                raw,
                truncated=False,
                redacted=False,
                sanitized=False,
                raw_size=raw_size,
                controlled_size=controlled_size,
                trust=trust,
            )
            content = self._error_content(error_dict, meta)
            controlled_body = error_text
            final_error = rejected_error
            applied.append("reject")
        elif truncated:
            applied.append("truncate")

        # 动作优先级：fail > reject > truncate > redact > sanitize > pass
        if rejected:
            action: GovernanceAction = "reject"
        elif truncated:
            action = "truncate"
        elif redacted:
            action = "redact"
        elif sanitized:
            action = "sanitize"
        else:
            action = "pass"

        if final_error is not None:
            result_code = final_error.code
            retry_scope = final_error.retry_scope
        else:
            result_code = "OK"
            retry_scope = "never"
        controlled_digest = _sha256(controlled_body)

        record = ResultGovernanceRecord(
            tool_call_id=raw.tool_call_id,
            tool_name=raw.tool_name,
            trace_id=trace_id,
            source=raw.source,
            risk=raw.risk,
            effect=raw.effect,
            audit_level=raw.audit_level,
            trust=trust,
            raw_digest=raw_digest,
            controlled_digest=controlled_digest,
            action=action,
            result_code=result_code,
            retry_scope=retry_scope,
            truncated=truncated,
            redacted=redacted,
            sanitized=sanitized,
            raw_size=raw_size,
            controlled_size=controlled_size,
            decision_id="",
            details={"actions": applied},
        )

        decision_id = self._audit_decision(
            record,
            raw=raw,
            action=action,
            trace_id=trace_id,
            user_id=user_id,
            tenant_id=tenant_id,
            round_no=round_no,
        )
        if decision_id:
            record = record.model_copy(update={"decision_id": decision_id})

        controlled = ControlledToolResult(
            tool_call_id=raw.tool_call_id,
            tool_name=raw.tool_name,
            content=content,
            is_error=final_error is not None,
            error=final_error,
            truncated=truncated,
            redacted=redacted,
            sanitized=sanitized,
            raw_size=raw_size,
            controlled_size=controlled_size,
            trust=trust,
            source=raw.source,
            governance_action=action,
            decision_id=decision_id,
            raw_digest=raw_digest,
            controlled_digest=controlled_digest,
            details=dict(raw.details),
        )

        self._emit_span(
            raw,
            trace_id=trace_id,
            round_no=round_no,
            action=action,
            result_code=result_code,
            status="error" if action in {"reject", "fail"} else "ok",
            truncated=truncated,
            redacted=redacted,
            sanitized=sanitized,
            trust=trust,
            raw_digest=raw_digest,
            controlled_digest=controlled_digest,
            tool_call_id=raw.tool_call_id,
            decision_id=decision_id,
        )
        return GovernedResult(raw=raw, controlled=controlled, record=record)

    def _truncate_data_preview(
        self,
        raw: RawToolResult,
        data_text: str,
        *,
        limit: int,
        redacted: bool,
        sanitized: bool,
        raw_size: int,
        trust: ResultTrust,
    ) -> tuple[str, dict[str, Any], str, int, str] | None:
        """把成功负载截断为字符串预览（功能点：治理第 4 步 truncate 分支）。

        按"先序列化外层信封再量长度"的口径二分搜索最大可用前缀：
        外层 JSON 序列化会转义引号/反斜杠/换行，直接按字符数算 available
        会低估膨胀导致超限；二分保证最终信封长度 <= limit。
        controlled_size 与 controlled_body 统一为受控负载（预览字符串）的
        序列化长度与序列化文本。放不下标记时返回 None（调用方回退为拒收）。

        Returns:
            (预览, meta, controlled_body, controlled_size, 信封 content)
            或 None。
        """
        marker = TRUNCATION_MARKER

        def build(prefix_len: int) -> tuple[str, dict[str, Any], str, int, str]:
            """按指定前缀长度构造受控信封，长度随 prefix_len 单调不减。"""
            preview = data_text[:prefix_len] + marker
            body = _json_dumps(preview)
            size = len(body)
            meta = self._meta(
                raw,
                truncated=True,
                redacted=redacted,
                sanitized=sanitized,
                raw_size=raw_size,
                controlled_size=size,
                trust=trust,
            )
            content = self._ok_content(preview, meta)
            return preview, meta, body, size, content

        # 下界：前缀为空时仍超限说明连标记与信封都放不下
        best = build(0)
        if len(best[4]) > limit:
            return None
        low, high = 0, len(data_text)
        while low <= high:
            mid = (low + high) // 2
            candidate = build(mid)
            if len(candidate[4]) <= limit:
                best = candidate
                low = mid + 1
            else:
                high = mid - 1
        return best

    def _truncate_error_message(
        self,
        message: str,
        *,
        limit: int,
        code: str,
        retry_scope: str,
        raw: RawToolResult,
        redacted: bool,
        sanitized: bool,
        raw_size: int,
        trust: ResultTrust,
    ) -> tuple[str, dict[str, Any], str, int, str] | None:
        """把失败结果的 message 截断（功能点：治理第 4 步截断失败分支）。

        保留 code 与 retry_scope 不变，只截断 message 并在末尾打标记；
        同样按序列化后的信封长度二分搜索，controlled_size / controlled_body
        统一为受控 error dict 的序列化长度与文本。放不下标记时返回 None。

        Returns:
            (预览 message, meta, controlled_body, controlled_size, content)
            或 None。
        """
        marker = TRUNCATION_MARKER

        def build(prefix_len: int) -> tuple[str, dict[str, Any], str, int, str]:
            """按指定前缀长度构造失败信封，长度随 prefix_len 单调不减。"""
            preview = message[:prefix_len] + marker
            error_dict = {
                "code": code,
                "message": preview,
                "retry_scope": retry_scope,
            }
            body = _json_dumps(error_dict)
            size = len(body)
            meta = self._meta(
                raw,
                truncated=True,
                redacted=redacted,
                sanitized=sanitized,
                raw_size=raw_size,
                controlled_size=size,
                trust=trust,
            )
            content = self._error_content(error_dict, meta)
            return preview, meta, body, size, content

        best = build(0)
        if len(best[4]) > limit:
            return None
        low, high = 0, len(message)
        while low <= high:
            mid = (low + high) // 2
            candidate = build(mid)
            if len(candidate[4]) <= limit:
                best = candidate
                low = mid + 1
            else:
                high = mid - 1
        return best

    def _audit_decision(
        self,
        record: ResultGovernanceRecord,
        *,
        raw: RawToolResult,
        action: GovernanceAction,
        trace_id: str,
        user_id: str,
        tenant_id: str,
        round_no: int | None,
    ) -> str:
        """写一条 result_governance 决策记录（功能点：治理决策落证）。

        高风险/副作用工具写失败会抛 DecisionAuditError，由外层统一转成
        RESULT_GOVERNANCE_FAILED 兜底（fail-closed）。

        Returns:
            decision_id；未装配审计器时返回空串。
        """
        if self._decision_auditor is None:
            return ""
        # 口径统一：pass -> allow；reject / fail -> reject；其余改写类 -> transform
        if action == "pass":
            verdict = "allow"
        elif action in {"reject", "fail"}:
            verdict = "reject"
        else:
            verdict = "transform"
        decision = self._decision_auditor.emit(
            decision_point="result_governance",
            actor="governance",
            verdict=verdict,
            trace_id=trace_id,
            round_no=round_no,
            user_id=user_id,
            tenant_id=tenant_id,
            tool_call_id=raw.tool_call_id,
            tool_name=raw.tool_name,
            tool_version=raw.version,
            source=raw.source,
            risk=raw.risk,
            effect=raw.effect,
            audit_level=raw.audit_level,
            reason_code=record.result_code,
            before_digest=record.raw_digest,
            after_digest=record.controlled_digest,
            detail={
                "action": action,
                "truncated": record.truncated,
                "redacted": record.redacted,
                "sanitized": record.sanitized,
                "raw_size": record.raw_size,
                "controlled_size": record.controlled_size,
                "trust": record.trust,
            },
        )
        return decision.decision_id

    def _emit_span(
        self,
        raw: RawToolResult,
        *,
        trace_id: str,
        round_no: int | None,
        action: GovernanceAction,
        result_code: str,
        status: str,
        truncated: bool,
        redacted: bool,
        sanitized: bool,
        trust: ResultTrust,
        raw_digest: str,
        controlled_digest: str,
        tool_call_id: str,
        decision_id: str,
    ) -> None:
        """打一条 result_governance trace span（功能点：治理观测；失败仅告警）。"""
        if self._trace_sink is None:
            return
        try:
            self._trace_sink.span(
                SPAN_RESULT_GOVERNANCE,
                trace_id=trace_id,
                round_no=round_no,
                tool_call_id=tool_call_id,
                decision_id=decision_id,
                raw_digest=raw_digest,
                controlled_digest=controlled_digest,
                status="error" if status == "error" else "ok",
                attributes={
                    "action": action,
                    "result_code": result_code,
                    "truncated": truncated,
                    "redacted": redacted,
                    "sanitized": sanitized,
                    "trust": trust,
                    "tool": raw.tool_name,
                },
            )
        except Exception:  # noqa: BLE001 - trace 是观测面
            logger.warning(
                "trace_span_failed name=result_governance tool=%s", raw.tool_name
            )

    def _governance_failed(
        self,
        raw: RawToolResult,
        exc: Exception,
        *,
        policy: ToolPolicy | None,
        trace_id: str,
        user_id: str,
        tenant_id: str,
        round_no: int | None,
    ) -> GovernedResult:
        """治理异常兜底（功能点：fail-closed 输出固定 RESULT_GOVERNANCE_FAILED）。

        决策审计按 best-effort 尝试落一条 result_governance/reject 事实记录
        （写入失败只告警吞掉，不递归二次失败）；无论审计是否成功都打
        error span；模型只看到固定错误信封，绝不暴露未经治理的原文。
        """
        trust, _limit, _overflow, _redact_on, _extra = self._resolve_settings(
            raw, policy
        )
        failed_raw = governance_failed_result(raw, message="工具结果治理失败")
        assert failed_raw.error is not None
        error_dict = failed_raw.error.model_dump()
        error_text = _json_dumps(error_dict)
        controlled_size = len(error_text)
        raw_size = 0
        raw_digest = ""
        try:
            raw_source: Any = (
                raw.payload if not raw.is_error else raw.error.model_dump()
            )
            raw_text = _json_dumps(raw_source, sort_keys=True)
            raw_size = len(raw_text)
            raw_digest = _sha256(raw_text)
        except Exception:  # noqa: BLE001 - 原始结果可能本身无法序列化
            raw_size = 0
            raw_digest = ""
        meta = self._meta(
            raw,
            truncated=False,
            redacted=False,
            sanitized=False,
            raw_size=raw_size,
            controlled_size=controlled_size,
            trust=trust,
        )
        content = self._error_content(error_dict, meta)
        controlled_digest = _sha256(error_text)
        error_summary = f"{type(exc).__name__}: {exc}"
        if len(error_summary) > 200:
            error_summary = error_summary[:200] + "..."
        record = ResultGovernanceRecord(
            tool_call_id=raw.tool_call_id,
            tool_name=raw.tool_name,
            trace_id=trace_id,
            source=raw.source,
            risk=raw.risk,
            effect=raw.effect,
            audit_level=raw.audit_level,
            trust=trust,
            raw_digest=raw_digest,
            controlled_digest=controlled_digest,
            action="fail",
            result_code=RESULT_GOVERNANCE_FAILED,
            retry_scope="never",
            truncated=False,
            redacted=False,
            sanitized=False,
            raw_size=raw_size,
            controlled_size=controlled_size,
            decision_id="",
            details={"error": error_summary},
        )
        # 功能点：兜底路径补一条可追溯的拒收决策（best-effort，失败不影响兜底信封）
        decision_id = ""
        if self._decision_auditor is not None:
            try:
                decision = self._decision_auditor.emit(
                    decision_point="result_governance",
                    actor="governance",
                    verdict="reject",
                    trace_id=trace_id,
                    round_no=round_no,
                    user_id=user_id,
                    tenant_id=tenant_id,
                    tool_call_id=raw.tool_call_id,
                    tool_name=raw.tool_name,
                    tool_version=raw.version,
                    source=raw.source,
                    risk=raw.risk,
                    effect=raw.effect,
                    audit_level=raw.audit_level,
                    reason_code=RESULT_GOVERNANCE_FAILED,
                    before_digest=raw_digest,
                    after_digest=controlled_digest,
                    detail={
                        "action": "fail",
                        "truncated": False,
                        "redacted": False,
                        "sanitized": False,
                        "raw_size": raw_size,
                        "controlled_size": controlled_size,
                        "trust": trust,
                        "error": error_summary,
                    },
                )
                decision_id = decision.decision_id
            except Exception as exc:  # noqa: BLE001 - 兜底路径不得二次上抛
                logger.warning(
                    "result_governance_failed_audit_skipped tool=%s err=%s",
                    raw.tool_name,
                    exc,
                )
        if decision_id:
            record = record.model_copy(update={"decision_id": decision_id})
        controlled = ControlledToolResult(
            tool_call_id=raw.tool_call_id,
            tool_name=raw.tool_name,
            content=content,
            is_error=True,
            error=failed_raw.error,
            truncated=False,
            redacted=False,
            sanitized=False,
            raw_size=raw_size,
            controlled_size=controlled_size,
            trust=trust,
            source=raw.source,
            governance_action="fail",
            decision_id=decision_id,
            raw_digest=raw_digest,
            controlled_digest=controlled_digest,
            details=dict(raw.details),
        )
        self._emit_span(
            raw,
            trace_id=trace_id,
            round_no=round_no,
            action="fail",
            result_code=RESULT_GOVERNANCE_FAILED,
            status="error",
            truncated=False,
            redacted=False,
            sanitized=False,
            trust=trust,
            raw_digest=raw_digest,
            controlled_digest=controlled_digest,
            tool_call_id=raw.tool_call_id,
            decision_id=decision_id,
        )
        return GovernedResult(raw=raw, controlled=controlled, record=record)


__all__ = [
    "RESULT_TOO_LARGE",
    "SENSITIVE_FIELDS",
    "TRUNCATION_MARKER",
    "DefaultRedactor",
    "ResultGovernor",
]
