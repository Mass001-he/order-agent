"""执行审计器：只读观察工具实际执行生命周期（start / end 两行）。

功能点（参考 pi agent 的执行事件只读广播语义）：
- 每次实际尝试（含重试）生成一个 execution_id，绑定授权的 decision_id；
- 开始写 phase="start"（status="running"），结束写 phase="end"
  （带 status / duration_ms / raw_digest / raw_size / error_code /
  retry_scope / side_effect / raw_ref）；
- **只读不干预**：写失败绝不影响执行结果——失败记录进 spool 补偿队列，
  下一次审计操作前先尝试补写；trace span 失败仅记日志；
- 原文只经可选的 RawPayloadStore 暂存（默认关闭、带 TTL），记录里只留 raw_ref。
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping
from typing import Any

from ..approvals.digest import args_digest as _args_digest
from ..trace.contracts import SPAN_EXECUTION_ATTEMPT, RawPayloadStore, TraceSink
from .contracts import (
    ExecutionAuditSink,
    ExecutionRecord,
    ExecutionStatus,
    utc_iso,
)
from .spool import AuditSpool

logger = logging.getLogger(__name__)


class ExecutionAuditor:
    """执行审计器（功能点：工具执行尝试的只读生命周期落证）。"""

    def __init__(
        self,
        sink: ExecutionAuditSink | None = None,
        trace: TraceSink | None = None,
        raw_payload_store: RawPayloadStore | None = None,
        *,
        spool: AuditSpool | None = None,
    ) -> None:
        """初始化执行审计器。

        Args:
            sink: 执行审计落点；None 时不落盘。
            trace: trace 落点；None 时不打 span。
            raw_payload_store: 受限原文暂存；None 表示不留存原文（默认关闭）。
            spool: 写失败补偿队列；None 表示失败只记日志（不丢证靠 spool）。
        """
        self._sink = sink
        self._trace = trace
        self._raw_payload_store = raw_payload_store
        self._spool = spool
        # 进行中的执行尝试：execution_id -> start 记录
        self._open: dict[str, ExecutionRecord] = {}

    # ------------------------------------------------------------ 补偿

    def flush(self) -> int:
        """尝试补写 spool 中遗留的失败记录（功能点：补偿重放，退出前可显式调用）。

        Returns:
            本次成功补写的条数；无 spool 或队列为空时返回 0。
        """
        if self._spool is None or len(self._spool) == 0:
            return 0
        return self._spool.flush(self._write_spooled)

    # ------------------------------------------------------------ 内部

    def _write_spooled(self, kind: str, payload: dict[str, Any]) -> None:
        """spool 补写回调（功能点：校验结构后写回 sink，失败由 spool 保留）。"""
        if self._sink is None:
            # 没有 sink 时无法补写，视为成功出队（避免 spool 永久堆积）
            return
        if kind == "execution":
            record = ExecutionRecord.model_validate(payload)
            self._sink.record(record)
            return
        if kind == "decision":  # pragma: no cover - 决策审计不走本 spool
            return

    def _record_or_spool(self, record: ExecutionRecord, *, op: str) -> None:
        """写执行记录；失败时记日志并进 spool（功能点：只读不干预的兜底）。"""
        if self._sink is None:
            return
        try:
            self._sink.record(record)
        except Exception as exc:  # noqa: BLE001 - 执行审计不允许影响执行结果
            logger.warning(
                "execution_audit_write_failed op=%s execution_id=%s err=%s",
                op,
                record.execution_id,
                exc,
            )
            if self._spool is not None:
                self._spool.append("execution", record.model_dump(mode="json"))

    # ------------------------------------------------------------ 生命周期

    def start(
        self,
        *,
        decision_id: str = "",
        trace_id: str = "",
        round_no: int | None = None,
        user_id: str = "",
        tenant_id: str = "",
        tool_call_id: str = "",
        tool_name: str = "",
        tool_version: str = "",
        source: str = "",
        risk: str = "",
        effect: str = "",
        audit_level: str = "",
        attempt_no: int = 1,
        args: Mapping[str, Any] | None = None,
        args_digest: str = "",
    ) -> str:
        """开始一次执行尝试（功能点：写 phase=start 行并返回 execution_id）。

        Args:
            decision_id: 授权本次执行的决策审计 ID。
            trace_id: 追踪 ID。
            round_no: 轮次编号。
            user_id / tenant_id: 会话身份。
            tool_call_id / tool_name / tool_version / source: 工具元数据。
            risk / effect / audit_level: 策略元数据。
            attempt_no: 第几次尝试（从 1 开始）。
            args: 工具参数（用于计算摘要）。
            args_digest: 已算好的参数摘要（优先使用）。

        Returns:
            本次尝试的 execution_id（供 end 与 trace 关联）。
        """
        self.flush()
        execution_id = uuid.uuid4().hex
        resolved_digest = args_digest
        if not resolved_digest and args is not None:
            resolved_digest = _args_digest(args)
        record = ExecutionRecord(
            execution_id=execution_id,
            phase="start",
            decision_id=decision_id,
            trace_id=trace_id,
            round_no=round_no,
            user_id=user_id,
            tenant_id=tenant_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tool_version=tool_version,
            source=source,
            risk=risk,
            effect=effect,
            audit_level=audit_level,
            attempt_no=attempt_no,
            args_digest=resolved_digest,
            status="running",
            started_at=utc_iso(),
            side_effect=effect in {"write", "commit", "unknown"},
        )
        self._record_or_spool(record, op="start")
        self._open[execution_id] = record
        # 功能点：start 阶段也打 execution_attempt span（phase=start）
        if self._trace is not None:
            try:
                self._trace.span(
                    SPAN_EXECUTION_ATTEMPT,
                    trace_id=record.trace_id,
                    round_no=record.round_no,
                    tool_call_id=record.tool_call_id,
                    decision_id=record.decision_id,
                    execution_id=execution_id,
                    status="ok",
                    attributes={
                        "phase": "start",
                        "status": record.status,
                        "attempt_no": record.attempt_no,
                        "tool": record.tool_name,
                        "risk": record.risk,
                        "effect": record.effect,
                        "side_effect": record.side_effect,
                    },
                )
            except Exception:  # noqa: BLE001 - trace 是观测面
                logger.warning(
                    "trace_span_failed name=execution_attempt phase=start "
                    "execution_id=%s",
                    execution_id,
                )
        return execution_id

    def end(
        self,
        execution_id: str,
        *,
        status: ExecutionStatus,
        duration_ms: int = 0,
        raw_digest: str = "",
        raw_size: int = 0,
        error_code: str = "",
        retry_scope: str = "",
        side_effect: bool | None = None,
        raw_payload: str | None = None,
        detail: Mapping[str, Any] | None = None,
    ) -> None:
        """结束一次执行尝试（功能点：写 phase=end 行 + 打 execution_attempt span）。

        若 start 时的记录缺失（例如未调用 start 或进程重启），仍会尽力用
        最小元数据写一条 end 行，保证生命周期可观测；任何写入/trace 失败
        都不会上抛（只读广播）。

        Args:
            execution_id: start 返回的尝试 ID。
            status: 终态（success / error / timeout / aborted / exception）。
            duration_ms: 耗时（毫秒）。
            raw_digest: 治理前结果摘要。
            raw_size: 治理前结果字符数。
            error_code: 失败错误码（可空）。
            retry_scope: 失败重试作用域（可空）。
            side_effect: 是否副作用操作；None 时沿用 start 记录的判定。
            raw_payload: 原始负载文本；开启 RawPayloadStore 时暂存得 raw_ref。
            detail: 附加事实。
        """
        self.flush()
        start_record = self._open.pop(execution_id, None)
        raw_ref = ""
        if raw_payload is not None and self._raw_payload_store is not None:
            try:
                raw_ref = self._raw_payload_store.put(
                    raw_payload,
                    trace_id=start_record.trace_id if start_record else "",
                    tool_call_id=start_record.tool_call_id if start_record else "",
                )
            except Exception as exc:  # noqa: BLE001 - 原文暂存失败不影响主流程
                logger.warning(
                    "raw_payload_store_put_failed execution_id=%s err=%s",
                    execution_id,
                    exc,
                )

        resolved_side_effect = (
            start_record.side_effect
            if side_effect is None and start_record is not None
            else bool(side_effect)
        )
        if start_record is not None:
            merged_detail = dict(start_record.detail)
            merged_detail.update(dict(detail or {}))
            merged_detail.setdefault("attempt_no", start_record.attempt_no)
            merged_detail.setdefault("outcome", status)
            end_record = start_record.model_copy(
                update={
                    "phase": "end",
                    "status": status,
                    "finished_at": utc_iso(),
                    "duration_ms": duration_ms,
                    "raw_digest": raw_digest,
                    "raw_size": raw_size,
                    "error_code": error_code,
                    "retry_scope": retry_scope,
                    "side_effect": resolved_side_effect,
                    "raw_ref": raw_ref,
                    "detail": merged_detail,
                }
            )
        else:
            # 找不到 start 记录：仍写一条最小 end 行，保证可观测
            end_record = ExecutionRecord(
                execution_id=execution_id,
                phase="end",
                status=status,
                started_at=utc_iso(),
                finished_at=utc_iso(),
                duration_ms=duration_ms,
                raw_digest=raw_digest,
                raw_size=raw_size,
                error_code=error_code,
                retry_scope=retry_scope,
                side_effect=resolved_side_effect,
                raw_ref=raw_ref,
                detail=dict(detail or {}),
            )
        self._record_or_spool(end_record, op="end")

        if self._trace is not None:
            try:
                self._trace.span(
                    SPAN_EXECUTION_ATTEMPT,
                    trace_id=end_record.trace_id,
                    round_no=end_record.round_no,
                    tool_call_id=end_record.tool_call_id,
                    decision_id=end_record.decision_id,
                    execution_id=execution_id,
                    raw_digest=raw_digest,
                    status="error"
                    if status not in {"success", "running"}
                    else "ok",
                    duration_ms=duration_ms,
                    attributes={
                        "phase": "end",
                        "status": status,
                        "error_code": error_code,
                        "attempt_no": end_record.attempt_no,
                        "side_effect": resolved_side_effect,
                        "raw_size": raw_size,
                    },
                )
            except Exception:  # noqa: BLE001 - trace 是观测面
                logger.warning(
                    "trace_span_failed name=execution_attempt execution_id=%s",
                    execution_id,
                )


__all__ = ["ExecutionAuditor"]
