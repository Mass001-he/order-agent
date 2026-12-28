"""决策审计器：同步落证 + 可拦截（fail-closed 分级策略）。

功能点（参考 pi agent 的决策钩子语义）：
- 每个"做了判断并影响后续流程"的点位同步调用 :meth:`DecisionAuditor.emit`；
- 记录 append-only（只追加，不修改），带 decision_id 供执行审计绑定；
- 写失败分级处理：
  - 高风险或带副作用（risk == "high" 或 effect in {write, commit, unknown}）
    → 抛 :class:`DecisionAuditError`（fail-closed：没有凭证就不允许动作）；
  - 其它低风险决策 → 默认降级为告警日志继续（low_risk_degrade=True），
    写失败的记录进可选 spool 补偿队列（fail-closed 阻断的动作不补偿），
    也可通过 low_risk_degrade=False 改为同样 fail-closed。
- 无论 sink 是否为空、写是否失败都会同步打一条 trace span（观测面，
  失败时 span status=error 并标 audit_write_failed，trace 异常仅记日志）。
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping
from typing import Any

from ..approvals.digest import args_digest as _args_digest
from ..trace.contracts import SPAN_DECISION, TraceSink
from .contracts import (
    AuditActor,
    DecisionAuditError,
    DecisionAuditSink,
    DecisionPoint,
    DecisionRecord,
    DecisionVerdict,
    utc_iso,
)
from .spool import AuditSpool

logger = logging.getLogger(__name__)

# 写失败必须 fail-closed 的副作用集合（与 runtime/policy.py 的副作用分类一致）
_SIDE_EFFECTS = frozenset({"write", "commit", "unknown"})


class DecisionAuditor:
    """决策审计器（功能点：决策点同步落证与 fail-closed 拦截）。"""

    def __init__(
        self,
        sink: DecisionAuditSink | None = None,
        trace: TraceSink | None = None,
        *,
        low_risk_degrade: bool = True,
        spool: AuditSpool | None = None,
    ) -> None:
        """初始化决策审计器。

        Args:
            sink: 决策审计落点；None 时不落盘（仍打 trace span）。
            trace: trace 落点；None 时不打 span。
            low_risk_degrade: 低风险决策写失败时是否降级为告警继续；
                False 时所有写失败都 fail-closed。
            spool: 低风险降级记录的补偿队列；None 时降级只记告警不重放。
        """
        self._sink = sink
        self._trace = trace
        self._low_risk_degrade = low_risk_degrade
        self._spool = spool

    def flush(self) -> int:
        """尝试补写 spool 中遗留的降级记录（功能点：补偿重放）。

        Returns:
            本次成功补写的条数；无 spool 或队列为空时返回 0。
        """
        if self._spool is None or len(self._spool) == 0:
            return 0
        return self._spool.flush(self._write_spooled)

    def _write_spooled(self, kind: str, payload: dict[str, Any]) -> None:
        """spool 补写回调（功能点：校验结构后写回 sink，失败由 spool 保留）。"""
        if kind != "decision":
            return
        if self._sink is None:
            # 没有 sink 时无法补写，直接出队（避免 spool 永久堆积）
            return
        record = DecisionRecord.model_validate(payload)
        self._sink.record(record)

    def emit(
        self,
        *,
        decision_point: DecisionPoint,
        actor: AuditActor,
        verdict: DecisionVerdict,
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
        reason_code: str = "",
        args: Mapping[str, Any] | None = None,
        args_digest: str = "",
        before_digest: str = "",
        after_digest: str = "",
        policy_ref: str = "",
        approval_ref: str = "",
        detail: Mapping[str, Any] | None = None,
    ) -> DecisionRecord:
        """落一条决策记录并打 trace span（功能点：所有决策点的统一入口）。

        写 sink 失败时按风险分级：高风险/带副作用 fail-closed 抛
        DecisionAuditError；低风险按 low_risk_degrade 决定降级（并进 spool
        补偿）或抛出。无论是否抛出都会先打 trace span（失败 span status=error）。

        Returns:
            已构造的 DecisionRecord（含 decision_id 与 created_at）。

        Raises:
            DecisionAuditError: 写失败且按策略必须 fail-closed。
        """
        self.flush()
        decision_id = uuid.uuid4().hex
        created_at = utc_iso()
        resolved_args_digest = args_digest
        if not resolved_args_digest and args is not None:
            resolved_args_digest = _args_digest(args)
        resolved_policy_ref = policy_ref
        if not resolved_policy_ref and tool_name:
            resolved_policy_ref = f"{tool_name}@{tool_version}:{risk}:{effect}"

        record = DecisionRecord(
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
            decision_point=decision_point,
            actor=actor,
            verdict=verdict,
            reason_code=reason_code,
            args_digest=resolved_args_digest,
            before_digest=before_digest,
            after_digest=after_digest,
            policy_ref=resolved_policy_ref,
            approval_ref=approval_ref,
            created_at=created_at,
            detail=dict(detail or {}),
        )

        write_failed = False
        failure_message = ""
        failure_exc: Exception | None = None
        if self._sink is not None:
            try:
                self._sink.record(record)
            except Exception as exc:  # noqa: BLE001 - 统一按分级策略处理
                write_failed = True
                failure_exc = exc
                # 高风险或带副作用的决策：没有凭证不能放行动作
                fail_closed = risk == "high" or effect in _SIDE_EFFECTS
                if fail_closed:
                    failure_message = (
                        f"决策审计写入失败（fail-closed）: "
                        f"{decision_point}/{verdict} ({exc})"
                    )
                elif not self._low_risk_degrade:
                    failure_message = (
                        f"决策审计写入失败（low_risk_degrade=False）: "
                        f"{decision_point}/{verdict} ({exc})"
                    )
                else:
                    logger.warning(
                        "decision_audit_write_failed_degraded point=%s verdict=%s "
                        "tool=%s err=%s",
                        decision_point,
                        verdict,
                        tool_name or "-",
                        exc,
                    )
                    # 功能点：低风险降级时把记录进 spool 补偿，避免丢证；
                    # fail-closed 阻断的动作不进 spool（不能留下未生效的 allow 凭证）
                    if self._spool is not None:
                        try:
                            self._spool.append(
                                "decision", record.model_dump(mode="json")
                            )
                        except Exception:  # noqa: BLE001 - 补偿入队失败只告警
                            logger.warning(
                                "decision_audit_spool_append_failed decision_id=%s",
                                decision_id,
                            )

        # 功能点：无论写是否失败都打 trace span，审计写失败在观测面可见
        if self._trace is not None:
            try:
                self._trace.span(
                    SPAN_DECISION,
                    trace_id=trace_id,
                    status="error" if write_failed else "ok",
                    round_no=round_no,
                    tool_call_id=tool_call_id,
                    decision_id=decision_id,
                    raw_digest=before_digest,
                    controlled_digest=after_digest,
                    attributes={
                        "decision_point": decision_point,
                        "actor": actor,
                        "verdict": verdict,
                        "reason_code": reason_code,
                        "tool": tool_name,
                        "audit_write_failed": write_failed,
                    },
                )
            except Exception:  # noqa: BLE001 - trace 是观测面，不允许打断主流程
                logger.warning(
                    "trace_span_failed name=decision decision_id=%s", decision_id
                )

        if failure_message:
            raise DecisionAuditError(failure_message) from failure_exc
        return record


__all__ = ["DecisionAuditor"]
