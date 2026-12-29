"""治理链路装配：trace / 决策审计 / 执行审计 / 结果治理的唯一组合根。

功能点（为什么单独成模块）：
- 三者的失败语义相反（治理 fail-closed 拦截 / 审计同步落证 / trace 可丢不干预），
  必须分成独立模块；但会话开始前必须把它们接成同一条链（共享 trace_sink、
  治理即落证、执行审计绑定原文暂存），这层"跨模块接线"集中在本模块；
- 本模块是应用装配层：只被 CLI / 会话入口 import，不被 trace / audit / runtime
  反向依赖，保持依赖方向 trace <- audit <- runtime 不变。

装配规则（见 :func:`build_governance`）：
- trace：TRACE_ENABLED 时用内存落点，否则 NoopTraceSink（默认关）；
- 原文暂存：TRACE_RAW_PAYLOAD_ENABLED 时开启带 TTL 的内存原文库；
- 决策审计：audit_store 非空时落库（同库分表），否则只打 trace 不落库；
  低风险降级记录进独立 spool 补偿队列；
- 执行审计：只读生命周期落库，写失败进 spool 补偿（本地 JSONL）；
- 结果治理：全局默认体积/超限/脱敏来自 Settings，
  决策审计、执行审计、治理关卡与 AgentLoop 共用同一 trace_sink。
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from .audit import (
    AuditSpool,
    AuditStore,
    DecisionAuditor,
    ExecutionAuditor,
    StoreDecisionAuditSink,
    StoreExecutionAuditSink,
    derive_decision_spool_path,
)
from .config import Settings
from .runtime.governor import ResultGovernor
from .trace import (
    InMemoryRawPayloadStore,
    InMemoryTraceSink,
    NoopTraceSink,
    RawPayloadStore,
    TraceSink,
)


def _default_notice(message: str) -> None:
    """默认提示输出：打印一条不影响流程的提示（功能点：导出结果反馈）。"""
    print(f"[提示] {message}")


def export_trace_dump(
    trace_sink: TraceSink,
    path: Path,
    *,
    on_notice: Callable[[str], None] | None = None,
) -> None:
    """把内存 trace span 导出为 JSON 文件（功能点：会话后离线排障）。

    Args:
        trace_sink: trace 落点；仅 InMemoryTraceSink 可导出。
        path: 导出文件路径。
        on_notice: 提示回调；None 时打印 [提示] 前缀到标准输出。
    """
    notify = on_notice or _default_notice
    if not isinstance(trace_sink, InMemoryTraceSink):
        notify("--trace-dump 需要内存 trace 落点（请开启 TRACE_ENABLED），已跳过导出")
        return
    spans = [asdict(span) for span in trace_sink.spans()]
    payload = {"span_count": len(spans), "spans": spans}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
    except OSError as exc:  # pragma: no cover - 取决于文件系统
        notify(f"trace 导出失败: {exc}")
        return
    notify(f"已导出 {len(spans)} 条 trace span 到 {path}")


@dataclass(frozen=True, slots=True)
class GovernanceStack:
    """治理链路装配结果（功能点：替代裸元组，收拢组件访问与生命周期收尾）。

    Attributes:
        trace_sink: 观测面落点（三个组件与 Loop/Runtime 共享同一实例）。
        decision_auditor: 决策审计器（同步落证、高风险 fail-closed）。
        execution_auditor: 执行审计器（只读生命周期落证）。
        governor: 结果治理唯一关卡。
    """

    trace_sink: TraceSink
    decision_auditor: DecisionAuditor
    execution_auditor: ExecutionAuditor
    governor: ResultGovernor

    def flush(self) -> tuple[int, int]:
        """补写双审计补偿 spool（功能点：退出前把遗留记录补回 sink）。

        Returns:
            (决策审计补写条数, 执行审计补写条数)。
        """
        return (
            self.decision_auditor.flush(),
            self.execution_auditor.flush(),
        )

    def dump_trace(
        self,
        path: Path,
        *,
        on_notice: Callable[[str], None] | None = None,
    ) -> None:
        """把本栈共享的内存 trace span 导出为 JSON 文件（功能点：会话后离线排障）。"""
        export_trace_dump(self.trace_sink, path, on_notice=on_notice)


def build_governance(
    settings: Settings,
    audit_store: AuditStore | None,
    *,
    spool_path: Path | None = None,
) -> GovernanceStack:
    """装配观测 / 双审计 / 结果治理组件（功能点：治理链路唯一组合根）。

    装配规则：
    - trace：TRACE_ENABLED 时用内存落点，否则 NoopTraceSink（默认关）；
    - 原文暂存：TRACE_RAW_PAYLOAD_ENABLED 时开启带 TTL 的内存原文库；
    - 决策审计：audit_store 非空时落库（同库分表），否则只打 trace 不落库；
      低风险降级记录进独立 spool 补偿队列；
    - 执行审计：只读生命周期落库，写失败进 spool 补偿（本地 JSONL）；
    - 结果治理：全局默认体积/超限/脱敏来自 Settings，
      决策审计、执行审计、治理关卡与 AgentLoop 共用同一 trace_sink。

    Args:
        settings: 全局配置。
        audit_store: 审计存储；None 表示不落库（AUDIT_ENABLED=false）。
        spool_path: 执行审计补偿队列的 JSONL 路径；None 时仅内存暂存。

    Returns:
        GovernanceStack（trace_sink / decision_auditor / execution_auditor / governor）。

    Raises:
        ValueError: 结果治理默认配置非法（如体积上限过小/超限策略非法）。
    """
    trace_sink: TraceSink = (
        InMemoryTraceSink() if settings.trace_enabled else NoopTraceSink()
    )
    raw_store: RawPayloadStore | None = (
        InMemoryRawPayloadStore(ttl_s=settings.trace_raw_payload_ttl_s)
        if settings.trace_raw_payload_enabled
        else None
    )
    if audit_store is not None:
        decision_auditor = DecisionAuditor(
            StoreDecisionAuditSink(audit_store),
            trace_sink,
            low_risk_degrade=settings.audit_low_risk_degrade,
            spool=AuditSpool(derive_decision_spool_path(spool_path)),
        )
        execution_auditor = ExecutionAuditor(
            StoreExecutionAuditSink(audit_store),
            trace_sink,
            raw_store,
            spool=AuditSpool(spool_path),
        )
    else:
        decision_auditor = DecisionAuditor(
            None,
            trace_sink,
            low_risk_degrade=settings.audit_low_risk_degrade,
        )
        execution_auditor = ExecutionAuditor(None, trace_sink, raw_store)
    governor = ResultGovernor(
        default_max_result_chars=settings.agent_result_max_chars,
        default_overflow=settings.agent_result_overflow,  # type: ignore[arg-type]
        redact_enabled=settings.agent_redact_sensitive,
        decision_auditor=decision_auditor,
        trace_sink=trace_sink,
    )
    return GovernanceStack(
        trace_sink=trace_sink,
        decision_auditor=decision_auditor,
        execution_auditor=execution_auditor,
        governor=governor,
    )


__all__ = [
    "GovernanceStack",
    "build_governance",
    "export_trace_dump",
]
