"""落库版审批交互 gate：(call, tool) -> bool，审批全程入库。

流程：
1. 先查 store 是否已有可用凭证（例如异步审批已批准）——命中直接放行，不再打扰人；
2. 否则为每个需要的通道（approval / confirmation）各写一条 pending 记录；
3. 有 prompter 时现场询问并落决定（approved / rejected）；
   没有 prompter（异步模式）时抛 ApprovalPending，由外部审批方稍后 decide。

本模块只做"向人拿决定"，凭证的核验与消费在 runtime 闸门 6/7 里完成。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .classifier import classify_shell_command
from .contracts import (
    DEFAULT_APPROVAL_TTL_S,
    ApprovalPending,
    ApprovalRecord,
    ApprovalRequest,
)
from .digest import args_digest
from .store import ApprovalStore

if TYPE_CHECKING:
    from ..runtime.contracts import ToolCall
    from ..runtime.registry import ToolDefinition


@dataclass(frozen=True)
class GateDecisionInfo:
    """给交互提示用的展示信息。

    Attributes:
        channels: 本次需要落决定的通道。
        args_digest: 参数摘要（防调包的绑定键）。
        classification: shell 命令分类标签（非 shell 工具为 None）。
        matched_rule: 命中的分类规则名。
        records: 本次新建的 pending 记录。
    """

    channels: tuple[str, ...]
    args_digest: str
    classification: str | None = None
    matched_rule: str | None = None
    records: tuple[ApprovalRecord, ...] = ()


# 交互提示函数：(调用, 工具, 展示信息) -> 是否同意
Prompter = Callable[["ToolCall", "ToolDefinition", GateDecisionInfo], bool]


class StoreBackedGate:
    """把审批决定落库的 gate（同步 CLI 与异步审批共用）。

    Attributes:
        _store: 审批存储。
        _user_id: 发起人用户标识（凭证绑定键之一）。
        _tenant_id: 发起人租户标识（凭证绑定键之一）。
        _trace_id: 会话追踪 ID（凭证绑定键之一）。
        _context_snapshot: 写入 context_json 的上下文快照。
        _prompter: 现场询问函数；None 表示异步模式。
        _decided_by: 决策人标识。
        _ttl_s: 审批有效期（秒）。
    """

    def __init__(
        self,
        store: ApprovalStore,
        *,
        user_id: str = "",
        tenant_id: str = "",
        trace_id: str = "",
        context_snapshot: Mapping[str, Any] | None = None,
        prompter: Prompter | None = None,
        decided_by: str = "cli:user",
        ttl_s: float = DEFAULT_APPROVAL_TTL_S,
    ) -> None:
        """初始化 gate。"""
        self._store = store
        self._user_id = user_id
        self._tenant_id = tenant_id
        self._trace_id = trace_id
        self._context_snapshot = dict(context_snapshot or {})
        self._prompter = prompter
        self._decided_by = decided_by
        self._ttl_s = ttl_s

    def __call__(self, call: "ToolCall", tool: "ToolDefinition") -> bool:
        """给 AgentLoop 用的放行判断。

        Args:
            call: 模型发起的工具调用。
            tool: 工具定义。

        Returns:
            True 表示放行（批准）。

        Raises:
            ApprovalPending: 异步模式且记录已写入 pending。
        """
        policy = tool.policy
        channels: list[str] = []
        if policy.needs_approval:
            channels.append("approval")
        if policy.needs_confirmation:
            channels.append("confirmation")
        if not channels:
            return True

        digest = args_digest(call.arguments)
        classification: str | None = None
        matched_rule: str | None = None
        if "command" in call.arguments:
            result = classify_shell_command(str(call.arguments.get("command", "")))
            classification = result.classification
            matched_rule = result.matched_rule

        # 已有可用凭证（异步批准过）的通道无需再问；凭证按身份与会话隔离
        pending_channels = [
            channel
            for channel in channels
            if self._store.find_consumable(
                tool_name=tool.name,
                args_digest=digest,
                channel=channel,
                user_id=self._user_id,
                tenant_id=self._tenant_id,
                trace_id=self._trace_id,
            )
            is None
        ]
        if not pending_channels:
            return True

        records = tuple(
            self._store.request(
                ApprovalRequest(
                    trace_id=self._trace_id,
                    user_id=self._user_id,
                    tenant_id=self._tenant_id,
                    tool_call_id=call.id,
                    tool_name=tool.name,
                    args=dict(call.arguments),
                    context=self._context_snapshot,
                    channel=channel,  # type: ignore[arg-type]
                    ttl_s=self._ttl_s,
                    risk_level=policy.risk,
                    classification=classification,
                    matched_rule=matched_rule,
                )
            )
            for channel in pending_channels
        )

        if self._prompter is None:
            raise ApprovalPending(records[0].id, tool.name)

        info = GateDecisionInfo(
            channels=tuple(pending_channels),
            args_digest=digest,
            classification=classification,
            matched_rule=matched_rule,
            records=records,
        )
        approved = bool(self._prompter(call, tool, info))
        for record in records:
            self._store.decide(
                record.id,
                approved=approved,
                decided_by=self._decided_by,
            )
        return approved
