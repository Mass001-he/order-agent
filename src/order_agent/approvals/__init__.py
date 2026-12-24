"""审批（approval）子包：命令分类、参数摘要、审批落库与凭证消费。

模块划分：
- contracts：审批记录 / 请求 / 消费结果等数据契约
- digest：参数规范化与摘要（防篡改、凭证绑定）
- store：ApprovalStore 协议 + SQLite 实现（开发用）+ 内存实现（测试用）
- classifier：shell 命令分类器（仅做审计标签与交互提示，不是安全边界）
- gate：落库版审批交互 gate（先写 pending，再落决定）

约束：不依赖 runtime / agent 模块，避免反向依赖。
"""

from .classifier import CommandClassification, classify_shell_command
from .contracts import (
    DEFAULT_APPROVAL_TTL_S,
    ApprovalPending,
    ApprovalRecord,
    ApprovalRequest,
    ApprovalStatus,
    ApprovalStoreError,
    ConsumeResult,
    utc_iso,
)
from .digest import args_digest, canonical_args_json
from .gate import GateDecisionInfo, StoreBackedGate
from .store import ApprovalStore, InMemoryApprovalStore, SqliteApprovalStore

__all__ = [
    "DEFAULT_APPROVAL_TTL_S",
    "ApprovalPending",
    "ApprovalRecord",
    "ApprovalRequest",
    "ApprovalStatus",
    "ApprovalStore",
    "ApprovalStoreError",
    "CommandClassification",
    "ConsumeResult",
    "GateDecisionInfo",
    "InMemoryApprovalStore",
    "SqliteApprovalStore",
    "StoreBackedGate",
    "args_digest",
    "canonical_args_json",
    "classify_shell_command",
    "utc_iso",
]
