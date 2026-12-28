"""运行时层：数据契约、工具声明、结果治理与执行逻辑。

模块划分（功能点导览）：
- contracts：基础契约（ToolCall / ToolError / ExecutionContext / Handler 协议等）
- policy：工具策略（副作用/风险/审批/重试/结果治理声明）
- registry：工具注册与只读快照
- results：结果契约（RawToolResult -> ControlledToolResult -> ResultGovernanceRecord）
- governor：结果治理唯一关卡 ResultGovernor（清洗/脱敏/体积/信封/落证/trace）
- executor：工具执行运行时（八道闸门 + 双审计 + 有限重试）
"""

from .contracts import (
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
    ToolSchema,
    UserLocationOutput,
)
from .executor import ToolRuntime
from .governor import (
    RESULT_TOO_LARGE,
    SENSITIVE_FIELDS,
    TRUNCATION_MARKER,
    DefaultRedactor,
    ResultGovernor,
)
from .policy import (
    DEFAULT_MAX_RESULT_CHARS,
    MIN_RESULT_CHARS,
    ResultOverflow,
    ResultTrust,
    ToolPolicy,
)
from .registry import ToolDefinition, ToolRegistry, ToolSnapshot
from .results import (
    RESULT_GOVERNANCE_FAILED,
    ControlledToolResult,
    GovernanceAction,
    GovernedResult,
    RawToolResult,
    ResultGovernanceRecord,
    ToolSource,
    aborted_result,
    error_result,
    governance_failed_result,
    invalid_arguments_result,
    ok_result,
)

__all__ = [
    "DEFAULT_MAX_RESULT_CHARS",
    "MIN_RESULT_CHARS",
    "RESULT_GOVERNANCE_FAILED",
    "RESULT_TOO_LARGE",
    "SENSITIVE_FIELDS",
    "TRUNCATION_MARKER",
    "ArgumentValidationError",
    "ControlledToolResult",
    "DefaultRedactor",
    "DrinkPreferenceOutput",
    "EmptyInput",
    "ExecutionContext",
    "GovernanceAction",
    "GovernedResult",
    "Handler",
    "InputModel",
    "McpToolOutput",
    "RawToolResult",
    "ResultGovernanceRecord",
    "ResultGovernor",
    "ResultOverflow",
    "ResultTrust",
    "StrictModel",
    "ToolBusinessError",
    "ToolCall",
    "ToolDefinition",
    "ToolError",
    "ToolPolicy",
    "ToolRegistry",
    "ToolRuntime",
    "ToolSchema",
    "ToolSnapshot",
    "ToolSource",
    "UserLocationOutput",
    "aborted_result",
    "error_result",
    "governance_failed_result",
    "invalid_arguments_result",
    "ok_result",
]
