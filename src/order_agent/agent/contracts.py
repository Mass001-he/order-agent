"""Agent 层结果契约：从 loop 内核事实到对外业务结果。

本模块只回答"长什么样"，不含执行逻辑；放在独立模块里，
让事件定义（agent/events.py）、护栏（agent/guard.py）与主循环（agent/loop.py）
都能引用而不产生循环依赖。

分两层：
- LoopResult：loop 内核停止时给出的原始事实（怎么停的、用了多少轮、文本）；
- RunOutcome：经 finalize（严格模式）映射后对外交付的业务结果。
另提供 RoundContext：每轮推理前组装好的上下文（快照 / 工具声明 / 执行上下文），
作为上下文变换钩子（hooks.context_transforms）的只读入参。

严格模式（显式完成声明）：只有 terminal 工具成功执行、或护栏显式裁决
completed=True，才算业务完成；模型自然停（不再调工具）只算"对话正常收束"，
不算完成（code="NATURAL_STOP"、completed=False）。

与 pi 对齐的结束标记（JSON 形状）：
    {"status", "code", "completed", "artifact", "message"}
另保留 text 字段：模型最终文本（中止/非正常结束时尽可能保留部分文本）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from ..llm.contracts import Message
from ..runtime.contracts import ExecutionContext, ToolCall
from ..runtime.registry import ToolSnapshot
from ..runtime.results import ControlledToolResult

# 对外运行状态：
# - completed：本轮正常收束（自然停或显式完成都算；是否业务完成看 completed 字段）；
# - stopped：被护栏停止（如 MAX_TURNS_EXCEEDED / 自定义策略叫停）；
# - aborted：主动中止（abort() / 外层取消）；
# - failed：模型输出截断 / LLM 错误 / 护栏异常 / 未预期异常。
RunStatus = Literal["completed", "stopped", "aborted", "failed"]

# loop 内核的停止方式（原始事实，尚未映射成业务状态）：
# - natural：模型不再调用工具，自然结束回复（严格模式下不算完成）；
# - tool_terminate：整批工具结果全部为成功执行的 terminal 工具；
# - policy_stop：finish_turn 护栏裁决 action="end"；
# - guard_error：finish_turn / finalize 护栏抛异常（fail-closed）；
# - length：模型输出达到 max_tokens 被截断；
# - error：模型输出异常结束（如 content_filter / 流中断）；
# - aborted：主动中止（可能带部分文本）。
StopKind = Literal[
    "natural",
    "tool_terminate",
    "policy_stop",
    "guard_error",
    "length",
    "error",
    "aborted",
]

# 机器可读的结束码：写入 RunOutcome.code
CODE_NATURAL_STOP = "NATURAL_STOP"
CODE_TASK_COMPLETED = "TASK_COMPLETED"
CODE_MAX_TURNS_EXCEEDED = "MAX_TURNS_EXCEEDED"
CODE_NO_PROGRESS = "NO_PROGRESS"
CODE_STOP_REQUESTED = "STOP_REQUESTED"
CODE_GUARD_ERROR = "GUARD_ERROR"
CODE_OUTPUT_TRUNCATED = "OUTPUT_TRUNCATED"
CODE_LLM_ERROR = "LLM_ERROR"
CODE_INTERNAL_ERROR = "INTERNAL_ERROR"
CODE_ABORTED = "ABORTED"


@dataclass(frozen=True, slots=True)
class RoundContext:
    """一轮推理前组装好的上下文：最新快照、工具声明与执行上下文。

    功能点：上下文变换钩子（hooks.context_transforms）的入参契约，业务 hook
    只读它，不改内核状态。

    Attributes:
        snapshot: 本轮可见的工具快照。
        tools: 本轮给模型的工具声明（provider 格式）。
        context: 带中止信号 / round_no / trace_id 的执行上下文。
    """

    snapshot: ToolSnapshot
    tools: list[dict[str, Any]]
    context: ExecutionContext


@dataclass(frozen=True, slots=True)
class ToolTermination:
    """terminal 工具成功执行后提交的完成声明。

    Attributes:
        tool_call_id: 提交声明的工具调用 ID。
        tool_name: 提交声明的工具名（如 finish_task）。
        message: 给调用方的完成说明。
        artifact: 结构化交付物；仅当工具返回 JSON 对象时非 None。
    """

    tool_call_id: str
    tool_name: str
    message: str = ""
    artifact: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class TurnReport:
    """一轮结束、即将决定是否继续下一轮时交给护栏的事实快照。

    类比 pi 的 finishTurn：在 assistant 消息与整批工具结果都定稿之后回调。
    只有"默认调度将继续下一轮"的轮次才会交给护栏（自然停、terminal 终止、
    中止、非正常终态都不会走到护栏）。

    Attributes:
        round_no: 当前轮次编号（从 1 开始）。
        will_continue: 默认调度是否会继续下一轮（预留给未来 steering/followUp）。
        tool_calls: 本轮解析成功的工具调用批次（与 tool_results 按 tool_call_id 配对）。
        assistant_message: 本轮写入历史的 assistant 消息。
        tool_results: 本轮整批受控工具结果（ControlledToolResult，与 assistant
            tool_calls 一一对应；已由 ResultGovernor 治理，模型可见口径）。
    """

    round_no: int
    will_continue: bool
    tool_calls: tuple[ToolCall, ...]
    assistant_message: Message | None = None
    tool_results: tuple[ControlledToolResult, ...] = ()


@dataclass(frozen=True, slots=True)
class GuardVerdict:
    """护栏（finish_turn 钩子）对当前轮次的裁决。

    Attributes:
        action: "end" 叫停本次 run；"continue" 放行进入下一轮。
        code: 结束码（action="end" 时写入 RunOutcome.code）。
        message: 面向调用方的说明。
        completed: 是否显式声明任务完成；严格模式下只有 True 才可能得到
            RunOutcome.completed=True。
        artifact: 完成交付物；仅 completed=True 时允许非 None。
    """

    action: Literal["end", "continue"] = "continue"
    code: str = CODE_STOP_REQUESTED
    message: str = ""
    completed: bool = False
    artifact: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class LoopResult:
    """loop 内核停止时给出的原始事实（尚未映射为对外 RunOutcome）。

    Attributes:
        stop_kind: 停止方式（见 :data:`StopKind`）。
        rounds_used: 已消耗的轮次数。
        text: 本轮可展示的最终文本；中止/截断/异常时尽量保留已产出的部分文本。
        termination: stop_kind="tool_terminate" 时的完成声明。
        verdict: stop_kind="policy_stop" 时护栏给出的裁决。
        abort_reason: stop_kind="aborted" 时的中止原因。
        error: stop_kind="guard_error" 时的护栏异常描述。
    """

    stop_kind: StopKind
    rounds_used: int = 0
    text: str = ""
    termination: ToolTermination | None = None
    verdict: GuardVerdict | None = None
    abort_reason: str | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """一次 run() 对外交付的业务结果（严格模式）。

    不变量（__post_init__ 强制）：
    - completed=True 仅当 status="completed"；
    - completed=False 时 artifact 必须为 None（交付物只随显式完成交付）。

    Attributes:
        status: 对外运行状态。completed 表示本轮正常收束（不等于业务完成）；
            stopped 表示被护栏停止；aborted 表示中止；failed 表示失败。
        code: 机器可读结束码（NATURAL_STOP / TASK_COMPLETED /
            MAX_TURNS_EXCEEDED / GUARD_ERROR / ABORTED ...）。
        completed: 任务是否在业务意义上显式完成（严格模式：自然停不算完成）。
        artifact: 完成交付物；仅 completed=True 时可能非 None。
        message: 面向用户/调用方的说明。
        text: 模型最终文本（保留旧口径；中止/截断/异常尽量保留部分文本）。
        abort_reason: 中止原因；仅 status="aborted" 时非 None。
    """

    status: RunStatus = "completed"
    code: str = CODE_NATURAL_STOP
    completed: bool = False
    artifact: dict[str, Any] | None = None
    message: str = ""
    text: str = ""
    abort_reason: str | None = None

    def __post_init__(self) -> None:
        """校验不变量，防止非完成态携带完成标记或交付物。"""
        if self.completed and self.status != "completed":
            raise ValueError(
                f"completed=True 仅允许 status='completed'，当前为 {self.status!r}"
            )
        if not self.completed and self.artifact is not None:
            raise ValueError("completed=False 时 artifact 必须为 None")
