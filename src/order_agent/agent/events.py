"""Agent 事件契约：一次 run() 的生命周期事件（对齐 pi agent 事件模型）。

事件层级与 pi agent 对齐：
- agent_start / agent_end：一次 AgentLoop.run() 调用（一次用户输入 = 一个 agent run，
  结果对应 RunOutcome）；
- turn_start / turn_end：run() 内部每一轮「一次 LLM 响应 + 该响应触发的工具调用/结果」；
- message_start / message_update / message_end / message_discarded：消息生命周期
  （user / assistant / tool；message_update 仅 assistant 流式期间）；
- tool_execution_start / tool_execution_update / tool_execution_end：一次工具调用的
  处理生命周期（含闸门/预算/审批拒绝与 ABORTED 回执，保证 start/end 成对）；
- approval_requested / approval_resolved：本项目特有的审批/确认双通道观测点；
- tool_call_invalid：模型返回的工具调用参数非法（无法解析为 ToolCall）时的回执事件。

约束：本模块只定义数据契约，不含发射逻辑；不 import agent.loop，避免循环依赖。
所有事件为 frozen dataclass，由 AgentLoop 在事件循环线程内同步发射。
所有事件都带 trace_id（功能点：事件流与 trace/audit 同一追踪 ID；
由 EventEmitter 在事件未自带时自动补齐）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from ..llm.contracts import ChatDelta, ChatResponse, LLMStopReason, Message
from ..runtime.policy import Effect, Risk
from ..runtime.results import ControlledToolResult, ResultGovernanceRecord
from .contracts import RunOutcome

# ---------------------------------------------------------------- 生命周期


@dataclass(frozen=True, slots=True)
class AgentStart:
    """一次 ``AgentLoop.run()`` 开始。"""

    type: Literal["agent_start"] = field(default="agent_start", init=False)
    trace_id: str = ""


@dataclass(frozen=True, slots=True)
class AgentEnd:
    """一次 ``AgentLoop.run()`` 结束（正常返回、中止或异常路径都会闭合）。

    Attributes:
        messages: 结束时的完整历史快照（含 system 消息）。
        outcome: 本次 run() 的最终结果（与 run() 返回值为同一对象；
            异常路径为描述失败原因的 RunOutcome，如 failed / LLM_ERROR）。
    """

    type: Literal["agent_end"] = field(default="agent_end", init=False)
    messages: tuple[Message, ...]
    outcome: RunOutcome
    trace_id: str = ""


@dataclass(frozen=True, slots=True)
class TurnStart:
    """一轮内部推理开始（对应 ``for _round_no`` 的一次迭代）。"""

    type: Literal["turn_start"] = field(default="turn_start", init=False)
    round_no: int
    trace_id: str = ""


@dataclass(frozen=True, slots=True)
class TurnEnd:
    """一轮内部推理结束。

    Attributes:
        round_no: 与 TurnStart 相同的轮次编号（从 1 开始）。
        message: 本轮写入历史的 assistant 消息；未产出时为 None。
        tool_results: 本轮分发的受控工具结果（ControlledToolResult；参数非法
            回执走 message/tool_call_invalid 事件）。
        stop_reason: 本轮 LLM 结束原因，或异常收尾时的 "error" / "aborted"。
        error: 本轮异常收尾时的错误信息。
        trace_id: 会话追踪 ID。
    """

    type: Literal["turn_end"] = field(default="turn_end", init=False)
    round_no: int
    message: Message | None = None
    tool_results: tuple[ControlledToolResult, ...] = ()
    stop_reason: LLMStopReason | Literal["error"] | None = None
    error: str | None = None
    trace_id: str = ""


# ------------------------------------------------------------ 消息生命周期


@dataclass(frozen=True, slots=True)
class MessageStart:
    """一条消息进入对话/流式输出（user、assistant 占位、tool 消息）。

    system 消息是会话初始化注入，不单独发 message 事件，仅出现在
    ``agent_end.messages`` 快照里。
    """

    type: Literal["message_start"] = field(default="message_start", init=False)
    message: Message
    trace_id: str = ""


@dataclass(frozen=True, slots=True)
class MessageUpdate:
    """assistant 流式输出的一段增量（每次 LLM 增量文本一条）。"""

    type: Literal["message_update"] = field(default="message_update", init=False)
    message: Message
    assistant_message_event: ChatDelta
    trace_id: str = ""


@dataclass(frozen=True, slots=True)
class MessageEnd:
    """一条消息完成（写入历史或 assistant 终态落定）。"""

    type: Literal["message_end"] = field(default="message_end", init=False)
    message: Message
    # assistant 专用：保留 stop_reason / usage / cost 等元数据，供统计与审计使用
    response: ChatResponse | None = None
    trace_id: str = ""


@dataclass(frozen=True, slots=True)
class MessageDiscarded:
    """一条曾以 message_start 表示过的消息最终未写入历史（回滚/未提交）。"""

    type: Literal["message_discarded"] = field(default="message_discarded", init=False)
    message: Message
    reason: Literal["llm_error", "aborted", "no_content"]
    trace_id: str = ""


# ------------------------------------------------------------ 工具执行生命周期


@dataclass(frozen=True, slots=True)
class ToolExecutionStart:
    """开始处理一次模型请求的工具调用（进入预算/闸门/审批与执行流程之前）。"""

    type: Literal["tool_execution_start"] = field(
        default="tool_execution_start", init=False
    )
    tool_call_id: str
    tool_name: str
    args: dict[str, Any]
    trace_id: str = ""


@dataclass(frozen=True, slots=True)
class ToolExecutionUpdate:
    """工具执行中的进度/部分结果（预留：当前 Handler 协议没有进度通道）。"""

    type: Literal["tool_execution_update"] = field(
        default="tool_execution_update", init=False
    )
    tool_call_id: str
    tool_name: str
    args: dict[str, Any]
    partial_result: Any
    trace_id: str = ""


@dataclass(frozen=True, slots=True)
class ToolExecutionEnd:
    """一次工具调用处理结束（成功、闸门拒绝、预算超限、审批未过或 ABORTED 都会发）。

    ``result`` 是治理后的受控结果（ControlledToolResult，模型可见口径），
    ``result.error.code`` 给出具体原因（如 TOOL_DISABLED / APPROVAL_REQUIRED /
    RETRY_BUDGET_EXCEEDED / ABORTED）；与 ToolExecutionStart 按 tool_call_id 成对。
    ``governance`` 是本次结果治理记录（ResultGovernanceRecord，审计/trace 事实源）。
    """

    type: Literal["tool_execution_end"] = field(
        default="tool_execution_end", init=False
    )
    tool_call_id: str
    tool_name: str
    result: ControlledToolResult
    is_error: bool
    governance: ResultGovernanceRecord | None = None
    trace_id: str = ""


@dataclass(frozen=True, slots=True)
class ToolCallInvalid:
    """模型给出的工具调用参数非法（parse_tool_calls 解析失败，无合法 ToolCall）。"""

    type: Literal["tool_call_invalid"] = field(
        default="tool_call_invalid", init=False
    )
    tool_call_id: str
    tool_name: str
    message: str
    trace_id: str = ""


# -------------------------------------------------- 审批/确认（本项目扩展）


@dataclass(frozen=True, slots=True)
class ApprovalRequested:
    """交互式审批/确认开始（预检通过后、调用审批方/用户之前发射）。"""

    type: Literal["approval_requested"] = field(
        default="approval_requested", init=False
    )
    tool_call_id: str
    tool_name: str
    args: dict[str, Any]
    channels: tuple[Literal["approval", "confirmation"], ...]
    risk: Risk
    effect: Effect
    trace_id: str = ""


@dataclass(frozen=True, slots=True)
class ApprovalResolved:
    """审批/确认有结果：granted / denied / pending（异步审批挂起）。"""

    type: Literal["approval_resolved"] = field(
        default="approval_resolved", init=False
    )
    tool_call_id: str
    tool_name: str
    outcome: Literal["granted", "denied", "pending"]
    trace_id: str = ""


# 统一联合类型：调用方用 isinstance 分发（与 llm.contracts.StreamEvent 同构）
AgentEvent = (
    AgentStart
    | AgentEnd
    | TurnStart
    | TurnEnd
    | MessageStart
    | MessageUpdate
    | MessageEnd
    | MessageDiscarded
    | ToolExecutionStart
    | ToolExecutionUpdate
    | ToolExecutionEnd
    | ToolCallInvalid
    | ApprovalRequested
    | ApprovalResolved
)
