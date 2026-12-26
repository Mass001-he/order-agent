"""Agent 主循环：把 LLM、工具快照与运行时串起来。

一轮对话的形状：
    LLM -> (纯文本 | tool_calls) -> 执行工具 -> 回填 tool 消息 -> 继续下一轮

多轮对话：循环内部维护消息历史，上一轮的 user / assistant / tool 消息会带到下一轮，
否则用户追问时模型已经忘了上一轮查到的信息。

审批与确认：按 ToolPolicy 判定。需要审批凭证的工具必须先拿到一次性审批凭证，
需要用户确认的工具必须先得到用户点头；没拿到就把拒绝结果当成一条 tool
消息回填给模型，让它自己改口。

失败处理：LLM 调用失败时撤掉本轮刚追加的 user 消息——它没被回答，
留在历史里会变成孤儿消息，跟着下一轮一起发给模型。

语义重试预算：模型可能原样重调同一个工具（同一工具 + 同一参数）。
这类重调不占轮次额度也没有退避，靠指纹计数封顶。

流式输出：每轮 LLM 调用走 ``LLMProvider.astream()``，增量文本经
``run(on_event=...)`` 以 message_update 事件实时流出（见 agent/events.py）；
循环后续逻辑（工具轮、历史回填、中止收束）与非流式完全一致——
终态 ``response`` 仍是完整 ChatResponse，工具调用从中解析。
工具轮之前的中间轮若先吐文本再调工具，这些文本也会实时展示并写入历史。

完成契约：一次 LLM 响应是否结束本轮，由响应自身的 stop_reason 与
tool_calls 共同决定：
- stop / tool_use：正常终态，写回 assistant 消息；无工具调用即完成，
  有工具调用则进入分发与写回，继续下一轮；
- length / error：非正常终态（被截断或上游异常），不执行其中可能不完整的
  tool_calls，只把已产出的文本写回历史，并以对应 stop_reason 结束本轮；
- aborted：按主动中止收束。

主动中止：每轮 run() 创建一个 AbortController，把只读 AbortSignal 放进
ExecutionContext.signal 并传给 LLM 调用，外部可调用 abort()（线程安全：
UI 取消按钮 / Ctrl+C 信号处理器）触发。中止后：
- 在飞的工具调用由 runtime 中止 handler，及时返回 ABORTED；
- 尚未执行的 tool_call 也会补一条 ABORTED 回执，保持 assistant tool_calls 成对；
- 正在等待的 LLM 调用被中止，若模型已经给出部分文本则保留为 assistant 消息，
  否则撤掉本轮 user 消息；
- ABORTED 不计入同参重调预算；
- 本轮以 TurnResult(stop_reason="aborted") 结束，历史保持成对，下一轮可以继续。

事件：每次 run() 通过 on_event 同步发射 AgentEvent 流（见 agent/events.py），
覆盖 agent / turn / message / tool_execution 生命周期与审批/确认点，
是调用方观测运行过程的唯一订阅入口。订阅器异常只记日志，不影响主循环。

约束：本模块只依赖 llm.contracts 的 LLMProvider 协议，
不直接依赖具体 provider，也不碰 MCP。
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from ..abort import ABORT_GRACE_S, AbortController, AbortSignal, abort_task_and_wait
from ..approvals.contracts import ApprovalPending
from ..llm.contracts import (
    ChatDelta,
    ChatResponse,
    ChatStreamEnd,
    LLMProvider,
    LLMStopReason,
    Message,
    ToolCallRequest,
    to_assistant_message,
)
from ..llm.errors import LLMError
from ..llm.quota import LLMQuota
from ..runtime.contracts import ExecutionContext, ToolCall, ToolError, ToolResultMessage
from ..runtime.executor import ToolRuntime, make_aborted_result
from ..runtime.registry import ToolDefinition, ToolSnapshot
from .contracts import TurnResult, TurnStopReason
from .events import (
    AgentEnd,
    AgentEvent,
    AgentStart,
    ApprovalRequested,
    ApprovalResolved,
    MessageDiscarded,
    MessageEnd,
    MessageStart,
    MessageUpdate,
    ToolCallInvalid,
    ToolExecutionEnd,
    ToolExecutionStart,
    TurnEnd,
    TurnStart,
)
from .tool_call_adapter import parse_tool_calls, to_provider_tool_message

logger = logging.getLogger(__name__)

# 审批凭证签发方：(调用, 工具) -> 是否放行
Approver = Callable[[ToolCall, ToolDefinition], bool]

# 用户当场确认方：(调用, 工具) -> 是否确认
Confirmer = Callable[[ToolCall, ToolDefinition], bool]

# LLM 正常终态：stop（正常结束）与 tool_use（要求调用工具）；
# 其余非 aborted 终态（length / error）由完成契约按非正常结束处理。
_NORMAL_LLM_STOP_REASONS = frozenset({"stop", "tool_use"})


@dataclass(frozen=True)
class _RoundContext:
    """一轮推理前组装好的上下文：最新快照、工具声明与执行上下文。"""

    snapshot: ToolSnapshot
    tools: list[dict[str, Any]]
    context: ExecutionContext


@dataclass(frozen=True)
class _ToolBatch:
    """正常终态的模型响应中解析出的工具调用批次。

    带上已写入历史的 assistant 消息与 LLM 结束原因，供工具阶段结束后
    统一发 turn_end（message / tool_results / stop_reason）。
    """

    calls: tuple[ToolCall, ...]
    invalid: tuple[dict[str, Any], ...]
    assistant_message: Message
    stop_reason: LLMStopReason


@dataclass(frozen=True)
class _TurnOutcome:
    """一轮推理的终态（不再分发工具，run() 直接返回）。

    Attributes:
        result: 本轮 run() 的返回值。
        message: 本轮写入历史的 assistant 消息；未产出时为 None。
        stop_reason: 本轮 LLM 结束原因（aborted / length / error / stop）。
    """

    result: TurnResult
    message: Message | None
    stop_reason: LLMStopReason


# 助手的基础设定：角色、目标与行为准则
BASE_SYSTEM_PROMPT = """你是「一点就好」的智能点单助手，服务于瑞幸与麦当劳的门店点单场景。

你的目标：
1. 用最少的轮次帮用户选到想喝、想吃的商品，并推进到下单前。
2. 每次回复不超过 3 句：先给结论，再给一句理由，最后给出明确的下一步。

行为准则：
1. 需要事实（菜单、价格、库存、优惠券、活动）时，必须调用工具获取，禁止凭空编造。
2. 工具返回失败时，如实说明失败原因，并给出可行的替代方案。
3. 涉及下单、支付等不可逆操作前，必须先复述最终内容并获得用户确认。
4. 不臆造工具没有返回的信息；信息不足时先澄清再行动。
5. 始终使用中文回答。"""

# 场景提示：当前场景下该怎么用工具
SCENARIO_HINT = """当前场景：综合对比推荐。
先调用工具拿到用户的城市、区域与饮品偏好，再结合工具返回的菜单与优惠信息，
给出 2 个以内的候选方案，每个候选都说明「商品 + 规格 + 价格 + 优惠」。
不要凭空给出菜单里没有的商品；信息不足时先向用户澄清。"""


def _fingerprint(call: ToolCall) -> str:
    """工具调用的指纹：工具名 + 规范化参数。

    参数要排序后序列化，否则 ``{"a":1,"b":2}`` 与 ``{"b":2,"a":1}``
    会被当成两次不同的调用，预算就漏了。

    Args:
        call: 工具调用。

    Returns:
        指纹字符串。
    """
    payload = json.dumps(call.arguments, ensure_ascii=False, sort_keys=True, default=str)
    return f"{call.name}|{payload}"


class _EventEmitter:
    """同步事件发射器：把事件顺序分发给 on_event 订阅器。

    约束：
    - 所有事件都在事件循环线程内顺序发射；
    - 订阅器抛异常只记日志，不让观测层把会话带崩。
    """

    __slots__ = ("_on_event",)

    def __init__(self, on_event: Callable[[AgentEvent], None] | None) -> None:
        self._on_event = on_event

    def emit(self, event: AgentEvent) -> None:
        """发射一条事件；未订阅时是空操作。"""
        if self._on_event is not None:
            self._safe_call(self._on_event, event)

    @staticmethod
    def _safe_call(callback: Callable[..., None], *args: Any) -> None:
        """调用订阅器；异常只记日志，不影响主循环。"""
        try:
            callback(*args)
        except Exception:
            logger.exception(
                "agent event listener failed: %s",
                getattr(callback, "__qualname__", repr(callback)),
            )


class _AssistantStream:
    """一轮 LLM 调用的 assistant 消息生命周期（message_start → update* → end/discard）。

    生命周期只终结一次：正常/异常终态落定发 message_end，未写入历史
    （流式中止且无部分文本、LLM 调用失败）发 message_discarded。
    """

    __slots__ = ("_emitter", "_text", "_closed")

    def __init__(self, emitter: _EventEmitter) -> None:
        self._emitter = emitter
        self._text = ""
        self._closed = False

    @property
    def text(self) -> str:
        """已收到的增量文本（用于中止时保留部分结果）。"""
        return self._text

    def start(self) -> None:
        """流式调用开始：发 assistant 占位消息的 message_start。"""
        self._emitter.emit(
            MessageStart(message={"role": "assistant", "content": ""})
        )

    def update(self, delta: ChatDelta) -> None:
        """收到一段增量文本：累积并发射 message_update。"""
        if self._closed:
            return
        self._text += delta.content
        self._emitter.emit(
            MessageUpdate(
                message={"role": "assistant", "content": self._text},
                assistant_message_event=delta,
            )
        )

    def end(self, message: Message, response: ChatResponse | None = None) -> None:
        """assistant 消息落定（写入历史或作为终态保留）：发射 message_end。"""
        if not self._mark_closed():
            return
        self._emitter.emit(MessageEnd(message=dict(message), response=response))

    def discard(self, reason: Literal["llm_error", "aborted", "no_content"]) -> None:
        """assistant 消息未写入历史：发射 message_discarded。"""
        if not self._mark_closed():
            return
        self._emitter.emit(
            MessageDiscarded(
                message={"role": "assistant", "content": self._text},
                reason=reason,
            )
        )

    def _mark_closed(self) -> bool:
        """标记收束状态：只允许第一次收束生效，避免重复事件。"""
        if self._closed:
            return False
        self._closed = True
        return True


class AgentLoop:
    """带工具调用能力的对话循环。"""

    def __init__(
        self,
        llm: LLMProvider,
        snapshot: ToolSnapshot,
        runtime: ToolRuntime,
        context: ExecutionContext,
        max_rounds: int = 10,
        model: str | None = None,
        approver: Approver | None = None,
        confirmer: Confirmer | None = None,
        snapshot_provider: Callable[[], ToolSnapshot] | None = None,
        quota: LLMQuota | None = None,
        call_retry_budget: int = 2,
    ) -> None:
        """初始化循环。

        Args:
            llm: 模型访问端口，需实现 llm.contracts.LLMProvider 协议
                （async complete() 与 async aclose()）。
            snapshot: 本次对话可见的工具快照。
            runtime: 工具运行时，负责八道闸门与执行。
            context: 执行上下文（用户、租户、权限）。
            max_rounds: 最多与模型交互多少轮。
            model: 使用的模型名；为 None 时取客户端的 ``model`` 属性。
            approver: 审批凭证签发方；为 None 时需要审批的工具一律不放行。
            confirmer: 用户确认方；为 None 时需要确认的工具一律不放行。
                审批与确认是两条独立通道：前者是系统侧的一次性凭证，
                后者是用户当场点头。两者都指向"人"时一次交互即可同时满足。
            snapshot_provider: 提供最新工具快照的可调用对象。
                运行中禁用某个 MCP Server 时它会重建快照，
                被禁的工具从模型可见范围里消失；为 None 时固定用初始快照。
            quota: 会话级配额账本；为 None 时不做轮次级配额。
            call_retry_budget: 同一 (工具, 参数) 在一次会话内最多执行几次。
                超过后模型再原样重调也不再执行。

        Raises:
            ValueError: 既没有显式传 model，客户端也没有 model 属性。
        """
        self._llm = llm
        self._snapshot = snapshot
        self._snapshot_provider = snapshot_provider
        self._runtime = runtime
        self._context = context
        self._max_rounds = max_rounds
        self._approver = approver
        self._confirmer = confirmer
        self._quota = quota
        self._call_retry_budget = max(call_retry_budget, 0)
        self._messages: list[Message] = []
        self._call_failures: dict[str, int] = {}
        # 当前进行中的轮次中止控制器（供跨线程 abort() 触发）
        self._active_controller: AbortController | None = None

        resolved_model = model or getattr(llm, "model", None)
        if not resolved_model:
            raise ValueError(
                "AgentLoop 需要模型名：请显式传入 model=...，"
                "或使用带 model 属性的 LLM 客户端"
            )
        self._model = resolved_model

    @property
    def model(self) -> str:
        """当前使用的模型名。"""
        return self._model

    def reset(self) -> None:
        """清空对话历史，开始一段新会话。

        同时清掉同参重调的指纹计数与配额账本：新会话重新算额度。
        """
        self._messages.clear()
        self._call_failures.clear()
        if self._quota is not None:
            self._quota.reset_session()

    @property
    def messages(self) -> list[Message]:
        """当前会话的消息历史（副本）。"""
        return list(self._messages)

    def abort(self, reason: str = "user") -> bool:
        """请求中止正在进行的轮次（线程安全：可在 UI 线程/信号处理器调用）。

        Args:
            reason: 中止原因，会写进 ABORTED 回执与 TurnResult.abort_reason；
                首次触发生效，后续调用不覆盖原因。

        Returns:
            True 表示本次调用触发了中止；
            当前没有进行中的轮次时返回 False。
        """
        controller = self._active_controller
        if controller is None:
            return False
        return controller.abort(reason)

    async def run(
        self,
        user_prompt: str,
        *,
        on_event: Callable[[AgentEvent], None] | None = None,
    ) -> TurnResult:
        """跑一轮带工具的对话，返回本轮结果。

        循环体按五个阶段组织：
        1. 组装当前 Context（最新快照 + 工具声明 + 带中止信号的执行上下文）；
        2. 调用模型（流式，增量以 message_update 事件流出）；
        3. 分发 Tool Call（含审批/确认/预检/重试预算）；
        4. 写回 Tool Result（保持 tool_call 与回执一一配对）；
        5. 停止控制（最大轮数、重复动作预算、取消信号、完成契约）。

        事件流：整个调用期间通过 ``on_event`` 同步发射 AgentEvent
        （agent_start → turn_start → message_* / tool_execution_* →
        turn_end → agent_end）。事件闭合保证：
        - 每次 run() 恰好一对 agent_start / agent_end（异常路径也闭合）；
        - 每个 turn_start 与 turn_end 成对；
        - 每个解析成功的 ToolCall 恒有 tool_execution_start / end 成对；
        - assistant 消息以 message_start 开始，以 message_end（落盘）或
          message_discarded（未落盘）收束，且只收束一次。

        多轮对话时，历史消息保留在循环内部，下一轮自动带上；
        需要清空时调用 :meth:`reset`。通过 :meth:`abort` 可以主动中止本轮，
        本轮以 stop_reason="aborted" 结束（不是异常故障），已产生的部分结果保留。

        Args:
            user_prompt: 用户输入。
            on_event: 事件订阅器，同步回调；为 None 时不发射事件。
                订阅器抛异常只记日志，不影响主循环。

        Returns:
            TurnResult：text 为模型最终文本（中止/非正常结束时尽可能保留部分文本），
            stop_reason 为 ``"stop"`` / ``"length"`` / ``"error"`` / ``"aborted"``
            / ``"max_rounds"``。

        Raises:
            LLMError: 模型调用失败（且不是本轮中止导致的），本轮 user 消息已撤回。
        """
        emitter = _EventEmitter(on_event)
        emitter.emit(AgentStart())

        user_message: Message | None = None
        result: TurnResult | None = None
        error_text: str | None = None
        # 当前进行中的内部轮次编号（0 表示尚未进入 turn_start）
        current_round = 0
        # 当前是否有一个已发 turn_start 但尚未发 turn_end 的轮次
        turn_open = False
        # 当前轮正在流式输出的 assistant 消息（用于异常/中止路径收束）
        current_stream: _AssistantStream | None = None
        signal: AbortSignal | None = None

        def close_turn(
            message: Message | None = None,
            tool_results: Sequence[ToolResultMessage] = (),
            *,
            stop_reason: LLMStopReason | Literal["error"] | None = None,
            error: str | None = None,
        ) -> None:
            """闭合当前轮次：发 turn_end 并复位标记，保证 turn_start/end 成对。"""
            nonlocal turn_open
            if not turn_open:
                return
            turn_open = False
            emitter.emit(
                TurnEnd(
                    round_no=current_round,
                    message=dict(message) if message is not None else None,
                    tool_results=tuple(tool_results),
                    stop_reason=stop_reason,
                    error=error,
                )
            )

        try:
            try:
                user_message = self._open_turn(user_prompt, emitter)

                # 一次用户输入 = 一个轮次：轮次级配额清零（会话级保留）
                if self._quota is not None:
                    self._quota.begin_turn()

                controller = AbortController(reason="user")
                signal = controller.signal
                self._active_controller = controller

                for round_no in range(1, self._max_rounds + 1):
                    current_round = round_no
                    emitter.emit(TurnStart(round_no=round_no))
                    turn_open = True

                    # 阶段 1：组装当前 Context
                    round_ctx = self._assemble_round(signal)

                    # 阶段 2：调用模型（流式；增量经 message_update 事件流出）
                    stream = _AssistantStream(emitter)
                    current_stream = stream
                    response = await self._call_model(round_ctx, signal, stream)

                    # 阶段 5（LLM 响应侧）：中止优先；否则按完成契约判断结束还是继续
                    decision = self._decide_after_llm(
                        response,
                        signal,
                        user_message,
                        emitter=emitter,
                        stream=stream,
                    )
                    current_stream = None
                    if isinstance(decision, _TurnOutcome):
                        close_turn(decision.message, stop_reason=decision.stop_reason)
                        result = decision.result
                        return result

                    # 阶段 3：分发 Tool Call
                    results = await self._dispatch_tool_calls(
                        decision.calls, round_ctx.context, emitter
                    )

                    # 阶段 4：写回 Tool Result
                    self._write_tool_results(decision.invalid, results, emitter)

                    # 阶段 5（工具阶段后）：中止已落成对回执，安全结束本轮
                    if signal.aborted:
                        result = self._aborted_after_tools(signal)
                        close_turn(
                            decision.assistant_message,
                            results,
                            stop_reason="aborted",
                        )
                        return result

                    close_turn(
                        decision.assistant_message,
                        results,
                        stop_reason=decision.stop_reason,
                    )

                # 阶段 5（最大轮数）：耗尽轮次仍未得到最终回复
                result = TurnResult(text="", stop_reason="max_rounds")
                return result
            except LLMError as exc:
                if signal is not None and signal.aborted and user_message is not None:
                    # 中止导致在飞 LLM 调用失败（连接被断等）：按中止收束，
                    # 不把用户主动中止报成故障
                    stream = current_stream or _AssistantStream(emitter)
                    outcome = self._aborted_at_llm(
                        user_message,
                        "",
                        signal,
                        response=None,
                        emitter=emitter,
                        stream=stream,
                    )
                    current_stream = None
                    close_turn(outcome.message, stop_reason=outcome.stop_reason)
                    result = outcome.result
                    return result
                # 本轮 user 消息没被回答，撤掉它：
                # 留在历史里会变成孤儿消息，跟着下一轮一起发给模型。
                if current_stream is not None:
                    current_stream.discard("llm_error")
                    current_stream = None
                if user_message is not None:
                    self._discard(user_message)
                    emitter.emit(
                        MessageDiscarded(
                            message=dict(user_message), reason="llm_error"
                        )
                    )
                error_text = str(exc)
                close_turn(stop_reason="error", error=error_text)
                raise
            except asyncio.CancelledError:
                # 外层任务被取消：收束在飞的 assistant 流与当前轮次后原样上抛
                if current_stream is not None:
                    current_stream.discard("aborted")
                    current_stream = None
                error_text = "cancelled"
                close_turn(stop_reason="aborted")
                raise
            except Exception as exc:
                # 其它未预期异常：收束在飞流与当前轮次，记录错误后原样上抛
                if current_stream is not None:
                    current_stream.discard("llm_error")
                    current_stream = None
                error_text = str(exc) or type(exc).__name__
                close_turn(stop_reason="error", error=error_text)
                raise
            finally:
                self._active_controller = None
        finally:
            # 无论正常返回、中止还是异常，都闭合一次 agent_end
            snapshot_messages = tuple(dict(m) for m in self._messages)
            if result is not None:
                emitter.emit(
                    AgentEnd(
                        messages=snapshot_messages,
                        text=result.text,
                        stop_reason=result.stop_reason,
                        abort_reason=result.abort_reason,
                    )
                )
            else:
                emitter.emit(
                    AgentEnd(
                        messages=snapshot_messages,
                        stop_reason="error",
                        error=error_text or "cancelled",
                    )
                )

    def _open_turn(self, user_prompt: str, emitter: _EventEmitter) -> Message:
        """准备新一轮对话的消息历史：首次注入 system 消息并追加 user 消息。

        system 消息是会话初始化注入，不单独发 message 事件，
        只出现在 agent_end.messages 快照里；user 消息发 message_start/end。

        Args:
            user_prompt: 用户输入。
            emitter: 事件发射器。

        Returns:
            本轮追加的 user 消息对象（失败/中止时可据此撤回）。
        """
        if not self._messages:
            self._messages.append(
                {
                    "role": "system",
                    "content": BASE_SYSTEM_PROMPT + "\n" + SCENARIO_HINT,
                }
            )
        user_message: Message = {"role": "user", "content": user_prompt}
        self._messages.append(user_message)
        # user 消息非流式：成对发 message_start / message_end
        emitter.emit(MessageStart(message=dict(user_message)))
        emitter.emit(MessageEnd(message=dict(user_message)))
        return user_message

    def _assemble_round(self, signal: AbortSignal) -> _RoundContext:
        """阶段 1：组装本轮推理的上下文。

        每轮都取最新快照：运行中被禁用的工具要能从模型可见范围里消失；
        执行上下文在此基础上注入本轮中止信号。

        Args:
            signal: 本轮中止信号。

        Returns:
            包含最新快照、工具声明与执行上下文的上下文对象。
        """
        snapshot = self._current_snapshot()
        return _RoundContext(
            snapshot=snapshot,
            tools=snapshot.provider_tools(),
            context=replace(self._context, signal=signal),
        )

    def _decide_after_llm(
        self,
        response: ChatResponse,
        signal: AbortSignal,
        user_message: Message,
        *,
        emitter: _EventEmitter,
        stream: _AssistantStream,
    ) -> _TurnOutcome | _ToolBatch:
        """阶段 5（完成契约）：按 LLM 的 stop_reason 决定结束方式或继续。

        - 中止优先：信号触发或响应 stop_reason="aborted"，收束 partial 文本；
        - 非正常终态（length / error）：不执行其中可能不完整的 tool_calls，
          只把已产出的文本写回 assistant 消息，并以对应 stop_reason 结束本轮；
        - 正常终态（stop / tool_use）：写回完整 assistant 消息；无工具调用
          即正常完成（stop），有工具调用则返回批次交给分发阶段继续下一轮。

        三种出口都会收束本轮 assistant 流（message_end 或 message_discarded）。

        Args:
            response: 本轮模型的终态响应。
            signal: 本轮中止信号。
            user_message: 本轮 user 消息（中止且无部分文本时撤回用）。
            emitter: 事件发射器。
            stream: 本轮 assistant 消息的流式生命周期。

        Returns:
            已结束本轮的 _TurnOutcome，或继续执行工具调用的 _ToolBatch。
        """
        # 中止优先：竞速中响应先完成但信号同时已触发时，
        # 仍按中止收束本轮，不继续跑工具
        if signal.aborted or response.stop_reason == "aborted":
            return self._aborted_at_llm(
                user_message,
                response.content or stream.text or "",
                signal,
                response=response,
                emitter=emitter,
                stream=stream,
            )

        if response.stop_reason not in _NORMAL_LLM_STOP_REASONS:
            # 非正常终态：tool_calls 可能被截断或来自断流，不执行也不留在历史里
            committed = to_assistant_message(replace(response, tool_calls=()))
            self._messages.append(committed)
            stream.end(committed, response=response)
            return _TurnOutcome(
                result=TurnResult(
                    text=response.content or "",
                    stop_reason=response.stop_reason,
                ),
                message=committed,
                stop_reason=response.stop_reason,
            )

        assistant_message = to_assistant_message(response)
        self._messages.append(assistant_message)
        stream.end(assistant_message, response=response)

        calls, invalid = parse_tool_calls(response.tool_calls)
        if invalid:
            self._emit_invalid_tool_calls(response.tool_calls, invalid, emitter)
        if not calls and not invalid:
            return _TurnOutcome(
                result=TurnResult(
                    text=response.content or "模型没有返回文本回复。"
                ),
                message=assistant_message,
                stop_reason=response.stop_reason,
            )
        return _ToolBatch(
            calls=tuple(calls),
            invalid=tuple(invalid),
            assistant_message=assistant_message,
            stop_reason=response.stop_reason,
        )

    def _emit_invalid_tool_calls(
        self,
        requests: Sequence[ToolCallRequest],
        receipts: Sequence[dict[str, Any]],
        emitter: _EventEmitter,
    ) -> None:
        """为参数解析失败的工具调用发射 tool_call_invalid 事件。

        parse_tool_calls 产出的回执只带 tool_call_id 与错误 JSON；
        这里按 id 从原始请求还原工具名，并解析出错误消息。

        Args:
            requests: 模型原始请求的工具调用列表。
            receipts: 解析失败对应的 tool 回执消息列表。
            emitter: 事件发射器。
        """
        tool_names = {request.id: request.name for request in requests}
        for receipt in receipts:
            tool_call_id = str(receipt.get("tool_call_id", ""))
            message = ""
            content = receipt.get("content")
            if isinstance(content, str):
                try:
                    payload = json.loads(content)
                except ValueError:
                    payload = None
                if isinstance(payload, dict):
                    message = str(payload.get("message", ""))
            emitter.emit(
                ToolCallInvalid(
                    tool_call_id=tool_call_id,
                    tool_name=tool_names.get(tool_call_id, ""),
                    message=message,
                )
            )

    async def _dispatch_tool_calls(
        self,
        calls: Sequence[ToolCall],
        context: ExecutionContext,
        emitter: _EventEmitter,
    ) -> list[ToolResultMessage]:
        """阶段 3：分发一批工具调用，返回对应的工具结果。

        每笔调用先发 tool_execution_start，无论结果是成功、闸门拒绝、预算超限、
        审批未过还是 ABORTED，都会发 tool_execution_end 与之成对。

        每笔调用先检查中止信号：已中止后不再启动新调用，直接补 ABORTED 回执，
        保证 assistant 的 tool_calls 与 tool 消息始终成对。

        Args:
            calls: 解析成功的工具调用批次。
            context: 带本轮中止信号的执行上下文。
            emitter: 事件发射器。

        Returns:
            与 calls 一一对应的工具结果列表。
        """
        results: list[ToolResultMessage] = []
        signal = context.signal
        for call in calls:
            emitter.emit(
                ToolExecutionStart(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    args=dict(call.arguments),
                )
            )
            try:
                if signal is not None and signal.aborted:
                    # 中止后不再启动新工具，但必须补 ABORTED 回执：
                    # 否则 assistant tool_calls 缺回执，下一轮会被上游拒绝
                    result = make_aborted_result(call, signal.reason or "user")
                else:
                    result = await self._invoke(call, context, emitter)
            except BaseException:
                # 任务被取消等异常中断：补一条 ABORTED 收尾事件，
                # 保持 tool_execution_start / end 成对，再把异常原样上抛
                reason = (
                    signal.reason
                    if signal is not None and signal.reason
                    else "cancelled"
                )
                fallback = make_aborted_result(call, reason)
                emitter.emit(
                    ToolExecutionEnd(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        result=fallback,
                        is_error=True,
                    )
                )
                raise
            emitter.emit(
                ToolExecutionEnd(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    result=result,
                    is_error=result.is_error,
                )
            )
            results.append(result)
        return results

    def _write_tool_results(
        self,
        invalid: Sequence[dict[str, Any]],
        results: Sequence[ToolResultMessage],
        emitter: _EventEmitter,
    ) -> None:
        """阶段 4：把工具结果写回历史，保持 tool_call 与回执成对。

        每条 tool 消息写入历史时成对发 message_start / message_end。

        Args:
            invalid: 参数非法调用的回执消息（已是 provider 的 tool 消息形状）。
            results: 每次工具调用的执行结果。
            emitter: 事件发射器。
        """
        # 参数非法的调用也要回一条 tool 消息，否则下一轮会因缺少回执被拒绝
        for receipt in invalid:
            self._messages.append(receipt)
            emitter.emit(MessageStart(message=dict(receipt)))
            emitter.emit(MessageEnd(message=dict(receipt)))
        for result in results:
            tool_message = to_provider_tool_message(result)
            self._messages.append(tool_message)
            emitter.emit(MessageStart(message=dict(tool_message)))
            emitter.emit(MessageEnd(message=dict(tool_message)))

    def _aborted_after_tools(self, signal: AbortSignal) -> TurnResult:
        """阶段 5（工具阶段被中止）：所有 tool_call 已有回执，历史成对。"""
        return TurnResult(
            text="",
            stop_reason="aborted",
            abort_reason=signal.reason or "user",
        )

    def _aborted_at_llm(
        self,
        user_message: Message,
        partial: str,
        signal: AbortSignal,
        *,
        response: ChatResponse | None,
        emitter: _EventEmitter,
        stream: _AssistantStream,
    ) -> _TurnOutcome:
        """LLM 阶段被中止时的收束：保留 partial 文本或撤回孤儿 user 消息。

        事件收束：
        - 有 partial：assistant 消息写入历史并发 message_end；
        - 无 partial：assistant 流发 message_discarded("aborted")，
          被撤回的 user 消息也补发 message_discarded("aborted")。

        Args:
            user_message: 本轮 user 消息对象。
            partial: 已收到的部分文本；为空表示模型还没产出内容。
            signal: 本轮中止信号。
            response: 中止时的终态响应（若流式调用已返回）。
            emitter: 事件发射器。
            stream: 本轮 assistant 消息的流式生命周期。

        Returns:
            本轮结束结果（_TurnOutcome）。
        """
        if partial:
            # 有部分文本：作为 assistant 消息留下，user 与 assistant 成对
            assistant_message: Message = {"role": "assistant", "content": partial}
            self._messages.append(assistant_message)
            stream.end(assistant_message, response=response)
            return _TurnOutcome(
                result=TurnResult(
                    text=partial,
                    stop_reason="aborted",
                    abort_reason=signal.reason or "user",
                ),
                message=assistant_message,
                stop_reason="aborted",
            )
        # 模型还没回答：本轮 user 消息是孤儿，撤掉它
        stream.discard("aborted")
        self._discard(user_message)
        emitter.emit(
            MessageDiscarded(message=dict(user_message), reason="aborted")
        )
        return _TurnOutcome(
            result=TurnResult(
                text="",
                stop_reason="aborted",
                abort_reason=signal.reason or "user",
            ),
            message=None,
            stop_reason="aborted",
        )

    async def _call_model(
        self,
        round_ctx: _RoundContext,
        signal: AbortSignal,
        stream: _AssistantStream,
    ) -> ChatResponse:
        """阶段 2：流式调用 LLM，并通过事件流实时发射增量文本。

        与工具执行同一套语义：LLM 调用以独立任务运行，与中止信号竞速；
        中止先到时取消在飞请求（宽限期内等它收尾），返回 stop_reason="aborted"
        的响应（content 为已收到的部分文本），由完成契约决定如何收束。

        流式增量经 stream.update() 发 message_update 事件；
        本方法不负责 assistant 流的终结（message_end / message_discarded
        由 _decide_after_llm 或 run 的异常路径收束）。

        Args:
            round_ctx: 本轮组装好的上下文（提供工具声明）。
            signal: 本轮中止信号。
            stream: 本轮 assistant 消息的流式生命周期。

        Returns:
            终态响应；中止先到时返回带已收部分文本、stop_reason="aborted" 的响应。
            普通 LLMError 原样上抛（由 run 回滚孤儿消息）。
        """
        final: ChatResponse | None = None

        async def consume() -> ChatResponse:
            nonlocal final
            async for event in self._llm.astream(
                messages=list(self._messages),
                tools=round_ctx.tools,
                tool_choice="auto",
                signal=signal,
            ):
                if isinstance(event, ChatDelta):
                    # 增量交给 stream：累积文本并发射 message_update
                    stream.update(event)
                elif isinstance(event, ChatStreamEnd):
                    final = event.response
            return final or ChatResponse(
                content=stream.text or None,
                model=self._model,
            )

        # 进入流式调用：发 assistant 占位消息的 message_start
        stream.start()
        call_task = asyncio.ensure_future(consume())
        signal_waiter = asyncio.ensure_future(signal.wait())
        try:
            done, _pending = await asyncio.wait(
                {call_task, signal_waiter},
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError:
            signal_waiter.cancel()
            await abort_task_and_wait(call_task, ABORT_GRACE_S)
            raise
        finally:
            if not signal_waiter.done():
                signal_waiter.cancel()

        if call_task in done and not signal.aborted:
            return call_task.result()
        await abort_task_and_wait(call_task, ABORT_GRACE_S)
        return ChatResponse(
            content=stream.text or None,
            model=self._model,
            stop_reason="aborted",
        )

    def _discard(self, message: Message) -> None:
        """按对象身份从历史里撤掉一条消息。

        不能按内容删：历史里可能有内容相同的两条 user 消息，
        按内容删会误伤。

        Args:
            message: 要撤掉的消息对象。
        """
        for index in range(len(self._messages) - 1, -1, -1):
            if self._messages[index] is message:
                del self._messages[index]
                return

    def _current_snapshot(self) -> ToolSnapshot:
        """取当前可见的工具快照。

        有 provider 时每轮向它要最新快照：运行中改 .env 禁用了某个 MCP Server 后，
        provider 会重建快照，被禁的工具模型就看不见了。

        Returns:
            当前可见的工具快照。
        """
        if self._snapshot_provider is None:
            return self._snapshot
        return self._snapshot_provider()

    async def _invoke(
        self,
        call: ToolCall,
        context: ExecutionContext,
        emitter: _EventEmitter,
    ) -> ToolResultMessage:
        """执行一次工具调用；按策略取得审批凭证与用户确认。

        审批/确认开始前发 approval_requested，有结果（granted / denied /
        pending）后发 approval_resolved；两者嵌套在 tool_execution_start/end 之间。

        Args:
            call: 模型发出的工具调用。
            context: 带本轮中止信号的执行上下文。
            emitter: 事件发射器。

        Returns:
            工具执行结果；未获放行时返回带 APPROVAL_REQUIRED 或
            CONFIRMATION_REQUIRED 的错误结果；本轮已中止时返回 ABORTED。
        """
        snapshot = self._current_snapshot()
        tool = snapshot.tools.get(call.name)
        signal = context.signal
        if signal is not None and signal.aborted:
            return make_aborted_result(call, signal.reason or "user")

        # 语义重试预算：同一 (工具, 参数) 反复失败时，再调一次也是同样的结果
        fingerprint = _fingerprint(call)
        if self._call_failures.get(fingerprint, 0) >= self._call_retry_budget:
            return self._budget_exceeded(call)

        if tool is not None:
            need_approval = (
                tool.policy.needs_approval
                and call.id not in context.approved_call_ids
            )
            need_confirmation = (
                tool.policy.needs_confirmation
                and call.id not in context.confirmed_call_ids
            )
            # 声明了业务预检查的工具：先跑只读预检（闸门 1-5 + 预检查），
            # 参数非法、缺权限或业务规则不通过时直接回错，不触发审批/确认交互。
            # 真正执行时 invoke 会完整重跑，预检通过不代表一定执行。
            if (need_approval or need_confirmation) and tool.precheck is not None:
                rejection = await self._runtime.preflight(snapshot, call, context)
                if rejection is not None:
                    if rejection.is_error and not self._is_aborted(rejection):
                        self._call_failures[fingerprint] = (
                            self._call_failures.get(fingerprint, 0) + 1
                        )
                    return rejection
            if need_approval or need_confirmation:
                # 预检通过（或无预检）后才进入审批/确认交互：
                # 先宣告请求，再等结果，并根据结果发 approval_resolved
                channels: list[Literal["approval", "confirmation"]] = []
                if need_approval:
                    channels.append("approval")
                if need_confirmation:
                    channels.append("confirmation")
                emitter.emit(
                    ApprovalRequested(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        args=dict(call.arguments),
                        channels=tuple(channels),
                        risk=tool.policy.risk,
                        effect=tool.policy.effect,
                    )
                )
                try:
                    granted = self._grant(call, tool, need_approval, need_confirmation)
                except ApprovalPending:
                    emitter.emit(
                        ApprovalResolved(
                            tool_call_id=call.id,
                            tool_name=call.name,
                            outcome="pending",
                        )
                    )
                    # 异步审批：请求已落库等待决定；不计入同参重调预算
                    return self._pending(call)
                except BaseException:
                    # 审批方抛异常等中断：按未放行收口事件后原样上抛
                    emitter.emit(
                        ApprovalResolved(
                            tool_call_id=call.id,
                            tool_name=call.name,
                            outcome="denied",
                        )
                    )
                    raise
                if not granted:
                    emitter.emit(
                        ApprovalResolved(
                            tool_call_id=call.id,
                            tool_name=call.name,
                            outcome="denied",
                        )
                    )
                    return self._denied(call, need_approval)
                emitter.emit(
                    ApprovalResolved(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        outcome="granted",
                    )
                )
                # 放行只对这一次调用生效
                if need_approval:
                    context = replace(
                        context,
                        approved_call_ids=context.approved_call_ids | {call.id},
                    )
                if need_confirmation:
                    context = replace(
                        context,
                        confirmed_call_ids=context.confirmed_call_ids | {call.id},
                    )

        result = await self._runtime.invoke(snapshot, call, context)
        if result.is_error and not self._is_aborted(result):
            # ABORTED 是用户中断而不是工具失败，不计入同参重调预算
            self._call_failures[fingerprint] = (
                self._call_failures.get(fingerprint, 0) + 1
            )
        return result

    @staticmethod
    def _is_aborted(result: ToolResultMessage) -> bool:
        """结果是否为本轮中止产生的 ABORTED。"""
        return result.error is not None and result.error.code == "ABORTED"

    def _budget_exceeded(self, call: ToolCall) -> ToolResultMessage:
        """同参重调预算用尽：不再执行，直接告诉模型别再试了。

        Args:
            call: 模型发出的工具调用。

        Returns:
            带 RETRY_BUDGET_EXCEEDED 的错误结果。
        """
        message = (
            f"同一调用已失败 {self._call_retry_budget} 次，不再重复执行：{call.name}。"
            "请换一种问法或直接给出结论。"
        )
        return ToolResultMessage(
            tool_call_id=call.id,
            tool_name=call.name,
            content=json.dumps(
                {"code": "RETRY_BUDGET_EXCEEDED", "message": message},
                ensure_ascii=False,
            ),
            is_error=True,
            error=ToolError(code="RETRY_BUDGET_EXCEEDED", message=message),
        )

    def _grant(
        self,
        call: ToolCall,
        tool: ToolDefinition,
        need_approval: bool,
        need_confirmation: bool,
    ) -> bool:
        """向审批方与用户取得放行。

        审批与确认是两条独立通道：
        - 两者是同一个交互 gate（同步 CLI）时，一次点头同时满足两条通道；
        - 两者是不同对象（例如异步审批器 + 用户确认）时，必须各自通过，
          不允许审批顶替确认；
        - 只提供了一方回调（未提供另一方）时，由该回调作为单一 gate 同时满足。

        Args:
            call: 模型发出的工具调用。
            tool: 工具定义。
            need_approval: 是否需要审批凭证。
            need_confirmation: 是否需要用户确认。

        Returns:
            True 表示放行。
        """
        if need_approval and need_confirmation:
            if self._approver is not None and self._confirmer is not None:
                if self._approver is self._confirmer:
                    return bool(self._approver(call, tool))
                return bool(self._approver(call, tool)) and bool(
                    self._confirmer(call, tool)
                )
            gate = self._approver or self._confirmer
            return gate is not None and bool(gate(call, tool))
        if need_approval:
            return self._approver is not None and bool(self._approver(call, tool))
        if need_confirmation:
            return self._confirmer is not None and bool(self._confirmer(call, tool))
        return True

    def _pending(self, call: ToolCall) -> ToolResultMessage:
        """构造"审批等待中"的工具结果（异步审批场景）。"""
        message = (
            f"操作已提交审批，等待决定后重试；本次不执行：{call.name}。"
        )
        return ToolResultMessage(
            tool_call_id=call.id,
            tool_name=call.name,
            content=json.dumps(
                {
                    "code": "APPROVAL_PENDING",
                    "message": message,
                    "retry_scope": "after_recovery",
                },
                ensure_ascii=False,
            ),
            is_error=True,
            error=ToolError(
                code="APPROVAL_PENDING",
                message=message,
                retry_scope="after_recovery",
            ),
        )

    def _denied(self, call: ToolCall, need_approval: bool) -> ToolResultMessage:
        """构造"未获放行"的工具结果，让模型知道自己该改口。"""
        if need_approval:
            code = "APPROVAL_REQUIRED"
            message = "操作未获审批凭证，已取消执行"
        else:
            code = "CONFIRMATION_REQUIRED"
            message = "操作未获用户确认，已取消执行"
        return ToolResultMessage(
            tool_call_id=call.id,
            tool_name=call.name,
            content=json.dumps(
                {"code": code, "message": message},
                ensure_ascii=False,
            ),
            is_error=True,
            error=ToolError(code=code, message=message),
        )