"""Agent 主循环内核：消息历史、轮次编排、事件闭合与停止判定。

一轮对话的形状：
    LLM -> (纯文本 | tool_calls) -> 执行工具 -> 回填 tool 消息 -> 继续下一轮

职责边界（纯内核，不含业务）：
- 本模块只负责"把轮次跑起来"：维护消息历史、驱动 LLM 与工具、保证事件闭合、
  判定循环如何停止；
- 不内置 system prompt：需要时由装配层通过 AgentLoopOptions(system_prompt=...)
  显式传入（默认 prompt 见 agent/prompts.py，由 main.py 选取）；
- 不设最大轮次：轮次上限等"什么时候该停"的决策通过 options.finish_turn 钩子
  交给可插拔护栏（见 agent/guard.py 的 LoopGuard / MaxRoundsGuard）；
- 不直接拼对外结果：原始停止事实（LoopResult）经 options.finalize 钩子映射为
  对外 RunOutcome（默认严格映射见 guard.finalize_outcome）。

完成契约（严格模式：自然停不算完成）：
- stop / tool_use：LLM 正常终态；无工具调用即自然停（stop_kind="natural"，
  对外 status="completed" / code="NATURAL_STOP" / completed=False）；
- 工具批次整批都是成功执行的 terminal 工具（如 finish_task）：显式完成声明
  （stop_kind="tool_terminate"，completed=True，携带 artifact）；
- length / error：非正常终态，不执行其中可能不完整的 tool_calls，只保留已产出
  文本（stop_kind="length"/"error"，对外 failed）；
- aborted：主动中止（stop_kind="aborted"，对外 aborted）；
- finish_turn 护栏裁决 action="end"：被护栏叫停（stop_kind="policy_stop"）；
- 护栏（finish_turn / finalize）抛异常：fail-closed（stop_kind="guard_error"
  或直接返回 failed / GUARD_ERROR，RunOutcome.text 保留已产出的文本）。

多轮对话：循环内部维护消息历史，上一轮的 user / assistant / tool 消息会带到下一轮，
否则用户追问时模型已经忘了上一轮查到的信息。

审批与确认：按 ToolPolicy 判定。需要审批凭证的工具必须先拿到一次性审批凭证，
需要用户确认的工具必须先得到用户点头；没拿到就把拒绝结果当成一条 tool
消息回填给模型，让它自己改口（实现见 agent/tool_dispatch.py）。

失败处理：LLM 调用失败时撤掉本轮刚追加的 user 消息——它没被回答，
留在历史里会变成孤儿消息，跟着下一轮一起发给模型。

语义重试预算：模型可能原样重调同一个工具（同一工具 + 同一参数）。
这类重调不占轮次额度也没有退避，靠指纹计数封顶（实现见 agent/tool_dispatch.py）。

流式输出：每轮 LLM 调用走 ``LLMProvider.astream()``，增量文本经
``run(on_event=...)`` 以 message_update 事件实时流出（见 agent/events.py）；
循环后续逻辑（工具轮、历史回填、中止收束）与非流式完全一致——终态
``response`` 仍是完整 ChatResponse，工具调用从中解析
（实现见 agent/model_step.py）。

主动中止：每轮 run() 创建一个 AbortController，把只读 AbortSignal 放进
ExecutionContext.signal 并传给 LLM 调用，外部可调用 abort()（线程安全：
UI 取消按钮 / Ctrl+C 信号处理器）触发。中止后：
- 在飞的工具调用由 runtime 中止 handler，及时返回 ABORTED；
- 尚未执行的 tool_call 也会补一条 ABORTED 回执，保持 assistant tool_calls 成对；
- 正在等待的 LLM 调用被中止，若模型已经给出部分文本则保留为 assistant 消息，
  否则撤掉本轮 user 消息；
- ABORTED 不计入同参重调预算；
- 本轮以 RunOutcome(status="aborted", code="ABORTED") 结束，历史保持成对，
  下一轮可以继续。

事件：每次 run() 通过 on_event 同步发射 AgentEvent 流（见 agent/events.py），
覆盖 agent / turn / message / tool_execution 生命周期与审批/确认点，
是调用方观测运行过程的唯一订阅入口。订阅器异常只记日志，不影响主循环。
本次 run() 返回的 RunOutcome 与 ``AgentEnd.outcome`` 是同一个对象。

拆分结构（loop.py 只保留编排内核）：
- agent/emitter.py：EventEmitter 事件安全分发；
- agent/assistant_stream.py：AssistantStream 流式消息生命周期；
- agent/model_step.py：call_model / decide_after_llm / aborted_turn_exit；
- agent/options.py：AgentLoopOptions 可选装配项；
- agent/tool_dispatch.py：ToolDispatcher / write_tool_results；
- agent/guard.py：GuardPolicy / MaxRoundsGuard / LoopGuard / finalize_outcome；
- agent/progress.py：ProgressGuard 无进展（死循环）护栏；
- agent/prompts.py：内置 system prompt 常量。

约束：本模块只依赖 llm.contracts 的 LLMProvider 协议，
不直接依赖具体 provider，也不碰 MCP。
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, Literal

from ..abort import AbortController, AbortSignal
from ..llm.contracts import LLMProvider, LLMStopReason, Message
from ..llm.errors import LLMError
from ..runtime.contracts import ExecutionContext, ToolCall, ToolResultMessage
from ..runtime.executor import ToolRuntime
from ..runtime.registry import ToolSnapshot
from .assistant_stream import AssistantStream
from .contracts import (
    CODE_ABORTED,
    CODE_GUARD_ERROR,
    CODE_INTERNAL_ERROR,
    CODE_LLM_ERROR,
    LoopResult,
    RunOutcome,
    ToolTermination,
    TurnReport,
)
from .emitter import EventEmitter
from .events import (
    AgentEnd,
    AgentEvent,
    AgentStart,
    MessageDiscarded,
    MessageEnd,
    MessageStart,
    TurnEnd,
    TurnStart,
)
from .guard import finalize_outcome
from .model_step import (
    RoundContext,
    ToolBatch,
    TurnExit,
    aborted_turn_exit,
    call_model,
    decide_after_llm,
    discard_message,
)
from .options import AgentLoopOptions
from .tool_dispatch import ToolDispatcher, write_tool_results

logger = logging.getLogger(__name__)


def _parse_payload(content: str) -> dict[str, Any] | None:
    """把工具结果 content 解析成 JSON 对象；解析失败或非对象返回 None。

    terminal 工具的完成声明要求回执是 JSON 对象（含 message / artifact），
    纯文本或非法 JSON 不算有效声明。

    Args:
        content: 工具结果的 content 字符串。

    Returns:
        JSON 对象；解析失败或顶层不是 dict 时为 None。
    """
    try:
        payload = json.loads(content)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def detect_termination(
    snapshot: ToolSnapshot,
    calls: Sequence[ToolCall],
    results: Sequence[ToolResultMessage],
    *,
    invalid: Sequence[dict[str, Any]] = (),
) -> ToolTermination | None:
    """判定一轮工具批次是否构成"显式完成声明"（terminal 工具成功执行）。

    只有"整批"都满足以下条件才终止：
    - 没有参数非法的调用（invalid 为空）；
    - 每个调用都对应一个成功执行的结果（is_error=False）；
    - 每个调用对应的工具都在本轮快照里且 ``terminal=True``；
    - 每个结果的 content 都是合法 JSON 对象。

    混批（terminal + 非 terminal）、失败/被闸门拒绝的 terminal 调用、
    非法回执都不算完成，返回 None 继续走默认调度。
    同一批有多个成功 terminal 时取最后一条作为最终声明。

    Args:
        snapshot: 本轮工具快照（与模型本轮看到的工具声明一致）。
        calls: 解析成功的工具调用批次。
        results: 与 calls 一一对应的工具结果。
        invalid: 参数非法调用的回执列表；非空即不构成完成声明。

    Returns:
        完成声明；不满足条件时为 None。
    """
    if not calls or invalid or len(calls) != len(results):
        return None
    termination: ToolTermination | None = None
    for call, result in zip(calls, results, strict=True):
        tool = snapshot.tools.get(call.name)
        if tool is None or not tool.terminal:
            return None
        if result.is_error:
            return None
        payload = _parse_payload(result.content)
        if payload is None:
            return None
        raw_artifact = payload.get("artifact")
        termination = ToolTermination(
            tool_call_id=call.id,
            tool_name=call.name,
            message=str(payload.get("message") or ""),
            # artifact 只接受 JSON 对象；其它形状（列表/字符串等）视为无交付物
            artifact=raw_artifact if isinstance(raw_artifact, dict) else None,
        )
    return termination


class AgentLoop:
    """带工具调用能力的对话循环（纯内核 + 可插拔护栏钩子）。"""

    def __init__(
        self,
        llm: LLMProvider,
        snapshot: ToolSnapshot,
        runtime: ToolRuntime,
        context: ExecutionContext,
        *,
        options: AgentLoopOptions | None = None,
    ) -> None:
        """初始化循环。

        Args:
            llm: 模型访问端口，需实现 llm.contracts.LLMProvider 协议
                （async astream() 等）。
            snapshot: 本次对话可见的工具快照。
            runtime: 工具运行时，负责八道闸门与执行。
            context: 执行上下文（用户、租户、权限）。
            options: 循环可选装配项（模型名、system 提示词、审批/确认回调、
                配额账本、护栏钩子等）；为 None 时全用默认值
                （无提示词、不设护栏、不做配额）。

        Raises:
            ValueError: 既没有显式传 options.model，客户端也没有 model 属性。
        """
        opts = options or AgentLoopOptions()
        self._llm = llm
        self._snapshot = snapshot
        self._snapshot_provider = opts.snapshot_provider
        self._runtime = runtime
        self._context = context
        self._system_prompt = opts.system_prompt
        self._quota = opts.quota
        self._finish_turn = opts.finish_turn
        self._finalize_hook = opts.finalize
        self._messages: list[Message] = []
        # 工具分发器：封装同参重试计数、审批/确认双通道与 runtime 调用
        self._dispatcher = ToolDispatcher(
            runtime,
            approver=opts.approver,
            confirmer=opts.confirmer,
            call_retry_budget=opts.call_retry_budget,
        )
        # 当前进行中的轮次中止控制器（供跨线程 abort() 触发）
        self._active_controller: AbortController | None = None

        resolved_model = opts.model or getattr(llm, "model", None)
        if not resolved_model:
            raise ValueError(
                "AgentLoop 需要模型名：请显式传入 options.model，"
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
        self._dispatcher.reset()
        if self._quota is not None:
            self._quota.reset_session()

    @property
    def messages(self) -> list[Message]:
        """当前会话的消息历史（副本）。"""
        return list(self._messages)

    def abort(self, reason: str = "user") -> bool:
        """请求中止正在进行的轮次（线程安全：可在 UI 线程/信号处理器调用）。

        Args:
            reason: 中止原因，会写进 ABORTED 回执与 RunOutcome.abort_reason；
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
    ) -> RunOutcome:
        """跑一轮带工具的对话，返回本轮结果。

        循环体按五个阶段组织：
        1. 组装当前 Context（最新快照 + 工具声明 + 带中止信号的执行上下文）；
        2. 调用模型（流式，增量以 message_update 事件流出）；
        3. 分发 Tool Call（含审批/确认/预检/重试预算）；
        4. 写回 Tool Result（保持 tool_call 与回执一一配对）；
        5. 停止控制（terminal 判定、护栏钩子 finish_turn、取消信号、完成契约）。

        停止优先级：aborted > 非正常终态（length / error）> terminal 终止 >
        finish_turn 护栏叫停 > 默认调度继续下一轮。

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
        本轮以 RunOutcome(status="aborted") 结束（不是异常故障），
        已产生的部分结果保留。

        Args:
            user_prompt: 用户输入。
            on_event: 事件订阅器，同步回调；为 None 时不发射事件。
                订阅器抛异常只记日志，不影响主循环。

        Returns:
            RunOutcome：经 finalize（默认严格模式）映射后的对外结果。
            - 自然停：status="completed"、code="NATURAL_STOP"、completed=False；
            - terminal 工具完成：status="completed"、code="TASK_COMPLETED"、completed=True；
            - 护栏叫停：status="stopped"（裁决 completed=True 时 completed）；
            - 截断 / LLM 异常 / 护栏异常：status="failed"；
            - 中止：status="aborted"。
            text 保留模型最终文本（中止/截断/异常时尽可能保留部分文本）。

        Raises:
            LLMError: 模型调用失败（且不是本轮中止导致的），本轮 user 消息已撤回。
            其它未预期异常原样上抛（事件已闭合，AgentEnd.outcome 记录失败原因）。
        """
        emitter = EventEmitter(on_event)
        emitter.emit(AgentStart())

        user_message: Message | None = None
        # 正常收束（含护栏叫停、中止收束）时对外返回的 RunOutcome；
        # 与 finally 里 AgentEnd.outcome 是同一个对象
        outcome: RunOutcome | None = None
        # 异常路径（LLMError / 取消 / 未预期异常）上抛前记录的失败结果
        failure_outcome: RunOutcome | None = None
        error_text: str | None = None
        # 当前进行中的内部轮次编号（0 表示尚未进入 turn_start）
        current_round = 0
        # 当前是否有一个已发 turn_start 但尚未发 turn_end 的轮次
        turn_open = False
        # 当前轮正在流式输出的 assistant 消息（用于异常/中止路径收束）
        current_stream: AssistantStream | None = None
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

                # 不设轮次上限：轮次护栏由 finish_turn 钩子注入
                round_no = 0
                while True:
                    round_no += 1
                    current_round = round_no
                    emitter.emit(TurnStart(round_no=round_no))
                    turn_open = True

                    # 阶段 1：组装当前 Context（每轮取最新快照，保证被禁工具不可见）
                    round_ctx = self._assemble_round(signal)

                    # 阶段 2：调用模型（流式；增量经 message_update 事件流出）
                    stream = AssistantStream(emitter)
                    current_stream = stream
                    response = await call_model(
                        self._llm,
                        model=self._model,
                        messages=self._messages,
                        round_ctx=round_ctx,
                        signal=signal,
                        stream=stream,
                    )

                    # 阶段 5（LLM 响应侧）：中止优先；否则按完成契约判断结束还是继续
                    decision = decide_after_llm(
                        response,
                        round_no=round_no,
                        signal=signal,
                        user_message=user_message,
                        messages=self._messages,
                        stream=stream,
                        emitter=emitter,
                    )
                    current_stream = None
                    if isinstance(decision, TurnExit):
                        # 自然停 / 中止 / 截断 / 异常：本轮直接收束
                        close_turn(decision.message, stop_reason=decision.stop_reason)
                        outcome = self._finalize(decision.result)
                        return outcome

                    # 阶段 3：分发 Tool Call
                    results = await self._dispatcher.dispatch(
                        decision.calls, round_ctx.snapshot, round_ctx.context, emitter
                    )

                    # 阶段 4：写回 Tool Result
                    write_tool_results(
                        self._messages, decision.invalid, results, emitter
                    )

                    # 阶段 5（工具阶段后）：中止已落成对回执，安全结束本轮
                    if signal.aborted:
                        close_turn(
                            decision.assistant_message,
                            results,
                            stop_reason="aborted",
                        )
                        outcome = self._finalize(
                            LoopResult(
                                stop_kind="aborted",
                                rounds_used=round_no,
                                text="",
                                abort_reason=signal.reason or "user",
                            )
                        )
                        return outcome

                    # 阶段 5（terminal 判定）：整批都是成功执行的 terminal 工具
                    # 才构成显式完成声明，立即终止，不再进入护栏或下一轮
                    termination = detect_termination(
                        round_ctx.snapshot,
                        decision.calls,
                        results,
                        invalid=decision.invalid,
                    )
                    close_turn(
                        decision.assistant_message,
                        results,
                        stop_reason=decision.stop_reason,
                    )
                    if termination is not None:
                        outcome = self._finalize(
                            LoopResult(
                                stop_kind="tool_terminate",
                                rounds_used=round_no,
                                text=self._termination_text(decision, termination),
                                termination=termination,
                            )
                        )
                        return outcome

                    # 阶段 5（护栏钩子）：默认调度将进入下一轮前询问护栏。
                    # 护栏抛异常按 fail-closed 收束，不再继续下一轮。
                    if self._finish_turn is not None:
                        report = TurnReport(
                            round_no=round_no,
                            will_continue=True,
                            tool_calls=decision.calls,
                            assistant_message=decision.assistant_message,
                            tool_results=tuple(results),
                        )
                        try:
                            verdict = self._finish_turn(report)
                        except Exception as exc:
                            # fail-closed：护栏坏了宁可停下，也不放行继续消耗
                            logger.exception(
                                "finish_turn guard failed at round %d", round_no
                            )
                            outcome = self._finalize(
                                LoopResult(
                                    stop_kind="guard_error",
                                    rounds_used=round_no,
                                    text="",
                                    error=str(exc) or type(exc).__name__,
                                )
                            )
                            return outcome
                        if verdict is not None and verdict.action == "end":
                            outcome = self._finalize(
                                LoopResult(
                                    stop_kind="policy_stop",
                                    rounds_used=round_no,
                                    text="",
                                    verdict=verdict,
                                )
                            )
                            return outcome
                    # 护栏放行（或未装配护栏）：默认调度继续下一轮
            except LLMError as exc:
                if signal is not None and signal.aborted and user_message is not None:
                    # 中止导致在飞 LLM 调用失败（连接被断等）：按中止收束，
                    # 不把用户主动中止报成故障
                    exit_ = aborted_turn_exit(
                        round_no=current_round,
                        user_message=user_message,
                        partial="",
                        signal=signal,
                        response=None,
                        messages=self._messages,
                        emitter=emitter,
                        stream=current_stream or AssistantStream(emitter),
                    )
                    current_stream = None
                    close_turn(exit_.message, stop_reason=exit_.stop_reason)
                    outcome = self._finalize(exit_.result)
                    return outcome
                # 本轮 user 消息没被回答，撤掉它：
                # 留在历史里会变成孤儿消息，跟着下一轮一起发给模型。
                if current_stream is not None:
                    current_stream.discard("llm_error")
                    current_stream = None
                if user_message is not None:
                    discard_message(self._messages, user_message)
                    emitter.emit(
                        MessageDiscarded(
                            message=dict(user_message), reason="llm_error"
                        )
                    )
                error_text = str(exc)
                close_turn(stop_reason="error", error=error_text)
                failure_outcome = RunOutcome(
                    status="failed",
                    code=CODE_LLM_ERROR,
                    message=error_text,
                    text="",
                )
                raise
            except asyncio.CancelledError:
                # 外层任务被取消：收束在飞的 assistant 流与当前轮次后原样上抛
                if current_stream is not None:
                    current_stream.discard("aborted")
                    current_stream = None
                error_text = "cancelled"
                close_turn(stop_reason="aborted")
                failure_outcome = RunOutcome(
                    status="aborted",
                    code=CODE_ABORTED,
                    message="本轮已中止（cancelled）",
                    text="",
                    abort_reason="cancelled",
                )
                raise
            except Exception as exc:
                # 其它未预期异常：收束在飞流与当前轮次，记录错误后原样上抛
                if current_stream is not None:
                    current_stream.discard("llm_error")
                    current_stream = None
                error_text = str(exc) or type(exc).__name__
                close_turn(stop_reason="error", error=error_text)
                failure_outcome = RunOutcome(
                    status="failed",
                    code=CODE_INTERNAL_ERROR,
                    message=error_text,
                    text="",
                )
                raise
            finally:
                self._active_controller = None
        finally:
            # 无论正常返回、中止还是异常，都闭合一次 agent_end；
            # outcome 与 run() 的返回值是同一个对象（异常路径为失败描述）
            snapshot_messages = tuple(dict(m) for m in self._messages)
            end_outcome = outcome or failure_outcome or RunOutcome(
                status="failed",
                code=CODE_INTERNAL_ERROR,
                message=error_text or "unknown",
                text="",
            )
            emitter.emit(
                AgentEnd(
                    messages=snapshot_messages,
                    outcome=end_outcome,
                )
            )

    def _finalize(self, result: LoopResult) -> RunOutcome:
        """把内核原始停止事实映射为对外 RunOutcome（fail-closed 兜底）。

        Args:
            result: loop 内核给出的原始停止事实。

        Returns:
            finalize 钩子的映射结果；钩子未装配时用严格映射 finalize_outcome。
            钩子抛异常时 fail-closed 返回 failed / GUARD_ERROR，
            并保留 result.text（不让护栏故障吞掉已产出的文本）。
        """
        hook = self._finalize_hook or finalize_outcome
        try:
            return hook(result)
        except Exception as exc:
            logger.exception("finalize guard failed stop_kind=%s", result.stop_kind)
            return RunOutcome(
                status="failed",
                code=CODE_GUARD_ERROR,
                message=str(exc) or type(exc).__name__,
                text=result.text,
            )

    @staticmethod
    def _termination_text(decision: ToolBatch, termination: ToolTermination) -> str:
        """terminal 终止轮次的展示文本：优先 assistant 文本，否则取完成声明。

        Args:
            decision: 本轮工具批次（含已写入历史的 assistant 消息）。
            termination: terminal 工具提交的完成声明。

        Returns:
            最终展示文本。
        """
        content = decision.assistant_message.get("content")
        if isinstance(content, str) and content.strip():
            return content
        return termination.message

    def _open_turn(self, user_prompt: str, emitter: EventEmitter) -> Message:
        """准备新一轮对话的消息历史：按需注入 system 消息并追加 user 消息。

        system 消息是会话初始化注入（仅首次且装配了 system_prompt 时），
        不单独发 message 事件，只出现在 agent_end.messages 快照里；
        user 消息成对发 message_start / message_end。

        Args:
            user_prompt: 用户输入。
            emitter: 事件发射器。

        Returns:
            本轮追加的 user 消息对象（失败/中止时可据此撤回）。
        """
        if not self._messages and self._system_prompt:
            self._messages.append(
                {"role": "system", "content": self._system_prompt}
            )
        user_message: Message = {"role": "user", "content": user_prompt}
        self._messages.append(user_message)
        # user 消息非流式：成对发 message_start / message_end
        emitter.emit(MessageStart(message=dict(user_message)))
        emitter.emit(MessageEnd(message=dict(user_message)))
        return user_message

    def _assemble_round(self, signal: AbortSignal) -> RoundContext:
        """阶段 1：组装本轮推理的上下文。

        每轮都取最新快照：运行中被禁用的工具要能从模型可见范围里消失；
        执行上下文在此基础上注入本轮中止信号。

        Args:
            signal: 本轮中止信号。

        Returns:
            包含最新快照、工具声明与执行上下文的上下文对象。
        """
        snapshot = self._current_snapshot()
        return RoundContext(
            snapshot=snapshot,
            tools=snapshot.provider_tools(),
            context=replace(self._context, signal=signal),
        )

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
