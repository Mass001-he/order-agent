"""模型调用阶段（阶段 2）与 LLM 响应侧的完成契约（阶段 5）。

从 agent/loop.py 拆出：
- call_model：流式调用 LLM 并与中止信号竞速；
- decide_after_llm：按响应 stop_reason 决定自然停 / 非正常终态 / 继续分发工具；
- aborted_turn_exit：LLM 阶段中止时的收束（保留 partial 或撤回孤儿 user 消息）；
- emit_invalid_tool_calls：参数解析失败调用（RawToolResult 回执）的事件；
- discard_message：按对象身份从历史撤销一条消息。

约束：不依赖 agent.loop，避免循环依赖。
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from ..abort import ABORT_GRACE_S, AbortSignal, abort_task_and_wait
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
from ..runtime.contracts import ExecutionContext, ToolCall
from ..runtime.registry import ToolSnapshot
from ..runtime.results import RawToolResult
from .assistant_stream import AssistantStream
from .contracts import LoopResult, StopKind
from .emitter import EventEmitter
from .events import MessageDiscarded, ToolCallInvalid
from .tool_call_adapter import parse_tool_calls

# LLM 正常终态：stop（正常结束）与 tool_use（要求调用工具）；
# 其余非 aborted 终态（length / error）由完成契约按非正常结束处理。
NORMAL_LLM_STOP_REASONS = frozenset({"stop", "tool_use"})


@dataclass(frozen=True)
class RoundContext:
    """一轮推理前组装好的上下文：最新快照、工具声明与执行上下文。

    Attributes:
        snapshot: 本轮可见的工具快照。
        tools: 本轮给模型的工具声明（provider 格式）。
        context: 带中止信号/轮次编号的执行上下文。
        plan_context: 本轮动态计划进度卡（功能点：planning）；非空时
            由 call_model 临时拼进 system 前缀，不写入历史消息。
    """

    snapshot: ToolSnapshot
    tools: list[dict[str, Any]]
    context: ExecutionContext
    plan_context: str | None = None


@dataclass(frozen=True)
class ToolBatch:
    """正常终态的模型响应中解析出的工具调用批次。

    带上已写入历史的 assistant 消息与 LLM 结束原因，供工具阶段结束后
    统一发 turn_end（message / tool_results / stop_reason）。
    """

    calls: tuple[ToolCall, ...]
    invalid: tuple[RawToolResult, ...]
    assistant_message: Message
    stop_reason: LLMStopReason


@dataclass(frozen=True)
class TurnExit:
    """一轮推理的终态（不再分发工具，run() 直接收束）。

    Attributes:
        result: 写给 finalize 的原始停止事实（LoopResult）。
        message: 本轮写入历史的 assistant 消息；未产出（中止且无部分文本）时为 None。
        stop_reason: 本轮 LLM 结束原因（aborted / length / error / stop）。
    """

    result: LoopResult
    message: Message | None
    stop_reason: LLMStopReason


# 计划进度卡拼接到 system 前缀时的固定分隔头
PLAN_CONTEXT_HEADER = "\n\n[当前计划状态]\n"


def with_plan_context(
    messages: Sequence[Message],
    plan_context: str | None,
) -> list[Message]:
    """把本轮计划进度卡临时拼进请求的 system 前缀（不修改历史 messages）。

    功能点（planning）：计划状态每轮刷新但不污染对话历史（tool_call 与
    回执配对、上下文压缩都作用于原 messages）。

    Args:
        messages: 当前对话历史（只读）。
        plan_context: 本轮进度卡文本；None/空串时原样返回副本。

    Returns:
        带进度卡的新消息列表（第一条 system 消息追加进度卡；没有 system 消息时在最前插入一条）。
    """
    # 步骤 1：无进度卡（None/空串）——直接返回浅拷贝，不触碰原列表
    if not plan_context:
        return list(messages)
    # 步骤 2：给进度卡套上固定分隔头（"\n\n[当前计划状态]\n"），
    # 让模型能把动态进度卡和原有 system 提示词区分开
    block = PLAN_CONTEXT_HEADER + plan_context
    # 步骤 3：新建列表承载注入结果，遍历原历史只读不改
    injected: list[Message] = []
    # 标记是否已找到并改写第一条 system 消息
    replaced = False
    for message in messages:
        if not replaced and message.get("role") == "system":
            # 第一条 system：用 {**message, ...} 生成新 dict（浅拷贝）
            # 在原 content 末尾追加进度卡，不污染原消息对象
            content = message.get("content")
            # content 可能为 None 或非字符串，兜底按空串处理
            base = content if isinstance(content, str) else ""
            injected.append({**message, "content": base + block})
            replaced = True
        else:
            # 其余消息（含后续 system）原样保留引用
            injected.append(message)
    if not replaced:
        # 步骤 4：历史里没有 system 消息，在最前插入一条承载进度卡。
        # 整条 system 都是进度卡，无需再套 PLAN_CONTEXT_HEADER 分隔头
        injected.insert(0, {"role": "system", "content": plan_context})
    return injected


def discard_message(messages: list[Message], message: Message) -> None:
    """按对象身份从历史里撤掉一条消息。

    不能按内容删：历史里可能有内容相同的两条 user 消息，
    按内容删会误伤。

    Args:
        messages: 对话历史（原地修改）。
        message: 要撤掉的消息对象。
    """
    for index in range(len(messages) - 1, -1, -1):
        if messages[index] is message:
            del messages[index]
            return


def emit_invalid_tool_calls(
    requests: Sequence[ToolCallRequest],
    receipts: Sequence[RawToolResult],
    emitter: EventEmitter,
) -> None:
    """为参数解析失败的工具调用发射 tool_call_invalid 事件。

    功能点：参数解析失败现在产出 RawToolResult（INVALID_ARGUMENT），
    事件直接从结构化结果里取 tool_call_id / 工具名 / 错误消息，
    不再解析字符串 JSON（后续治理由 ResultGovernor 统一完成）。

    Args:
        requests: 模型原始请求的工具调用列表（兜底还原工具名）。
        receipts: 解析失败对应的原始结果列表。
        emitter: 事件发射器。
    """
    tool_names = {request.id: request.name for request in requests}
    for receipt in receipts:
        message = receipt.error.message if receipt.error is not None else ""
        emitter.emit(
            ToolCallInvalid(
                tool_call_id=receipt.tool_call_id,
                tool_name=receipt.tool_name
                or tool_names.get(receipt.tool_call_id, ""),
                message=message,
            )
        )


def aborted_turn_exit(
    *,
    round_no: int,
    user_message: Message,
    partial: str,
    signal: AbortSignal,
    response: ChatResponse | None,
    messages: list[Message],
    emitter: EventEmitter,
    stream: AssistantStream,
) -> TurnExit:
    """LLM 阶段被中止时的收束：保留 partial 文本或撤回孤儿 user 消息。

    事件收束：
    - 有 partial：assistant 消息写入历史并发 message_end；
    - 无 partial：assistant 流发 message_discarded("aborted")，
      被撤回的 user 消息也补发 message_discarded("aborted")。

    Args:
        round_no: 当前轮次编号。
        user_message: 本轮 user 消息对象。
        partial: 已收到的部分文本；为空表示模型还没产出内容。
        signal: 本轮中止信号。
        response: 中止时的终态响应（若流式调用已返回）。
        messages: 对话历史（原地修改）。
        emitter: 事件发射器。
        stream: 本轮 assistant 消息的流式生命周期。

    Returns:
        本轮结束的 TurnExit（stop_kind="aborted"）。
    """
    reason = signal.reason or "user"
    if partial:
        # 有部分文本：作为 assistant 消息留下，user 与 assistant 成对
        assistant_message: Message = {"role": "assistant", "content": partial}
        messages.append(assistant_message)
        stream.end(assistant_message, response=response)
        return TurnExit(
            result=LoopResult(
                stop_kind="aborted",
                rounds_used=round_no,
                text=partial,
                abort_reason=reason,
            ),
            message=assistant_message,
            stop_reason="aborted",
        )
    # 模型还没回答：本轮 user 消息是孤儿，撤掉它
    stream.discard("aborted")
    discard_message(messages, user_message)
    emitter.emit(
        MessageDiscarded(message=dict(user_message), reason="aborted")
    )
    return TurnExit(
        result=LoopResult(
            stop_kind="aborted",
            rounds_used=round_no,
            text="",
            abort_reason=reason,
        ),
        message=None,
        stop_reason="aborted",
    )


def decide_after_llm(
    response: ChatResponse,
    *,
    round_no: int,
    signal: AbortSignal,
    user_message: Message,
    messages: list[Message],
    stream: AssistantStream,
    emitter: EventEmitter,
) -> TurnExit | ToolBatch:
    """阶段 5（完成契约）：按 LLM 的 stop_reason 决定结束方式或继续。

    - 中止优先：信号触发或响应 stop_reason="aborted"，收束 partial 文本；
    - 非正常终态（length / error）：不执行其中可能不完整的 tool_calls，
      只把已产出的文本写回 assistant 消息，并以对应 stop_kind 结束本轮；
    - 正常终态（stop / tool_use）：写回完整 assistant 消息；无工具调用
      即自然停（stop_kind="natural"，严格模式下不算完成），有工具调用则
      返回批次交给分发阶段继续下一轮。

    三种出口都会收束本轮 assistant 流（message_end 或 message_discarded）。

    Args:
        response: 本轮模型的终态响应。
        round_no: 当前轮次编号。
        signal: 本轮中止信号。
        user_message: 本轮 user 消息（中止且无部分文本时撤回用）。
        messages: 对话历史（原地修改）。
        stream: 本轮 assistant 消息的流式生命周期。
        emitter: 事件发射器。

    Returns:
        已结束本轮的 TurnExit，或继续执行工具调用的 ToolBatch。
    """
    # 中止优先：竞速中响应先完成但信号同时已触发时，
    # 仍按中止收束本轮，不继续跑工具
    if signal.aborted or response.stop_reason == "aborted":
        return aborted_turn_exit(
            round_no=round_no,
            user_message=user_message,
            partial=response.content or stream.text or "",
            signal=signal,
            response=response,
            messages=messages,
            emitter=emitter,
            stream=stream,
        )

    if response.stop_reason not in NORMAL_LLM_STOP_REASONS:
        # 非正常终态：tool_calls 可能被截断或来自断流，不执行也不留在历史里
        committed = to_assistant_message(replace(response, tool_calls=()))
        messages.append(committed)
        stream.end(committed, response=response)
        stop_kind: StopKind = (
            "length" if response.stop_reason == "length" else "error"
        )
        return TurnExit(
            result=LoopResult(
                stop_kind=stop_kind,
                rounds_used=round_no,
                text=response.content or "",
            ),
            message=committed,
            stop_reason=response.stop_reason,
        )

    assistant_message = to_assistant_message(response)
    messages.append(assistant_message)
    stream.end(assistant_message, response=response)

    calls, invalid = parse_tool_calls(response.tool_calls)
    if invalid:
        emit_invalid_tool_calls(response.tool_calls, invalid, emitter)
    if not calls and not invalid:
        return TurnExit(
            result=LoopResult(
                stop_kind="natural",
                rounds_used=round_no,
                text=response.content or "模型没有返回文本回复。",
            ),
            message=assistant_message,
            stop_reason=response.stop_reason,
        )
    return ToolBatch(
        calls=tuple(calls),
        invalid=tuple(invalid),
        assistant_message=assistant_message,
        stop_reason=response.stop_reason,
    )


async def call_model(
    llm: LLMProvider,
    *,
    model: str,
    messages: list[Message],
    round_ctx: RoundContext,
    signal: AbortSignal,
    stream: AssistantStream,
) -> ChatResponse:
    """阶段 2：流式调用 LLM，并通过事件流实时发射增量文本。

    与工具执行同一套语义：LLM 调用以独立任务运行，与中止信号竞速；
    中止先到时取消在飞请求（宽限期内等它收尾），返回 stop_reason="aborted"
    的响应（content 为已收到的部分文本），由完成契约决定如何收束。

    流式增量经 stream.update() 发 message_update 事件；
    本方法不负责 assistant 流的终结（message_end / message_discarded
    由 decide_after_llm 或 run 的异常路径收束）。

    Args:
        llm: 模型访问端口。
        model: 模型名（构造兜底/中止响应时使用）。
        messages: 对话历史（调用时传副本）。
        round_ctx: 本轮组装好的上下文（提供工具声明）。
        signal: 本轮中止信号。
        stream: 本轮 assistant 消息的流式生命周期。

    Returns:
        终态响应；中止先到时返回带已收部分文本、stop_reason="aborted" 的响应。
        普通 LLMError 原样上抛（由 run 回滚孤儿消息）。
    """
    final: ChatResponse | None = None
    # 功能点（planning）：把本轮计划进度卡临时拼进 system 前缀（不改历史消息）
    request_messages = with_plan_context(messages, round_ctx.plan_context)

    async def consume() -> ChatResponse:
        nonlocal final
        async for event in llm.astream(
            messages=request_messages,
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
            model=model,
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
        model=model,
        stop_reason="aborted",
    )
