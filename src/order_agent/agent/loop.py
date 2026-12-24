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
``run(on_text=...)`` 实时回调，每轮结束经 ``on_round_end=...`` 通知收行；
循环后续逻辑（工具轮、历史回填、中止收束）与非流式完全一致——
终态 ``response`` 仍是完整 ChatResponse，工具调用从中解析。
工具轮之前的中间轮若先吐文本再调工具，这些文本也会实时展示并写入历史。

主动中止：每轮 run() 创建一个 AbortController，把只读 AbortSignal 放进
ExecutionContext.signal 并传给 LLM 调用，外部可调用 abort()（线程安全：
UI 取消按钮 / Ctrl+C 信号处理器）触发。中止后：
- 在飞的工具调用由 runtime 中止 handler，及时返回 ABORTED；
- 尚未执行的 tool_call 也会补一条 ABORTED 回执，保持 assistant tool_calls 成对；
- 正在等待的 LLM 调用被中止，若模型已经给出部分文本则保留为 assistant 消息，
  否则撤掉本轮 user 消息；
- ABORTED 不计入同参重调预算；
- 本轮以 TurnResult(stop_reason="aborted") 结束，历史保持成对，下一轮可以继续。

约束：本模块只依赖 llm.contracts 的 LLMProvider 协议，
不直接依赖具体 provider，也不碰 MCP。
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

from ..abort import ABORT_GRACE_S, AbortController, AbortSignal, abort_task_and_wait
from ..approvals.contracts import ApprovalPending
from ..llm.contracts import (
    ChatDelta,
    ChatResponse,
    ChatStreamEnd,
    LLMProvider,
    Message,
    to_assistant_message,
)
from ..llm.errors import LLMError
from ..llm.quota import LLMQuota
from ..runtime.contracts import ExecutionContext, ToolCall, ToolError, ToolResultMessage
from ..runtime.executor import ToolRuntime, make_aborted_result
from ..runtime.registry import ToolDefinition, ToolSnapshot
from .tool_call_adapter import parse_tool_calls, to_provider_tool_message

# 审批凭证签发方：(调用, 工具) -> 是否放行
Approver = Callable[[ToolCall, ToolDefinition], bool]

# 用户当场确认方：(调用, 工具) -> 是否确认
Confirmer = Callable[[ToolCall, ToolDefinition], bool]

# 一轮对话的结束原因（对齐 pi 的 stopReason 命名）：
# - stop：正常得到模型最终回复（或模型没有回复文本的完成态）；
# - aborted：外部 abort() 中止，可能带部分结果；
# - max_rounds：耗尽最大轮次仍未得到最终回复。
TurnStopReason = Literal["stop", "aborted", "max_rounds"]


@dataclass(frozen=True)
class TurnResult:
    """一轮 run() 的结果。

    Attributes:
        text: 模型最终文本；中止时尽可能保留已产生的部分文本，无则空串。
        stop_reason: 本轮结束原因（stop / aborted / max_rounds）。
        abort_reason: 中止原因（如 ``"ctrl+c"`` / ``"user"``）；未中止时为 None。
    """

    text: str
    stop_reason: TurnStopReason = "stop"
    abort_reason: str | None = None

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
        on_text: Callable[[str], None] | None = None,
        on_round_end: Callable[[], None] | None = None,
    ) -> TurnResult:
        """跑一轮带工具的对话，返回本轮结果。

        多轮对话时，历史消息保留在循环内部，下一轮自动带上；
        需要清空时调用 :meth:`reset`。通过 :meth:`abort` 可以主动中止本轮，
        本轮以 stop_reason="aborted" 结束（不是异常故障），已产生的部分结果保留。

        Args:
            user_prompt: 用户输入。
            on_text: 每收到一段增量文本回调一次（同步，与 approver 同风格）；
                为 None 时不展示增量，只返回最终结果。
            on_round_end: 每轮 LLM 调用结束（正常/中止/异常）时回调一次，
                供调用方收行（如打印换行）；为 None 时不回调。

        Returns:
            TurnResult：text 为模型最终文本（中止时尽可能保留部分文本），
            stop_reason 为 ``"stop"`` / ``"aborted"`` / ``"max_rounds"``。

        Raises:
            LLMError: 模型调用失败（且不是本轮中止导致的），本轮 user 消息已撤回。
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
        messages = self._messages

        # 一次用户输入 = 一个轮次：轮次级配额清零（会话级保留）
        if self._quota is not None:
            self._quota.begin_turn()

        controller = AbortController(reason="user")
        signal = controller.signal
        context = replace(self._context, signal=signal)
        self._active_controller = controller
        try:
            for _round_no in range(1, self._max_rounds + 1):
                # 每轮都取最新快照：运行中被禁用的工具要能从模型可见范围里消失
                snapshot = self._current_snapshot()
                selected_tools = snapshot.provider_tools()

                # 传副本给模型：历史列表会在本轮持续追加，
                # 直接传引用会让「本次请求的内容」随后被改写
                # 流式调用：增量文本经 on_text 实时回调，每轮结束经 on_round_end 收行
                response = await self._complete_stream(
                    messages,
                    selected_tools,
                    signal,
                    on_text=on_text,
                    on_round_end=on_round_end,
                )
                # 中止优先：竞速中响应先完成但信号同时已触发时，
                # 仍按中止收束本轮，不继续跑工具
                if signal.aborted or response.stop_reason == "aborted":
                    return self._aborted_at_llm(
                        user_message, response.content or "", signal
                    )
                messages.append(to_assistant_message(response))

                calls, invalid = parse_tool_calls(response.tool_calls)
                if not calls and not invalid:
                    return TurnResult(
                        text=response.content or "模型没有返回文本回复。"
                    )

                # 参数非法的调用也要回一条 tool 消息，否则下一轮会因缺少回执被拒绝
                messages.extend(invalid)

                for call in calls:
                    if signal.aborted:
                        # 中止后不再启动新工具，但必须补 ABORTED 回执：
                        # 否则 assistant tool_calls 缺回执，下一轮会被上游拒绝
                        messages.append(
                            to_provider_tool_message(
                                make_aborted_result(call, signal.reason or "user")
                            )
                        )
                        continue
                    result = await self._invoke(call, context)
                    messages.append(to_provider_tool_message(result))

                # 工具阶段被中止（或中止在最后一个工具完成后才到）：
                # 此时所有 tool_call 都已有回执，历史成对，可安全中断本轮
                if signal.aborted:
                    return TurnResult(
                        text="",
                        stop_reason="aborted",
                        abort_reason=signal.reason or "user",
                    )
        except LLMError:
            if signal.aborted:
                # 中止导致在飞 LLM 调用失败（连接被断等）：按中止收束，
                # 不把用户主动中止报成故障
                return self._aborted_at_llm(user_message, "", signal)
            # 本轮 user 消息没被回答，撤掉它：
            # 留在历史里会变成孤儿消息，跟着下一轮一起发给模型。
            self._discard(user_message)
            raise
        finally:
            self._active_controller = None

        return TurnResult(text="", stop_reason="max_rounds")

    def _aborted_at_llm(
        self,
        user_message: Message,
        partial: str,
        signal: AbortSignal,
    ) -> TurnResult:
        """LLM 阶段被中止时的收束：保留 partial 文本或撤回孤儿 user 消息。

        Args:
            user_message: 本轮 user 消息对象。
            partial: 已收到的部分文本；为空表示模型还没产出内容。
            signal: 本轮中止信号。

        Returns:
            stop_reason="aborted" 的 TurnResult。
        """
        if partial:
            # 有部分文本：作为 assistant 消息留下，user 与 assistant 成对
            self._messages.append({"role": "assistant", "content": partial})
        else:
            # 模型还没回答：本轮 user 消息是孤儿，撤掉它
            self._discard(user_message)
        return TurnResult(
            text=partial,
            stop_reason="aborted",
            abort_reason=signal.reason or "user",
        )

    async def _complete_stream(
        self,
        messages: list[Message],
        selected_tools: list[dict[str, Any]],
        signal: AbortSignal,
        *,
        on_text: Callable[[str], None] | None,
        on_round_end: Callable[[], None] | None,
    ) -> ChatResponse:
        """流式调用 LLM，并把增量文本实时回调给调用方。

        与工具执行同一套语义：LLM 调用以独立任务运行，与中止信号竞速；
        中止先到时取消在飞请求（宽限期内等它收尾），返回 stop_reason="aborted"
        的响应（content 为已收到的部分文本），由 run() 决定部分结果如何收束。

        Args:
            messages: 当前消息历史（传副本给模型）。
            selected_tools: 最新工具快照转换出的 tools 参数。
            signal: 本轮中止信号。
            on_text: 每收到一段增量文本回调一次；为 None 时仅内部累积。
            on_round_end: 本轮 LLM 调用结束（正常/中止/异常）时回调一次，
                供 CLI 收行；为 None 时不回调。

        Returns:
            终态响应；中止先到时返回带已收部分文本、stop_reason="aborted" 的响应。
            普通 LLMError 原样上抛（由 run 回滚孤儿消息）。
        """
        received: list[str] = []
        final: ChatResponse | None = None

        async def consume() -> ChatResponse:
            nonlocal final
            async for event in self._llm.astream(
                messages=list(messages),
                tools=selected_tools,
                tool_choice="auto",
                signal=signal,
            ):
                if isinstance(event, ChatDelta):
                    received.append(event.content)
                    if on_text is not None:
                        on_text(event.content)
                elif isinstance(event, ChatStreamEnd):
                    final = event.response
            return final or ChatResponse(
                content="".join(received) or None,
                model=self._model,
            )

        call_task = asyncio.ensure_future(consume())
        signal_waiter = asyncio.ensure_future(signal.wait())
        try:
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
                content="".join(received) or None,
                model=self._model,
                stop_reason="aborted",
            )
        finally:
            if on_round_end is not None:
                on_round_end()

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
    ) -> ToolResultMessage:
        """执行一次工具调用；按策略取得审批凭证与用户确认。

        Args:
            call: 模型发出的工具调用。
            context: 带本轮中止信号的执行上下文。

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
                try:
                    granted = self._grant(call, tool, need_approval, need_confirmation)
                except ApprovalPending:
                    # 异步审批：请求已落库等待决定；不计入同参重调预算
                    return self._pending(call)
                if not granted:
                    return self._denied(call, need_approval)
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