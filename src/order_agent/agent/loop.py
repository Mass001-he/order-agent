"""Agent 主循环：把 LLM、工具快照与运行时串起来。

一轮对话的形状：
    LLM -> (纯文本 | tool_calls) -> 执行工具 -> 回填 tool 消息 -> 继续下一轮

多轮对话：循环内部维护消息历史，上一轮的 user / assistant / tool 消息会带到下一轮，
否则用户追问时模型已经忘了上一轮查到的信息。

审批与确认：按 ToolPolicy 判定。需要审批凭证的工具必须先拿到一次性审批凭证，
需要用户确认的工具必须先得到用户点头；没拿到就把拒绝结果当成一条 tool
消息回填给模型，让它自己改口。

约束：本模块只依赖 OpenAI 兼容的异步客户端（llm.chat.completions.create），
不直接依赖具体 provider，也不碰 MCP。
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from ..runtime.contracts import ExecutionContext, ToolCall, ToolError, ToolResultMessage
from ..runtime.executor import ToolRuntime
from ..runtime.registry import ToolDefinition, ToolSnapshot
from .provider_adapter import parse_tool_calls, to_provider_tool_message

# 审批凭证签发方：(调用, 工具) -> 是否放行
Approver = Callable[[ToolCall, ToolDefinition], bool]

# 用户当场确认方：(调用, 工具) -> 是否确认
Confirmer = Callable[[ToolCall, ToolDefinition], bool]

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


class AgentLoop:
    """带工具调用能力的对话循环。"""

    def __init__(
        self,
        llm: Any,
        snapshot: ToolSnapshot,
        runtime: ToolRuntime,
        context: ExecutionContext,
        max_rounds: int = 10,
        model: str | None = None,
        approver: Approver | None = None,
        confirmer: Confirmer | None = None,
        snapshot_provider: Callable[[], ToolSnapshot] | None = None,
    ) -> None:
        """初始化循环。

        Args:
            llm: OpenAI 兼容的异步客户端，需支持
                ``await llm.chat.completions.create(...)``。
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
        self._messages: list[Any] = []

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
        """清空对话历史，开始一段新会话。"""
        self._messages.clear()

    @property
    def messages(self) -> list[Any]:
        """当前会话的消息历史（副本）。"""
        return list(self._messages)

    async def run(self, user_prompt: str) -> str:
        """跑一轮带工具的对话，返回最终给用户的文本。

        多轮对话时，历史消息保留在循环内部，下一轮自动带上；
        需要清空时调用 :meth:`reset`。

        Args:
            user_prompt: 用户输入。

        Returns:
            模型最后一次的文本回复。

        Raises:
            RuntimeError: 超过 max_rounds 仍未给出最终回复。
        """
        if not self._messages:
            self._messages.append(
                {
                    "role": "system",
                    "content": BASE_SYSTEM_PROMPT + "\n" + SCENARIO_HINT,
                }
            )
        self._messages.append({"role": "user", "content": user_prompt})
        messages = self._messages

        for _round_no in range(1, self._max_rounds + 1):
            # 每轮都取最新快照：运行中被禁用的工具要能从模型可见范围里消失
            snapshot = self._current_snapshot()
            selected_tools = snapshot.provider_tools()

            # 传副本给模型：历史列表会在本轮持续追加，
            # 直接传引用会让「本次请求的内容」随后被改写
            response = await self._llm.chat.completions.create(
                model=self._model,
                messages=list(messages),
                tools=selected_tools,
                tool_choice="auto",
            )
            assistant_message = response.choices[0].message
            messages.append(assistant_message.model_dump(exclude_none=True))

            calls, invalid = parse_tool_calls(assistant_message)
            if not calls and not invalid:
                return assistant_message.content or "模型没有返回文本回复。"

            # 参数非法的调用也要回一条 tool 消息，否则下一轮会因缺少回执被拒绝
            messages.extend(invalid)

            for call in calls:
                result = await self._invoke(call)
                messages.append(to_provider_tool_message(result))

        raise RuntimeError("MAX_ROUNDS_EXCEEDED")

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

    async def _invoke(self, call: ToolCall) -> ToolResultMessage:
        """执行一次工具调用；按策略取得审批凭证与用户确认。

        Args:
            call: 模型发出的工具调用。

        Returns:
            工具执行结果；未获放行时返回带 APPROVAL_REQUIRED 或
            CONFIRMATION_REQUIRED 的错误结果。
        """
        snapshot = self._current_snapshot()
        tool = snapshot.tools.get(call.name)
        context = self._context

        if tool is not None:
            need_approval = (
                tool.policy.needs_approval
                and call.id not in context.approved_call_ids
            )
            need_confirmation = (
                tool.policy.needs_confirmation
                and call.id not in context.confirmed_call_ids
            )
            if need_approval or need_confirmation:
                if not self._grant(call, tool, need_approval, need_confirmation):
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

        return await self._runtime.invoke(snapshot, call, context)

    def _grant(
        self,
        call: ToolCall,
        tool: ToolDefinition,
        need_approval: bool,
        need_confirmation: bool,
    ) -> bool:
        """向审批方或用户取得放行。
    
        审批与确认是两条独立通道，但都指向"人"时一次交互即可同时满足：
        审批凭证签发即代表用户在场并点头。
    
        Args:
            call: 模型发出的工具调用。
            tool: 工具定义。
            need_approval: 是否需要审批凭证。
            need_confirmation: 是否需要用户确认。
    
        Returns:
            True 表示放行。
        """
        if need_approval and self._approver is not None:
            return bool(self._approver(call, tool))
        if need_confirmation and self._confirmer is not None:
            return bool(self._confirmer(call, tool))
        if self._approver is not None:
            return bool(self._approver(call, tool))
        if self._confirmer is not None:
            return bool(self._confirmer(call, tool))
        return False
    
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