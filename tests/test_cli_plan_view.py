"""CLI 计划验证入口测试：/plan 查看、--show-plan 查看、--show-tools 过程打印。

测试重点：
- render_plan_detail：步骤状态 / 验收标准 / 观测证据 / 事件时间线一次展示；
- _StreamPrinter(show_tools=True)：打印 LLM 轮次（[轮次 N] / [轮次 N 结束]）与工具参数/受控结果摘要；
- CLI：--show-plan 只读查看计划库（不调 LLM）；/plan 在会话内查看计划；
- CLI：--show-tools 把打印开关透传到事件流打印器。
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from order_agent import main as main_module
from order_agent.agent.events import (
    ToolExecutionEnd,
    ToolExecutionStart,
    TurnEnd,
    TurnStart,
)
from order_agent.llm.contracts import (
    ChatDelta,
    ChatResponse,
    ChatStreamEnd,
    Message,
    StreamEvent,
    ToolCallRequest,
)
from order_agent.planning import SqlitePlanStore, StepSpec, render_plan_detail
from order_agent.runtime.results import ControlledToolResult
from order_agent.toolchain import ToolchainOptions, build_toolchain


class FakeLLM:
    """实现 LLMProvider 协议的假客户端（按预设顺序返回响应）。"""

    def __init__(self, responses: list[ChatResponse] | None = None) -> None:
        self._responses = list(responses or [])
        self.model = "fake-model"

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """非流式接口（本文件用例不走这里）。"""
        raise NotImplementedError

    async def astream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """按预设顺序以流式事件返回响应。"""
        response = self._responses.pop(0)
        if response.content:
            yield ChatDelta(content=response.content)
        yield ChatStreamEnd(response)

    async def aclose(self) -> None:
        """释放资源（空操作）。"""
        return None


def _make_input(answers: list[str]) -> Any:
    """构造一个按顺序返回答案的 input 替身。"""
    iterator = iter(answers)

    def fake_input(prompt: str = "") -> str:
        try:
            return next(iterator)
        except StopIteration:
            raise EOFError from None

    return fake_input


def _seed_completed_plan(db_path: Path, *, trace_id: str = "trace-cli-plan") -> str:
    """在计划库里造一份已完成计划（带一条步骤观测），返回 plan_id。"""
    store = SqlitePlanStore(db_path)
    try:
        plan = store.create_plan(
            goal="根据我的口味推荐一杯咖啡",
            constraints=["只读，不执行下单"],
            steps=[
                StepSpec(
                    id="step-1",
                    objective="查询用户饮品偏好",
                    success_criteria=["拿到 favorite_product/cup_size"],
                )
            ],
            trace_id=trace_id,
        )
        store.start_step(plan.plan_id, "step-1")
        store.complete_step(plan.plan_id, "step-1", "偏好：生椰拿铁 大杯 热 不加糖")
        return plan.plan_id
    finally:
        store.close()


def _tool_result(
    tool_name: str,
    envelope: dict[str, Any],
    *,
    is_error: bool = False,
) -> ControlledToolResult:
    """构造一条受控工具结果（envelope 为统一信封：status/data 或 status/error）。"""
    return ControlledToolResult(
        tool_call_id="call-1",
        tool_name=tool_name,
        content=json.dumps(envelope, ensure_ascii=False),
        is_error=is_error,
    )


# ---------------------------------------------------------------- 详情渲染


def test_render_plan_detail_shows_steps_observations_and_events() -> None:
    """计划详情包含步骤状态/验收/观测与 append-only 事件时间线。"""
    store = SqlitePlanStore(":memory:")
    plan = store.create_plan(
        goal="推荐咖啡",
        constraints=["只读"],
        steps=[StepSpec(id="step-1", objective="查询偏好", success_criteria=["拿到口味"])],
        trace_id="trace-1",
    )
    store.start_step(plan.plan_id, "step-1")
    updated = store.complete_step(plan.plan_id, "step-1", "生椰拿铁 大杯")
    events = store.list_events(plan.plan_id)

    text = render_plan_detail(updated, events)

    assert "目标：推荐咖啡" in text
    assert "约束：只读" in text
    assert "[completed] step-1：查询偏好" in text
    assert "验收：拿到口味" in text
    assert "- 生椰拿铁 大杯" in text
    assert "step_started" in text
    assert "step_completed" in text
    assert "plan_completed" in text
    store.close()


# ---------------------------------------------------------------- 过程打印


def test_stream_printer_show_tools_prints_args_and_plan_summary(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """show_tools=True：打印工具参数与计划快照单行摘要。"""
    printer = main_module._StreamPrinter(show_tools=True)
    printer.on_event(
        ToolExecutionStart(
            tool_call_id="call-1",
            tool_name="update_plan_step",
            args={
                "plan_id": "plan-abc",
                "step_id": "step-1",
                "action": "complete",
                "observation": "偏好：生椰拿铁",
            },
        )
    )
    printer.on_event(
        ToolExecutionEnd(
            tool_call_id="call-1",
            tool_name="update_plan_step",
            result=_tool_result(
                "update_plan_step",
                {
                    "status": "ok",
                    "data": {
                        "ok": True,
                        "plan": {
                            "plan_id": "plan-abc",
                            "goal": "推荐咖啡",
                            "status": "active",
                            "version": 1,
                            "completed_steps": 1,
                            "total_steps": 2,
                            "steps": [
                                {"id": "step-1", "status": "completed"},
                                {"id": "step-2", "status": "pending"},
                            ],
                            "ready_steps": ["step-2"],
                        },
                    },
                    "meta": {},
                },
            ),
            is_error=False,
        )
    )

    out = capsys.readouterr().out
    assert "[工具] update_plan_step" in out
    assert "偏好：生椰拿铁" in out
    assert (
        "[工具结果] update_plan_step "
        "计划 plan-abc（active，v1，进度 1/2） 步骤：step-1=completed step-2=pending "
        "就绪：step-2"
    ) in out


def test_stream_printer_show_tools_prints_llm_round_bounds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """show_tools=True：打印每轮 LLM 推理的开始与结束摘要（轮次号/stop_reason/工具结果数）。"""
    printer = main_module._StreamPrinter(show_tools=True)
    printer.on_event(TurnStart(round_no=1))
    printer.on_event(
        TurnEnd(
            round_no=1,
            stop_reason="tool_use",
            tool_results=(
                _tool_result(
                    "local_get_drink_preference",
                    {"status": "ok", "data": {"ok": True}, "meta": {}},
                ),
            ),
        )
    )
    printer.on_event(TurnStart(round_no=2))
    printer.on_event(TurnEnd(round_no=2, stop_reason="stop"))

    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "[轮次 1]",
        "[轮次 1 结束] stop_reason=tool_use 工具结果=1",
        "[轮次 2]",
        "[轮次 2 结束] stop_reason=stop",
    ]


def test_stream_printer_show_tools_prints_error_envelope(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """show_tools=True：失败结果打印错误码与可读描述。"""
    printer = main_module._StreamPrinter(show_tools=True)
    printer.on_event(
        ToolExecutionEnd(
            tool_call_id="call-1",
            tool_name="update_plan_step",
            result=_tool_result(
                "update_plan_step",
                {
                    "status": "error",
                    "error": {
                        "code": "PLAN_COMPLETION_REQUIRES_OBSERVATION",
                        "message": "步骤 step-1 完成必须携带 observation",
                        "retry_scope": "new_args",
                    },
                },
                is_error=True,
            ),
            is_error=True,
        )
    )

    out = capsys.readouterr().out
    assert "ERROR PLAN_COMPLETION_REQUIRES_OBSERVATION" in out
    assert "必须携带 observation" in out


def test_stream_printer_ignores_tool_events_by_default(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """默认不打印工具事件（保持原交互输出简洁）。"""
    printer = main_module._StreamPrinter()
    printer.on_event(TurnStart(round_no=1))
    printer.on_event(
        ToolExecutionStart(tool_call_id="call-1", tool_name="get_plan", args={})
    )
    printer.on_event(
        ToolExecutionEnd(
            tool_call_id="call-1",
            tool_name="get_plan",
            result=_tool_result(
                "get_plan",
                {
                    "status": "ok",
                    "data": {"ok": True, "plan": None, "events": []},
                    "meta": {},
                },
            ),
            is_error=False,
        )
    )
    printer.on_event(TurnEnd(round_no=1, stop_reason="stop"))

    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------- CLI 入口


def test_cli_show_plan_prints_latest_plan_without_llm(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """--show-plan 不传 plan_id：打印计划库最新计划的详情与事件时间线。"""
    db_path = tmp_path / "plans.db"
    plan_id = _seed_completed_plan(db_path)

    main_module.main(["--show-plan", "--plan-db", str(db_path)])

    out = capsys.readouterr().out
    assert plan_id in out
    assert "目标：根据我的口味推荐一杯咖啡" in out
    assert "[completed] step-1：查询用户饮品偏好" in out
    assert "偏好：生椰拿铁 大杯 热 不加糖" in out
    assert "step_completed" in out
    assert "plan_completed" in out


def test_cli_show_plan_specific_id_and_missing_plan(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """--show-plan PLAN_ID：按主键查看；不存在 / 空库给出可读提示。"""
    db_path = tmp_path / "plans.db"
    plan_id = _seed_completed_plan(db_path)

    main_module.main(["--show-plan", plan_id, "--plan-db", str(db_path)])
    assert plan_id in capsys.readouterr().out

    main_module.main(["--show-plan", "plan-missing", "--plan-db", str(db_path)])
    assert "未找到计划：plan-missing" in capsys.readouterr().out

    empty_db = tmp_path / "empty.db"
    main_module.main(["--show-plan", "--plan-db", str(empty_db)])
    assert "计划库中还没有计划" in capsys.readouterr().out


def test_cli_plan_command_prints_session_plan(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """/plan 在会话内打印当前会话（同 trace）最新计划，不消耗模型轮次。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    db_path = tmp_path / "plans.db"
    plan_id = _seed_completed_plan(db_path, trace_id="trace-cli-plan")

    @asynccontextmanager
    async def fake_session(specs: Any, options: ToolchainOptions | None = None):
        opts = options or ToolchainOptions()
        # 固定 trace_id，让预置计划归属当前会话上下文
        yield build_toolchain(options=replace(opts, trace_id="trace-cli-plan"))

    created: list[FakeLLM] = []

    def factory(settings: Any, quota: Any = None) -> FakeLLM:
        client = FakeLLM([])
        created.append(client)
        return client

    monkeypatch.setattr(main_module, "toolchain_session", fake_session)
    monkeypatch.setattr(main_module, "create_llm", factory)
    monkeypatch.setattr("builtins.input", _make_input(["/plan", "exit"]))

    main_module.main(["--local-only", "--plan-db", str(db_path)])

    out = capsys.readouterr().out
    assert plan_id in out
    assert "步骤（1）" in out
    assert "[completed] step-1：查询用户饮品偏好" in out
    assert "偏好：生椰拿铁 大杯 热 不加糖" in out
    assert "事件时间线" in out
    assert created[0]._responses == []


def test_cli_show_tools_prints_tool_execution_in_repl(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--show-tools 透传到 _StreamPrinter：终端打印工具调用与结果摘要。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")

    @asynccontextmanager
    async def fake_session(specs: Any, options: ToolchainOptions | None = None):
        opts = options or ToolchainOptions()
        yield build_toolchain(options=opts)

    def factory(settings: Any, quota: Any = None) -> FakeLLM:
        return FakeLLM(
            [
                ChatResponse(
                    content=None,
                    tool_calls=(
                        ToolCallRequest(
                            id="call-loc-1",
                            name="local_get_user_location",
                            arguments="{}",
                        ),
                    ),
                ),
                ChatResponse(content="你在朝阳门"),
            ]
        )

    monkeypatch.setattr(main_module, "toolchain_session", fake_session)
    monkeypatch.setattr(main_module, "create_llm", factory)
    monkeypatch.setattr("builtins.input", _make_input(["我在哪", "exit"]))

    main_module.main(["--local-only", "--show-tools"])

    out = capsys.readouterr().out
    assert "[轮次 1]" in out
    assert "[轮次 1 结束]" in out and "工具结果=1" in out
    assert "[工具] local_get_user_location {}" in out
    assert "[工具结果] local_get_user_location ok " in out
    assert "[轮次 2]" in out
    assert "[轮次 2 结束] stop_reason=stop" in out
    assert "助手> 你在朝阳门" in out
