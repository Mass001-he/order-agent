"""ProgressGuard（无进展/死循环护栏）验收测试（mock LLM，不联网）。

覆盖六个进展维度与汇总裁决：
1. 相同动作重复调用且结果不变 -> 连续无进展累计，达到窗口叫停（NO_PROGRESS）；
2. 文件内容变化 -> 同一读取请求再次读取 digest 变了，算进展；
3. 测试结果改善 -> 算进展；恶化/持平不算；
4. 新增可验证事实 -> 历史未见过的成功结果摘要，算进展（易变字段先剔除）；
5. 计划向前推进 -> 可插拔 plan_probe 的游标前进，算进展；
6. 错误类型变化 -> 弱进展，受 weak_progress_budget 限制。

另覆盖：新 run（round_no == 1）自动清状态、空轮（参数非法）按无进展计、
提取器单元测试、以及挂到 AgentLoop 上的端到端叫停与 MaxRoundsGuard 组合。
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import pytest

from order_agent.agent import (
    CODE_NO_PROGRESS,
    AgentHooks,
    AgentLoop,
    AgentLoopOptions,
    GuardVerdict,
    LoopGuard,
    MaxRoundsGuard,
    ProgressGuard,
    TurnReport,
)
from order_agent.agent.progress import (
    TestResult,
    extract_file_digests,
    extract_test_result,
    is_test_improved,
    observe_round,
    plan_advanced,
)
from order_agent.llm.contracts import (
    ChatResponse,
    ChatStreamEnd,
    Message,
    StreamEvent,
    ToolCallRequest,
)
from order_agent.runtime.contracts import (
    ExecutionContext,
    ToolCall,
    ToolError,
)
from order_agent.runtime.executor import ToolRuntime
from order_agent.runtime.results import ControlledToolResult
from order_agent.runtime.registry import ToolRegistry, ToolSnapshot
from order_agent.tools import build_local_tools

# ------------------------------------------------------------ TurnReport 构造


def _call(
    call_id: str,
    name: str,
    arguments: dict[str, Any] | None = None,
) -> ToolCall:
    """构造一个工具调用。"""
    return ToolCall(id=call_id, name=name, arguments=arguments or {})


def _ok(call_id: str, name: str, content: str) -> ControlledToolResult:
    """构造一个成功的受控工具结果（功能点：按 v2 受控信封包裹业务负载）。"""
    try:
        data: Any = json.loads(content)
    except (TypeError, ValueError):
        data = content
    return ControlledToolResult(
        tool_call_id=call_id,
        tool_name=name,
        content=json.dumps(
            {"status": "ok", "data": data, "meta": {}}, ensure_ascii=False
        ),
    )


def _err(
    call_id: str,
    name: str,
    code: str,
    message: str = "失败了",
) -> ControlledToolResult:
    """构造一个失败的受控工具结果（功能点：按 v2 失败信封携带 error/retry_scope）。"""
    error = ToolError(code=code, message=message)
    return ControlledToolResult(
        tool_call_id=call_id,
        tool_name=name,
        content=json.dumps(
            {
                "status": "error",
                "error": {
                    "code": code,
                    "message": message,
                    "retry_scope": error.retry_scope,
                },
                "meta": {},
            },
            ensure_ascii=False,
        ),
        is_error=True,
        error=error,
    )


def _report(
    round_no: int,
    calls: Sequence[ToolCall] = (),
    results: Sequence[ControlledToolResult] = (),
) -> TurnReport:
    """构造一轮定稿的 TurnReport。"""
    return TurnReport(
        round_no=round_no,
        will_continue=True,
        tool_calls=tuple(calls),
        tool_results=tuple(results),
    )


def _fs_call(call_id: str, **extra: Any) -> ToolCall:
    """一次读取 a.txt 的 local_fs_read 调用。"""
    return _call(call_id, "local_fs_read", {"path": "a.txt", **extra})


def _fs_result(call_id: str, content_text: str) -> ControlledToolResult:
    """local_fs_read 形状的成功结果（path/content/truncated/total_lines）。"""
    return _ok(
        call_id,
        "local_fs_read",
        json.dumps(
            {
                "path": "a.txt",
                "content": content_text,
                "truncated": False,
                "total_lines": 1,
            },
            ensure_ascii=False,
        ),
    )


# ------------------------------------------------------------ 六维度：单元测试


def test_repeated_action_with_identical_result_stops_after_window() -> None:
    """相同动作重复、结果完全不变：连续 2 轮无进展后叫停并带重复证据。"""
    guard = ProgressGuard()

    # 第 1 轮：首次看到事实 -> 进展
    assert guard.after_turn(_report(1, [_fs_call("c1")], [_fs_result("c1", "v1")])) is None
    assert guard.streak == 0

    # 第 2 轮：同动作同结果 -> 无进展，先放行一次
    assert guard.after_turn(_report(2, [_fs_call("c2")], [_fs_result("c2", "v1")])) is None
    assert guard.streak == 1

    # 第 3 轮：连续第 2 轮无进展 -> 叫停
    verdict = guard.after_turn(
        _report(3, [_fs_call("c3")], [_fs_result("c3", "v1")])
    )
    assert verdict is not None
    assert verdict.action == "end"
    assert verdict.code == CODE_NO_PROGRESS
    assert verdict.completed is False
    assert "连续 2 轮没有取得实质进展" in verdict.message
    assert "重复调用" in verdict.message
    assert "local_fs_read" in verdict.message
    assert guard.streak == 2


def test_file_content_change_resets_stagnation() -> None:
    """同一读取请求再次读取时内容变了：文件内容变化算进展，清零停滞计数。"""
    guard = ProgressGuard()

    assert guard.after_turn(_report(1, [_fs_call("c1")], [_fs_result("c1", "v1")])) is None
    # 同参数再读一次，内容变了（v1 -> v2） -> 文件变化 + 新事实
    assert guard.after_turn(_report(2, [_fs_call("c2")], [_fs_result("c2", "v2")])) is None
    assert guard.streak == 0
    # 之后再读到同样的 v2 才算停滞
    assert guard.after_turn(_report(3, [_fs_call("c3")], [_fs_result("c3", "v2")])) is None
    assert guard.streak == 1
    verdict = guard.after_turn(
        _report(4, [_fs_call("c4")], [_fs_result("c4", "v2")])
    )
    assert verdict is not None
    assert verdict.code == CODE_NO_PROGRESS


def test_sliced_reads_of_same_file_do_not_fake_file_changes() -> None:
    """同一文件按不同切片交替读取：观察键不同，不误判成"文件内容变化"。"""

    def slice_a(call_id: str) -> ToolCall:
        return _fs_call(call_id, offset=0, limit=5)

    def slice_b(call_id: str) -> ToolCall:
        return _fs_call(call_id, offset=5, limit=5)

    guard = ProgressGuard()
    # 第 1、2 轮：两个切片首读，各自是新事实
    assert guard.after_turn(_report(1, [slice_a("a1")], [_fs_result("a1", "line1")])) is None
    assert guard.after_turn(_report(2, [slice_b("b2")], [_fs_result("b2", "line2")])) is None
    assert guard.streak == 0

    # 第 3 轮：重读切片 A，内容没变 -> 无进展（若按 path 比较会被误判成文件变化）
    assert guard.after_turn(_report(3, [slice_a("a3")], [_fs_result("a3", "line1")])) is None
    assert guard.streak == 1

    # 第 4 轮：重读切片 B，内容没变 -> 连续无进展叫停
    verdict = guard.after_turn(
        _report(4, [slice_b("b4")], [_fs_result("b4", "line2")])
    )
    assert verdict is not None
    assert verdict.code == CODE_NO_PROGRESS


def _pytest_call(call_id: str) -> ToolCall:
    """一次 pytest 测试运行器调用。"""
    return _call(call_id, "local_shell", {"command": "pytest -q"})


def _pytest_result(
    call_id: str,
    exit_code: int,
    output: str,
    duration_ms: int = 10,
) -> ControlledToolResult:
    """local_shell 形状的结果（带易变的 duration_ms）。"""
    return _ok(
        call_id,
        "local_shell",
        json.dumps(
            {
                "exit_code": exit_code,
                "timed_out": False,
                "output": output,
                "truncated": False,
                "full_output_path": None,
                "duration_ms": duration_ms,
                "classification": "read",
                "matched_rule": None,
            },
            ensure_ascii=False,
        ),
    )


def test_test_result_improvement_resets_stagnation() -> None:
    """测试结果改善（失败变通过）算进展；未改善的重复跑算停滞。"""
    guard = ProgressGuard()

    # 第 1 轮：首次测试失败（没有"前一次"可比，不算改善）
    assert (
        guard.after_turn(
            _report(1, [_pytest_call("c1")], [_pytest_result("c1", 1, "1 failed, 0 passed")])
        )
        is None
    )
    assert guard.streak == 1

    # 第 2 轮：失败变通过（0 passed -> 1 passed, 1 failed -> 0 failed） -> 改善
    assert (
        guard.after_turn(
            _report(2, [_pytest_call("c2")], [_pytest_result("c2", 0, "1 passed")])
        )
        is None
    )
    assert guard.streak == 0

    # 第 3、4 轮：同样的测试结果重复跑 -> 停滞累计到叫停
    assert (
        guard.after_turn(
            _report(3, [_pytest_call("c3")], [_pytest_result("c3", 0, "1 passed")])
        )
        is None
    )
    verdict = guard.after_turn(
        _report(4, [_pytest_call("c4")], [_pytest_result("c4", 0, "1 passed")])
    )
    assert verdict is not None
    assert verdict.code == CODE_NO_PROGRESS
    assert verdict.completed is False


def test_test_regression_is_not_progress() -> None:
    """测试从通过变失败是恶化，不算进展。"""
    guard = ProgressGuard()

    assert (
        guard.after_turn(
            _report(1, [_pytest_call("c1")], [_pytest_result("c1", 0, "1 passed")])
        )
        is None
    )
    assert guard.streak == 1

    verdict = guard.after_turn(
        _report(2, [_pytest_call("c2")], [_pytest_result("c2", 1, "1 failed")])
    )
    assert verdict is not None
    assert verdict.code == CODE_NO_PROGRESS


def test_non_test_shell_output_counts_as_fact_with_volatile_fields_stripped() -> None:
    """普通 shell 命令输出算新事实；只有 duration_ms 变了不算新事实。"""

    def ls_call(call_id: str) -> ToolCall:
        return _call(call_id, "local_shell", {"command": "ls"})

    def ls_result(call_id: str, duration_ms: int) -> ControlledToolResult:
        return _ok(
            call_id,
            "local_shell",
            json.dumps(
                {
                    "exit_code": 0,
                    "timed_out": False,
                    "output": "a.txt\nb.txt",
                    "truncated": False,
                    "full_output_path": None,
                    "duration_ms": duration_ms,
                    "classification": "read",
                    "matched_rule": None,
                },
                ensure_ascii=False,
            ),
        )

    guard = ProgressGuard()
    # 第 1 轮：新输出 -> 新事实
    assert guard.after_turn(_report(1, [ls_call("c1")], [ls_result("c1", 5)])) is None
    assert guard.streak == 0

    # 第 2 轮：输出相同、只有 duration_ms 不同 -> 不算新事实
    assert guard.after_turn(_report(2, [ls_call("c2")], [ls_result("c2", 9)])) is None
    assert guard.streak == 1

    # 第 3 轮：仍然一样 -> 叫停
    verdict = guard.after_turn(_report(3, [ls_call("c3")], [ls_result("c3", 12)]))
    assert verdict is not None
    assert verdict.code == CODE_NO_PROGRESS


def test_plan_probe_advance_resets_stagnation() -> None:
    """计划游标前进（1 -> 2）算进展；游标不动则停滞累计。"""
    state = {"step": 1}
    guard = ProgressGuard(plan_probe=lambda report: state["step"])

    assert guard.after_turn(_report(1, [_fs_call("c1")], [_fs_result("c1", "v1")])) is None
    assert guard.after_turn(_report(2, [_fs_call("c2")], [_fs_result("c2", "v1")])) is None
    assert guard.streak == 1

    # 计划推进：停滞计数清零
    state["step"] = 2
    assert guard.after_turn(_report(3, [_fs_call("c3")], [_fs_result("c3", "v1")])) is None
    assert guard.streak == 0

    assert guard.after_turn(_report(4, [_fs_call("c4")], [_fs_result("c4", "v1")])) is None
    verdict = guard.after_turn(
        _report(5, [_fs_call("c5")], [_fs_result("c5", "v1")])
    )
    assert verdict is not None
    assert verdict.code == CODE_NO_PROGRESS


def test_error_type_change_is_weak_progress_limited_by_budget() -> None:
    """错误类型变化算弱进展（受预算限制）：首次报错不算变化，预算耗尽后不再续命。"""
    guard = ProgressGuard(weak_progress_budget=1)

    def error_round(round_no: int, code: str) -> TurnReport:
        return _report(
            round_no,
            [_call(f"c{round_no}", "local_transfer", {"amount": 1})],
            [_err(f"c{round_no}", "local_transfer", code)],
        )

    # 第 1 轮：首次报错，没有"变化"可言 -> 停滞 1
    assert guard.after_turn(error_round(1, "PERMISSION_DENIED")) is None
    assert guard.streak == 1

    # 第 2 轮：错误类型变了（换了个错法） -> 弱进展，清零并消耗 1 次预算
    assert guard.after_turn(error_round(2, "INVALID_ARGUMENT")) is None
    assert guard.streak == 0

    # 第 3 轮：错误类型又变，但弱进展预算已耗尽 -> 不再算进展
    assert guard.after_turn(error_round(3, "TIMEOUT")) is None
    assert guard.streak == 1

    # 第 4 轮：错误类型不变 -> 连续无进展叫停，并附上错误证据
    verdict = guard.after_turn(error_round(4, "TIMEOUT"))
    assert verdict is not None
    assert verdict.code == CODE_NO_PROGRESS
    assert "错误未变：TIMEOUT" in verdict.message


def test_same_error_repeated_stops() -> None:
    """反复撞同一个错误（同动作同错误码）-> 停滞累计到叫停。"""

    def error_round(round_no: int) -> TurnReport:
        return _report(
            round_no,
            [_call(f"c{round_no}", "local_transfer", {"amount": 1})],
            [_err(f"c{round_no}", "local_transfer", "APPROVAL_REQUIRED")],
        )

    guard = ProgressGuard()
    assert guard.after_turn(error_round(1)) is None
    assert guard.streak == 1
    verdict = guard.after_turn(error_round(2))
    assert verdict is not None
    assert verdict.code == CODE_NO_PROGRESS
    assert "重复调用" in verdict.message
    assert "错误未变：APPROVAL_REQUIRED" in verdict.message


def test_empty_round_counts_as_no_progress() -> None:
    """空轮（如整轮参数非法、没有工具结果）按无进展累计。"""
    guard = ProgressGuard()
    assert guard.after_turn(_report(1)) is None
    assert guard.streak == 1
    verdict = guard.after_turn(_report(2))
    assert verdict is not None
    assert verdict.code == CODE_NO_PROGRESS


def test_new_run_resets_state_on_round_one() -> None:
    """新一次 run()（round_no 回到 1）自动清空上一轮 run 的状态。"""
    guard = ProgressGuard()
    assert guard.after_turn(_report(1, [_fs_call("c1")], [_fs_result("c1", "v1")])) is None
    assert guard.after_turn(_report(2, [_fs_call("c2")], [_fs_result("c2", "v1")])) is None
    assert guard.streak == 1

    # 新 run：同一条结果重新按"新事实"计，停滞计数清零
    assert guard.after_turn(_report(1, [_fs_call("c3")], [_fs_result("c3", "v1")])) is None
    assert guard.streak == 0


def test_constructor_validates_arguments() -> None:
    """非法参数的构造直接拒绝。"""
    with pytest.raises(ValueError, match="stagnation_window"):
        ProgressGuard(stagnation_window=0)
    with pytest.raises(ValueError, match="weak_progress_budget"):
        ProgressGuard(weak_progress_budget=-1)


# ------------------------------------------------------------ 提取器与观察单元测试


def test_extract_file_digests_requires_path_and_content() -> None:
    """文件观察提取器：只认成功结果里的 {path, content}。"""
    call = _fs_call("c1")
    digests = extract_file_digests(call, _fs_result("c1", "hello"))
    assert len(digests) == 1
    key, digest = next(iter(digests.items()))
    assert key.startswith("a.txt|")
    assert len(digest) == 64

    assert extract_file_digests(call, _err("c1", "local_fs_read", "X")) == {}
    assert extract_file_digests(call, _ok("c1", "local_fs_read", "not json")) == {}
    assert extract_file_digests(
        call, _ok("c1", "local_fs_read", '{"path": "a.txt"}')
    ) == {}


def test_extract_test_result_structured_and_shell() -> None:
    """测试结果提取器：结构化 passed/failed 计数与测试运行器 shell 调用。"""
    structured = extract_test_result(
        None, _ok("c1", "run_tests", '{"passed": 3, "failed": 1}')
    )
    assert structured == TestResult(passed=3, failed=1, ok=None)

    nested = extract_test_result(
        None,
        _ok(
            "c1",
            "run_tests",
            '{"tests": {"passed": 2, "failed": 0}, "exit_code": 0}',
        ),
    )
    assert nested == TestResult(passed=2, failed=0, ok=True)

    shell = extract_test_result(
        _pytest_call("c1"), _pytest_result("c1", 1, "2 passed, 1 failed")
    )
    assert shell == TestResult(passed=2, failed=1, ok=False)

    # 普通 shell 命令（非测试运行器）不算测试结果
    ls_call = _call("c1", "local_shell", {"command": "ls -la"})
    assert (
        extract_test_result(
            ls_call,
            _ok("c1", "local_shell", '{"exit_code": 0, "output": "a.txt"}'),
        )
        is None
    )


def test_improvement_semantics() -> None:
    """改善判定：通过数上升或失败数下降；持平/恶化都不算。"""
    assert is_test_improved(
        TestResult(passed=1, failed=2), TestResult(passed=2, failed=1)
    )
    assert is_test_improved(TestResult(ok=False), TestResult(ok=True))
    assert not is_test_improved(TestResult(ok=True), TestResult(ok=False))
    assert not is_test_improved(
        TestResult(passed=2, failed=0), TestResult(passed=2, failed=0)
    )
    assert not is_test_improved(
        TestResult(passed=3, failed=0), TestResult(passed=2, failed=1)
    )
    assert not is_test_improved(TestResult(), TestResult())


def test_plan_advanced_semantics() -> None:
    """计划游标判定：整数比大小、集合看真超集、其它看变化。"""
    assert plan_advanced(1, 2)
    assert not plan_advanced(2, 1)
    assert not plan_advanced(2, 2)
    assert plan_advanced(frozenset({"a"}), frozenset({"a", "b"}))
    assert not plan_advanced(frozenset({"a"}), frozenset({"b"}))
    assert plan_advanced("step-1", "step-2")
    assert not plan_advanced("step-1", "step-1")


def test_observe_round_extracts_all_signals() -> None:
    """一轮混合工具结果：动作指纹 / 事实 / 错误码 / 文件 / 测试各自归类。"""
    calls = [
        _fs_call("c1"),
        _pytest_call("c2"),
        _call("c3", "local_transfer", {"amount": 1}),
    ]
    results = [
        _fs_result("c1", "v1"),
        _pytest_result("c2", 0, "1 passed"),
        _err("c3", "local_transfer", "TIMEOUT"),
    ]

    observation = observe_round(_report(1, calls, results))

    assert len(observation.action_fps) == 3
    # 测试结果不计入泛化事实：只剩 fs_read 一条
    assert len(observation.fact_digests) == 1
    assert all(
        digest.startswith("local_fs_read:")
        for digest in observation.fact_digests
    )
    assert observation.error_codes == frozenset({"TIMEOUT"})
    assert len(observation.file_digests) == 1
    assert observation.test_result == TestResult(passed=1, failed=None, ok=True)
    assert observation.plan_cursor is None


# ------------------------------------------------------------ 端到端（挂到 AgentLoop）


class _ScriptedLLM:
    """按脚本产出流式事件的假客户端。"""

    def __init__(self, script: list[list[StreamEvent]]) -> None:
        self._script = list(script)
        self.model = "fake-model"
        self.requests: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: Sequence[Message],
        **kwargs: Any,
    ) -> ChatResponse:  # pragma: no cover - 流式路径不走 complete
        raise AssertionError("流式路径不应调用 complete")

    async def astream(
        self,
        messages: Sequence[Message],
        *,
        tools: Mapping[str, Any] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        self.requests.append({"messages": list(messages)})
        for event in self._script.pop(0):
            yield event

    async def aclose(self) -> None:
        return None


def _tool_batch(
    calls: Sequence[tuple[str, str, dict[str, Any]]],
) -> list[StreamEvent]:
    """构造一批工具调用的流式脚本（(call_id, name, arguments) 三元组）。"""
    requests = tuple(
        ToolCallRequest(
            id=call_id,
            name=name,
            arguments=json.dumps(arguments, ensure_ascii=False),
        )
        for call_id, name, arguments in calls
    )
    return [ChatStreamEnd(ChatResponse(tool_calls=requests))]


def _text(content: str) -> list[StreamEvent]:
    """纯文本回复的流式脚本。"""
    return [ChatStreamEnd(ChatResponse(content=content))]


def _local_runtime() -> ToolRuntime:
    """装配只挂本地工具的运行时。"""
    tools = build_local_tools()
    enabled = {tool.name: True for tool in tools}
    return ToolRuntime(enabled, healthy_dependencies={"local-profile-store"})


def _local_snapshot() -> ToolSnapshot:
    """构造只挂本地工具的快照。"""
    tools = build_local_tools()
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    routes = {tool.name: tool.version for tool in tools}
    return registry.snapshot(routes, {name: True for name in routes})


def _context() -> ExecutionContext:
    """构造测试用执行上下文（默认带 finish_task 所需权限）。"""
    return ExecutionContext(
        user_id="cust-1001",
        tenant_id="demo-tenant",
        permissions=frozenset({"profile:read", "task:finish"}),
    )


def _agent(llm: Any, **kwargs: Any) -> AgentLoop:
    """装配一个挂本地工具的 AgentLoop。"""
    return AgentLoop(
        llm,
        _local_snapshot(),
        _local_runtime(),
        _context(),
        options=AgentLoopOptions(**kwargs),
    )


def test_loop_stops_with_no_progress_after_repeated_identical_calls() -> None:
    """端到端：模型每轮重复调同一个成功工具 -> ProgressGuard 叫停（NO_PROGRESS）。"""
    llm = _ScriptedLLM(
        [
            _tool_batch([("c1", "local_get_user_location", {})]),
            _tool_batch([("c2", "local_get_user_location", {})]),
            _tool_batch([("c3", "local_get_user_location", {})]),
            _text("这一轮不该被调用"),
        ]
    )
    reports: list[TurnReport] = []

    class _Recorder:
        def after_turn(self, report: TurnReport) -> GuardVerdict | None:
            reports.append(report)
            return None

    guard = LoopGuard([_Recorder(), ProgressGuard(), MaxRoundsGuard(10)])
    agent = _agent(
        llm,
        hooks=AgentHooks(finish_turn=guard.after_turn, finalize=guard.finalize),
    )

    result = asyncio.run(agent.run("查位置"))

    assert result.status == "stopped"
    assert result.code == CODE_NO_PROGRESS
    assert result.completed is False
    assert result.artifact is None
    assert "连续 2 轮没有取得实质进展" in result.message
    assert "重复调用" in result.message
    # 第 3 轮叫停：不再发起第 4 次模型调用
    assert len(llm.requests) == 3
    # TurnReport 携带了本轮 tool_calls，guard 据此识别重复动作
    assert [r.tool_calls[0].name for r in reports] == [
        "local_get_user_location"
    ] * 3


def test_new_fact_after_one_stagnant_round_resets_and_continues() -> None:
    """停滞 1 轮后换工具产生新事实：清零停滞计数，正常收束不被误杀。"""
    llm = _ScriptedLLM(
        [
            _tool_batch([("c1", "local_get_user_location", {})]),
            _tool_batch([("c2", "local_get_user_location", {})]),
            _tool_batch([("c3", "local_get_drink_preference", {})]),
            _text("都查好了。"),
        ]
    )
    guard = LoopGuard([ProgressGuard(), MaxRoundsGuard()])
    agent = _agent(
        llm,
        hooks=AgentHooks(finish_turn=guard.after_turn, finalize=guard.finalize),
    )

    result = asyncio.run(agent.run("了解一下我"))

    assert result.status == "completed"
    assert result.code == "NATURAL_STOP"
    assert len(llm.requests) == 4


def test_max_rounds_still_caps_when_progress_guard_passes() -> None:
    """ProgressGuard 放行（未到停滞窗口）时，MaxRoundsGuard 仍按轮次上限兜底。"""
    llm = _ScriptedLLM(
        [
            _tool_batch([("c1", "local_get_user_location", {})]),
            _tool_batch([("c2", "local_get_user_location", {})]),
            _text("这一轮不该被调用"),
        ]
    )
    guard = LoopGuard([ProgressGuard(), MaxRoundsGuard(2)])
    agent = _agent(
        llm,
        hooks=AgentHooks(finish_turn=guard.after_turn, finalize=guard.finalize),
    )

    result = asyncio.run(agent.run("查位置"))

    assert result.status == "stopped"
    assert result.code == "MAX_TURNS_EXCEEDED"
    assert result.completed is False
    assert len(llm.requests) == 2
