"""ProgressGuard：基于进展信号的无进展（死循环）护栏。

把"每轮有没有向前推进"做成可插拔的 GuardPolicy 策略：
- 承接 agent/guard.py 的 finish_turn 钩子：每轮工具批次定稿、默认调度
  即将进入下一轮前，拿到 TurnReport 做裁决；
- 六个进展维度（强进展命中任意一个就清零停滞计数）：
  1. 相同动作重复调用 —— 全部动作指纹历史上都做过（负向证据，本身不构成进展）；
  2. 文件内容是否变化 —— 同一读取请求再次读取时内容 digest 变了；
  3. 测试结果是否改善 —— 通过数上升 / 失败数下降 / 失败变通过（恶化不算）；
  4. 是否新增可验证事实 —— 成功结果的规范化 digest 历史上从未出现过；
  5. 计划是否向前推进 —— 可插拔 plan_probe 给出的计划游标前进；
  6. 错误类型是否发生变化 —— 错误码集合相对上一轮变了（弱进展，受预算限制：
     首次报错不算变化，弱进展预算耗尽后不再续命）。

裁决：连续 stagnation_window 轮没有强进展（且没有可用弱进展），返回
action="end"、code="NO_PROGRESS" 的 GuardVerdict 叫停本次 run；否则返回 None
放行。新一次 run() 的 round_no 从 1 重新开始，收到 round_no == 1 时自动清空
上一轮 run 留下的状态，跨 run 不串账。

约束：不依赖 agent.loop，避免循环依赖；观察过程防御式解析、绝不外抛
（即使抛了，loop 内核也会按 fail-closed 收束成 GUARD_ERROR）。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ..runtime.contracts import ToolCall
from ..runtime.results import ControlledToolResult
from .contracts import CODE_NO_PROGRESS, GuardVerdict, TurnReport
from .tool_dispatch import fingerprint

# 默认连续无进展轮数阈值：连续这么多轮没有实质进展才叫停
# （第 1 轮无进展先放行一次，模型下一轮能看到相同结果，通常自己会改口）
DEFAULT_STAGNATION_WINDOW = 2

# 默认弱进展（错误类型变化）预算：最多靠"换个错误码"续命几次，
# 防止"每轮试出一个新错误码"把停滞计数无限清零
DEFAULT_WEAK_PROGRESS_BUDGET = 2

# 结果摘要前递归剔除的易变字段：每次调用都不同，但不代表新事实
# （耗时、落盘临时路径等；不剔除的话同一调用重调永远像"新增事实"）
VOLATILE_RESULT_KEYS = frozenset(
    {"duration_ms", "elapsed_ms", "latency_ms", "timestamp", "full_output_path"}
)

# 常见测试运行器命令：只有这类 shell 调用的 exit_code 才视为"测试结果"，
# 普通 shell 命令（ls/cat 等）的输出仍按普通工具结果计入"可验证事实"
_TEST_COMMAND_RE = re.compile(
    r"\b(?:pytest|py\.test|unittest|vitest|jest|tox|nox|ctest)\b"
    r"|\b(?:go|cargo|dotnet|mvn|gradle|rake)\s+test\b"
    r"|\b(?:npm|yarn|pnpm)\s+(?:run\s+)?test\b"
)

# 从测试输出里提取通过/失败计数（pytest 风格摘要）
_PASSED_RE = re.compile(r"(\d+)\s+passed")
_FAILED_RE = re.compile(r"(\d+)\s+failed")


@dataclass(frozen=True, slots=True)
class TestResult:
    """一次工具结果里的测试摘要（passed/failed 计数或通过与否）。

    Attributes:
        passed: 通过数；识别不到时为 None。
        failed: 失败数；识别不到时为 None。
        ok: 整体是否通过；无 exit_code 可参考时为 None。
    """

    # 防止 pytest 把本类误当成测试类收集
    __test__ = False

    passed: int | None = None
    failed: int | None = None
    ok: bool | None = None


# 文件观察提取器：(配对的调用, 受控工具结果) -> {观察键: 内容 digest}
FileDigestExtractor = Callable[[ToolCall | None, ControlledToolResult], Mapping[str, str]]

# 测试结果提取器：(配对的调用, 受控工具结果) -> 测试摘要；识别不了返回 None
TestResultExtractor = Callable[
    [ToolCall | None, ControlledToolResult], TestResult | None
]

# 计划探针：从本轮快照提取计划游标（如当前步骤号 / 已完成步骤集合）；
# 未装配时该维度中性（不参与判定）
PlanProbe = Callable[[TurnReport], Any]


@dataclass(frozen=True, slots=True)
class RoundObservation:
    """一轮工具批次提炼出的观察事实（ProgressGuard 的全部输入）。

    Attributes:
        action_fps: 本轮工具调用的动作指纹（工具名 + 规范化参数）。
        fact_digests: 成功结果（测试结果除外）的规范化摘要，代表"可验证事实"。
        error_codes: 失败结果的错误码集合。
        file_digests: 文件观察提取器给出的 {观察键: 内容 digest}。
        test_result: 本轮识别出的测试摘要；没有测试类结果时为 None。
        plan_cursor: 计划探针给出的计划游标；未装配探针为 None。
    """

    action_fps: frozenset[str] = frozenset()
    fact_digests: frozenset[str] = frozenset()
    error_codes: frozenset[str] = frozenset()
    file_digests: Mapping[str, str] = field(default_factory=dict)
    test_result: TestResult | None = None
    plan_cursor: Any | None = None


def _sha256(text: str) -> str:
    """计算文本的 SHA-256 十六进制摘要。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_int(value: Any) -> bool:
    """是否为真整数（排除 bool：bool 是 int 的子类）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_json_object(content: str) -> dict[str, Any] | None:
    """把工具结果 content 解析成 JSON 对象；解析失败或非对象返回 None。"""
    try:
        payload = json.loads(content)
    except (TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _unwrap_controlled_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """从受控信封中取出业务负载（功能点：适配 v2 受控结果信封）。

    受控结果 content 是统一信封 ``{"status", "data", "meta"}``（成功）或
    ``{"status", "error", "meta"}``（失败）；进展观察只关心业务负载，
    因此成功信封取 ``data``（非 dict 时返回空 dict），非信封形状原样返回。

    Args:
        payload: content 解析出的 JSON 对象。

    Returns:
        业务负载 dict（信封 data 非 dict 时为空 dict）。
    """
    if "status" in payload and "data" in payload:
        data = payload.get("data")
        return data if isinstance(data, dict) else {}
    return payload


def _strip_volatile(value: Any) -> Any:
    """递归剔除易变字段，让重复调用的结果摘要保持稳定。"""
    if isinstance(value, dict):
        return {
            key: _strip_volatile(item)
            for key, item in value.items()
            if key not in VOLATILE_RESULT_KEYS
        }
    if isinstance(value, list):
        return [_strip_volatile(item) for item in value]
    return value


def _result_digest(tool_name: str, content: str) -> str:
    """成功结果的规范化摘要：JSON 归一化并剔除易变字段后取 SHA-256。

    非 JSON 结果直接用原文摘要；带上工具名避免不同工具返回相同内容时撞键。
    """
    try:
        payload = json.loads(content)
    except (TypeError, ValueError):
        canonical = content
    else:
        canonical = json.dumps(
            _strip_volatile(payload),
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
    return f"{tool_name}:{_sha256(canonical)}"


def _error_code(result: ControlledToolResult) -> str:
    """失败结果的错误码（功能点：优先结构化 error，其次受控信封 error.code）。

    优先级：结构化 ``result.error.code`` > 受控信封 ``payload["error"]["code"]``
    > 旧形状 ``payload["code"]`` > 常量 "ERROR"。
    """
    if result.error is not None and result.error.code:
        return result.error.code
    payload = _parse_json_object(result.content)
    if payload is not None:
        envelope_error = payload.get("error")
        if isinstance(envelope_error, dict):
            code = envelope_error.get("code")
            if isinstance(code, str) and code:
                return code
        code = payload.get("code")
        if isinstance(code, str) and code:
            return code
    return "ERROR"


def extract_file_digests(
    call: ToolCall | None,
    result: ControlledToolResult,
) -> Mapping[str, str]:
    """默认文件观察提取器：从含 {path, content} 的成功结果提炼内容 digest。

    观察键是本次读取请求的指纹（工具名 + 规范化参数），不是单纯的 path：
    同一个文件用不同 offset/limit 读不同切片属于不同观察请求，首读不会被
    误判成"文件内容变化"；只有同一请求再次读取时内容 digest 变了，
    才算文件发生了变化。装配自定义工具时可通过构造函数替换本提取器。

    功能点：结果 content 可能是受控信封（status/data/meta），先解包
    ``data`` 再取 path/content。

    Args:
        call: 与该结果配对的工具调用；配对不上时为 None（退化为按 path 观察）。
        result: 受控工具结果。

    Returns:
        {观察键: 内容 digest}；结果不含 path/content 或失败时为空。
    """
    if result.is_error:
        return {}
    parsed = _parse_json_object(result.content)
    if parsed is None:
        return {}
    payload = _unwrap_controlled_payload(parsed)
    path = payload.get("path")
    content = payload.get("content")
    if not isinstance(path, str) or not isinstance(content, str):
        return {}
    key = f"{path}|{fingerprint(call)}" if call is not None else path
    return {key: _sha256(content)}


def _looks_like_test_command(call: ToolCall | None) -> bool:
    """配对的调用是不是一次测试运行器命令。"""
    if call is None:
        return False
    command = call.arguments.get("command")
    return isinstance(command, str) and bool(_TEST_COMMAND_RE.search(command))


def extract_test_result(
    call: ToolCall | None,
    result: ControlledToolResult,
) -> TestResult | None:
    """默认测试结果提取器。

    识别两类形状：
    - 结构化 JSON：顶层或 tests 子对象里的 passed / failed 计数；
    - 测试运行器的 shell 调用（pytest / go test 等）：exit_code 决定是否通过，
      输出里能解析到 passed / failed 计数时一并带上。
    识别不了返回 None：该结果按普通工具结果计入"可验证事实"。

    功能点：结果 content 可能是受控信封（status/data/meta），先解包
    ``data`` 再做结构识别。

    Args:
        call: 与该结果配对的工具调用（识别测试命令用）。
        result: 受控工具结果。

    Returns:
        测试摘要；不是测试结果时为 None。
    """
    if result.is_error:
        return None
    parsed = _parse_json_object(result.content)
    if parsed is None:
        return None
    payload = _unwrap_controlled_payload(parsed)

    # 结构化计数：顶层或 tests 子对象
    counts: tuple[int | None, int | None] | None = None
    for candidate in (payload, payload.get("tests")):
        if not isinstance(candidate, dict):
            continue
        passed = candidate.get("passed")
        failed = candidate.get("failed")
        if _is_int(passed) or _is_int(failed):
            counts = (
                passed if _is_int(passed) else None,
                failed if _is_int(failed) else None,
            )
            break
    if counts is not None:
        exit_code = payload.get("exit_code")
        ok = exit_code == 0 if _is_int(exit_code) else None
        return TestResult(passed=counts[0], failed=counts[1], ok=ok)

    # 测试运行器的 shell 调用：退出码 + 输出里的摘要计数
    exit_code = payload.get("exit_code")
    if _is_int(exit_code) and _looks_like_test_command(call):
        output = payload.get("output")
        passed: int | None = None
        failed: int | None = None
        if isinstance(output, str):
            passed_match = _PASSED_RE.search(output)
            failed_match = _FAILED_RE.search(output)
            passed = int(passed_match.group(1)) if passed_match else None
            failed = int(failed_match.group(1)) if failed_match else None
        ok = exit_code == 0 and not bool(payload.get("timed_out"))
        return TestResult(passed=passed, failed=failed, ok=ok)
    return None


def _test_scores(result: TestResult) -> tuple[int, int] | None:
    """把测试摘要归一成 (passed, failed) 分数；两者皆无返回 None。"""
    if result.passed is not None or result.failed is not None:
        return (result.passed or 0, result.failed or 0)
    if result.ok is not None:
        return (1, 0) if result.ok else (0, 1)
    return None


def is_test_improved(previous: TestResult, current: TestResult) -> bool:
    """测试结果是否改善：通过数上升或失败数下降；持平/恶化都不算。"""
    prev_scores = _test_scores(previous)
    cur_scores = _test_scores(current)
    if prev_scores is None or cur_scores is None:
        return False
    return cur_scores[0] > prev_scores[0] or cur_scores[1] < prev_scores[1]


def plan_advanced(previous: Any, current: Any) -> bool:
    """计划游标是否向前推进：整数比大小，集合看真超集，其它看是否变化。"""
    if _is_int(previous) and _is_int(current):
        return current > previous
    if isinstance(previous, (set, frozenset)) and isinstance(
        current, (set, frozenset)
    ):
        return current > previous
    return current != previous


def observe_round(
    report: TurnReport,
    *,
    file_extractor: FileDigestExtractor = extract_file_digests,
    test_extractor: TestResultExtractor = extract_test_result,
    plan_probe: PlanProbe | None = None,
) -> RoundObservation:
    """从一轮 TurnReport 提炼观察事实（防御式解析，绝不外抛）。

    注意：被测试提取器识别为"测试结果"的成功结果**不计入**泛化事实——
    测试只是换了个失败输出（没有改善）不算新增可验证事实，只按维度 3
    的"是否改善"计进展。

    Args:
        report: 本轮定稿的 TurnReport。
        file_extractor: 文件观察提取器。
        test_extractor: 测试结果提取器。
        plan_probe: 计划探针；为 None 时该维度中性。

    Returns:
        观察事实 RoundObservation。
    """
    calls = {call.id: call for call in report.tool_calls}

    action_fps: set[str] = set()
    for call in report.tool_calls:
        try:
            action_fps.add(fingerprint(call))
        except Exception:
            action_fps.add(call.name)

    facts: set[str] = set()
    errors: set[str] = set()
    files: dict[str, str] = {}
    test_result: TestResult | None = None

    for result in report.tool_results:
        call = calls.get(result.tool_call_id)
        try:
            detected_test = test_extractor(call, result)
        except Exception:
            detected_test = None
        if detected_test is not None:
            test_result = detected_test
        if result.is_error:
            errors.add(_error_code(result))
            continue
        try:
            files.update(file_extractor(call, result))
        except Exception:
            pass
        if detected_test is None:
            facts.add(_result_digest(result.tool_name, result.content))

    cursor: Any = None
    if plan_probe is not None:
        try:
            cursor = plan_probe(report)
        except Exception:
            cursor = None

    return RoundObservation(
        action_fps=frozenset(action_fps),
        fact_digests=frozenset(facts),
        error_codes=frozenset(errors),
        file_digests=files,
        test_result=test_result,
        plan_cursor=cursor,
    )


def _brief(text: str, limit: int = 80) -> str:
    """截断过长的指纹/描述，保持叫停信息可读。"""
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


# 计划游标"尚未记录过"的哨兵：None 是合法的"探针没给游标"，不能混用
_UNSET: Any = object()


class ProgressGuard:
    """无进展（死循环）护栏：实现 GuardPolicy 协议。

    每轮工具批次定稿后由 finish_turn 钩子调用 :meth:`after_turn`：
    命中任一强进展维度就清零停滞计数；连续 stagnation_window 轮无进展
    （且没有可用弱进展续命）则返回 action="end" / code=NO_PROGRESS 的叫停裁决。

    状态按 run 自动隔离：每个 run() 的 round_no 从 1 开始，
    after_turn 收到 round_no == 1 时清空上一轮 run 留下的全部状态。
    """

    def __init__(
        self,
        *,
        stagnation_window: int = DEFAULT_STAGNATION_WINDOW,
        weak_progress_budget: int = DEFAULT_WEAK_PROGRESS_BUDGET,
        file_extractor: FileDigestExtractor = extract_file_digests,
        test_extractor: TestResultExtractor = extract_test_result,
        plan_probe: PlanProbe | None = None,
    ) -> None:
        """初始化护栏。

        Args:
            stagnation_window: 连续无进展多少轮后叫停（正数）。
            weak_progress_budget: 弱进展（错误类型变化）最多重置几次停滞计数
                （非负数；0 表示错误类型变化不算进展）。
            file_extractor: 文件观察提取器。
            test_extractor: 测试结果提取器。
            plan_probe: 计划探针；为 None 时"计划是否推进"维度中性。

        Raises:
            ValueError: stagnation_window 不是正数，或 weak_progress_budget 为负数。
        """
        if stagnation_window <= 0:
            raise ValueError(
                f"stagnation_window must be positive, got {stagnation_window}"
            )
        if weak_progress_budget < 0:
            raise ValueError(
                "weak_progress_budget must be non-negative, "
                f"got {weak_progress_budget}"
            )
        self._stagnation_window = stagnation_window
        self._weak_progress_budget = weak_progress_budget
        self._file_extractor = file_extractor
        self._test_extractor = test_extractor
        self._plan_probe = plan_probe
        self._seen_actions: set[str] = set()
        self._seen_facts: set[str] = set()
        self._file_digests: dict[str, str] = {}
        self._last_test: TestResult | None = None
        self._last_plan: Any = _UNSET
        self._last_errors: frozenset[str] = frozenset()
        self._streak = 0
        self._weak_used = 0

    @property
    def stagnation_window(self) -> int:
        """连续无进展多少轮后叫停。"""
        return self._stagnation_window

    @property
    def streak(self) -> int:
        """当前连续无进展轮数。"""
        return self._streak

    def reset(self) -> None:
        """清空全部跨轮状态（新会话/新 run 重新计数）。"""
        self._seen_actions = set()
        self._seen_facts = set()
        self._file_digests = {}
        self._last_test = None
        self._last_plan = _UNSET
        self._last_errors = frozenset()
        self._streak = 0
        self._weak_used = 0

    def after_turn(self, report: TurnReport) -> GuardVerdict | None:
        """裁决是否继续下一轮：连续无进展达到阈值叫停，否则放行。

        Args:
            report: 本轮定稿的 TurnReport（含本轮 tool_calls 与 tool_results）。

        Returns:
            叫停裁决（action="end"、code=NO_PROGRESS）；放行返回 None。
        """
        if report.round_no <= 1:
            self.reset()

        observation = observe_round(
            report,
            file_extractor=self._file_extractor,
            test_extractor=self._test_extractor,
            plan_probe=self._plan_probe,
        )

        # 维度 2：文件内容是否变化（同一观察请求再次读取，内容 digest 变了）
        file_changed = False
        for key, digest in observation.file_digests.items():
            previous = self._file_digests.get(key)
            if previous is not None and previous != digest:
                file_changed = True
            self._file_digests[key] = digest

        # 维度 3：测试结果是否改善（恶化或持平都不算）
        test_improved = False
        if observation.test_result is not None:
            if self._last_test is not None and is_test_improved(
                self._last_test, observation.test_result
            ):
                test_improved = True
            self._last_test = observation.test_result

        # 维度 4：是否新增可验证事实（历史从未见过的成功结果摘要）
        new_facts = observation.fact_digests - self._seen_facts
        self._seen_facts |= observation.fact_digests

        # 维度 5：计划是否向前推进（可插拔计划探针）
        plan_progressed = False
        if observation.plan_cursor is not None:
            if self._last_plan is not _UNSET and plan_advanced(
                self._last_plan, observation.plan_cursor
            ):
                plan_progressed = True
            self._last_plan = observation.plan_cursor

        # 维度 6：错误类型是否变化（弱进展：首次报错不算变化，受预算限制）
        error_changed = (
            bool(self._last_errors)
            and bool(observation.error_codes)
            and observation.error_codes != self._last_errors
        )
        self._last_errors = observation.error_codes

        # 维度 1：相同动作重复调用（负向证据，本身不构成进展）
        repeated_actions = (
            bool(observation.action_fps)
            and observation.action_fps <= self._seen_actions
        )
        self._seen_actions |= observation.action_fps

        if file_changed or test_improved or new_facts or plan_progressed:
            self._streak = 0
        elif error_changed and self._weak_used < self._weak_progress_budget:
            self._weak_used += 1
            self._streak = 0
        else:
            self._streak += 1

        if self._streak < self._stagnation_window:
            return None

        return GuardVerdict(
            action="end",
            code=CODE_NO_PROGRESS,
            message=self._stop_message(observation, repeated_actions),
            completed=False,
        )

    def _stop_message(
        self, observation: RoundObservation, repeated_actions: bool
    ) -> str:
        """构造带停滞证据的叫停说明。"""
        parts = [
            f"连续 {self._streak} 轮没有取得实质进展"
            "（无新事实、文件未变、测试无改善、计划未推进）"
        ]
        if repeated_actions:
            shown = "，".join(_brief(item) for item in sorted(observation.action_fps))
            parts.append(f"重复调用：{shown}")
        if observation.error_codes:
            parts.append("错误未变：" + "，".join(sorted(observation.error_codes)))
        return "；".join(parts)
