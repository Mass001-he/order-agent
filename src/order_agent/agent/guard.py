"""LoopGuard：把"什么时候该停"从 loop 内核上移到可插拔的护栏策略层。

分工：
- AgentLoop 只负责跑轮次，并在"默认调度将进入下一轮"之前回调
  finish_turn(report)，把本轮事实交给护栏；
- GuardPolicy 根据 TurnReport 决定放行（返回 None / action="continue"）
  或叫停（返回 action="end" 的 GuardVerdict）；
- LoopGuard 汇总一组策略（按序询问，首个非 None 裁决生效），并提供 finalize：
  把 loop 内核的原始停止事实（LoopResult）按严格模式映射成对外 RunOutcome。

严格模式（显式完成声明）：
- 自然停（模型不再调工具）不算完成：status="completed"、code="NATURAL_STOP"、
  completed=False、artifact=None；
- 只有 terminal 工具（如 finish_task）整批成功执行，或护栏显式裁决
  completed=True，才得到 completed=True 并携带 artifact；
- 其余（截断 / LLM 异常 / 中止 / 护栏异常）都是非完成态，分别映射为
  failed / aborted；护栏异常走 fail-closed（code="GUARD_ERROR"）。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from .contracts import (
    CODE_ABORTED,
    CODE_GUARD_ERROR,
    CODE_LLM_ERROR,
    CODE_MAX_TURNS_EXCEEDED,
    CODE_NATURAL_STOP,
    CODE_OUTPUT_TRUNCATED,
    CODE_STOP_REQUESTED,
    CODE_TASK_COMPLETED,
    GuardVerdict,
    LoopResult,
    RunOutcome,
    TurnReport,
)

# 默认最大轮次：护栏层兜底上限（loop 内核本身不设轮次上限）
DEFAULT_MAX_ROUNDS = 12


@runtime_checkable
class GuardPolicy(Protocol):
    """轮次护栏策略协议。

    实现者只需回答一个回合问题：本轮结果定稿、默认调度即将继续下一轮时，
    是放行（None / action="continue"）还是叫停（action="end"）。
    """

    def after_turn(self, report: TurnReport) -> GuardVerdict | None:
        """裁决是否继续下一轮；返回 None 表示放行。"""
        ...


class MaxRoundsGuard:
    """最大轮次护栏：消耗完 max_rounds 轮且仍需继续时叫停。

    仅在"默认调度会继续下一轮"的轮次计数（自然停、terminal 终止不会走到这里），
    因此第 N 轮恰好自然收束时不会被误报为超限。
    """

    def __init__(self, max_rounds: int = DEFAULT_MAX_ROUNDS) -> None:
        """初始化护栏。

        Args:
            max_rounds: 允许与模型交互的最大轮次（正数）。

        Raises:
            ValueError: max_rounds 不是正数。
        """
        if max_rounds <= 0:
            raise ValueError(f"max_rounds must be positive, got {max_rounds}")
        self._max_rounds = max_rounds

    @property
    def max_rounds(self) -> int:
        """允许的最大轮次数。"""
        return self._max_rounds

    def after_turn(self, report: TurnReport) -> GuardVerdict | None:
        """轮次未耗尽放行；耗尽且仍需继续下一轮时叫停。"""
        if not report.will_continue or report.round_no < self._max_rounds:
            return None
        return GuardVerdict(
            action="end",
            code=CODE_MAX_TURNS_EXCEEDED,
            message=f"任务未完成，已达到 {self._max_rounds} 轮上限",
            completed=False,
        )


class LoopGuard:
    """组合护栏：按序询问策略，并把 LoopResult 严格映射为 RunOutcome。

    策略异常不在这里吞掉：由 AgentLoop 捕获并按 fail-closed 收束
    （failed / GUARD_ERROR），这样异常语义集中在内核的一处。
    """

    def __init__(self, policies: Sequence[GuardPolicy] = ()) -> None:
        """初始化组合护栏。

        Args:
            policies: 护栏策略列表，按序询问，首个非 None 的裁决生效。
        """
        self._policies = tuple(policies)

    @property
    def policies(self) -> tuple[GuardPolicy, ...]:
        """当前注册的策略（副本）。"""
        return self._policies

    def after_turn(self, report: TurnReport) -> GuardVerdict | None:
        """按序询问各策略；首个非 None 的裁决生效，全部放行返回 None。"""
        for policy in self._policies:
            verdict = policy.after_turn(report)
            if verdict is not None:
                return verdict
        return None

    def finalize(self, result: LoopResult) -> RunOutcome:
        """把 loop 内核的原始停止事实映射为对外 RunOutcome（严格模式）。"""
        return finalize_outcome(result)


def finalize_outcome(result: LoopResult) -> RunOutcome:
    """LoopResult -> RunOutcome 的唯一映射（严格模式）。

    映射表：
    - natural        → completed / NATURAL_STOP / completed=False（自然停不算完成）
    - tool_terminate → completed / TASK_COMPLETED / completed=True + artifact
    - policy_stop    → 裁决 completed=True 时 completed / 裁决 code + artifact；
                       否则 stopped / 裁决 code
    - guard_error    → failed / GUARD_ERROR（护栏异常 fail-closed；text 保留）
    - length         → failed / OUTPUT_TRUNCATED（text 保留部分文本）
    - error          → failed / LLM_ERROR（text 保留部分文本）
    - aborted        → aborted / ABORTED（message 注明中止原因；text 保留部分文本）

    Args:
        result: loop 内核给出的原始停止事实。

    Returns:
        对外的 RunOutcome。

    Raises:
        ValueError: stop_kind 不在约定枚举内。
    """
    kind = result.stop_kind

    if kind == "natural":
        # 严格模式：自然停只代表模型结束了回复，不代表任务完成
        return RunOutcome(
            status="completed",
            code=CODE_NATURAL_STOP,
            completed=False,
            message="模型已结束回复，但未显式声明任务完成",
            text=result.text,
        )

    if kind == "tool_terminate":
        termination = result.termination
        if termination is None:
            # 防御：tool_terminate 必须携带完成声明，缺失按护栏错误 fail-closed
            return RunOutcome(
                status="failed",
                code=CODE_GUARD_ERROR,
                message="tool_terminate 缺少完成声明",
                text=result.text,
            )
        return RunOutcome(
            status="completed",
            code=CODE_TASK_COMPLETED,
            completed=True,
            artifact=termination.artifact,
            message=termination.message or "任务已完成",
            text=result.text,
        )

    if kind == "policy_stop":
        verdict = result.verdict
        if verdict is None or verdict.action != "end":
            # 防御：policy_stop 必须来自 end 裁决，缺失按通用叫停处理
            return RunOutcome(
                status="stopped",
                code=CODE_STOP_REQUESTED,
                message="本轮已被护栏停止。",
                text=result.text,
            )
        if verdict.completed:
            return RunOutcome(
                status="completed",
                code=verdict.code or CODE_TASK_COMPLETED,
                completed=True,
                artifact=verdict.artifact,
                message=verdict.message,
                text=result.text,
            )
        return RunOutcome(
            status="stopped",
            code=verdict.code or CODE_STOP_REQUESTED,
            completed=False,
            message=verdict.message,
            text=result.text,
        )

    if kind == "guard_error":
        return RunOutcome(
            status="failed",
            code=CODE_GUARD_ERROR,
            message=result.error or "护栏执行异常",
            text=result.text,
        )

    if kind == "length":
        return RunOutcome(
            status="failed",
            code=CODE_OUTPUT_TRUNCATED,
            message="模型输出因长度限制被截断，本轮未完成",
            text=result.text,
        )

    if kind == "error":
        return RunOutcome(
            status="failed",
            code=CODE_LLM_ERROR,
            message="模型输出异常结束，本轮未完成",
            text=result.text,
        )

    if kind == "aborted":
        reason = result.abort_reason or "user"
        return RunOutcome(
            status="aborted",
            code=CODE_ABORTED,
            message=f"本轮已中止（{reason}）",
            text=result.text,
            abort_reason=reason,
        )

    raise ValueError(f"未知 stop_kind: {kind!r}")
