"""计划存储（PlanStore）测试：DAG 校验、状态机、版本乐观锁、修订预算与事件历史。

同一套用例同时跑内存实现与 SQLite 实现（子类共用规则，语义必须一致）。
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from order_agent.planning import (
    DEFAULT_MAX_REVISIONS,
    DependencyChange,
    InMemoryPlanStore,
    PatchPlanInput,
    PlanStore,
    ReplaceStepSpec,
    SkipStepSpec,
    SqlitePlanStore,
    StepSpec,
)
from order_agent.runtime.contracts import ToolBusinessError


def _spec(
    step_id: str,
    *,
    depends_on: Sequence[str] = (),
    criteria: Sequence[str] = (),
) -> StepSpec:
    """构造一个步骤规格（objective 固定可读文本）。"""
    return StepSpec(
        id=step_id,
        objective=f"完成 {step_id}",
        depends_on=list(depends_on),
        success_criteria=list(criteria),
    )


def _expect_error(code: str, fn) -> ToolBusinessError:
    """断言调用抛出指定 code 的业务错误。"""
    with pytest.raises(ToolBusinessError) as excinfo:
        fn()
    assert excinfo.value.code == code
    return excinfo.value


@pytest.fixture(params=["memory", "sqlite"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[PlanStore]:
    """参数化 fixture：内存实现与 SQLite 实现各跑一遍同一套断言。"""
    if request.param == "memory":
        backend: PlanStore = InMemoryPlanStore()
    else:
        backend = SqlitePlanStore(tmp_path / "plans.db")
    yield backend
    backend.close()


# ---------------------------------------------------------------- 创建与校验


def test_create_plan_persists_plan_and_created_event(store: PlanStore) -> None:
    """创建计划：version=1、步骤全部 pending、落 created 事件、可按 trace 查活跃计划。"""
    plan = store.create_plan(
        goal="帮我点一杯咖啡",
        constraints=["只允许只读操作", "  "],
        steps=[_spec("s1"), _spec("s2", depends_on=["s1"], criteria=["拿到门店列表"])],
        trace_id="trace-1",
        user_id="cust-1001",
        tenant_id="tenant_a",
    )

    assert plan.plan_id.startswith("plan-")
    assert plan.status == "active"
    assert plan.version == 1
    assert plan.revision_count == 0
    assert plan.max_revisions == DEFAULT_MAX_REVISIONS
    assert plan.constraints == ["只允许只读操作"]
    assert [step.status for step in plan.steps] == ["pending", "pending"]
    assert plan.steps[0].attempts == 0

    loaded = store.get_plan(plan.plan_id)
    assert loaded is not None
    assert loaded.goal == "帮我点一杯咖啡"
    assert loaded.trace_id == "trace-1"

    events = store.list_events(plan.plan_id)
    assert [event.event_type for event in events] == ["created"]
    assert events[0].payload["step_count"] == 2

    # find_active 按 trace_id 隔离
    assert store.find_active(trace_id="trace-1") is not None
    assert store.find_active(trace_id="trace-other") is None
    # 不限定 trace 时能取到
    assert store.find_active() is not None


def test_get_plan_returns_isolated_copy(store: PlanStore) -> None:
    """返回副本：外部修改返回值不会污染存储。"""
    plan = store.create_plan(goal="目标", steps=[_spec("s1")])
    plan.steps[0].status = "completed"
    plan.goal = "被篡改"

    loaded = store.get_plan(plan.plan_id)
    assert loaded is not None
    assert loaded.goal == "目标"
    assert loaded.steps[0].status == "pending"


def test_get_unknown_plan_returns_none(store: PlanStore) -> None:
    """查询不存在的计划返回 None（而不是抛错）。"""
    assert store.get_plan("plan-missing") is None
    assert store.list_events("plan-missing") == []


def test_create_plan_rejects_empty_goal_and_bad_budget(store: PlanStore) -> None:
    """goal 空白、修订预算为负都会被拒绝。"""
    _expect_error(
        "PLAN_REQUIRES_GOAL",
        lambda: store.create_plan(goal="   ", steps=[_spec("s1")]),
    )
    _expect_error(
        "PLAN_INVALID_MAX_REVISIONS",
        lambda: store.create_plan(
            goal="目标", steps=[_spec("s1")], max_revisions=-1
        ),
    )


def test_create_plan_rejects_invalid_dag(store: PlanStore) -> None:
    """DAG 不变量：非空、id 唯一、依赖存在、无自环/环。"""
    _expect_error(
        "PLAN_REQUIRES_STEPS",
        lambda: store.create_plan(goal="目标", steps=[]),
    )
    _expect_error(
        "PLAN_DUPLICATE_STEP",
        lambda: store.create_plan(goal="目标", steps=[_spec("s1"), _spec("s1")]),
    )
    _expect_error(
        "PLAN_UNKNOWN_DEPENDENCY",
        lambda: store.create_plan(goal="目标", steps=[_spec("s1", depends_on=["ghost"])]),
    )
    _expect_error(
        "PLAN_DEPENDENCY_CYCLE",
        lambda: store.create_plan(goal="目标", steps=[_spec("s1", depends_on=["s1"])]),
    )
    _expect_error(
        "PLAN_DEPENDENCY_CYCLE",
        lambda: store.create_plan(
            goal="目标",
            steps=[
                _spec("s1", depends_on=["s2"]),
                _spec("s2", depends_on=["s1"]),
            ],
        ),
    )
    # 校验失败不落库
    assert store.list_plans() == []


# ---------------------------------------------------------------- 步骤状态机


def test_step_lifecycle_and_auto_completion(store: PlanStore) -> None:
    """pending -> in_progress -> completed；依赖满足才就绪；最后一步完成自动收口。"""
    plan = store.create_plan(
        goal="两步任务",
        steps=[_spec("s1"), _spec("s2", depends_on=["s1"])],
        trace_id="t-1",
    )

    # start 前先校验依赖：s2 依赖未完成的 s1 -> 未就绪
    _expect_error("PLAN_STEP_NOT_READY", lambda: store.start_step(plan.plan_id, "s2"))

    started = store.start_step(plan.plan_id, "s1")
    assert started.steps[0].status == "in_progress"
    assert started.steps[0].attempts == 1
    assert started.version == 1  # 步骤迁移不改变修订版本号

    # 幂等：重复 start 不重复计 attempts、不追加事件
    again = store.start_step(plan.plan_id, "s1")
    assert again.steps[0].attempts == 1
    assert [e.event_type for e in store.list_events(plan.plan_id)].count(
        "step_started"
    ) == 1

    # 完成必须带非空 observation
    _expect_error(
        "PLAN_COMPLETION_REQUIRES_OBSERVATION",
        lambda: store.complete_step(plan.plan_id, "s1", "   "),
    )

    after_s1 = store.complete_step(plan.plan_id, "s1", "已拿到门店列表")
    assert after_s1.status == "active"
    assert after_s1.steps[0].status == "completed"
    assert after_s1.steps[0].observations == ["已拿到门店列表"]

    # 已完成的步骤不能再完成或重复开始
    _expect_error(
        "PLAN_STEP_NOT_RUNNING",
        lambda: store.complete_step(plan.plan_id, "s1", "重复观测"),
    )
    _expect_error(
        "PLAN_STEP_INVALID_TRANSITION",
        lambda: store.start_step(plan.plan_id, "s1"),
    )

    # 依赖满足后 s2 可开始
    store.start_step(plan.plan_id, "s2")
    completed = store.complete_step(plan.plan_id, "s2", "已下单成功")
    assert completed.status == "completed"
    assert store.find_active(trace_id="t-1") is None

    events = store.list_events(plan.plan_id)
    assert [event.event_type for event in events] == [
        "created",
        "step_started",
        "step_completed",
        "step_started",
        "step_completed",
        "plan_completed",
    ]

    # 已完成计划拒绝任何推进/修订/取消
    _expect_error(
        "PLAN_NOT_ACTIVE", lambda: store.start_step(plan.plan_id, "s2")
    )
    _expect_error(
        "PLAN_NOT_ACTIVE",
        lambda: store.patch_plan(
            plan.plan_id,
            PatchPlanInput(
                plan_id=plan.plan_id,
                reason="改计划",
                expected_version=1,
                skip_step=SkipStepSpec(step_id="s2", reason="跳过"),
            ),
        ),
    )
    _expect_error(
        "PLAN_NOT_ACTIVE", lambda: store.cancel_plan(plan.plan_id, "取消")
    )


def test_fail_and_block_transitions(store: PlanStore) -> None:
    """fail / block 记录原因；completed 步骤不能再标记失败或阻塞。"""
    plan = store.create_plan(
        goal="异常路径", steps=[_spec("s1"), _spec("s2"), _spec("s3")]
    )

    failed = store.fail_step(plan.plan_id, "s1", "接口报库存不足")
    assert failed.steps[0].status == "failed"
    assert failed.steps[0].last_error == "接口报库存不足"

    blocked = store.block_step(plan.plan_id, "s2", "缺少权限")
    assert blocked.steps[1].status == "blocked"
    assert blocked.steps[1].last_error == "缺少权限"

    # 失败的步骤重新开始 -> 非 pending 不允许
    _expect_error(
        "PLAN_STEP_INVALID_TRANSITION", lambda: store.start_step(plan.plan_id, "s1")
    )

    store.start_step(plan.plan_id, "s3")
    store.complete_step(plan.plan_id, "s3", "完成")
    _expect_error(
        "PLAN_STEP_INVALID_TRANSITION", lambda: store.fail_step(plan.plan_id, "s3", "x")
    )
    _expect_error(
        "PLAN_STEP_INVALID_TRANSITION",
        lambda: store.block_step(plan.plan_id, "s3", "x"),
    )

    # 有 failed/blocked 时计划不算完成
    current = store.get_plan(plan.plan_id)
    assert current is not None
    assert current.status == "active"


def test_unknown_plan_and_step_errors(store: PlanStore) -> None:
    """不存在的计划/步骤返回明确错误码。"""
    _expect_error("PLAN_NOT_FOUND", lambda: store.start_step("plan-ghost", "s1"))

    plan = store.create_plan(goal="目标", steps=[_spec("s1")])
    _expect_error("PLAN_UNKNOWN_STEP", lambda: store.start_step(plan.plan_id, "ghost"))
    _expect_error(
        "PLAN_UNKNOWN_STEP",
        lambda: store.complete_step(plan.plan_id, "ghost", "观测"),
    )


def test_expected_version_conflict_on_step_transition(store: PlanStore) -> None:
    """步骤迁移同样受版本乐观锁约束。"""
    plan = store.create_plan(goal="目标", steps=[_spec("s1")])

    _expect_error(
        "PLAN_VERSION_CONFLICT",
        lambda: store.start_step(plan.plan_id, "s1", expected_version=99),
    )
    started = store.start_step(plan.plan_id, "s1", expected_version=1)
    assert started.steps[0].status == "in_progress"


# ---------------------------------------------------------------- 局部修订 patch


def test_patch_replace_step_rewires_dependents_atomically(store: PlanStore) -> None:
    """replace_step：旧步骤 skipped、新步骤插入、下游依赖原子改接到新步骤。"""
    plan = store.create_plan(
        goal="替换步骤",
        steps=[_spec("s1"), _spec("s2", depends_on=["s1"])],
        max_revisions=1,
    )

    patched = store.patch_plan(
        plan.plan_id,
        PatchPlanInput(
            plan_id=plan.plan_id,
            reason="方案调整：换一种查询方式",
            expected_version=1,
            replace_step=ReplaceStepSpec(
                old_step_id="s1",
                new_step=StepSpec(id="s1b", objective="换用新接口查询门店"),
            ),
            add_steps=[_spec("s3", depends_on=["s1b"])],
        ),
    )

    assert patched.version == 2
    assert patched.revision_count == 1
    assert [step.id for step in patched.steps] == ["s1", "s1b", "s2", "s3"]
    assert patched.steps[0].status == "skipped"
    assert patched.steps[1].status == "pending"
    assert patched.steps[2].depends_on == ["s1b"]  # 下游依赖自动改接
    assert patched.steps[3].depends_on == ["s1b"]

    events = store.list_events(plan.plan_id)
    assert events[-1].event_type == "patched"
    assert events[-1].version == 2
    assert "replace:s1->s1b" in events[-1].payload["changes"]

    # 旧版本提交被拒绝（乐观并发）
    _expect_error(
        "PLAN_VERSION_CONFLICT",
        lambda: store.patch_plan(
            plan.plan_id,
            PatchPlanInput(
                plan_id=plan.plan_id,
                reason="过期版本",
                expected_version=1,
                add_steps=[_spec("s4")],
            ),
        ),
    )

    # 修订预算已用尽（max_revisions=1）
    _expect_error(
        "PLAN_MAX_REVISIONS_EXCEEDED",
        lambda: store.patch_plan(
            plan.plan_id,
            PatchPlanInput(
                plan_id=plan.plan_id,
                reason="再改一次",
                expected_version=2,
                add_steps=[_spec("s5")],
            ),
        ),
    )


def test_patch_skip_requires_rewire_and_set_dependencies(store: PlanStore) -> None:
    """skip 前必须先改接下游依赖；set_dependencies 整体替换并去重。"""
    plan = store.create_plan(
        goal="跳过步骤",
        steps=[_spec("s1"), _spec("s2", depends_on=["s1"])],
    )

    _expect_error(
        "PLAN_SKIP_REQUIRES_REWIRE",
        lambda: store.patch_plan(
            plan.plan_id,
            PatchPlanInput(
                plan_id=plan.plan_id,
                reason="跳过 s1",
                expected_version=1,
                skip_step=SkipStepSpec(step_id="s1", reason="不需要了"),
            ),
        ),
    )

    patched = store.patch_plan(
        plan.plan_id,
        PatchPlanInput(
            plan_id=plan.plan_id,
            reason="s2 不再依赖 s1，跳过 s1",
            expected_version=1,
            set_dependencies=[
                DependencyChange(step_id="s2", depends_on=[])
            ],
            skip_step=SkipStepSpec(step_id="s1", reason="不需要了"),
        ),
    )
    assert patched.steps[0].status == "skipped"
    assert patched.steps[1].depends_on == []
    assert patched.version == 2

    # 只剩 s2：开始并完成 -> 计划完成（至少一个 completed 即可）
    store.start_step(plan.plan_id, "s2")
    done = store.complete_step(plan.plan_id, "s2", "完成剩余步骤")
    assert done.status == "completed"


def test_patch_validation_errors_and_atomicity(store: PlanStore) -> None:
    """patch 的输入约束与失败回滚：任何一步校验失败，原计划不变。"""
    plan = store.create_plan(goal="原子性", steps=[_spec("s1"), _spec("s2")])

    _expect_error(
        "PLAN_PATCH_REQUIRES_CHANGE",
        lambda: store.patch_plan(
            plan.plan_id,
            PatchPlanInput(
                plan_id=plan.plan_id, reason="没给变更", expected_version=1
            ),
        ),
    )
    _expect_error(
        "PLAN_REVISION_REQUIRES_REASON",
        lambda: store.patch_plan(
            plan.plan_id,
            PatchPlanInput(
                plan_id=plan.plan_id,
                reason="   ",
                expected_version=1,
                add_steps=[_spec("s3")],
            ),
        ),
    )
    _expect_error(
        "PLAN_DUPLICATE_STEP",
        lambda: store.patch_plan(
            plan.plan_id,
            PatchPlanInput(
                plan_id=plan.plan_id,
                reason="重复追加",
                expected_version=1,
                add_steps=[_spec("s1")],
            ),
        ),
    )

    # 组合变更里有一项失败（依赖指向不存在步骤）：整笔不提交
    _expect_error(
        "PLAN_UNKNOWN_DEPENDENCY",
        lambda: store.patch_plan(
            plan.plan_id,
            PatchPlanInput(
                plan_id=plan.plan_id,
                reason="先替换再改到不存在的依赖",
                expected_version=1,
                replace_step=ReplaceStepSpec(
                    old_step_id="s1", new_step=StepSpec(id="s1b", objective="新步骤")
                ),
                set_dependencies=[
                    DependencyChange(step_id="s2", depends_on=["ghost"])
                ],
            ),
        ),
    )
    unchanged = store.get_plan(plan.plan_id)
    assert unchanged is not None
    assert unchanged.version == 1
    assert unchanged.revision_count == 0
    assert [step.id for step in unchanged.steps] == ["s1", "s2"]

    # 替换后的新 id 与已有步骤冲突同样被拒
    _expect_error(
        "PLAN_DUPLICATE_STEP",
        lambda: store.patch_plan(
            plan.plan_id,
            PatchPlanInput(
                plan_id=plan.plan_id,
                reason="新 id 冲突",
                expected_version=1,
                replace_step=ReplaceStepSpec(
                    old_step_id="s1", new_step=StepSpec(id="s2", objective="冲突")
                ),
            ),
        ),
    )


# ---------------------------------------------------------------- 重规划 replan


def test_replan_keeps_completed_and_replaces_remaining(store: PlanStore) -> None:
    """replan：保留 completed/skipped，未完成步骤移除，新步骤可依赖已完成步骤。"""
    plan = store.create_plan(
        goal="路线失效重规划",
        steps=[_spec("s1"), _spec("s2"), _spec("s3", depends_on=["s2"])],
        max_revisions=DEFAULT_MAX_REVISIONS,
    )
    store.start_step(plan.plan_id, "s1")
    store.complete_step(plan.plan_id, "s1", "已完成第一步")

    replanned = store.replan(
        plan.plan_id,
        reason="原路线 s2 接口下线",
        expected_version=1,
        remaining_steps=[
            _spec("s2b", depends_on=["s1"]),
            _spec("s3b", depends_on=["s2b"]),
        ],
    )

    assert replanned.version == 2
    assert replanned.revision_count == 1
    assert [step.id for step in replanned.steps] == ["s1", "s2b", "s3b"]
    assert replanned.steps[0].status == "completed"
    assert replanned.steps[1].status == "pending"
    assert replanned.steps[1].depends_on == ["s1"]

    events = store.list_events(plan.plan_id)
    assert events[-1].event_type == "replanned"
    assert events[-1].payload["replaced"] == ["s2", "s3"]
    assert events[-1].payload["added"] == ["s2b", "s3b"]

    # 新步骤不能依赖已被移除的旧步骤
    _expect_error(
        "PLAN_UNKNOWN_DEPENDENCY",
        lambda: store.replan(
            plan.plan_id,
            reason="依赖旧步骤",
            expected_version=2,
            remaining_steps=[_spec("s4", depends_on=["s2"])],
        ),
    )
    # 新步骤 id 不能与保留步骤冲突
    _expect_error(
        "PLAN_DUPLICATE_STEP",
        lambda: store.replan(
            plan.plan_id,
            reason="id 冲突",
            expected_version=2,
            remaining_steps=[_spec("s1")],
        ),
    )
    # 剩余步骤为空 / 理由为空 / 版本过期
    _expect_error(
        "PLAN_REQUIRES_REMAINING_STEPS",
        lambda: store.replan(
            plan.plan_id, reason="x", expected_version=2, remaining_steps=[]
        ),
    )
    _expect_error(
        "PLAN_REVISION_REQUIRES_REASON",
        lambda: store.replan(
            plan.plan_id,
            reason="  ",
            expected_version=2,
            remaining_steps=[_spec("s4")],
        ),
    )
    _expect_error(
        "PLAN_VERSION_CONFLICT",
        lambda: store.replan(
            plan.plan_id,
            reason="旧版本",
            expected_version=1,
            remaining_steps=[_spec("s4")],
        ),
    )


def test_replan_respects_revision_budget(store: PlanStore) -> None:
    """replan 与 patch 共用修订预算：用尽后拒绝重规划，计划保持不变。"""
    plan = store.create_plan(
        goal="无预算重规划", steps=[_spec("s1"), _spec("s2")], max_revisions=0
    )
    _expect_error(
        "PLAN_MAX_REVISIONS_EXCEEDED",
        lambda: store.replan(
            plan.plan_id,
            reason="想改",
            expected_version=1,
            remaining_steps=[_spec("s2b")],
        ),
    )
    current = store.get_plan(plan.plan_id)
    assert current is not None
    assert [step.id for step in current.steps] == ["s1", "s2"]


# ---------------------------------------------------------------- 取消 cancel


def test_cancel_plan_is_idempotent_and_blocks_further_changes(store: PlanStore) -> None:
    """取消后不可再推进；重复取消幂等不追加事件；空理由拒绝。"""
    plan = store.create_plan(goal="取消计划", steps=[_spec("s1")])

    _expect_error(
        "PLAN_CANCEL_REQUIRES_REASON", lambda: store.cancel_plan(plan.plan_id, " ")
    )

    cancelled = store.cancel_plan(plan.plan_id, "用户不需要了")
    assert cancelled.status == "cancelled"
    event_count = len(store.list_events(plan.plan_id))

    again = store.cancel_plan(plan.plan_id, "重复取消")
    assert again.status == "cancelled"
    assert len(store.list_events(plan.plan_id)) == event_count

    _expect_error("PLAN_NOT_ACTIVE", lambda: store.start_step(plan.plan_id, "s1"))
    assert store.find_active() is None


# ---------------------------------------------------------------- 列表与持久化


def test_list_plans_filters_by_status_and_trace(store: PlanStore) -> None:
    """list_plans 支持状态/trace 过滤；find_active 只找 active。"""
    first = store.create_plan(goal="计划一", steps=[_spec("s1")], trace_id="t-1")
    second = store.create_plan(goal="计划二", steps=[_spec("s1")], trace_id="t-2")
    store.cancel_plan(first.plan_id, "取消计划一")

    all_plans = store.list_plans()
    assert {plan.plan_id for plan in all_plans} == {first.plan_id, second.plan_id}
    assert len(all_plans) == 2

    active = store.list_plans(status="active")
    assert [plan.goal for plan in active] == ["计划二"]

    cancelled = store.list_plans(status="cancelled")
    assert [plan.plan_id for plan in cancelled] == [first.plan_id]

    by_trace = store.list_plans(trace_id="t-2")
    assert [plan.goal for plan in by_trace] == ["计划二"]

    assert store.find_active(trace_id="t-1") is None
    assert store.find_active(trace_id="t-2") is not None
    assert len(store.list_plans(limit=1)) == 1


def test_sqlite_store_persists_across_reopen(tmp_path: Path) -> None:
    """SQLite 实现：关闭后重新打开，计划与事件历史完整恢复。"""
    db_path = tmp_path / "persist-plans.db"
    first = SqlitePlanStore(db_path)
    try:
        plan = first.create_plan(
            goal="持久化验证",
            constraints=["只读"],
            steps=[_spec("s1"), _spec("s2", depends_on=["s1"])],
            trace_id="trace-persist",
        )
        first.start_step(plan.plan_id, "s1")
        first.complete_step(plan.plan_id, "s1", "观测一")
        plan_id = plan.plan_id
    finally:
        first.close()

    reopened = SqlitePlanStore(db_path)
    try:
        loaded = reopened.get_plan(plan_id)
        assert loaded is not None
        assert loaded.goal == "持久化验证"
        assert loaded.constraints == ["只读"]
        assert loaded.trace_id == "trace-persist"
        assert loaded.steps[0].status == "completed"
        assert loaded.steps[0].observations == ["观测一"]
        assert loaded.steps[1].status == "pending"
        assert loaded.steps[1].depends_on == ["s1"]
        assert [event.event_type for event in reopened.list_events(plan_id)] == [
            "created",
            "step_started",
            "step_completed",
        ]
    finally:
        reopened.close()
