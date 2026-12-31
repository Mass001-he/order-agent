# Planning（显式计划）技术文档

> 本文档描述 order-agent 的 planning 功能：从数据契约、计划存储与状态机、确定性执行辅助、
> 七个计划工具、提示词、运行时装配，到测试与后续扩展。  
> 当前阶段：**契约、存储、执行辅助、七个工具 handler、提示词与运行时装配均已实现**
> （create_plan / replan 内部调用注入的 LLM 拆解步骤；其余为 Store 转接）。
>
> 人工验证流程（终端 `--show-tools` 实时输出、`/plan` 与 `--show-plan` 查看、证据落库与步骤关联、
> 实测样例）见 [planning-verification.md](./planning-verification.md)。

---

## 1. 目标流程与实现落点

目标流程（用户最初定义的闭环）：

```
User -> Agent: 我要完成任务
  -> LLM 判断：需要规划
  -> LLM 调 create_plan(goal, constraints)
       工具内部：校验 -> LLM 拆解步骤 -> 入库生成 plan_id
  -> 工具返回：plan_id + 摘要 + 可执行步骤（ready_steps）
  -> Executor 加载 plan_id，按 DAG 推进步骤
  -> 步骤执行完成，带回观测（observation）
  -> LLM 评估观测：
       正常       -> update_plan_step 继续下一步
       局部不对   -> patch_plan（结构化局部修订）
       路线失效   -> replan（重建剩余步骤）
       做不了     -> cancel_plan（终止并保留记录）
  -> 所有必要步骤跑完 + 目标校验通过 -> plan completed
  -> finish_task 放行，返回最终结果
```

| 流程节点 | 代码落点 | 说明 |
| --- | --- | --- |
| LLM 判断是否需要规划 | `agent/prompts.py::PLANNING_PROMPT` + `planning/executor.py::render_card` | 提示词是软约束；每轮进度卡把活跃计划事实注入 system 前缀 |
| `create_plan` 校验/拆解/入库 | `planning/tools.py::make_create_plan_handler` + `planning/prompts.py` + `planning/store.py::create_plan` | 校验 goal/单活跃计划 → 调拆解 LLM（共享 llm 网关）→ 白名单归一化解析 StepSpec → 入库生成 plan_id |
| Executor 按 DAG 推进 | `planning/executor.py::ready_steps/render_snapshot` + `planning/store.py::apply_start/apply_complete` | 不新建第二套主循环：由 LLM 提案、ToolRuntime 治理、PlanStore 裁决状态迁移 |
| 步骤观测回填 | `planning/contracts.py::UpdatePlanStepInput.observation` + `apply_complete` | 完成步骤必须带非空 observation，否则 `PLAN_COMPLETION_REQUIRES_OBSERVATION` |
| 局部修订 | `planning/store.py::apply_patch` | replace/add/set_dependencies/skip 原子提交，版本 +1、修订计数 +1 |
| 路线重规划 | `planning/store.py::apply_replan` | 保留 completed/skipped，移除未完成旧步骤并记录事件 payload.replaced |
| 终止计划 | `planning/store.py::apply_cancel` | 保留记录不物理删除，幂等 |
| plan completed | `planning/store.py::_maybe_complete` | 全部步骤 completed/skipped 且至少一个 completed 时自动收口，模型不能自己标完成 |
| finish_task 放行 | `planning/executor.py::make_finish_task_plan_gate` | 作为 `finish_task` 的 `BusinessPrecheck`，在 RBAC 后、审批前执行 |

---

## 2. 目录与模块职责

```
src/order_agent/planning/
├── __init__.py      # 统一导出（契约 / 存储 / 执行辅助 / 工具常量与工厂）
├── contracts.py     # 数据契约：Plan/PlanStep/StepSpec/PlanSnapshot/PlanEvent + 7 工具入出参
├── schema.sql       # SQLite 表结构（plans / plan_steps / plan_events + 索引）
├── store.py         # PlanStore 协议 + 纯状态迁移函数 + InMemoryPlanStore + SqlitePlanStore
├── executor.py      # 确定性只读辅助：ready_steps / render_snapshot / render_card /
│                    # plan_probe / finish_task 闸门 / 每轮进度卡提供方
├── prompts.py       # create_plan / replan 内部 LLM 拆解步骤用提示词（JSON 输出约定 + replan 上下文）
└── tools.py         # 七个 ToolDefinition + 已实现 handler（拆解/转接/会话归属/限长守卫）
```

分层原则：

1. **契约（contracts）只描述"长什么样"**，继承 `runtime.contracts.StrictModel`（`extra=forbid`）；
   模型能写的只有 `StepSpec`（无 status/attempts/observations），运行期状态由 `PlanStore` 托管。
2. **纯状态迁移（store 内 `apply_*` / `build_new_plan`）**：只校验与改写 `Plan` 深拷贝，
   违反不变量抛 `ToolBusinessError`（模型可读、可改参）；内存与 SQLite 两个实现共用同一套规则。
3. **执行辅助（executor）只读、无副作用**：就绪步骤、快照、进度卡、计划游标、完成闸门。
4. **工具（tools）负责契约、策略与 handler 编排**："读入参 → 调 LLM（如需）→ 调 Store → 组装出参"，
   并做会话归属、单活跃计划、输入/观测限长等守卫；状态机规则仍只在 Store。
5. **运行时（agent / toolchain / main）只做装配与钩子**：不内嵌计划规则。

调用关系（从外到内）：

```
main.py 装配（创建 SqlitePlanStore，传 ToolchainOptions / AgentLoopOptions）
  -> toolchain.py 挂载七个计划工具 + 给 finish_task 注入计划完成预检查
  -> AgentLoop 每轮执行 hooks.context_transforms（预算压缩 + 计划进度卡），进度卡只拼请求视图不改历史
  -> LLM 调计划工具
  -> ToolRuntime 八道闸门 → 业务预检查 → timeout → handler（含拆解 LLM 调用）
  -> ResultGovernor 结果治理 → 决策/执行双审计 → trace span
  -> PlanStore（纯迁移函数 + 事件落库）
```

---

## 3. 数据契约（`planning/contracts.py`）

### 3.1 核心模型

| 模型 | 关键字段 | 说明 |
| --- | --- | --- |
| `StepSpec` | `id`、`objective`、`depends_on[]`、`success_criteria[]` | 模型唯一可写的计划形态；**不含状态字段**，防止创建/修订时预置完成态 |
| `PlanStep` | `StepSpec` 字段 + `status`、`attempts`、`last_error`、`observations[]` | 运行期托管步骤 |
| `Plan` | `plan_id`、`trace_id`、`user_id`、`tenant_id`、`goal`、`constraints[]`、`status`、`version`、`steps[]`、`revision_count`、`max_revisions`、`created_at`、`updated_at` | 一份显式计划；`plan_id` 形如 `plan-<12位hex>` |
| `PlanEvent` | `event_id`、`plan_id`、`version`、`event_type`、`payload`、`created_at` | append-only 生命周期事件，供审计回放 |
| `PlanSnapshot` | 核心字段 + `steps[]`、`ready_steps[]`、`completed_steps`、`total_steps` | 模型可见快照（工具出参 / 进度卡数据源） |
| `PlanSummary` | `plan_id`、`goal`、`status`、`version`、`completed_steps`、`total_steps` | `list_plans` 列表项 |

状态字面量：

- `PlanStatus = "active" | "completed" | "cancelled"`
- `StepStatus = "pending" | "in_progress" | "completed" | "blocked" | "failed" | "skipped"`
- `StepAction = "start" | "complete" | "block" | "fail"`（`update_plan_step` 的 action 入参）
- `DEFAULT_MAX_REVISIONS = 2`（默认修订预算，patch/replan 共用）
- `utc_iso()`：固定宽度微秒精度 UTC ISO-8601 字符串（可字典序排序，与 audit 口径一致）。

### 3.2 七个工具入参/出参

| 工具 | 入参模型 | 出参模型 |
| --- | --- | --- |
| `create_plan` | `CreatePlanInput(goal, constraints[], max_revisions?)` | `CreatePlanOutput(ok, plan_id, summary, plan: PlanSnapshot)` |
| `get_plan` | `GetPlanInput(plan_id?)` | `GetPlanOutput(ok, plan: PlanSnapshot\|None, events[])` |
| `list_plans` | `ListPlansInput(status?, limit=20)` | `ListPlansOutput(ok, plans: PlanSummary[])` |
| `update_plan_step` | `UpdatePlanStepInput(plan_id, step_id, action, observation?, reason?, expected_version?)` | `PlanSnapshotOutput(ok, plan)` |
| `patch_plan` | `PatchPlanInput(plan_id, reason, expected_version, replace_step?, add_steps[], set_dependencies[], skip_step?)` | `PlanSnapshotOutput(ok, plan)` |
| `replan` | `ReplanInput(plan_id, reason, expected_version, hint?)` | `PlanSnapshotOutput(ok, plan)` |
| `cancel_plan` | `CancelPlanInput(plan_id, reason)` | `PlanSnapshotOutput(ok, plan)` |

`patch_plan` 的子结构：

- `ReplaceStepSpec(old_step_id, new_step: StepSpec)`：旧步骤置 `skipped`，新步骤插入其后，下游依赖自动改接到新步骤；
- `DependencyChange(step_id, depends_on[])`：整体替换该步骤依赖（去重）；
- `SkipStepSpec(step_id, reason)`：跳过步骤；仍被下游依赖时必须先改接，否则 `PLAN_SKIP_REQUIRES_REWIRE`。

---

## 4. 存储层与状态机（`planning/store.py` / `schema.sql`）

### 4.1 表结构

- `plans(plan_id PK, trace_id, user_id, tenant_id, goal, constraints_json, status CHECK, version, revision_count, max_revisions, created_at, updated_at)`
- `plan_steps(plan_id, step_id, seq, objective, depends_on_json, success_criteria_json, status CHECK, attempts, last_error, observations_json, PK(plan_id, step_id), FK plans CASCADE)`
- `plan_events(event_id PK, plan_id, version, event_type, payload_json, created_at, FK plans CASCADE)`
- 索引：`idx_plans_trace_status(trace_id, status, updated_at)`（`find_active` / 列表查询）、`idx_plan_events_plan(plan_id, created_at)`（事件回放）。

`SqlitePlanStore` 细节：RLock 串行化、`journal_mode=WAL`、`busy_timeout=5000`、`foreign_keys=ON`、
`executescript(schema.sql)` 幂等建表；`_save` 在单事务内 UPSERT `plans` 行 + 整体重建 `plan_steps` 行，
`_append_event` 追加 `plan_events`。`InMemoryPlanStore` 与它共用 `_PlanStoreBase` 的公共骨架与全部纯迁移函数。

### 4.2 强制不变量（任一违反即抛 `ToolBusinessError`，不落库）

1. `steps` 非空、step id 唯一、`depends_on` 引用存在、依赖图无环（DAG）；
2. `patch` / `replan` 必带 `expected_version` 乐观并发：不匹配 → `PLAN_VERSION_CONFLICT`；
   步骤迁移的 `expected_version` 可选，给了也要校验；
3. 修订预算：`revision_count < max_revisions`，超限 → `PLAN_MAX_REVISIONS_EXCEEDED`；
4. 只有 `in_progress` 的步骤才能 `complete`，且必须带非空 `observation`；
5. 依赖全部 `completed` 的 `pending` 步骤才可 `start`（`skipped/failed/blocked` 不满足依赖）；
6. `skip` 前必须先把下游依赖改接走，否则 `PLAN_SKIP_REQUIRES_REWIRE`；
7. 全部步骤 `completed/skipped` 且至少一个 `completed` → 计划自动收口为 `completed`。

### 4.3 状态机

计划状态：

```
active ──(全部步骤 completed/skipped 且至少一个 completed)──> completed
   │
   └──(cancel_plan)──> cancelled

completed / cancelled：终态，拒绝任何步骤迁移 / patch / replan / cancel（PLAN_NOT_ACTIVE）
```

步骤状态迁移（均由 `update_plan_step` 经 Store 触发）：

| 动作 | 允许源状态 | 目标状态 | 前置校验 | 事件 |
| --- | --- | --- | --- | --- |
| `start` | `pending`（`in_progress` 幂等返回） | `in_progress`（`attempts += 1`） | active、版本匹配、依赖全部 completed | `step_started` |
| `complete` | `in_progress` | `completed`（追加 observation） | active、版本匹配、observation 非空 | `step_completed`（若收口再追加 `plan_completed`） |
| `fail` | 非 `completed/skipped` | `failed`（记录 last_error） | active、版本匹配 | `step_failed` |
| `block` | 非 `completed/skipped` | `blocked`（记录 last_error） | active、版本匹配 | `step_blocked` |
| `patch_plan` | 计划 active | 计划仍 active，`version+1`、`revision_count+1` | 版本匹配、预算未用尽、reason 非空、至少一项变更、图合法 | `patched`（payload: reason/changes） |
| `replan` | 计划 active | 计划仍 active，`version+1`、`revision_count+1` | 版本匹配、预算未用尽、reason 非空、剩余步骤非空、新步骤依赖只能指「已完成」或「本次新增」 | `replanned`（payload: reason/replaced/added） |
| `cancel_plan` | `active`（`cancelled` 幂等） | `cancelled` | reason 非空；completed 拒绝 | `cancelled` |

关键设计点：

- **修订事件记录在一次原子提交里**：`apply_patch` 在 `Plan` 深拷贝上施工，全部校验通过才
  `version+1 / revision_count+1` 并落 `patched` 事件；中途失败原计划保持不变。
- **replace_step 的下游改接**：旧 id 置 `skipped` 并插入新步骤后，所有 `depends_on` 含旧 id 的
  步骤原子改接为 `new_spec.id`，避免下游永远等待已跳过步骤。
- **replan 的边界**：移除未完成旧步骤（记录在事件 `payload.replaced`），保留 `completed/skipped`；
  新步骤不能复用旧未完成 id，也不能依赖被移除的步骤（否则永远无法就绪）。
- **自动收口只看事实**：`_maybe_complete` 由 `complete_step` 内部触发，模型无法自己把计划标成
  `completed`。

### 4.4 `PlanStore` 协议

```python
create_plan(*, goal, constraints=(), steps, max_revisions=DEFAULT_MAX_REVISIONS,
            trace_id="", user_id="", tenant_id="") -> Plan
get_plan(plan_id) -> Plan | None
list_plans(*, status=None, limit=20, trace_id=None) -> list[Plan]
find_active(*, trace_id=None) -> Plan | None           # 最新 active 计划
list_events(plan_id) -> list[PlanEvent]
start_step(plan_id, step_id, expected_version=None) -> Plan
complete_step(plan_id, step_id, observation, expected_version=None) -> Plan
fail_step(plan_id, step_id, error, expected_version=None) -> Plan
block_step(plan_id, step_id, reason, expected_version=None) -> Plan
patch_plan(plan_id, request: PatchPlanInput) -> Plan
replan(plan_id, *, reason, expected_version, remaining_steps) -> Plan
cancel_plan(plan_id, reason) -> Plan
close() -> None
```

所有写路径在 `self._lock` 内完成「读当前计划 → 纯函数迁移 → 保存 + 追加事件」；
所有读返回值都是深拷贝，外部修改不会污染存储。

### 4.5 错误码一览

| 错误码 | 触发场景 | retry_scope |
| --- | --- | --- |
| `PLAN_REQUIRES_GOAL` | goal 空白 | `new_args` |
| `PLAN_REQUIRES_STEPS` | 步骤列表为空 | `new_args` |
| `PLAN_DUPLICATE_STEP` | 步骤 id 重复 / patch 新增冲突 / replan 冲突 | `new_args` |
| `PLAN_UNKNOWN_DEPENDENCY` | 依赖指向不存在步骤 / replan 依赖被移除步骤 | `new_args` |
| `PLAN_DEPENDENCY_CYCLE` | 自依赖或依赖图成环 | `new_args` |
| `PLAN_INVALID_MAX_REVISIONS` | max_revisions < 0 | `new_args` |
| `PLAN_NOT_FOUND` | 计划不存在 / 跨会话归属不符（不泄露存在性） | `never` |
| `PLAN_UNKNOWN_STEP` | 步骤不存在 | `new_args` |
| `PLAN_NOT_ACTIVE` | 计划已完成/已取消 | `never` |
| `PLAN_VERSION_CONFLICT` | expected_version 不匹配 | `new_args` |
| `PLAN_STEP_INVALID_TRANSITION` | 步骤当前状态不允许该动作 | `new_args` |
| `PLAN_STEP_NOT_READY` | start 时依赖未全部 completed | `new_args` |
| `PLAN_STEP_NOT_RUNNING` | complete 时步骤不在 in_progress | `new_args` |
| `PLAN_COMPLETION_REQUIRES_OBSERVATION` | complete 未带 observation | `new_args` |
| `PLAN_MAX_REVISIONS_EXCEEDED` | 修订预算用尽 | `never` |
| `PLAN_REVISION_REQUIRES_REASON` | patch / replan 的 reason 空白 | `new_args` |
| `PLAN_PATCH_REQUIRES_CHANGE` | patch 未给任何变更 | `new_args` |
| `PLAN_SKIP_REQUIRES_REWIRE` | skip 的步骤仍被下游依赖 | `new_args` |
| `PLAN_REQUIRES_REMAINING_STEPS` | replan 剩余步骤为空 | `new_args` |
| `PLAN_CANCEL_REQUIRES_REASON` | cancel 的 reason 空白 | `new_args` |
| `PLAN_NOT_COMPLETED` | `finish_task` 预检查：存在活跃未完成计划 | `new_args` |
| `PLAN_LLM_UNAVAILABLE` | create_plan / replan 未注入拆解 LLM | `never` |
| `PLAN_DECOMPOSE_FAILED` | 调拆解 LLM 失败（网关重试耗尽/不可重试） | 瞬态 kind → `after_recovery`，其余 → `never` |
| `PLAN_DECOMPOSE_INVALID` | 拆解输出非法 JSON / 结构不合法 / 被截断 / 空响应 | `new_args` |
| `PLAN_ALREADY_ACTIVE` | create_plan 时当前会话已有活跃计划 | `never` |

---

## 5. 执行层辅助（`planning/executor.py`）

> 不新建第二套 Executor 主循环：确定性规则集中在 Store 与这里的只读辅助，
> 主循环仍是 `AgentLoop`，由 LLM 每轮评估观测并提案下一步工具调用。

| 函数 | 作用 |
| --- | --- |
| `ready_steps(plan)` / `ready_step_ids(plan)` | 自身 `pending` 且依赖全部 `completed` 的步骤；`skipped/failed/blocked` 不满足依赖 |
| `completed_count(plan)` | 已完成步骤数（进度统计 / 计划游标） |
| `render_snapshot(plan)` | `PlanSnapshot`（含 `ready_steps`、`completed_steps`、`total_steps`） |
| `render_summary(plan)` | 一行摘要：`计划 plan-xxx：goal（状态=active，进度 1/3，版本 v2，修订 0/2）` |
| `plan_summary(plan)` | `PlanSummary`（list_plans 列表项） |
| `render_card(plan \| None)` | 每轮注入的「当前计划状态」进度卡（摘要、约束、进行中、可执行步骤+验收标准，最多 12 条）；无计划返回 `None` |
| `make_plan_context_transform(store, *, trace_id)` | 返回上下文变换钩子 `ContextTransform`：每轮取活跃计划并 `render_card`，经 `append_system_context` 拼进请求视图 |
| `make_plan_probe(store, *, trace_id=None)` | 返回 `(TurnReport) -> int \| None`：计划游标 = 已完成步骤数，供 `ProgressGuard.plan_probe` 判断「计划是否推进」 |
| `make_finish_task_plan_gate(store)` | 返回 `BusinessPrecheck`：当前会话存在 active 计划时抛 `PLAN_NOT_COMPLETED`（消息含 plan_id 与剩余步骤），无计划/已完成/已取消放行 |

**为什么 finish_task 用 precheck 而不是护栏？**

1. 严格完成契约中，terminal 工具整批成功会提前触发 `tool_terminate` 收束，`finish_turn` 护栏不会走到；
2. `BusinessPrecheck` 在 RBAC 之后、审批/确认之前执行（fail-closed），错误会作为受控业务错误
   回执给模型并进入下一轮上下文，引导继续推进步骤或先 `cancel_plan`；
3. 预检查只读 Store，不产生副作用。

**为什么计划进度卡不写入历史消息？**

- 进度卡反映的是"当前计划状态"，每轮都会变化；写进历史会膨胀上下文、破坏 tool_call 与回执配对、
  干扰上下文压缩；
- `planning/executor.py::make_plan_context_transform` 作为 `hooks.context_transforms` 的一环，
  只在请求发出前经 `agent/hooks.py::append_system_context` 把进度卡拼到第一条 system 消息末尾
  （请求视图副本），历史 `self._messages` 保持原样。

---

## 6. 七个计划工具（`planning/tools.py`）

### 6.1 工具清单与策略

| 工具 | 作用 | effect | permission | timeout_s | max_retries | dependencies |
| --- | --- | --- | --- | --- | --- | --- |
| `create_plan` | 复杂任务建计划（内部 LLM 拆解步骤） | `idempotent_write` | `plan:write` | 60 | 0（禁止执行层重放，重试交 llm 网关） | `plan-store` |
| `get_plan` | 读计划快照 + 事件；不传 plan_id 取活跃计划 | `read` | `plan:read` | 3 | 派生 1 | `plan-store` |
| `list_plans` | 列出当前会话历史计划摘要 | `read` | `plan:read` | 3 | 派生 1 | `plan-store` |
| `update_plan_step` | 步骤状态迁移 start/complete/block/fail | `idempotent_write` | `plan:write` | 3 | 派生 1 | `plan-store` |
| `patch_plan` | 结构化局部修订（原子提交） | `idempotent_write` | `plan:write` | 3 | 派生 1 | `plan-store` |
| `replan` | 路线失效重建剩余步骤（内部 LLM 拆解） | `idempotent_write` | `plan:write` | 60 | 0 | `plan-store` |
| `cancel_plan` | 终止计划（保留记录） | `idempotent_write` | `plan:write` | 3 | 派生 1 | `plan-store` |

设计决策：

- **写工具用 `idempotent_write` 而非 `write`**：计划工具是内部治理状态写入，带版本乐观锁/幂等语义，
  使用 `idempotent_write` 不触发人工审批/确认（`_EFFECT_SIDE_EFFECT` 才会触发），避免交互卡死；
- **`create_plan` / `replan` 显式 `max_retries=0`**：它们内部会调 LLM，禁止执行层重放，
  重试交给 `llm/` 网关（同一重试预算与退避策略）；
- 全部工具 `source="local"`、`terminal=False`、依赖名统一 `plan-store`，装配时由 toolchain
  标记为健康（`healthy_dependencies`）；
- 权限键 `plan:read` / `plan:write` 可被 `--allow-permission` 白名单收紧（未授予则整组摘除）。

### 6.2 handler 实现行为

公共约定（全部 handler）：

1. 先检查 `context.signal.throw_if_aborted()`（协作式中止）；
2. 防御式 `model_validate(params)`：runtime 闸门 4 传入的是 `model_dump()` 结果，嵌套模型
   （`patch_plan` 的 `replace_step` / `skip_step`）已拍平为 dict，这里重建强类型；
3. 按 `plan_id` 操作的工具统一经 `_require_owned_plan` 校验 `plan.trace_id == context.trace_id`
   （越权/不存在都抛 `PLAN_NOT_FOUND`，不泄露存在性；读接口 `get_plan` 按 `plan=None` 处理）；
4. Store 抛出的 `ToolBusinessError` 原样透传（错误码 / 文案 / retry_scope 由 runtime 治理成错误回执）；
5. `update_plan_step` 的 `observation` / `reason` 落库前经 `_truncate_text` 限长到
   `PLAN_OBSERVATION_MAX_CHARS = 500`（超长截断加 `...`），保护计划库与后续 `get_plan` 返回体。

| handler | 实现行为 |
| --- | --- |
| `create_plan` | 校验 `goal.strip()` 非空（否则 `PLAN_REQUIRES_GOAL`）→ 过滤空白 constraints → 单活跃计划守卫：`store.find_active(trace_id=context.trace_id)` 存在则 `PLAN_ALREADY_ACTIVE`（在调模型前拒绝）→ `max_revisions` 取入参或 `default_max_revisions` → 用 `DECOMPOSE_SYSTEM_PROMPT` + `build_decompose_user_prompt(goal, constraints)` 调注入的 `llm.complete(messages, temperature=0.0, signal=context.signal)`（不传 tools，共享 llm 网关/配额）→ `_parse_step_specs` 解析 → `store.create_plan(..., trace_id/user_id/tenant_id)` → `CreatePlanOutput(plan_id, summary, plan=render_snapshot(plan))` |
| `get_plan` | 显式 `plan_id`：`store.get_plan` 并校验 trace 归属（不符按不存在）；缺省：`store.find_active(trace_id=context.trace_id)`；取不到返回 `GetPlanOutput(plan=None, events=[])`；取到返回 `render_snapshot(plan)` + `store.list_events(plan.plan_id)` |
| `list_plans` | `store.list_plans(status=payload.status, limit=payload.limit, trace_id=context.trace_id)` → `ListPlansOutput(plans=[plan_summary(p) ...])` |
| `update_plan_step` | 归属校验 → 按 action 分派 `store.start_step / complete_step(observation) / fail_step(reason) / block_step(reason)`，透传 `expected_version` → `PlanSnapshotOutput(plan=render_snapshot(plan))`；空 observation/空 reason 的兜底错误由 Store 抛出 |
| `patch_plan` | 归属校验 → `PatchPlanInput.model_validate` 重建嵌套模型 → `store.patch_plan(plan_id, payload)`（原子校验+版本+修订预算+图合法）→ `PlanSnapshotOutput` |
| `replan` | 归属校验 → `ensure_replan_allowed(plan, reason=..., expected_version=...)` 预检（active / 版本 / 修订预算 / reason，与 `apply_replan` 共用口径，避免白花一次 LLM 调用）→ `build_replan_user_prompt(plan, reason, hint)` 带上已完成步骤观测/已跳过/已废弃步骤/原因/方向提示 → 调拆解 LLM → `_parse_step_specs` → `store.replan(plan_id, reason=..., expected_version=..., remaining_steps=...)`（锁内复核）→ `PlanSnapshotOutput` |
| `cancel_plan` | 归属校验 → `store.cancel_plan(plan_id, payload.reason)`（已取消幂等、已完成/空理由拒绝）→ `PlanSnapshotOutput` |

**拆解结果解析（`_parse_step_specs`）不信任模型输出**：

- `_extract_json_object` 容忍 markdown 代码围栏与前后解释文字（优先整体 `json.loads`，
  失败则从首个 `{` 用 `JSONDecoder.raw_decode` 取对象）；
- 顶层必须含非空 `steps` 数组且步骤数 <= `PLAN_MAX_STEPS = 12`（对齐进度卡展示上限）；
- 每步按白名单字段 `id / objective / depends_on / success_criteria` 归一化（去空白、保序去重）
  后再交给 `StepSpec`（StrictModel）校验：模型额外输出的 `status/attempts` 等字段会被丢弃，
  无法借此预置运行期状态；图结构（重复 id / 依赖存在 / 无环）仍由 Store 入库时统一校验；
- 任何解析/结构/类型失败 → `PLAN_DECOMPOSE_INVALID`（`retry_scope="new_args"`）。

**拆解 LLM 调用与错误映射（`_request_decomposition`）**：

- `llm is None` → `PLAN_LLM_UNAVAILABLE`（`never`）；
- 调用前后 `signal.throw_if_aborted()`；`stop_reason="aborted"` 且无 signal 时按
  `PLAN_DECOMPOSE_FAILED`（`after_recovery`）处理；
- `stop_reason="length"` / 空 content → `PLAN_DECOMPOSE_INVALID`（`new_args`）；
- `stop_reason="error"` → `PLAN_DECOMPOSE_FAILED`（`never`）；
- 捕获 `LLMError`（网关已完成有限重试，handler **不再包第二层重试**）：
  `exc.kind in RETRYABLE_KINDS`（RATE_LIMIT / TIMEOUT / UPSTREAM / NETWORK）→
  `PLAN_DECOMPOSE_FAILED` + `retry_scope="after_recovery"`；其余（AUTH / QUOTA / BAD_REQUEST 等）→
  `PLAN_DECOMPOSE_FAILED` + `retry_scope="never"`。

**replan 前置预检（`store.ensure_replan_allowed`）**：

`apply_replan` 与 handler 预检共用同一函数，返回归一化 reason；依次校验 active → 版本匹配 →
修订预算未用尽 → reason 非空（`PLAN_NOT_ACTIVE` / `PLAN_VERSION_CONFLICT` /
`PLAN_MAX_REVISIONS_EXCEEDED` / `PLAN_REVISION_REQUIRES_REASON`），最终提交仍由
`store.replan` 在锁内再校验一次（乐观并发兜底）。

---

## 7. 提示词

### 7.1 主对话提示（`agent/prompts.py`）

- `DEFAULT_SYSTEM_PROMPT = BASE_SYSTEM_PROMPT + "\n" + SCENARIO_HINT`（保持不变，兼容既有测试）；
- 新增 `PLANNING_PROMPT`（6 条规则）：
  1. 仅当任务包含多个有依赖关系的步骤、需要多轮多工具协作时才 `create_plan`，简单单步请求直接完成；
  2. 只推进依赖已满足的 `ready_steps`，不确定状态先 `get_plan`；
  3. 步骤完成必须 `update_plan_step(action="complete", observation=...)`，禁止只口头声称；
  4. 评估观测后的四分支：符合预期继续 / 局部不合理 `patch_plan` / 路线失效 `replan` / 做不了 `cancel_plan`；
  5. 存在未完成活跃计划时禁止 `finish_task`；全部完成且目标达标后再 `finish_task` 并把 plan_id 写入 artifact；
  6. 进度卡只反映运行期事实，不得伪造状态。
- `PLANNING_SYSTEM_PROMPT = DEFAULT_SYSTEM_PROMPT + "\n" + PLANNING_PROMPT`；
  `main.py` 在 `plan_store is not None` 时选用它，否则回退 `DEFAULT_SYSTEM_PROMPT`。
- 软约束在提示词，硬约束在 `PlanStore` 不变量 + `finish_task` 业务预检查。

### 7.2 拆解提示（`planning/prompts.py`）

- `DECOMPOSE_SYSTEM_PROMPT`：要求只输出 JSON 对象
  `{"steps":[{"id","objective","depends_on","success_criteria"}]}`，并约束 id 短横线唯一、
  objective 是可验收新事实、depends_on 无环、至少一条验收标准、粒度适中、不编造约束外能力；
- `build_decompose_user_prompt(goal, constraints, *, hint=None)`：create_plan 的用户提示；
- `build_replan_user_prompt(plan, *, reason, hint=None)`：replan 的用户提示，带上已完成步骤
  （含观测与可依赖 id）、已跳过/已废弃步骤、失效原因、方向提示，并强调新 id 不与保留步骤冲突、
  depends_on 只能指向已完成或新步骤、至少输出一个剩余步骤；
- 主对话模型看到的规划规则与工具内部拆解提示**分离**，避免主提示膨胀。

---

## 8. 运行时集成（关键调用点，均已在代码中注释）

### 8.1 `src/order_agent/toolchain.py`

- 新增 `ToolchainOptions` 字段：
  - `plan_store: PlanStore | None = None`：非 None 时挂载七个计划工具 + 给 `finish_task` 挂预检查；
  - `plan_llm: LLMProvider | None = None`：`create_plan/replan` 内部拆解用同一客户端（同一配额/重试网关）；
  - `plan_max_revisions: int = DEFAULT_MAX_REVISIONS`：来自 `Settings.agent_plan_max_revisions`。
- `build_toolchain`：
  - 本地工具注册循环内，命中 `finish_task` 且 `plan_store` 非空时
    `tool = replace(tool, precheck=make_finish_task_plan_gate(plan_store))`；
  - 本地工具之后挂载 `build_plan_tools(plan_store, llm=plan_llm, default_max_revisions=plan_max_revisions)`：
    重名冲突跳过、denied 名单标记、`healthy.update(dependencies)`（把 `plan-store` 标为健康）。

### 8.2 `src/order_agent/agent/options.py` / `agent/hooks.py`

- `AgentLoopOptions.hooks: AgentHooks | None = None`：阶段钩子统一收口——
  `context_transforms`（每轮调模型前的上下文变换链，接收 `RoundContext`）、
  `finish_turn`（停止护栏）、`finalize`（退出结果映射）；
- `agent/hooks.py`：`append_system_context(messages, text, *, header)` 不修改原消息；
  变换链逐环隔离拷贝，单环异常降级告警（`context_transform_failed`）并保留上一步视图。

### 8.3 `src/order_agent/agent/model_step.py` / `planning/executor.py`

- `RoundContext` 迁至 `agent/contracts.py`（snapshot / tools / context：signal、round_no、trace_id）；
- `PLAN_CONTEXT_HEADER = "\n\n[当前计划状态]\n"` 与 `make_plan_context_transform(store, *, trace_id)`
  位于 `planning/executor.py`，内部调 `append_system_context`；
- `call_model` 直接发送请求视图 `llm.astream(messages=request_messages, ...)`，不感知业务上下文。

### 8.4 `src/order_agent/agent/loop.py`

- `__init__`：从 `opts.hooks` 取出 `context_transforms` / `finish_turn` / `finalize`；
- 每轮调模型前：`apply_context_transforms(self._context_transforms, self._messages, round_ctx)`
  得到请求视图，单环异常由变换链统一降级（告警 `context_transform_failed`），不打断主循环。

### 8.5 `src/order_agent/config.py` / `.env.example`

| 配置字段 | 环境变量 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `plan_db_path` | `PLAN_DB_PATH` | `None`（→ `var/plans.db`） | 计划库 SQLite 路径 |
| `agent_plan_max_revisions` | `AGENT_PLAN_MAX_REVISIONS` | `2` | 默认修订预算（patch/replan 上限） |
| `agent_max_rounds` | `AGENT_MAX_ROUNDS` | `12` | `MaxRoundsGuard` 轮次上限（由 main 传入） |

### 8.6 `src/order_agent/main.py`

- 新增 CLI 参数 `--plan-db PATH` 与 `_resolve_plan_db_path(args_db, settings)`
  （优先级：命令行 > `PLAN_DB_PATH` > 项目根 `var/plans.db`）；
- `main()`：当 `args.list_tools or include_local or include_mcp`（即非 `--chat-only` 且非 `--check`）时
  创建 `SqlitePlanStore`，并 `replace(toolchain_options, plan_store=plan_store,
  plan_max_revisions=settings.agent_plan_max_revisions)`；`--chat-only` 不创建计划库；
  用 `try/finally` 保证 `plan_store.close()`；
- `_agent_session(..., plan_store=None)`：
  - `toolchain_session` 的 `replace(options, ..., plan_llm=llm)`（共享 LLM 客户端/配额/重试网关）；
  - `ProgressGuard(..., plan_probe=make_plan_probe(plan_store, trace_id=chain.context.trace_id))`
    —— 已完成步骤数上升即强进展，清零无进展停滞计数；
  - `MaxRoundsGuard(settings.agent_max_rounds)`；
  - `AgentLoopOptions(system_prompt=PLANNING_SYSTEM_PROMPT if plan_store else DEFAULT_SYSTEM_PROMPT,
    hooks=AgentHooks(context_transforms=(预算压缩 transform?, 计划进度卡 transform?), finish_turn=guard.after_turn, finalize=guard.finalize), ...)`：
    预算压缩 transform（`make_context_budget_transform`）仅在 `agent_context_budget_chars > 0` 时挂，
    计划进度卡 transform（`make_plan_context_transform`）在 `plan_store` 非空时挂。
- 可观测与查看入口（功能点：终端验证 planning 执行过程）：
  - `--show-tools`：`_StreamPrinter` 额外订阅轮次与工具事件——`turn_start/end` 打印 `[轮次 N]`
    与 `[轮次 N 结束] stop_reason=… 工具结果=N`，`tool_execution_start/end` 打印 `[工具]` 参数与
    `[工具结果]` 受控摘要（计划快照压成一行：状态/版本/进度/步骤状态/就绪列表）；
  - `/plan [PLAN_ID]`：会话内只读查看计划（缺省取本会话 trace 最近更新的计划）；
  - `--show-plan [PLAN_ID]`：不进入对话、不调 LLM，只读打印计划详情与事件时间线后退出；
  - 渲染函数 `planning/executor.py::render_plan_detail(plan, events)`（步骤状态/验收/观测/事件时间线）。

### 8.7 端到端时序（实现视角）

```
用户输入
  -> AgentLoop 组装 RoundContext -> apply_context_transforms（预算压缩 + 计划进度卡 transform）
  -> call_model：发送请求视图（进度卡只拼 system 前缀，不写历史）-> llm.astream
  -> LLM 返回 tool_calls（如 create_plan / update_plan_step / finish_task）
  -> ToolDispatcher -> ToolRuntime.invoke
        闸门 1-8（白名单/RBAC/审批/参数/超时/依赖健康…）
        -> BusinessPrecheck（仅 finish_task：make_finish_task_plan_gate；有活跃计划则 PLAN_NOT_COMPLETED）
        -> handler（create_plan/replan 内部调拆解 LLM；其余转接 PlanStore）
        -> RawToolResult
  -> ResultGovernor（受控信封、截断、脱敏、审计）-> ControlledToolResult
  -> 回填 tool 消息 -> 下一轮（进度卡自动刷新）
  -> 计划收口 completed -> finish_task 预检查放行 -> tool_terminate -> RunOutcome.completed=True
```

---

## 9. 测试

新增 3 个测试文件（82 个用例，全部通过；全量回归 740 passed, 1 skipped）：

- `tests/test_plan_store.py`（参数化跑内存 + SQLite）：
  计划创建与事件、返回副本隔离、goal/预算校验、DAG 校验（空/重复/未知依赖/自环/成环）、
  步骤生命周期与自动收口、fail/block、未知计划与步骤、版本冲突、patch replace 下游改接、
  patch skip 需改接、patch 原子性与校验、replan 保留已完成/移除未完成、修订预算、
  cancel 幂等与阻挡、list 过滤与 find_active、SQLite 关闭重开持久化。
- `tests/test_plan_tools.py`：
  七工具契约与策略、create_plan（围栏/额外字段归一化、max_revisions 覆盖、单活跃计划守卫、
  空白 goal / 无 LLM、非法拆解输出参数化、截断/空响应、LLM 错误映射与 retry_scope、中止协作、
  DAG 错误透传）、get_plan 归属与空结果、list_plans trace/状态/limit 过滤、
  update_plan_step 分派与 observation 截断、fail/block、patch 嵌套模型重建与版本冲突、
  cancel 幂等与拒绝、replan 预检不调 LLM（未知/跨会话/已取消/预算/空白理由/无 LLM）、
  replan 成功保留已完成步骤与提示内容、replan 坏 JSON 不改计划、toolchain 挂载 7 工具 +
  finish_task precheck、权限白名单摘除、runtime 调用读工具与无 LLM 创建错误、
  finish_task 预检查阻挡与放行、ready_steps/快照/摘要/进度卡渲染、计划进度卡 transform 与
  plan_probe、ProgressGuard 用 plan_probe 清零停滞计数。
- `tests/test_plan_loop.py`：
  `append_system_context` 拼接/插入/空操作且不修改原消息、AgentLoop 每轮注入进度卡且不污染历史、
  变换异常降级、活跃计划存在时 finish_task 被拦（错误回执进入下轮上下文）、
  全链路端到端（主模型 create_plan → 拆解 LLM → 进度卡注入 → update_plan_step start/complete →
  plan 自动 completed → finish_task 放行、RunOutcome.completed=True 且 artifact 携带 plan_id）。
- `tests/test_cli_plan_view.py`：`render_plan_detail` 渲染、`_StreamPrinter(show_tools=True)` 过程打印、
  `--show-plan`（最新/指定/空库）、会话内 `/plan`、`--show-tools` 透传。
- `tests/test_cli_modes.py` 更新：CLI 挂载计划工具后的工具数量断言（默认 11、`--enable-shell` 12、
  `--enable-fs-tools` 14）。
- `tests/conftest.py`：隔离 `PLAN_DB_PATH` / `AGENT_MAX_ROUNDS` / `AGENT_PLAN_MAX_REVISIONS`
  并把计划库指向 `tmp_path/plans.db`，避免测试写项目 `var/`。

运行方式：

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_plan_store.py tests/test_plan_tools.py tests/test_plan_loop.py -q
.\.venv\Scripts\python.exe -m pytest -q
```

---

## 10. 后续扩展（可选）

1. **可选：计划事件与审计联动**：`PlanStore` 已有 append-only `plan_events`，若需在 trace/审计中
   看到计划变更，可给 Store 注入回调或在 handler 里发 trace span。
2. **可选：步骤级自动执行辅助**：当前由 LLM 按进度卡逐轮推进；如果希望确定性"自动跑完就绪步骤"，
   可在 `planning/executor.py` 增加 `run_ready_steps(...)` 调度器（仍应通过 ToolRuntime 执行步骤工具，
   保持治理链路一致），但这属于扩展，不是当前流程必需。
3. **可选：敏感信息脱敏**：`update_plan_step` 目前仅对 observation/reason 做 500 字符限长，
   如需防止密钥等写入计划库，可在 handler 内复用或抽离 `ResultGovernor.redact_text` 口径。
4. **可选：PostgreSQL 存储（生产）**：`SqlitePlanStore` 是开发/教学实现；生产可按 `PlanStore` 协议实现
   PG 版本（事务内 UPSERT plans + 重建 plan_steps + 追加 plan_events，版本列做 CAS 更新）。
5. **可选：单活跃计划的数据库级约束**：当前 `create_plan` 在 handler 层用
   `find_active(trace_id=...)` 守卫；多进程/并发场景可再加部分唯一索引或事务级检查。

---

## 11. 设计决策速查

| 问题 | 决策 | 理由 |
| --- | --- | --- |
| 是否新建独立 Executor 循环？ | 不新建，复用 AgentLoop | 不重复实现治理链路/中止/护栏/事件；LLM 是提案者，Store 是状态裁决者 |
| 模型能不能自己把计划标完成？ | 不能 | `StepSpec` 无状态字段；`_maybe_complete` 只在 Store 内根据步骤事实收口 |
| 计划工具写操作为何免审批？ | `effect="idempotent_write"` | 内部治理状态写入，带版本乐观锁与幂等语义；避免人工交互卡死主循环 |
| 如何防止 LLM 疯狂改计划？ | `max_revisions` 预算 + `expected_version` 乐观锁 + reason 必填 | 修订次数到顶后只能继续执行 |
| 活跃计划未完成如何阻止提前收束？ | `finish_task` 的 `BusinessPrecheck` | terminal 判定早于 `finish_turn` 护栏；预检查把错误回执给模型引导继续 |
| 进度卡为何每轮刷新但不入历史？ | `apply_context_transforms` + `append_system_context` 临时拼接请求副本 | 避免上下文膨胀、tool_call 配对破坏与压缩干扰 |
| 多步计划会不会被无进展护栏误杀？ | `ProgressGuard.plan_probe` = 已完成步骤数 | 每完成一步即强进展，清零停滞计数 |
| 计划落库格式？ | SQLite WAL + 幂等 schema.sql + 整计划事务替换步骤 | 与 approvals/audit 实现口径一致，便于测试与替换 PG |
| 拆解结果不可信如何处理？ | 白名单字段归一化丢弃额外字段 + 限 12 步 + Store 图校验 | 防模型预置 status/注入多余字段与上下文爆炸 |
| 拆解失败要不要自动重试？ | 不嵌套重试，映射为业务错误回执 | LLM 域唯一重试点在 `RetryingProvider`；工具策略 `max_retries=0` |
| 跨会话 plan_id 访问？ | 写工具 `PLAN_NOT_FOUND`；get_plan 返回 `plan=None` | 按 trace 隔离，不泄露存在性 |
| 同会话多个活跃计划？ | `create_plan` 拒绝（`PLAN_ALREADY_ACTIVE`） | 进度卡与完成闸门只看最新活跃计划，避免隐形阻塞 |
| 模型长文本写入计划库？ | observation/reason 落库前截断 500 字符 | 防止计划库与 get_plan 返回体被撑大 |
