# Planning 策略路由与计划内嵌 Workflow 设计（TODO）

> **状态：TODO（仅完成规划，尚未实施）**  
> 本文档描述 order-agent 的下一阶段规划功能：将“是否需要 planning”从提示词软约束改为业务侧确定性策略路由，并支持在显式计划中内嵌已注册的固定 workflow。  
> 当前代码未做任何对应改动；实施时按本文档第 9 节顺序推进，并同步更新 `docs/planning.md` 与测试。

---

## 1. 目标与总设计

把"要不要 planning"从提示词软约束改为业务侧确定性策略路由；同时解决"开放复杂目标中夹带标准化业务流程"的场景：**计划可内嵌已注册的固定 workflow 作为复合步骤**。

整体采用行业常见的 **Policy-based Routing + Plan-and-Execute + 可组合 Workflow + Human-in-the-loop 计划审批**：

- 路由维度：`ExecutionMode = direct | workflow | planned`；审批维度：`PlanApprovalPolicy = on_risk | always | never`。
- 计划步骤维度：`StepKind = task | workflow`。
  - `task`：开放任务步骤，由 LLM 通过工具推进；
  - `workflow`：内嵌固定流程的复合步骤，引用业务注册的 `WorkflowSpec`（含版本、输入/输出契约、固定工具步骤），**由系统确定性执行，模型不能改内部顺序与工具**。
- "高风险动作"不是独立模式：planned / standalone workflow 叠加计划级人工审批；现有工具级审批/确认保留，形成双层防护。
- 路由与复杂度判定不调用 LLM：显式业务配置/规则优先，规则分类器只做确定性判断，不确定时 fail-safe 到 `planned`。

---

## 2. 为什么计划要支持内嵌 workflow（方案取舍）

真实复杂目标常混合两类子任务：开放探索/对比/汇总（适合 LLM 计划内自由推进）与标准化强规则流程（如退款校验、转账合规步骤，不允许模型乱排步骤）。若不支持内嵌，只能二选一：整体降级为自由 LLM 调用（破坏强规则），或整体固定 workflow（无法表达开放目标）。

备选方案：

1. **拆解时把 workflow 模板展开进父计划 DAG（扁平化）**：复用存储简单，但父计划会被内部步骤撑大；执行仍由 LLM 驱动，无法保证"固定流程不被模型乱序/改参"；修订/审批语义混杂。**不推荐。**
2. **复合步骤 + 子计划（推荐）**：父计划只保留一个 `kind="workflow"` 步骤作为黑盒；内部由 `WorkflowRunner` 物化子计划并确定性执行；输入/输出有契约，审批绑定 workflow 版本摘要。父计划保持紧凑，开放步骤与固定流程清晰分层。

边界约束（v1）：

- 计划只能内嵌**业务注册且 `embeddable=True`** 的 workflow，模型不能自由编造 workflow 定义；未知/未授权 workflow 入库即拒绝。
- workflow 内部步骤不允许再内嵌 workflow（嵌套深度固定为 1，避免递归、审批与取消语义爆炸）。
- 内嵌 workflow 不可 patch/replan 内部步骤；只能通过父计划的 patch/replan 替换/跳过整个 workflow 步骤（受父计划修订预算与审批失效约束）。
- 内嵌步骤的输入来自拆解时填写的字面量或 `${request.params.*}`，入库/执行前按 workflow 输入 schema 校验；不支持从父计划前序开放步骤的原始工具输出做无类型绑定（后续如需可由模型读观测后用 patch 更新输入，仍经 schema 校验）。

---

## 3. 执行模式与硬性效果

### 3.1 direct（简单查询 / 隐式 tool call loop）

- 模型可见快照过滤：摘掉 7 个计划工具；摘掉任何 `needs_approval or needs_confirmation or risk == "high" or effect not in {"read","idempotent_write"}` 的工具（保留 `finish_task`）。直接模式只处理只读/低风险简单查询，高风险动作不可能漏到 direct 绕过规划审批。
- 不注入 planning 指南与计划进度卡；基础 system prompt 固定（不再按 `plan_store is not None` 切换 `PLANNING_SYSTEM_PROMPT`）。
- 模型看不到计划工具，幻觉调用被闸门 1 拦为 TOOL_NOT_FOUND。

### 3.2 planned（开放复杂目标 / 显式计划 + 校验 + 执行器）

- 计划工具可见；每轮通过非持久化运行上下文注入 planned 操作说明 + 计划进度卡（含步骤 kind/workflow 标识与审批状态）。
- 拆解提示词附带可内嵌 workflow 目录（id、描述、输入 schema），`StepSpec` 允许输出 `kind="workflow"` + `workflow_id/workflow_version/inputs`；解析后由 PlanStore + WorkflowCatalog 校验（存在性、版本、输入、是否可内嵌、非递归）。
- `create_plan` 入参不新增任何审批/来源字段；`origin`、`requires_approval`、`workflow_version/workflow_digest` 均由路由状态/目录在 Store 内部盖章，模型不可伪造。
- Runtime 只读业务预检查（`BusinessPrecheck`）硬约束：
  - 非计划工具无 active 计划：`PLAN_REQUIRED`（`new_args`）；
  - 计划需要审批但当前版本未批准：`PLAN_APPROVAL_REQUIRED`（`after_recovery`）；
  - 计划 active 但没有 `in_progress` 的 task 步骤（且不是待自动执行的 workflow 步骤）时调用业务工具：`PLAN_STEP_NOT_STARTED`；
  - 模型试图用普通工具手动执行 `kind="workflow"` 的步骤不会生效：workflow 步骤只能由系统执行器推进；
  - `finish_task` 继续用现有 `PLAN_NOT_COMPLETED` 预检查。
- 计划修订（patch/replan）版本 +1；若有审批要求，审批失效重置 pending 并重新审批。
- 会话存在 active 计划时路由粘滞为 `planned`，避免 direct 被未完成计划闸门卡住。

### 3.3 workflow（整单标准化业务流程 / 显式固定 workflow）

- 业务注册不可变 `WorkflowSpec`：`workflow_id/version/description/match_rules(task_type、keywords/regex、priority)/embeddable/requires_approval/inputs_model/outputs_model/steps`；每个步骤绑定固定 `tool_name`、参数模板（字面量、`${params.x}`、`${steps.<id>.data.<field>}`）、`depends_on`、验收标准。
- `WorkflowRunner` 直接执行：参数解析（缺参只返回澄清，不执行工具；可选有界 LLM 仅做参数抽取并严格 schema 校验，绝不决定步骤）→ 物化顶层计划（`origin="workflow"`, `max_revisions=0`，不调拆解 LLM）→ 逐步经共享受控调用管线执行 → 全部完成后自动收口并走 `finish_task` 返回统一 `RunOutcome`。
- 失败立即停止并取消计划，不做 replan；工具缺失/绑定失败 fail-closed：`WORKFLOW_TOOL_UNAVAILABLE / WORKFLOW_BINDING_FAILED`。
- 首批由业务登记 1 个真实固定流程作为样板，框架不猜测业务步骤。

---

## 4. 计划内嵌 Workflow 的执行设计

### 4.1 数据与校验

- 扩展 `StepSpec`（模型可写白名单字段）：`kind: Literal["task","workflow"]="task"`、`workflow_id: str|None`、`workflow_version: str|None`、`inputs: dict[str, Any]`；仍无 status/attempts 等运行期字段。
- `PlanStep` 运行期新增：`workflow_id/workflow_version/workflow_digest`、`inputs`、`child_plan_id: str|None`；`Plans` 表新增 `parent_plan_id/parent_step_id`（仅内部创建子计划时写入）。
- `planning/contracts.py` 定义 `WorkflowDescriptor` 与 `WorkflowCatalog` 协议（查描述、取定义摘要、校验输入）；`orchestration`/workflow 注册表实现该协议并注入 Store，保证 planning 不反向依赖编排层。
- Store 校验补充：workflow 步骤必须引用存在的 catalog 条目并钉住版本/定义摘要；inputs 满足输入模型；task 步骤不得带 workflow 字段（`PLAN_INVALID_STEP_KIND`）；子计划不能成为父计划/不能嵌套；一个父步骤最多一个活跃子计划。
- SQLite `plans/plan_steps` 增列与幂等 `ALTER TABLE` 迁移，InMemory 与 SQLite 共用纯迁移函数。

### 4.2 执行入口：planned 模式的 before_round 钩子

- `AgentLoopOptions` 新增通用异步 `before_round(context) -> str | None` 钩子（每轮组装上下文/调用模型前调用；返回的非持久化提示并入运行上下文，不写历史）。loop 内核不感知 workflow 业务。
- planned 路由向钩子注入 `EmbeddedWorkflowExecutor`：
  1. 读取 active 计划；按计划步骤顺序找出**就绪**（依赖全 completed）的 `kind="workflow"` pending 步骤。
  2. 若计划需要审批且当前版本未批准：先调用 `PlanApprovalGate`（同步人工审批或异步 pending）；拒绝则原子取消计划并返回提示；未批准不执行。
  3. 对每个就绪 workflow 步骤：`PlanStore.start_step` 标记父步骤 in_progress → 创建子计划（`origin="workflow"`, `parent_plan_id/parent_step_id`, `max_revisions=0`, 步骤来自 WorkflowSpec 模板）→ `WorkflowRunner` 通过共享受控调用管线逐步执行并写子计划状态/事件 → 用子计划受控输出摘要作为 observation 调 `complete_step` 完成父步骤，记录 `child_plan_id`（父计划事件可带 workflow 元数据）。
  4. 失败：子步骤失败即停，子计划取消；父步骤 `fail_step` 记录原因；**不自动 replan**，下一轮模型从进度卡/运行提示看到失败，可按预算 patch/replan 或取消计划。
  5. 中止：`context.signal` 传播到子工具调用；中止时取消子计划并释放，父步骤置 blocked（记录 aborted），无孤儿 active 子计划；下一轮可继续处理。
  6. 多个就绪 workflow 步骤按计划顺序串行确定执行；task 步骤仍由 LLM 推进。
- 模型不负责调用内部工具执行 workflow 步骤；它的职责是创建/修订计划、推进 task 步骤、读取 workflow 汇总观测。
- 子计划与父计划共享同一 `trace_id`、执行上下文（身份/权限）与治理栈；子计划事件/步骤状态可在 `/plan` 查看（父详情显示 `workflow_id@version` 与 `child_plan_id`，可继续查看子计划）。
- 顶层 workflow 与内嵌 workflow 共用同一 `WorkflowRunner` 和 `WorkflowSpec` 模板编译；区别仅是否有父计划挂接与审批归属。

### 4.3 审批与修订的嵌套语义

- 高风险传播：创建/修订父计划时，若任一内嵌 workflow 的 `requires_approval` 为真（由 workflow 步骤工具的 ToolPolicy 在注册期计算），父计划 `requires_approval` 自动置真。
- 父计划审批凭证 payload 包含规范化计划内容，其中 workflow 步骤包含 `workflow_id@version + workflow_digest + inputs`；因此人工批准的是"父计划 + 内嵌 workflow 固定版本与输入"。
- 内嵌子计划不再单独审批（父计划批准覆盖）；但内部工具调用仍逐个走现有工具级审批/确认，不放宽任何闸门。
- 父计划 patch/replan 改动 workflow 步骤引用/输入或版本 → 版本 +1、审批失效重审；`expected_version` 乐观锁与修订预算照旧。
- `patch_plan` 可替换/跳过/新增 workflow 步骤（等价于父 DAG 中的复合节点），若该步骤存在活跃子计划则拒绝 `PLAN_WORKFLOW_RUN_ACTIVE`（执行是同步钩子，正常轮次间不应出现活跃子计划）。

---

## 5. 路由判定规则（确定性，无 LLM 决策）

`RouteRequest`：user_prompt、trace/user/tenant、explicit_hint（CLI/API `--strategy/--workflow`、task_type、route params、risk_tags）、会话 active 计划状态、配置。  
`RouteDecision`：`mode/workflow_id/requires_plan_approval/reason_code/matched_rule/features/classifier_version`，全量落审计/trace。

优先级 first-match：

1. **会话粘滞**：存在 active 计划 → `planned`（workflow 来源则恢复执行该 workflow；reason=ACTIVE_PLAN_CONTINUE）。
2. **显式业务覆盖**：请求/CLI `--workflow ID` 或 `--strategy` 或业务入口 route hint；非法值/未知 workflow 启动即 fail-closed。
3. **全局强制开关**：`AGENT_ORCHESTRATION_MODE=direct|planned`（默认 `auto`）覆盖自动流程/分类器，不覆盖显式 workflow。
4. **固定流程匹配**：WorkflowRegistry 按 task_type 精确 > 关键词/正则 > priority；同优先级冲突注册期报错。
5. **高风险规则**：命中业务高风险 task_type/risk_tags → `planned` + `requires_plan_approval=true`（若计划内嵌高风险 workflow 还会在创建时自动升级）。
6. **复杂度分类器（auto）**：仅当全部满足才判简单：业务简单任务表命中或单领域只读查询、预计步骤 ≤ `AGENT_PLANNING_SIMPLE_MAX_STEPS`（默认 3）、无多步依赖/多工具协作信号、无副作用/高成本/审计/重规划需要；否则 complex → `planned`。
7. **兜底**：未命中/低置信/规则异常 → `AGENT_ROUTE_FALLBACK`（默认 `planned`），保证复杂目标不漏规划。

可选演进：配置一个有界 LLM classifier 插件，只输出枚举+原因并严格校验，失败仍走兜底；默认关闭，不作为唯一决策点。

---

## 6. 高风险动作：计划级人工审批

- 触发：`AGENT_PLAN_APPROVAL=on_risk`（默认）时，路由高风险规则、计划内含高风险内嵌 workflow、或 planned 路由下即将调用高风险工具而当前计划版本未批准，均需计划审批；`always` 全部计划审批；`never` 关闭计划级审批（工具级审批仍生效）。
- `Plan`/`PlanSnapshot` 新增：`origin`、`workflow_id`、`requires_approval`、`approval_status(not_required/pending/approved/rejected)`、`approved_version`、`approval_ref`。
- Store 内部方法（非模型工具）：`approve_plan(plan_id, expected_version, approval_ref)`、`reject_plan(plan_id, expected_version, reason, approval_ref)`；创建时 requires_approval 则 pending。
- 不变量：
  - `start/complete/fail/block` 要求 `approval_status in {not_required, approved}` 且 `approved_version == version`，否则 `PLAN_APPROVAL_REQUIRED/PLAN_APPROVAL_STALE`；
  - patch/replan 版本 +1 时重置 pending，并写 `approval_invalidated` 事件；
  - 拒绝审批：`approval_status="rejected"` 且计划原子置 `cancelled`，写 `approval_rejected`；
  - `PlanEvent` 新增 `approval_requested/approval_granted/approval_rejected/approval_invalidated`。
- 凭证复用现有 `ApprovalStore`：保留名 `tool_name="plan.execute"`、`channel="approval"`、`tool_call_id=plan_id`；`args` 为规范化计划版本内容（含内嵌 workflow 引用/摘要/输入），摘要用现有 `args_digest`；绑定键沿用 `(tool_name, args_digest, channel, user_id, tenant_id, trace_id)`，防调包/跨身份/跨会话复用。
- 新增 `PlanApprovalGate`（编排层）：先查可用凭证 → 命中则原子 `consume` 再 `approve_plan(expected_version)` 回填 `approval_ref`（版本冲突 fail-closed 重审）；同步 CLI 写 pending 记录 → 展示目标/约束/步骤（内嵌 workflow 展开摘要）→ 用户确认（高风险要求大写 YES）→ 落决定；无 prompter 按异步 pending 返回 `PLAN_APPROVAL_PENDING`（`after_recovery`），后续轮次重查凭证。
- 集成点：
  - planned 模式下 `ToolDispatcher` 在 preflight 之后若得到 `PLAN_APPROVAL_REQUIRED` → 调 `PlanApprovalGate` → 批准后重跑 preflight 继续；拒绝/挂起直接回错误；`update_plan_step` 挂只读审批预检查，模型首次 start 即触发审批；
  - 内嵌 workflow 自动执行前由 `EmbeddedWorkflowExecutor` 先走同一 Gate（人工审批发生在任何内部工具执行之前）；
  - 批准后内部/外部工具级审批继续按 `ToolPolicy` 独立执行，不合并语义。

---

## 7. 组件与文件改造

### 新增 `src/order_agent/orchestration/`（最外层编排策略包）

- `contracts.py`：RouteRequest/RouteDecision、ExecutionMode、PlanApprovalPolicy、ClassifierFeatures、StrategyConfig。
- `router.py`：纯函数确定性 `StrategyRouter.resolve`（无 IO/LLM）。
- `classifier.py`：规则复杂度分类器与特征提取（固定版本号、可单测）。
- `workflows/` + `workflow_registry.py`：业务 WorkflowSpec 定义、注册、匹配、`WorkflowCatalog` 实现、启动期校验（重名/优先级冲突/输入输出模型/模板/步骤工具存在性）；每个流程独立模块。
- `workflow_runner.py`：顶层与内嵌共用执行器（模板物化计划、参数绑定、共享受控调用、失败收口、子计划挂接）。
- `embedded_workflow.py`：`EmbeddedWorkflowExecutor`（before_round 钩子：审批检查→就绪 workflow 步骤自动执行→父步骤状态/子计划收口→返回非持久化提示）。
- `gates.py`：planned 只读预检查（PLAN_REQUIRED / PLAN_APPROVAL_REQUIRED / PLAN_STEP_NOT_STARTED）与 precheck 组合器（与 finish_task precheck 串联）。
- `plan_approval.py`：PlanApprovalGate（凭证构造、consume、approve/reject、prompter 适配）。
- `runner.py`：每轮路由→分发 AgentLoop（direct/planned）或 WorkflowRunner（workflow）→记录路由决策/span→统一 RunOutcome/AgentEvent；保存最近 RouteDecision 给 `/route`。

依赖方向：`orchestration → planning / runtime / approvals / audit / trace / agent(受控调用入口)`；`agent` 内核不 import orchestration。

### 修改现有模块

- `planning/contracts.py / store.py / schema.sql / executor.py / tools.py / prompts.py`：
  - StepSpec/PlanStep/Plan/PlanSnapshot 新字段（step kind、workflow 引用/输入/子计划链接、origin、审批字段）与 catalog 校验；
  - Store 新迁移/事件/错误码/审批与内嵌校验；SQLite 幂等增列；
  - `render_card/render_plan_detail` 展示 task/workflow 类型、workflow_id@version、审批状态、child_plan_id；
  - 拆解/重规划提示词附带可内嵌 workflow 目录与输出字段说明；`_parse_step_specs` 白名单扩展并交由 Store 校验；
  - `PLANNING_PROMPT` 删除"何时建计划"规则，改为 planned 操作指南（说明 workflow 步骤由系统执行，不要手动做）。
- `toolchain.py`：保留工具注册与 finish_task precheck；支持 precheck 组合；按路由过滤快照（direct 摘计划工具+高风险工具）；不再因 plan_store 存在就默认 planning。
- `agent/options.py / model_step.py / loop.py`：`plan_context_provider/plan_context/with_plan_context` 重命名扩展为 `runtime_context_provider/runtime_context/with_runtime_context`；新增通用 `before_round(context)` 异步钩子（返回值并入非持久化运行上下文）；loop 保持业务无关。
- `agent/tool_dispatch.py`（+ 抽出 `agent/invocation.py` 或公开受控调用入口）：preflight → plan gate → 工具审批/确认 → runtime.invoke → ResultGovernor 的共享管线，AgentLoop 与 WorkflowRunner/EmbeddedWorkflowExecutor 共用；AgentLoop 侧通过回调协议接入 PlanGate。
- `agent/prompts.py`：基础提示词固定；新增 planned 模式操作指南常量，不再决定是否规划。
- `audit/contracts.py` + `trace/contracts.py`：`DecisionPoint` 增 `route_decision`、`plan_approval`；新增 actor `router`；span 常量 `strategy_route`、`plan_approval`、`workflow_run`、`embedded_workflow`。
- `config.py` / `.env.example` / `tests/conftest.py`：新增配置并纳入测试隔离。
- `main.py`：CLI `--strategy auto|direct|planned`、`--workflow ID`、`--list-workflows`；构造 WorkflowRegistry 注入 PlanStore 作为 WorkflowCatalog；横幅显示策略配置/最近路由；会话命令 `/route`；plan 审批 prompt 复用 `_PromptState`；workflow 回合结果写入简短 user/assistant 摘要保持后续上下文连续。
- 文档：更新 `docs/planning.md`、`docs/planning-verification.md`，新增 `docs/strategy-routing.md`（本文件为规划稿，实施后转为实施文档并更新状态）。

---

## 8. 配置与错误码

| 环境变量 | 默认 | 说明 |
| --- | --- | --- |
| `AGENT_ORCHESTRATION_MODE` | `auto` | `auto/direct/planned` 总开关 |
| `AGENT_PLAN_APPROVAL` | `on_risk` | 计划级审批 `on_risk/always/never` |
| `AGENT_PLANNING_SIMPLE_MAX_STEPS` | `3` | auto 判简单任务步骤上限 |
| `AGENT_ROUTE_FALLBACK` | `planned` | 不确定/分类异常兜底（`planned/direct`），默认 fail-safe |

错误码：

- 路由/执行门禁：`PLAN_REQUIRED`、`PLAN_STEP_NOT_STARTED`（`new_args`）；`PLAN_APPROVAL_REQUIRED`、`PLAN_APPROVAL_PENDING`（`after_recovery`）；`PLAN_APPROVAL_REJECTED`、`PLAN_APPROVAL_STALE`（`never`）。
- 计划内嵌校验：`PLAN_UNKNOWN_WORKFLOW`、`PLAN_WORKFLOW_NOT_EMBEDDABLE`、`PLAN_WORKFLOW_VERSION_UNAVAILABLE`、`PLAN_WORKFLOW_INPUT_INVALID`（Store 入库拒绝，`new_args`）；`PLAN_INVALID_STEP_KIND`（`new_args`）；`PLAN_WORKFLOW_RUN_ACTIVE`（`never`）。
- 执行/流程：`WORKFLOW_NOT_FOUND`、`WORKFLOW_STEP_FAILED`、`WORKFLOW_TOOL_UNAVAILABLE`、`WORKFLOW_BINDING_FAILED`、`WORKFLOW_MISSING_INPUT`（`never` 或引导澄清）。
- 路由非法配置/未知显式 workflow 属启动配置错误，不进模型上下文。

---

## 9. 实施顺序

1. **路由契约与骨架**：orchestration/contracts/router/classifier + config + audit/trace 扩展 + CLI `--strategy`/`/route`；不改变现有执行路径，纯新增与单测。
2. **计划内嵌 workflow 契约与校验**：StepSpec/PlanStep/Plan/WorkflowDescriptor/WorkflowCatalog、Store 校验与迁移、拆解提示词目录、`_parse_step_specs` 扩展、计划卡/详情展示；先不执行。
3. **计划审批与模式强制**：Plan 审批字段/状态机/事件/错误码 + PlanApprovalGate + precheck 组合 + direct/planned 快照过滤 + runtime context 重命名 + 提示词去决策化 + ToolDispatcher plan gate/共享调用入口；打通 direct/planned/审批闭环。
4. **Workflow 执行与内嵌执行**：WorkflowRegistry/WorkflowRunner（顶层）+ before_round 钩子 + EmbeddedWorkflowExecutor（子计划、就绪执行、失败/中止/审批衔接）+ 登记 1 个样板流程。
5. **收尾**：横幅/`/route`/`/list-workflows`、文档与验收、全量回归。

---

## 10. 测试与验收

- 路由单测：优先级（粘滞 > 显式 > 强制开关 > workflow > 高风险 > 分类器 > 兜底）、确定性、无 LLM 调用、规则冲突启动报错、未知 workflow fail-closed、simple/complex/不确定。
- direct 模式：请求 tools 不含计划工具与高风险工具；无 planning 指南/计划卡；普通工具循环正常；`create_plan` 不可达（TOOL_NOT_FOUND）。
- planned 模式：无计划调业务工具 → PLAN_REQUIRED；未 start task 步骤调工具 → PLAN_STEP_NOT_STARTED；create→start→工具→complete→finish 链路；finish 闸门回归。
- 计划内嵌 workflow 校验：模型选择目录内 workflow 入库成功；未知/不可内嵌/版本不存在/输入不符合 schema → 入库拒绝且 retry_scope=new_args；task 步骤带 workflow 字段拒绝；workflow 步骤内嵌套 workflow 拒绝；模型无法伪造 origin/approval/workflow_digest。
- 计划内嵌 workflow 执行：就绪 workflow 步骤在模型下一轮前自动执行（不调拆解 LLM、模型不手动调内部工具）；子计划 origin=workflow/parent 链接/max_revisions=0；内部工具走共享管线（RBAC/审批/确认/结果治理/双审计/trace 不绕过）；父步骤 completed 且 observation 为受控摘要；task 与 workflow 混合计划的顺序/依赖正确；多就绪 workflow 步骤串行确定。
- 内嵌失败/修订：内部步骤失败 → 子计划取消、父步骤 failed、父计划仍 active；模型可 patch/replan（受预算）或取消；patch 替换/跳过 workflow 步骤；存在活跃子计划时 patch 拒绝；父计划取消/中止时子计划不遗留 active。
- 审批嵌套：高风险内嵌 workflow 自动升级父计划 requires_approval；计划创建后自动执行前触发人工审批；审批 payload 包含 workflow_id@version/digest/inputs；拒绝 → 父计划 cancelled 且内部工具零执行；修改 workflow 引用/输入/版本 → 审批失效重审；内嵌子计划不重复审批但内部工具级审批仍生效；异步 pending → 后续轮次凭证消费；跨 user/tenant/trace/版本不命中。
- 顶层 workflow：匹配/显式 `--workflow`、无拆解 LLM、参数绑定与失败收口、产出 RunOutcome/事件、`/plan` 可查。
- CLI/集成与回归：横幅、`/route`、`/list-workflows`、配置与 conftest 清理、更新 `test_cli_modes`/`test_plan_*` 相关断言；`.\.venv\Scripts\python.exe -m pytest -q` 全量通过。

---

## 11. 风险与边界

- **默认行为变化**：默认 auto 下简单请求 direct（计划工具不可见）、复杂请求 planned；`/route` 与 reason_code 可观测，配置可强制。
- **分类器误判**：仅规则且偏向 planned；业务显式 route hint/task_type 优先；每次路由落决策审计便于调规则。
- **粘滞计划**：active 计划存在时简单追问保持 planned，避免 finish 被 PLAN_NOT_COMPLETED 卡住；提供 `/plan` 查看与取消路径。
- **子计划与 PlanStore 体积**：内嵌 workflow 会产生子计划，V1 禁止嵌套且 workflow 步骤上限沿用 `PLAN_MAX_STEPS`（12）；`/plan` 默认展示父计划并链接子计划，避免一次打印过大。
- **executor 钩子与中止**：`before_round` 可能执行较长 workflow，必须全程透传 `context.signal`；中止时取消子计划、父步骤 blocked，不产生孤儿 active 子计划；钩子异常 fail-closed（不继续调用模型）。
- **双重审批体验**：计划级审批（父计划+内嵌 workflow 版本/摘要/输入）+ 工具级审批（参数级）有意保留；文案区分风险来源，后续可同屏展示但不合并安全语义。
- **跨库一致性**：Plan 审批状态与 ApprovalStore 凭证非同事务；采用先原子消费凭证再按 expected_version 转计划、冲突 fail-closed 重审，保证不误放行。
- **Workflow 漂移**：MCP 工具/参数变化导致绑定失败；启动前校验工具存在/模板合法，运行期 fail-closed，WorkflowSpec 带版本与定义摘要进入审批绑定。
