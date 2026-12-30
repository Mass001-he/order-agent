# Planning 验证流程（终端可观察 → 查看计划 → 证据落库关联）

> 目标：用一条真实的终端会话验证 planning 闭环：
> `用户输入 → create_plan（LLM 拆解步骤）→ 按 DAG 推进步骤 → 每步回填观测证据 → 计划自动收口 → finish_task 放行`；
> 同时回答三个问题：**计划怎么看、执行流程怎么看到、证据存在哪并如何与步骤关联**。
>
> 相关实现：`planning/executor.py::render_plan_detail`（计划详情渲染）、
> `main.py` 的 `--show-tools` / `--show-plan [PLAN_ID]` / 会话内 `/plan [PLAN_ID]`。

---

## 0. 一句话流程

```powershell
# 1) 启动（本地工具即可验证，不依赖 MCP；独立产物文件不污染默认库）
uv run order-agent --local-only --show-tools --plan-db var/plans-verify.db --audit-db var/audit-verify.db --trace-dump var/trace-plan.json

# 2) 输入验证问题（推荐话术，见 2.1 说明）
请使用 planning（先调用 create_plan 建计划）：根据我的口味，帮我推荐一杯咖啡。只依据我的饮品偏好推荐，不需要查询菜单、价格或优惠。

# 3) 会话内查看计划（也可带 plan_id）
/plan

# 4) 退出后只读查看落库计划（不调 LLM）
uv run order-agent --show-plan --plan-db var/plans-verify.db
```

---

## 1. 准备与检查

```powershell
# LLM 配置是否就绪（可选再跑 --check --ping 验证连通性）
uv run order-agent --check

# 自动化回归（不联网，覆盖存储/工具/loop/CLI 查看入口）
uv run pytest tests/test_plan_store.py tests/test_plan_tools.py tests/test_plan_loop.py tests/test_cli_plan_view.py -q
```

说明：

- `--local-only` 不连 MCP，只挂本地工具（画像 + 转账 + finish_task）与 7 个计划工具，
  验证不依赖外网工具；默认模式（连 MCP）同样适用本流程，还能让"查菜单/价格"的步骤真正执行。
- 本次验证的产物全部写独立路径：`var/plans-verify.db`（计划库）、`var/audit-verify.db`（审计库）、
  `var/trace-plan.json`（trace 导出）。想从头再来就换一个文件名，避免旧会话的 active 计划触发
  `PLAN_ALREADY_ACTIVE`。
- 多步计划需要较多推理轮次：默认 `AGENT_MAX_ROUNDS=12` 时，实测计划在第 12 轮刚收口、
  来不及调 `finish_task` 就被轮次护栏叫停（计划本身已 `completed`）。建议本地验证时放宽：
  ```powershell
  $env:AGENT_MAX_ROUNDS = "20"
  ```
- 在 PowerShell 里用管道喂中文（脚本化复现）时先设置 `$OutputEncoding = [System.Text.UTF8Encoding]::new($false)`，
  否则中文会被转码成问号；手工交互输入不受影响。

---

## 2. 输入与终端实时输出（`--show-tools`）

### 2.1 输入话术

**推荐话术**（保证本地工具集下能完整收口）：

```text
请使用 planning（先调用 create_plan 建计划）：根据我的口味，帮我推荐一杯咖啡。只依据我的饮品偏好推荐，不需要查询菜单、价格或优惠。
```

- 直接输入 `根据我的口味，帮我推荐一杯咖啡` 也会触发 planning（`PLANNING_PROMPT` 已把这类多步推荐
  列为应建计划，实测拆出 8 步）；但在 `--local-only` 下拆解模型常把"查菜单/价格/优惠"也拆成步骤，
  执行到该步会因缺少菜单工具而 `block` → `cancel`（可用来验证阻塞/取消分支）。
- 只输入 `根据我的口味，帮我推荐一杯咖啡（只依据饮品偏好，不查菜单价格）` 时，模型可能判定为简单
  单步请求而**不建计划**（`PLANNING_PROMPT` 规则 1 是软约束）；要验证 planning 请用上面的明确话术。

### 2.2 终端打印格式（`--show-tools`）

开启后 `_StreamPrinter` 额外订阅轮次与工具事件：

- `[轮次 N]`：一轮 LLM 推理开始（`turn_start`，对齐内部轮次编号 `round_no`）；
- `[轮次 N 结束] stop_reason=<原因> 工具结果=<数量>`：一轮结束（`turn_end`；有错误时追加 `error=…`）；
- `[工具] <工具名> <参数 JSON>`：模型发起一次工具调用的参数；
- `[工具结果] <工具名> <受控结果摘要>`：
  - 计划类结果压成一行状态：`计划 plan-xxx（active，v1，进度 1/3） 步骤：step-1=completed … 就绪：step-2`；
  - 普通结果给出 `ok <截断 JSON>`；失败给出 `ERROR <错误码>：<可读描述>`。

### 2.3 实测输出节选（2026-12-30，deepseek-v4-flash，`--local-only`）

```text
你> 请使用 planning（先调用 create_plan 建计划）：根据我的口味，帮我推荐一杯咖啡。只依据我的饮品偏好推荐，不需要查询菜单、价格或优惠。
[轮次 1]
[工具] create_plan {"goal": "根据用户的饮品偏好，推荐一杯咖啡给用户", "constraints": ["只依据饮品偏好推荐，不查询菜单、价格或优惠", ...]}
[工具结果] create_plan 计划 plan-7be1eada7c89：根据用户的饮品偏好，推荐一杯咖啡给用户（状态=active，进度 0/3，版本 v1，修订 0/2） 步骤：step-1=pending step-2=pending step-3=pending 就绪：step-1
[轮次 1 结束] stop_reason=tool_use 工具结果=1
[轮次 2]
[工具] local_get_drink_preference {}
[工具结果] local_get_drink_preference ok {"favorite_product": "生椰拿铁", "cup_size": "大杯", "temperature": "热", "sweetness": "不另外加糖", ...}
[工具] update_plan_step {"plan_id": "plan-7be1eada7c89", "step_id": "step-1", "action": "complete", "observation": "local_get_drink_preference 返回：..."}
[工具结果] update_plan_step ERROR PLAN_STEP_NOT_RUNNING：步骤 step-1 当前状态为 pending，只有进行中的步骤才能完成
[轮次 2 结束] stop_reason=tool_use 工具结果=2
[轮次 3]
[工具] update_plan_step {"plan_id": "plan-7be1eada7c89", "step_id": "step-1", "action": "start", "expected_version": 1}
[工具结果] update_plan_step 计划 plan-7be1eada7c89（active，v1，进度 0/3） 步骤：step-1=in_progress step-2=pending step-3=pending
[工具] update_plan_step {"plan_id": "plan-7be1eada7c89", "step_id": "step-1", "action": "complete", "observation": "local_get_drink_preference 返回：favorite_product=生椰拿铁，cup_size=大杯，..."}
[工具结果] update_plan_step 计划 plan-7be1eada7c89（active，v1，进度 1/3） 步骤：step-1=completed step-2=pending step-3=pending 就绪：step-2
...（step-2、step-3 依次 start / complete）
[工具结果] update_plan_step 计划 plan-7be1eada7c89（completed，v1，进度 3/3） 步骤：step-1=completed step-2=completed step-3=completed
[轮次 N 结束] stop_reason=tool_use 工具结果=2
[轮次 N+1]
[工具] finish_task {"message": "推荐你「生椰拿铁 大杯 / 热 / 不另外加糖」...", "artifact": {"plan_id": "plan-7be1eada7c89", ...}}
[工具结果] finish_task 推荐你「生椰拿铁 大杯 / 热 / 不另外加糖」...
[轮次 N+1 结束] stop_reason=tool_use 工具结果=1
助手> 推荐你「生椰拿铁 大杯 / 热 / 不另外加糖」...
```

观察要点：

1. `[轮次 N]` 标出每轮 LLM 推理的边界（同一轮内可能依次出现多个工具调用与结果）；
2. `create_plan` 调用 + 返回 `plan_id` → **planning 已启用**；
3. 每个步骤经历 `pending → in_progress → completed`（状态行实时刷新）；
4. `update_plan_step(action="complete", observation=...)` 的参数里能看到**本轮工具实际返回**被写成观测；
5. 上方 `ERROR PLAN_STEP_NOT_RUNNING` 是 Store 不变量在起作用（必须先 `start` 再 `complete`），
   错误回执会进下一轮上下文，模型自行改参重试；
6. 计划全部完成后 `finish_task` 放行（存在未完成 active 计划时会被预检查 `PLAN_NOT_COMPLETED` 拦下）；
   终端退出前若模型还轮了一轮纯文本，可看到 `[轮次 N 结束] stop_reason=stop`。

---

## 3. 查看计划（两种入口）

| 入口 | 命令 | 说明 |
| --- | --- | --- |
| 会话内 | `/plan` 或 `/plan plan-xxxx` | 只读打印当前会话（同 `trace_id`）最近更新的计划；不改变对话历史与计划状态 |
| 退出后 | `uv run order-agent --show-plan --plan-db var/plans-verify.db` | 不进入对话、不调 LLM；不传 `PLAN_ID` 取库中最近更新的计划（active/completed/cancelled 均可看） |
| 指定计划 | `uv run order-agent --show-plan plan-7be1eada7c89 --plan-db var/plans-verify.db` | 按主键查看 |

输出包含：一行摘要（`plan_id / 状态 / 进度 / 版本 / 修订`）、目标、约束、
每个步骤的 `[状态]` + 依赖 + 尝试次数 + 验收标准（事前）+ 观测证据（事后）+ 备注，
以及 append-only 事件时间线（`created / step_started / step_completed / patched / plan_completed …`）。

实测 `--show-plan` 的 `plan-7be1eada7c89` 输出（节选）：

```text
计划 plan-7be1eada7c89：根据用户的饮品偏好，推荐一杯咖啡给用户（状态=completed，进度 3/3，版本 v1，修订 0/2）
目标：根据用户的饮品偏好，推荐一杯咖啡给用户
约束：只依据用户饮品偏好推荐，不查询菜单、价格或优惠；推荐候选不超过2个；不臆造工具未返回的信息
步骤（3）：
  1. [completed] step-1：获得用户饮品偏好事实…（依赖：-，尝试：1）
     验收：存在至少一条明确的用户饮品偏好事实，可指出其来源…
     观测：
       - local_get_drink_preference 返回：favorite_product=生椰拿铁，cup_size=大杯，temperature=热，sweetness=不另外加糖（来源：偏好数据工具字段，不含价格/菜单/优惠信息）
  ...
事件时间线（8）：
  [2026-12-30T12:22:25…] v1 created {"goal": "根据用户的饮品偏好，推荐一杯咖啡给用户", "step_count": 3}
  [2026-12-30T12:22:28…] v1 step_started {"step_id": "step-1"}
  [2026-12-30T12:22:29…] v1 step_completed {"observation": "local_get_drink_preference 返回：…", "step_id": "step-1"}
  ...
  [2026-12-30T12:22:34…] v1 plan_completed {"completed_steps": 3, "total_steps": 3}
```

---

## 4. 证据怎么存储、怎么和计划步骤关联

### 4.1 写入时机（代码链路）

1. **事前验收标准**：`create_plan` 内部 LLM 拆解出 `StepSpec(id / objective / depends_on / success_criteria)`，
   入库到 `plan_steps.success_criteria_json`；模型不能预置 `status/observations`（白名单字段 + `StepSpec` 校验）。
2. **事后证据（observation）**：模型调用 `update_plan_step(action="complete", observation=<本轮工具实际结果摘要>)`；
   - handler（`planning/tools.py::make_update_plan_step_handler`）先把 `observation` 限长到 500 字符
     （`PLAN_OBSERVATION_MAX_CHARS`，超长截断加 `...`）；
   - Store（`planning/store.py::apply_complete`）在锁内把 observation **追加**到 `PlanStep.observations`
     （`observations_json` 字符串数组），`status` 置 `completed`，同时写一条 `step_completed` 事件
     （payload = `{"step_id": ..., "observation": ...}`）。
3. **状态迁移事件**：`start → step_started`、`complete → step_completed`、`fail → step_failed`、
   `block → step_blocked`、`patch → patched`、`replan → replanned`、`cancel → cancelled`；
   全部 append-only 写 `plan_events`，按 `created_at, rowid` 回放。
4. **自动收口**：步骤全部 `completed/skipped` 且至少一个 `completed` 时，`_maybe_complete` 把
   `plan.status` 置 `completed` 并追加 `plan_completed`（模型不能自己把计划标完成）。
5. **版本号**：步骤状态迁移不改 `version`；只有 `patch_plan / replan` 原子提交时 `version+1`、
   `revision_count+1`（默认修订预算 2，超限 `PLAN_MAX_REVISIONS_EXCEEDED`）。

### 4.2 存储位置与关联键

| 内容 | 物理位置 | 与计划的关联 |
| --- | --- | --- |
| 计划主记录（goal / 约束 / 状态 / 版本 / 修订 / **trace_id**） | `var/plans-*.db` → `plans` | 主键 `plan_id`；`trace_id` 对齐整条会话治理链 |
| 步骤状态、依赖、尝试次数、失败原因 | `plan_steps`（`status / depends_on_json / attempts / last_error`） | `(plan_id, step_id)` |
| 事前验收标准 | `plan_steps.success_criteria_json` | `(plan_id, step_id)` |
| **事后证据原文** | `plan_steps.observations_json` | `(plan_id, step_id)`；每完成一次追加一条 |
| 证据产生时间线 | `plan_events.payload_json`（`step_completed` 内同时有 `step_id` 与 `observation`） | `plan_id` + `payload.step_id` |
| 工具调用的治理决策/执行记录 | `var/audit-*.db` → `audit_decisions`（`model_tool_call / gate_check / result_governance / context_write / termination` 等）、`audit_executions`（每次调用 start/end 两行） | `trace_id`（同 plans.trace_id）+ `tool_call_id` + `tool_name`（如 `update_plan_step`） |
| 时序观测（span 摘要） | `--trace-dump` 导出的 `var/trace-plan.json` | 每条 span 的 `trace_id` 与会话一致；`tool_call_id / decision_id / execution_id` 串联同一次调用 |

跨库关联链路：

```text
trace_id（chain.context.trace_id，一次进程会话一个）
  ├─ plans.trace_id ── plan_id ── plan_steps(plan_id, step_id)
  │                                ├─ success_criteria_json   （事前：验收标准）
  │                                ├─ observations_json        （事后：证据原文数组）
  │                                └─ status / attempts / last_error / depends_on_json
  │                    └─ plan_events(plan_id) ── payload.step_id + payload.observation（时间线）
  ├─ audit_decisions.trace_id / audit_executions.trace_id ── tool_call_id + tool_name（如 update_plan_step）
  └─ trace-plan.json spans[].trace_id ── tool_call_id / decision_id / execution_id（模型调用→闸门→执行→原样治理）
```

注意边界：**审计库只存 `args_digest`（参数摘要）与治理结论，不存 observation 原文**；trace span 也只存摘要。
证据原文在 `plans.db` 的 `observations_json / plan_events.payload_json`；audit/trace 用 `trace_id` 把
"谁在何时经过哪些闸门产生这条证据"串起来，`tool_call_id` 定位到单次 `update_plan_step` 调用。

### 4.3 落库核对命令（PowerShell 可直接粘贴）

```powershell
# 1) 计划主记录：plan_id / trace_id / 状态 / 版本 / 修订次数（实测：('plan-7be1eada7c89', '95fb3c45…', 'completed', 1, 0)）
uv run python -c "import sqlite3; c=sqlite3.connect('var/plans-verify.db'); print(c.execute('select plan_id,trace_id,status,version,revision_count from plans').fetchall())"

# 2) 每个步骤的：状态 / 尝试次数 / 观测证据（observations_json）
uv run python -c "import sqlite3; c=sqlite3.connect('var/plans-verify.db'); pid=c.execute('select plan_id from plans order by updated_at desc limit 1').fetchone()[0]; rows=c.execute('select step_id,status,attempts,observations_json from plan_steps where plan_id=? order by seq',(pid,)).fetchall(); [print(r[0],r[1],'attempts='+str(r[2]),'观测='+r[3]) for r in rows]"

# 3) 事件时间线：version / event_type / payload（step_completed 内含 observation）
uv run python -c "import sqlite3; c=sqlite3.connect('var/plans-verify.db'); rows=c.execute('select version,event_type,substr(payload_json,1,80) from plan_events order by created_at,rowid').fetchall(); [print(r) for r in rows]"

# 4) 审计：同 trace_id 的工具调用分布 + 执行记录行数（每次调用 start/end 两行）
uv run python -c "import sqlite3; p=sqlite3.connect('var/plans-verify.db'); tid=p.execute('select trace_id from plans order by updated_at desc limit 1').fetchone()[0]; a=sqlite3.connect('var/audit-verify.db'); print('trace_id=',tid); print(a.execute('select tool_name,count(*) from audit_decisions where trace_id=? group by tool_name order by count(*) desc',(tid,)).fetchall()); print('executions_rows=', a.execute('select count(*) from audit_executions where trace_id=?',(tid,)).fetchone()[0])"

# 5) trace 导出：span 数量与名称分布
uv run python -c "import json,collections; d=json.load(open('var/trace-plan.json',encoding='utf-8')); print(d['span_count'], dict(collections.Counter(s['name'] for s in d['spans'])))"
```

### 4.4 实测样例（2026-12-30，`plan-7be1eada7c89`）

| 核对项 | 实测结果 |
| --- | --- |
| `plans` | `plan-7be1eada7c89`，`status=completed`，`version=1`，`revision_count=0/2`，`trace_id=95fb3c45dad7483ead1ac14ac64f811a` |
| `plan_steps` | 3 步全部 `completed`，`attempts=1`，`observations_json` 均非空（step-1 记录 `local_get_drink_preference` 返回的四项偏好） |
| `plan_events` | 8 条：`created → step_started/step_completed ×3 → plan_completed(3/3)` |
| `audit_decisions`（同 trace_id） | `update_plan_step`、`local_get_drink_preference`、`create_plan`、`finish_task` 均有记录（其中一次先 complete 后 start 的非法调用以 `PLAN_STEP_NOT_RUNNING` 被拒） |
| `audit_executions`（同 trace_id） | 20 行 = 10 次工具调用 × start/end |
| `trace-plan.json` | 132 条 span，全部 `trace_id` 与 `plans.trace_id` 相同；名称含 `model_call / tool_dispatch / decision / execution_attempt / result_governance / context_write / termination / turn / agent_run` |

> 另一次用原始句子 `根据我的口味，帮我推荐一杯咖啡` 的实测：建出 8 步计划，完成 step-1/step-2 后
> 因本地模式缺菜单工具把 step-3 标 `blocked`，随后 `cancel_plan` 收口为 `cancelled` —— 可在 `/plan`
> 与 `plan_events` 里看到 `step_blocked` / `cancelled` 事件与原因，同样可用于验证失败/取消分支。
>
> 实测产物已保留在 `var/plans-verify-5.db` / `var/audit-verify-5.db` / `var/trace-plan-5.json`，
> 可直接跑 `uv run order-agent --show-plan --plan-db var/plans-verify-5.db` 复核。

---

## 5. 验收清单

1. 启动 banner 挂载 11 个工具（含 7 个计划工具），提示 `输入 /plan 查看计划`。
2. 终端出现 `[工具] create_plan …` 与 `[工具结果] create_plan 计划 plan-xxx：…`（生成了 `plan_id`）。
3. 终端逐步出现 `step-N=pending → in_progress → completed`；`complete` 参数里的 `observation` 来自本轮工具实际返回。
4. 非法迁移（如未 start 直接 complete）显示 `ERROR <code>：<message>`，模型下一轮自动纠正。
5. 会话内 `/plan` 输出：步骤 `[completed]` + 每步验收标准 + 观测 + 事件时间线（以 `plan_completed` 收尾）。
6. 退出后 `--show-plan --plan-db …` 能复现同一份计划详情（证明已持久化到 SQLite）。
7. 落库核对：`plans.status=completed`；所有 `completed` 步骤的 `observations_json` 非空；
   `plan_events` 顺序为 `created → step_started/step_completed … → plan_completed`。
8. 关联核对：`plans.trace_id` == `audit_*.trace_id` == `trace-plan.json` 的 `trace_id`；
   audit 中能查到 `create_plan / update_plan_step / finish_task` 等调用，trace 中 `tool_call_id` 能串起
   同一次调用的决策、执行与治理 span。

---

## 6. 常见问题排查

| 现象 | 原因与处理 |
| --- | --- |
| 模型没调 `create_plan`，直接 `local_get_drink_preference` 后结束 | `PLANNING_PROMPT` 是软约束，模型判定为简单单步请求；用 2.1 的明确话术（"请使用 planning（先调用 create_plan 建计划）…"） |
| `PLAN_ALREADY_ACTIVE` | 复用了仍有 active 计划的 `--plan-db`；换一个新的 `--plan-db` 路径，或让助手 `cancel_plan` 后再建 |
| 终端没有 `[工具]` 行 | 没加 `--show-tools`，或用了 `--chat-only`（不挂工具）；该开关同时打印 `[轮次 N]` / `[轮次 N 结束]` 与工具过程 |
| `/plan` 提示 "当前会话还没有计划" | 本次输入没触发 `create_plan`；每次进程启动是一个新 `trace_id`，旧会话的计划请用 `--show-plan` 查 |
| 计划收口后提示 "任务未完成，已达到 12 轮上限" | 默认 `AGENT_MAX_ROUNDS=12` 不够用；启动前 `$env:AGENT_MAX_ROUNDS = "20"` |
| `--local-only` 下 step 被 `blocked` 后计划 `cancelled` | 拆解出的步骤依赖菜单/价格/优惠工具，本地工具集没有；改用 2.1 话术限定范围，或去掉 `--local-only` 走 MCP |
| 观测文字被截断带 `...` | `update_plan_step` 落库前限长 500 字符（`PLAN_OBSERVATION_MAX_CHARS`），属预期保护 |
| PowerShell 管道输入中文变问号 | 先执行 `$OutputEncoding = [System.Text.UTF8Encoding]::new($false)`，或直接在当前终端手工输入 |
