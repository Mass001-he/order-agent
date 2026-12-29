# order-agent 术语表

本表是本工作区的规范语言：所有课件、速查表、学习记录都用这里的词。
各课引入的词条标为"待验证"，等检索练习通过后再去掉标注。
第 1 单元（第 1 课）＝启动链路；第 2 单元（第 2 课起）＝治理 / 审计 / 追踪。

## 运行与入口

**启动链路**:
从 `uv run order-agent` 这条命令敲进终端，到程序打印 `你> ` 等待用户输入为止的全部过程。
_Avoid_: 启动流程、初始化流程、bootstrap

**控制台脚本 (console script)**:
`[project.scripts]` 声明的表项，由构建后端生成的可执行包装器，等价于 `import 模块; 调用入口函数()`。
_Avoid_: 入口点脚本、exe 入口

**项目脚本 (project script)**:
`pyproject.toml` 里 `[project.scripts]` 表中的一条声明，形如 `order-agent = "order_agent.main:main"`。
_Avoid_: 命令映射、script 配置

**import 期副作用**:
模块被首次导入时执行的顶层代码产生的副作用。本项目的典型例子是 `.env` 在 `config` 模块被导入的当下就写进了 `os.environ`，而不是等到 `main()` 才开始。
_Avoid_: 导入时副作用、模块初始化

## 配置

**配置快照**:
`get_settings()` 在进程内构造并缓存的那一份 `Settings`。它是一次快照，运行中改 `.env` 不会让它自动更新。
_Avoid_: 当前配置、实时配置

**白名单摘除**:
权限白名单不包含某工具所需权限时，该工具被从工具快照里直接摘掉——模型看不见它，也就不会去调一个必然被拒的工具。
_Avoid_: 权限过滤、工具移除

**黑名单摘除**:
`MCP_DENIED_TOOLS` 命中的工具在装配阶段被整体摘除，策略上标记为 `denied`。
_Avoid_: 拉黑、禁用

## 工具链

**工具链 (ToolChain)**:
一次会话挂载的全部工具及其配套运行时、执行上下文、权限授予结果的只读聚合体。
_Avoid_: 工具集、工具列表

**工具快照 (ToolSnapshot)**:
模型在本次请求中能看见的工具集合，是 `ToolRegistry.snapshot(routes, enabled)` 的产物，不可修改。
_Avoid_: 工具视图、可见工具

**策略表**:
`mcp/setup.py` 里的 `_TOOL_POLICY`：远端工具真实名 → 治理策略声明（权限、风险、副作用）。查不到才按名字推断，推断不出则 fail-closed。
_Avoid_: 策略映射表、权限表

**副作用分类 (effect)**:
`read / idempotent_write / write / commit / unknown` 五档。幂等性、重试资格、审批门槛、是否需要用户确认，全部由它派生。
_Avoid_: 副作用类型、effect 类型

**闸门**:
`runtime/executor.py` 里 `_prepare` 的八道检查。任何一道不过就短路返回错误结果，不进入执行。
_Avoid_: 检查、守卫、校验

**降级**:
MCP 全部连接失败且允许降级时，丢弃远端工具、只用本地工具继续运行。
_Avoid_: 回退、兜底

**一次性审批凭证**:
高风险或写类工具必须持有的、仅对单次调用有效的放行凭据，由审批方签发。
_Avoid_: 审批、授权

**用户当场确认**:
不可逆操作（`commit` / `unknown`）必须由用户在提示符前点头才可执行。
_Avoid_: 二次确认、确认弹窗

## 边界

**启动就绪**:
banner 打印完毕、程序阻塞在 `input("\n你> ")` 上的状态。
_Avoid_: 启动完成、就绪态

## 治理 / 审计 / 追踪（第 2 单元）

**结果治理关卡 (ResultGovernor)**:
把原始工具结果统一治理为受控结果的唯一关卡（`runtime/governor.py`）。顺序固定：契约归一 → ANSI/控制字符清洗 → 脱敏 → 体积预算 → 受控信封 → 落证与 trace。治理异常一律 fail-closed，模型只看到固定错误 `RESULT_GOVERNANCE_FAILED`。
_Avoid_: 过滤器、后处理、结果处理

**原始工具结果 (RawToolResult)**:
未治理的结果形态，只允许作为治理关卡的输入——禁止直接进入模型 Context。
_Avoid_: 工具输出、原始返回

**受控工具结果 (ControlledToolResult)**:
治理后唯一允许写入 messages 与事件广播的形态；`content` 是 JSON 受控信封（`{"status":"ok","data":...,"meta":...}` 或 `{"status":"error","error":{...},"meta":...}`）。
_Avoid_: 治理结果、最终结果

**治理三件套 (GovernedResult)**:
一次治理的完整产出：`raw`（控制面，terminal 判定只读它）/ `controlled`（数据面，进模型 Context）/ `record`（审计事实源）。
_Avoid_: 返回值三元组

**治理记录 (ResultGovernanceRecord)**:
治理决策的事实源记录，写入决策审计（`decision_point="result_governance"`）并打 `result_governance` span。
_Avoid_: governance 日志

**决策审计 (decision audit)**:
在每一个“做了判断”的点位同步落证的 append-only 事实凭证；存在 `var/audit.db` 的 `audit_decisions` 表。写失败对高风险/带副作用决策 fail-closed（抛 `DecisionAuditError`），低风险按 `audit_low_risk_degrade` 降级并进 spool。
_Avoid_: 决策日志、操作日志

**决策点 (decision_point)**:
决策审计的分类枚举（13 种）：model_tool_call / argument_validation / gate_check / permission_check / business_precheck / approval_decision / confirmation_decision / retry_decision / result_governance / context_write / context_compaction / termination / deliverable_acceptance。
_Avoid_: 审计类型、事件类型

**执行审计 (execution audit)**:
对工具实际执行尝试的只读生命周期落证；存在 `audit_executions` 表，一个 `execution_id` 固定两行（phase=start / end），写失败绝不改变执行结果，只进 spool 补偿。
_Avoid_: 执行日志

**补偿队列 (spool)**:
审计落库失败时的本地暂存队列（内存 deque + 可选 JSONL：`audit.spool.jsonl` / `audit.spool.decision.jsonl`）；下次审计操作前或会话退出 `flush()` 时按序补写。
_Avoid_: 重试队列、缓冲区

**span**:
trace 的最小时序摘要单元（`TraceSpan`）：trace_id / name / status / duration_ms / 关联 id（tool_call_id、decision_id、execution_id）/ 摘要 / attributes。只存摘要，不存工具原文。
_Avoid_: 日志、追踪记录

**trace 落点 (TraceSink)**:
trace 的可插拔落点。默认 `NoopTraceSink`；`TRACE_ENABLED=true` 或 `--trace-dump` 时用 `InMemoryTraceSink`（有界 2048 条），会话结束可导出 JSON。
_Avoid_: trace 存储、追踪器

**trace_id**:
一次会话/运行的追踪 ID（`AgentLoop` 首次创建，`context.trace_id` 优先），贯穿决策审计、执行审计与 trace span，是把三层账串起来的唯一钥匙。
_Avoid_: 会话ID、请求ID

**治理栈 (GovernanceStack)**:
`governance.py::build_governance()` 的返回值：把 trace_sink / decision_auditor / execution_auditor / governor 打包成一个只读数据类，并收拢生命周期收尾——`flush()` 补写双审计 spool、`dump_trace()` 导出内存 trace。`governance.py` 是治理链路的唯一组合根，只被 CLI / 会话入口 import。
_Avoid_: 治理容器、stack 对象
