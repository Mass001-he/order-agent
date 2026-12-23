# order-agent 启动链路 术语表

本表是本工作区的规范语言：所有课件、速查表、学习记录都用这里的词。
第 1 课引入的词条标为"待验证"，等检索练习通过后再去掉标注。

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
