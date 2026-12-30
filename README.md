# order-agent

基于 MCP 的智能点单助手（开发中）。

当前进度：**第 10 步 —— 本地 shell 教学工具 + 只读文件工具 + 审批落库**。已支持多 provider 配置切换、纯对话模式、运行时数据契约、工具注册表、八道闸门、本地工具、AgentLoop 工具调用链路、MCP Server 的连接与工具装配，以及带审批落库的本地 shell 教学工具与只读文件工具。

LLM 接入层已完成 **P0：异步统一入口** 改造：`llm/` 是全项目唯一的模型调用入口，
Agent 层只依赖项目自有协议，不再直接依赖任何厂商 SDK。

交互式的 `order-agent` 现在是完整的 Agent 模式：本地工具与 MCP 工具挂进同一条工具链，模型可以直接调工具；
高风险操作（下单、支付等）会先向你确认；对话支持多轮上下文。

每个工具都带一份 `ToolPolicy`（副作用分类 / 风险 / 权限 / 超时 / 重试 / 依赖），
策略决定了它要不要审批、要不要你当场点头、失败后能不能自动重试。

本地 shell 教学工具（`local_shell`）和只读文件工具（`local_fs_read` / `local_fs_list` / `local_fs_grep`）
**默认不挂载**，分别用 `--enable-shell` 与 `--enable-fs-tools` 显式开启；
每次审批决策都会落库留痕（SQLite 开发用，生产建议 PostgreSQL，见下面“审批落库”）。

## 环境准备

```bash
cp .env.example .env
# 编辑 .env，至少填一个 provider 的 API_KEY，并设置 LLM_PROVIDER
```

`.env` 会在导入配置层时自动加载（`config.py` 显式定位 `env_file=".env"`），其中的值会覆盖
`.env.example` 里的默认值；`.env` 不会被写入修改。

## 使用

```bash
# 查看当前 LLM 配置（provider / model / base_url）
order-agent --check

# 发一条真实请求，验证连通性与延迟
order-agent --check --ping

# 临时切换 provider / model，只对本次进程生效，不写回 .env
order-agent --provider openai --model gpt-4o

# ---- 四种对话模式（互斥）----

# 默认：挂载本地工具 + MCP 工具，用真实 LLM 跑 AgentLoop
order-agent

# 纯对话模式：不接任何工具
order-agent --chat-only

# 只挂载本地工具，不连 MCP（离线调试最快）
order-agent --local-only

# 只连接 MCP 工具，不挂本地工具
order-agent --mcp-only

# ---- 其它 ----

# 列出本次挂载的工具（含权限、风险等级、副作用分类、来源、重试与审批标记）
order-agent --list-tools

# 权限白名单：只允许这些权限的工具挂载，其余直接摘掉
order-agent --allow-permission profile:read --allow-permission coffee:read

# 指定会话用户（决定本地画像工具查谁的画像）
order-agent --user-id cust-2002

# 指定 MCP 配置文件位置（默认项目根目录的 mcp.json）
order-agent --mcp-config ./mcp.json

# ---- 本地教学工具（默认不挂载，需要显式开启）----

# 挂载本地 shell 教学工具（所有命令都要审批 + 用户确认）
order-agent --local-only --enable-shell

# 挂载三个只读文件工具（local_fs_read / local_fs_list / local_fs_grep）
order-agent --local-only --enable-fs-tools

# 指定审批记录库路径（默认 var/approvals.db，也可用 .env 的 APPROVAL_DB_PATH）
order-agent --local-only --enable-shell --approval-db ./var/approvals.db

# ---- 计划验证（planning）----

# 在终端打印每个 LLM 轮次、每次工具调用的参数与受控结果摘要（观察计划执行过程）
order-agent --local-only --show-tools

# 只读查看计划详情与事件时间线（不进入对话、不调 LLM；不传 PLAN_ID 取最新计划）
order-agent --show-plan --plan-db ./var/plans.db
order-agent --show-plan plan-xxxxxxxxxxxx --plan-db ./var/plans.db
```

对话过程中输入 `/plan`（或 `/plan plan-xxxxxxxxxxxx`）可查看当前会话计划的步骤状态、观测证据与事件时间线；
完整的 planning 验证流程见 [docs/planning-verification.md](./docs/planning-verification.md)。

对话过程中输入 `/reset` 可以清空对话历史与配额账本，开启一段新会话：
上下文、token 累计、重试预算与同参重调指纹账全部重新计算。

默认模式下如果 MCP 全部连不上，会提示并降级为“只用本地工具”继续跑；
`--mcp-only` 不降级，直接报错。

## LLM 接入层

`llm/` 是全项目**唯一**调用模型的地方：CLI 的 `--chat-only`、`--check --ping` 与 Agent 主链路
走同一条路径，靠 `create_llm(settings)` 按配置选后端。

```
调用方（main.py / AgentLoop）
        │  只依赖 LLMProvider 协议
        ▼
llm/retry.py         RetryingProvider（网关：重试 + 配额拦截，唯一决策点）
        │
        ▼
llm/contracts.py    Message / ToolCallRequest / TokenUsage / ChatResponse / LLMProvider
        │
        ▼
llm/providers/      openai_compat.py（httpx 异步，deepseek / openai / qwen / ollama 共用）
```

### 端口与适配器

- **端口（Port）**：`llm/contracts.py` 里的 `LLMProvider` 协议，只要求三样东西：
  `model` 属性、`async complete(...)`、`async aclose()`。Agent 层只认这个协议，
  不认任何厂商 SDK；换厂商只换适配器，不动调用方。
- **适配器（Adapter）**：`llm/providers/` 下的具体实现，负责把各家响应归一成 `ChatResponse`。
  目前只实现了 OpenAI 兼容协议；`anthropic` 的消息格式不同，尚未适配，
  选它会直接报错，而不是静默走错协议。

### 统一异常

provider 把底层异常统一转成 `LLMError`，带 `kind`（失败原因）与 `retryable`（是否值得原样重试）：

| kind | 触发场景 | retryable |
| --- | --- | --- |
| `AUTH` | 401 / 403，凭证无效 | 否 |
| `RATE_LIMIT` | 429，被限流 | 是 |
| `TIMEOUT` | 请求超时 | 是 |
| `BAD_REQUEST` | 其他 4xx，请求本身有问题 | 否 |
| `UPSTREAM` | 5xx，上游服务报错 | 是 |
| `BAD_RESPONSE` | 响应不是合法 JSON，或结构对不上 | 否 |
| `NETWORK` | 连不上上游 | 是 |
| `QUOTA` | 本地配额超限（token / 重试预算 / 墙钟） | 否 |

### tool_call id 归一化

模型偶尔会漏掉 `tool_call.id`。空 id 会让下一轮请求被上游拒绝
（每个 tool_call 都必须有对应的 tool 回执），所以在 llm 层统一补一个占位 id，
解析与回填共用同一份结果，ID 天然对齐。

## MCP 配置

`mcp.json`（项目根目录）描述要连的 MCP Server，`${VAR}` 会用环境变量展开，
所以 token 直接写在 `.env` 里就行：

```json
{
  "mcpServers": {
    "my-coffee": {
      "type": "streamable-http",
      "url": "${LUCKIN_MCP_URL}",
      "headers": { "Authorization": "Bearer ${LUCKIN_TOKEN}" }
    },
    "mcd-mcp": {
      "type": "streamable-http",
      "url": "${MCD_MCP_URL}",
      "headers": { "Authorization": "Bearer ${MCD_TOKEN}" },
      "enabled": false
    }
  }
}
```

- `type` 归一化后只接受 `streamablehttp` / `streamable-http` / `http`；
- 已知 Server 有固定画像：`my-coffee` → 前缀 `coffee`、协议 `luckin`；`mcd-mcp` → 前缀 `mcd`、协议 `mcd`；
- 未知 Server 自动用安全默认：前缀取清洗后的名字、协议 `generic`、依赖 `mcp-<名字>`；
- 文件不存在 / 为空 / 非法 JSON / 缺 `mcpServers`，都会直接报错，不会静默跳过。

### 禁用某个 MCP Server

不想用某个 Server 时，给它加 `"enabled": false`：

```json
"mcd-mcp": { "type": "streamable-http", "url": "${MCD_MCP_URL}", "enabled": false }
```

被禁用的 Server **连接前就被跳过**（不发请求、不消耗 token），
它的工具也**不会进注册表**——不是"降权"，而是彻底不存在。
可写布尔，也接受 `"false"` / `"0"` / `"no"` / `"off"` 字符串写法。

也可以在 `.env` 里禁用（逗号分隔的 Server 名，大小写不敏感）：

```
MCP_DISABLED_SERVERS=mcd-mcp
```

环境变量只能**额外禁用**，不能反过来启用配置文件里已禁用的 Server。
两者可以叠加：`mcp.json` 禁用 + 环境变量禁用，效果一致。

### 运行中禁用（热生效）

会话启动后直接改 `.env` 里的 `MCP_DISABLED_SERVERS`，**下一轮对话就生效**，
不用重启：

```
# 改之前
MCP_DISABLED_SERVERS=
# 改之后：麦当劳的服务立刻下线
MCP_DISABLED_SERVERS=mcd-mcp
```

生效时做三件事：

1. 该 Server 的工具从**模型可见范围**里消失（模型不会再去调它）；
2. 运行时的工具开关同步关掉（万一模型还在调，会被闸门 3 以 `TOOL_DISABLED` 拦下）；
3. 该 Server 的健康依赖同步摘掉（闸门 8 再兜一层）。

已建立的 MCP 连接**不会断开**——禁用只影响“能不能调”，不影响“连没连”；
想重新启用，把这一行改回空即可。

实现上按 `.env` 的修改时间判断有没有变，没变就不重新解析文件。
注意读的是**文件**而不是进程环境变量：`load_dotenv` 只写不删，
你把某一行从 `.env` 里删掉后，环境变量里的旧值还留着，会读到过期数据。

远端工具在 provider 侧的名字是 `{前缀}_{远端名}`（非法字符转下划线，最长 64 字符）；
权限与风险查策略表决定，认不出来的工具默认**无权限 + 高风险**（fail-closed）。
本机如果配了系统代理，MCP 请求会走代理；本地回环地址可用 `NO_PROXY` 排除。

## 权限策略

工具要过三道关，任何一道不过，模型就看不见它：

1. **策略表**：远端工具按**真实工具名**查表（瑞幸是 camelCase、麦当劳是 kebab-case，
   查表时两边都会归一化再比较）；表里没有的按动词兜底推断
   （`query*` / `list*` → 读，`create*` / `cancel*` → 下单），再推不出来就 fail-closed：
   无权限 + 高风险。
2. **白名单**：`--allow-permission` 或 `.env` 里的 `AGENT_PERMISSIONS` 指定允许的权限；
   白名单外的工具直接不进快照（模型看不见，也不会去调必然被拒的工具）。
   注意白名单是**工具级**的；想整个关掉某个 Server，请用上面的 `enabled` 开关。
3. **运行时闸门**：调用时再校验一次权限、开关、参数、审批凭证与依赖健康，
   任何一道不过就短路返回错误结果（详见下面“运行时八道闸门”）。

另外还有一个**工具黑名单**（按工具名拉黑），与白名单独立：

```
# .env
MCP_DENIED_TOOLS=create-order,draw-lottery
```

命中的工具不进快照、模型看不见，也不会再被调必然被拒的工具；
闸门 2 还会在运行时再兜一层（`TOOL_DENIED`），防止被硬塞回快照的工具绕过。

常用权限标识：

| 权限 | 含义 |
| --- | --- |
| `profile:read` | 本地用户画像（城市、区域、饮品偏好） |
| `coffee:read` / `coffee:order` / `coffee:coupon` / `coffee:profile:write` | 瑞幸的读 / 下单 / 优惠券 / 资料 |
| `mcd:read` / `mcd:order` / `mcd:coupon` / `mcd:profile:write` | 麦当劳的读 / 下单 / 优惠券 / 资料 |
| `shell:exec` | 本地 shell 教学工具（所有命令都需审批 + 确认） |
| `fs:read` | 只读文件工具（读文件 / 列目录 / 搜索，限定在工作区内） |

`.env` 里可以这样配：

```
AGENT_PERMISSIONS=profile:read,coffee:read,mcd:read
AGENT_USER_ID=cust-1001
```

命令行上的 `--allow-permission` 优先于 `.env`。

交互示例：

```
已连接 provider=deepseek model=deepseek-chat
已挂载 50 个工具：coffee_queryShopList, coffee_searchProductForMcp, ...
已授予权限：coffee:order, coffee:read, mcd:coupon, mcd:order, mcd:profile:write, mcd:read, profile:read
有副作用的操作会先向你确认；输入 exit 退出。

你> 我人在哪个城市？
助手> 您在北京市朝阳区，我会按您常喝的生椰拿铁大杯来推荐。
```

`--list-tools` 会把每个工具的策略一并打出来：

```
  - coffee_queryShopList  permission=coffee:read risk=low effect=read source=mcp [可重试x1]
  - coffee_createOrder     permission=coffee:order risk=high effect=commit source=mcp [需审批, 需确认]
```

调用失败时不会中断对话，会打印 `LLM 调用失败: <原因>` 后继续下一轮；
工具调用被闸门拦下时，会把错误回填给模型，由它自己改口。

## 工具策略（ToolPolicy）

每个工具都挂一份不可变的 `ToolPolicy`（`runtime/policy.py`），
它把“怎么被允许、怎么被执行”集中在一处声明：

```python
ToolPolicy(
    effect="write",          # 副作用分类：主轴
    risk="high",             # 风险等级：决定审计侧重
    permission="coffee:order",
    denied=False,            # 显式拉黑（优先级高于一切）
    requires_confirmation=False,
    requires_approval=False,
    timeout_s=3.0,
    max_retries=0,
    retry_backoff_s=0.5,
    dependencies=("luckin-mcp",),
)
```

### effect 是主轴，其余属性全部派生

幂等性、重试资格、审批门槛、审计级别、并发锁需求**不单独声明**，
一律从 `effect` 推导——避免 `effect=write` 与 `idempotent=True` 互相矛盾：

| effect | 含义 | 幂等 | 可自动重试 | 需审批 | 需用户确认 |
| --- | --- | --- | --- | --- | --- |
| `read` | 只读 | 是 | 是 | 否 | 否 |
| `idempotent_write` | 覆盖写（改画像、改地址） | 是 | 是 | 否 | 否 |
| `write` | 新建类副作用（领券、下单草稿） | 否 | 否 | 是 | 否 |
| `commit` | 不可逆（下单、支付） | 否 | 否 | 是 | 是 |
| `unknown` | 认不出来（fail-closed） | 否 | 否 | 是 | 是 |

### 审批与确认是两条独立通道

- **审批凭证**（`requires_approval`）：系统侧一次性凭证，在 Runtime 闸门 6 校验；
- **用户确认**（`requires_confirmation`）：当场点头，在 AgentLoop 层交互，闸门 7 校验。

`risk=high` 只是审批门槛的下限，不再等价于“必须确认”；
`commit` / `unknown` 这类不可逆动作才额外要求你当场点头。
两者互不替代：审批过了不代表用户确认了。

## 本地教学工具（shell / 只读文件）

### 本地 shell 工具（对齐 pi agent）

`local_shell`（`tools/shell.py`）参考 pi agent 的 shell 工具实现，**默认不挂载**，`--enable-shell` 开启：

- 入参是单个 `command` 字符串，由系统 shell 执行（Windows 用 PowerShell，其余用 `/bin/sh`）；
- `stdout` 与 `stderr` 合并，回执做尾部截断（最多 2000 行 / 50KB），完整输出落盘为私有临时文件（0o600），路径一并返回；
- 超时杀整个进程树（Windows `taskkill /F /T`，POSIX 杀进程组）；执行层走 `ShellOperations` 协议 + `SpawnHook`，测试可直接注入假后端；
- 子进程环境剥离密钥类变量（`*_KEY` / `*_TOKEN` / `*_SECRET` / `*_PASSWORD` / `*_CREDENTIAL`），不把 API key 泄给命令；
- PowerShell 下强制 UTF-8 输出并回填 `$LASTEXITCODE`，信号退出码按 `128+signum` 归一；
- 非 0 退出码不算执行失败：`is_error=False`，退出码放在 `exit_code` 字段里返回给模型。

静态策略是项目里最严的一档：`effect="unknown"`、`risk="high"`、`permission="shell:exec"`、`max_retries=0`
——所有命令都要审批与确认，永不自动重试。

命令分类器（`approvals/classifier.py`）把命令分成 `read` / `write` / `dangerous` 三档：
14 条危险正则优先，其次读白名单首词（`ls` / `cat` / `type` / `echo` / `pwd` 等且不含管道重定向元字符），其余算 `write`。
分类器只用于审计标签和交互提示：`dangerous` 要求输入大写 `YES` 才放行，通常 `y/N`；
**它不是安全边界**——真正的门槛是“所有命令一律审批 + 确认”。

### 只读文件工具

`local_fs_read` / `local_fs_list` / `local_fs_grep`（`tools/fs_*.py`，`build_fs_tools` 装配），**默认不挂载**，`--enable-fs-tools` 开启：

- `WorkspaceScope` 用 `realpath` 解析后校验目标必须落在工作区内，拒绝 `..` 越界与 symlink 逃逸；
- `fs_read` 单文件上限 2MB 并支持起止行片段；`fs_list` 目录优先排序，最多 200 条；
  `fs_grep` 跳过 `.git` 等目录与二进制文件，单文件上限 1MB，命中行截断到 200 字符，最多 200 条；
- 策略统一 `effect="read"` / `risk="low"` / `permission="fs:read"`，免审批、可自动重试。

## 审批落库

审批与确认的决策通过 `approvals/` 子包落库（不依赖 runtime / agent）：

| 模块 | 职责 |
| --- | --- |
| `contracts.py` | `ApprovalRecord` / `ApprovalRequest` / `ConsumeResult` / `ApprovalPending` 等契约 |
| `digest.py` | 参数规范化序列化与 `args_digest`（sha256，顺序无关、值敏感） |
| `schema.sql` | 表结构：11 个参考字段 + 审计扩展列 + 3 个索引 |
| `store.py` | `ApprovalStore` 协议 + `SqliteApprovalStore`（开发用）+ `InMemoryApprovalStore`（测试用） |
| `classifier.py` | shell 命令三档分类（仅审计提示） |
| `gate.py` | `StoreBackedGate`：先写 pending 记录，再落最终决定 |

审批记录包含 11 个参考字段：`id` / `trace_id` / `tool_call_id` / `tool_name` / `context_json` /
`args_json` / `args_digest` / `status` / `expires_at` / `decided_by` / `created_at`，
另加 `channel`（`approval` / `confirmation` 双通道）、`risk_level`、`classification`、`matched_rule`、`reason` 等审计列。

> **存储选型**：SQLite 只用于本地开发与演示。生产环境建议 PostgreSQL——理由见 `approvals/store.py` 模块注释
> （多实例并发写、行级锁与原子状态迁移、审计数据保留与权限分离、高可用备份等）。`ApprovalStore` 是协议，换库只换实现。

状态机与凭证安全：

- 状态流转：`pending → approved → consumed`；`pending → rejected`；`pending | approved → expired`（按 `expires_at`）；
- 凭证绑定 `(tool_name, args_digest, channel)`：换参数、换工具、换通道都不匹配（防篡改）；
- 消费是**原子**的：`UPDATE ... WHERE id=? AND status='approved' AND expires_at > ?` 且 rowcount 必须为 1，
  同一张凭证只能执行一次（防重放，并发下也只有一个成功）；
- 配置了审批存储时，Runtime 的闸门 6/7 在执行前一刻才从库里原子消费凭证；没配存储时保持内存 `call_id` 集合模式；
- 异步审批：gate 没有交互 prompter 时会写入 `pending` 记录并抛 `ApprovalPending`，AgentLoop 回给模型
  `APPROVAL_PENDING`（`retry_scope="after_recovery"`，不计入同参重调预算）；外部 `store.decide(...)` 批准后，
  模型用同样的参数再调一次即可直接放行并原子消费。

审批库路径优先级：`--approval-db` > `.env` 的 `APPROVAL_DB_PATH` > 项目根 `var/approvals.db`（`var/` 已在 `.gitignore`）。

## 运行时八道闸门

一次工具调用必须依次通过八道闸门，任何一道不过就短路返回错误结果：

| # | 错误码 | 判定 |
| --- | --- | --- |
| 1 | `TOOL_NOT_FOUND` | 工具不在本次快照里 |
| 2 | `TOOL_DENIED` | 工具被策略显式拉黑 |
| 3 | `TOOL_DISABLED` | 工具已被关掉（读实时开关，防 TOCTOU） |
| 4 | `INVALID_ARGUMENT` | 入参不满足契约 |
| 5 | `PERMISSION_DENIED` | 缺少所需权限 |
| 6 | `APPROVAL_REQUIRED` | 缺少一次性人工审批凭证 |
| 7 | `CONFIRMATION_REQUIRED` | 缺少用户当场确认记录 |
| 8 | `DEPENDENCY_UNAVAILABLE` | 前置依赖不健康 |

配置审批存储（`approval_store`）后，闸门 6/7 的凭证校验推迟到执行前一刻：`invoke` 里依次检查并
**原子消费**库内 `approved` 且未过期的凭证，消费失败按闸门 6/7 短路返回，同参重放被自动拒绝。

## 失败重试

### 重试作用域

每个错误带一个 `retry_scope`，告诉模型（和执行层）下一步该怎么走：

| retry_scope | 含义 | 谁来重试 |
| --- | --- | --- |
| `never` | 重试没有意义（参数非法、鉴权失败、业务规则不满足） | 都不重试 |
| `same_args` | 同参重试可能成功（超时、传输层故障） | 执行层自动重试 |
| `new_args` | 需要换参数（结果过大、参数校验失败） | 模型换参重来 |
| `after_recovery` | 等外部恢复（依赖不可用、被限流） | 等依赖/限流恢复后 |

### 有限重试

执行层只在**两个条件同时成立**时自动重试：
错误的 `retry_scope == "same_args"`，且工具的 `policy.retry_eligible` 为真
（`max_retries > 0` 且工具幂等）。退避是指数的：`retry_backoff_s * 2^重试次数`。

这意味着**非幂等的写操作永远不会自动重放**——超时也只执行一次，
绝不出现“超时了又下了一单”的情况。

`max_retries` 的**唯一来源**是 `runtime/policy.py` 的派生表 `default_max_retries(effect)`：
只读与幂等写 1 次，`write` / `commit` / `unknown` 一律 0 次。
本地工具与 MCP 工具都不再各自硬编码——两处写迟早打架。

重试前会**重查闸门 3**（工具开关）：退避窗口里被禁用的工具不再重放，
改为返回 `TOOL_DISABLED`。禁用必须“立即生效”，不能因为在重试就绕过。

### LLM 重试与配额

LLM 层的重试只有一个决策点：`llm/retry.py` 的 `RetryingProvider`（网关）。
底层适配器只负责“发一次请求、翻译响应与异常”，该不该重试、什么时候停、
还剩多少额度全部由网关判。

网关对模型是透明的：重试成功后模型拿到的是最终结果，不占 AgentLoop 的轮次额度，
也不往消息历史里塞任何东西。

#### kind → 重试决策

重试要同时过两道闸门：**分类层**说“瞬态”（`LLMError.retryable`）
+ **策略层**许可（`kind ∈ retryable_kinds`）。少任何一道都可能让
“永远不会成功”的调用反复重试。

| kind | 触发场景 | 可重试 |
| --- | --- | --- |
| `AUTH` | 401 / 403 | 否 |
| `BAD_REQUEST` | 其他 4xx | 否 |
| `BAD_RESPONSE` | 响应结构异常 | 否 |
| `BACKEND` | 后端不可用 | 否 |
| `QUOTA` | 本地配额超限 | 否 |
| `NETWORK` | 连不上上游 | 是 |
| `TIMEOUT` | 请求超时 | 是 |
| `UPSTREAM` | 5xx | 是 |
| `RATE_LIMIT` | 429 | 是（退避基数更大，并尊重 `Retry-After`） |

重试参数（均可在 `.env` 调整）：

| 配置项 | 默认 | 含义 |
| --- | --- | --- |
| `LLM_MAX_RETRIES` | 2 | 单次调用最多重试几次（不含首次尝试） |
| `LLM_RETRY_BUDGET` | 8 | 整个会话允许的总重试次数 |
| `LLM_RETRY_BACKOFF_S` | 0.5 | 指数退避基数（秒） |
| `LLM_RETRY_DEADLINE_S` | 45 | 单次调用（含全部重试）的墙钟上限（秒） |
| `LLM_TIMEOUT_S` | 20 | 单次尝试的超时上限（秒） |

`LLM_TIMEOUT_S` 必须 ≤ `LLM_RETRY_DEADLINE_S`：单次超时就会吃光整个 deadline，
等于永远没有重试空间（策略层会直接报错）。会话级重试预算防的是
“轮次循环 × 单次重试”相乘。

#### 四种限额

| 限额 | 配置项 | 默认 | 归属 | 越界时的行为 |
| --- | --- | --- | --- | --- |
| 单次输出 | `LLM_MAX_TOKENS` | 4096 | 网关 | 传给上游 |
| 单次上下文 | `LLM_CONTEXT_TOKENS` | 60000 | 网关 | **发请求前**本地拒发 |
| 单轮次 | `LLM_TURN_TOKENS` | 120000 | AgentLoop 开启轮次账 | 发请求前本地拒发 |
| 整会话 | `LLM_SESSION_TOKENS` | 500000 | AgentLoop 持有会话账 | 发请求前本地拒发 |

归属按“谁拥有边界信息分”：网关知道这次请求有多大、单次能发多少；
AgentLoop 知道一次用户输入算一轮、整个会话有多长。

`LLM_MAX_TOKENS` 不能调小：太小会截断 tool_call 的 JSON，
上游返回不完整内容会被归成 `BAD_RESPONSE`（不可重试），工具链直接报废。

#### 保守记账

失败尝试按**预估输入成本**记账（`charge_failed_attempt`），不是记 0。
超时或 5xx 时上游可能已经生成完并计费，只是响应没回来，错误响应里没有 usage。
记 0 会让账本严重失真——一轮超时风暴在本地显示 0 token，实际烧掉好几份 prompt 的钱。

但**不是所有失败都记账**：鉴权失败（401/403）、请求本身非法（400）、被限流（429）
这三类上游并没有生成内容，照记会让账本虚高，把“没花钱”误报成“快到上限了”。
只有 `TIMEOUT` / `NETWORK` / `UPSTREAM` / `BAD_RESPONSE` 这四种
可能已计费的失败才入账。

token 估算走字符启发式（CJK 1 字 ≈ 1 token，其余 4 字符 ≈ 1 token），
并把上次观测到的真实 `prompt_tokens` 当作本次估算的下界。
它是**护栏**，不是计费：只判断“会不会超”，不出账单。

#### 语义重试预算

模型可能原样重调同一个工具（同一工具 + 同一参数）。这类重调不占轮次额度也没有退避，
靠指纹计数封顶：同一 `(工具名, 规范化参数)` 在一次会话内最多执行
`AGENT_CALL_RETRY_BUDGET`（默认 2）次，超了直接回一条 `RETRY_BUDGET_EXCEEDED`，不再执行。
参数按 key 排序后序列化，`{"a":1,"b":2}` 与 `{"b":2,"a":1}` 算同一次调用。

审批挂起（`APPROVAL_PENDING`）是“等外部批准”不是执行失败：它不计入这里的同参重调预算，
批准后同参重调不占额度。

### MCP 错误四层分类

远端 MCP 的故障按性质分四层（`mcp/errors.py`），分层决定了能不能重试：

| 层 | 故障位置 | 典型错误码 | 重试作用域 |
| --- | --- | --- | --- |
| transport | 链路（连接、超时、SSE 中断、5xx） | `MCP_TRANSPORT_ERROR` | `same_args` |
| protocol | 协议交互（响应结构不合约、JSON-RPC 错误） | `MCP_PROTOCOL_ERROR` | `never` |
| tool | 工具实现（远端工具自己报错） | `MCP_TOOL_ERROR` | `never` |
| business | 业务规则（缺货、门店打烊） | `LUCKIN_API_ERROR` / `MCD_API_ERROR` | `never` |

鉴权失败（401/403）单独归 `MCP_AUTH_ERROR`，限流归 `MCP_RATE_LIMITED`（`after_recovery`），
远端内部错误（JSON-RPC `-32603`）归 `MCP_REMOTE_INTERNAL_ERROR`（可同参重试一次）。
认不出来的异常一律 fail-closed：归 `MCP_PROTOCOL_ERROR`，不重试。

## 测试

```bash
uv run pytest
```

当前共 438 个用例（Windows 下 1 个 symlink 用例因权限自动跳过）。测试全部 mock 掉 LLM 调用，不联网：
`llm/` 层用 `httpx.MockTransport` 拦截请求，其余用例直接用假 provider。
shell 执行测试真实起子进程（`echo` / 退出码 / 超时 / 截断落盘），
审批链路测试对 SQLite 与内存两种 store 参数化跑同一套用例。

## 目录结构

```
src/order_agent/
├── agent/          # Agent 层
│   ├── loop.py      # BASE_SYSTEM_PROMPT / SCENARIO_HINT / AgentLoop（多轮上下文 + 审批/确认钩子 + APPROVAL_PENDING 异步挂起）
│   ├── prompts.py   # SYSTEM_PROMPT
│   └── tool_call_adapter.py # parse_tool_calls / to_provider_tool_message（模型侧消息协议翻译）
├── llm/            # 模型访问端口（Port）与提供商适配器（Adapter），全项目唯一的模型调用入口
│   ├── contracts.py # Message / ToolCallRequest / TokenUsage / ChatResponse / LLMProvider 协议
│   ├── errors.py   # LLMError / LLMErrorKind / LLMRetriesExhausted / LLMQuotaExceeded / retry_decision
│   ├── policy.py   # LLMRetryPolicy / LLMTokenPolicy：重试与配额声明（只声明，不执行）
│   ├── quota.py    # LLMQuota：会话级配额账本（重试次数 / 墙钟 / token）
│   ├── retry.py    # RetryingProvider：网关，全项目唯一的 LLM 重试决策点
│   ├── factory.py  # build_quota(settings) / create_llm(settings, quota)：按配置装配网关
│   └── providers/
│       └── openai_compat.py # OpenAI 兼容协议后端（httpx 异步）
├── mcp/            # MCP 接入层
│   ├── config.py   # ServerSpec / load_server_specs（读 mcp.json）/ 禁用名单与黑名单解析
│   ├── connection.py # connect_servers（连接 + 生命周期托管，原 loop_app.py）
│   ├── errors.py   # classify_exception：transport / protocol / tool / business 四层分类
│   ├── handler.py  # make_mcp_handler（远端调用 -> 内部 handler）
│   ├── normalize.py# provider_tool_name / normalize_mcp_result（结果归一化）
│   └── setup.py    # JsonSchemaInput / build_registry（远端工具 -> ToolDefinition + ToolPolicy）
├── approvals/      # 审批子包（不依赖 runtime / agent）
│   ├── classifier.py # shell 命令三档分类（仅审计标签与交互提示）
│   ├── contracts.py  # ApprovalRecord / ApprovalRequest / ConsumeResult / ApprovalPending
│   ├── digest.py     # canonical_args_json / args_digest（凭证绑定）
│   ├── gate.py       # StoreBackedGate（先写 pending 再落决定）
│   ├── schema.sql    # 审批表结构（11 参考字段 + 审计扩展列 + 索引）
│   └── store.py      # ApprovalStore 协议 + SqliteApprovalStore + InMemoryApprovalStore
├── runtime/        # 数据契约与异常（无运行时逻辑）
│   ├── contracts.py # StrictModel / ToolCall / ToolResultMessage / ExecutionContext / RetryScope
│   ├── policy.py   # ToolPolicy：effect 主轴 + 派生语义（幂等 / 重试 / 审批 / 审计 / 锁）
│   ├── registry.py  # ToolDefinition / ToolRegistry / ToolSnapshot
│   └── executor.py  # ToolRuntime：八道闸门 + 有限重试 + 审批凭证原子消费
├── tools/          # 工具实现
│   ├── local.py    # 本地画像工具（build_local_tools）
│   ├── shell.py    # 本地 shell 教学工具（local_shell，全部审批 + 确认）
│   ├── fs_scope.py # WorkspaceScope：工作区 realpath 沙箱
│   ├── fs_read.py  # local_fs_read 只读文件
│   ├── fs_list.py  # local_fs_list 列目录
│   └── fs_grep.py  # local_fs_grep 文本搜索
├── config.py       # Settings（pydantic）+ .env 加载
├── permissions.py  # 权限白名单解析与授予（PermissionGrant）
├── toolchain.py    # 本地 + MCP 工具链装配与 MCP 连接会话（含 shell / fs 开关与审批存储注入）
└── main.py         # 命令行入口：四种模式 / --check / --list-tools / --enable-shell / --enable-fs-tools / --approval-db
```