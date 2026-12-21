# order-agent

基于 MCP 的智能点单助手（开发中）。

当前进度：**第 9 步 —— MCP 接入**。已支持多 provider 配置切换、纯对话模式、运行时数据契约、工具注册表、六道闸门、本地工具、AgentLoop 工具调用链路，以及 MCP Server 的连接与工具装配。

交互式的 `order-agent` 现在是完整的 Agent 模式：本地工具与 MCP 工具挂进同一条工具链，模型可以直接调工具；
高风险操作（下单、支付等）会先向你确认；对话支持多轮上下文。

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

# 列出本次挂载的工具（含权限、风险等级、来源）
order-agent --list-tools

# 权限白名单：只允许这些权限的工具挂载，其余直接摘掉
order-agent --allow-permission profile:read --allow-permission coffee:read

# 指定会话用户（决定本地画像工具查谁的画像）
order-agent --user-id cust-2002

# 指定 MCP 配置文件位置（默认项目根目录的 mcp.json）
order-agent --mcp-config ./mcp.json
```

默认模式下如果 MCP 全部连不上，会提示并降级为“只用本地工具”继续跑；
`--mcp-only` 不降级，直接报错。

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
2. 运行时的工具开关同步关掉（万一模型还在调，会被闸门 2 以 `TOOL_DISABLED` 拦下）；
3. 该 Server 的健康依赖同步摘掉（闸门 6 再兜一层）。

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
3. **运行时闸门**：调用时再校验一次权限；`risk=high` 的工具必须先拿到批准，
   未批准会回一条 `APPROVAL_REQUIRED` 给模型，让它自己改口。

常用权限标识：

| 权限 | 含义 |
| --- | --- |
| `profile:read` | 本地用户画像（城市、区域、饮品偏好） |
| `coffee:read` / `coffee:order` / `coffee:coupon` / `coffee:profile:write` | 瑞幸的读 / 下单 / 优惠券 / 资料 |
| `mcd:read` / `mcd:order` / `mcd:coupon` / `mcd:profile:write` | 麦当劳的读 / 下单 / 优惠券 / 资料 |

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
高风险操作会先向你确认；输入 exit 退出。

你> 我人在哪个城市？
助手> 您在北京市朝阳区，我会按您常喝的生椰拿铁大杯来推荐。
```

调用失败时不会中断对话，会打印 `LLM 调用失败: <原因>` 后继续下一轮；
工具调用被闸门拦下时，会把错误回填给模型，由它自己改口。

## 测试

```bash
uv run pytest
```

测试全部 mock 掉 LLM 调用，不联网。

## 目录结构

```
src/order_agent/
├── agent/          # Agent 层
│   ├── loop.py      # BASE_SYSTEM_PROMPT / SCENARIO_HINT / AgentLoop（多轮上下文 + 审批钩子）
│   ├── prompts.py   # SYSTEM_PROMPT
│   └── provider_adapter.py # parse_tool_calls / to_provider_tool_message
├── llm/            # provider 抽象、OpenAI 兼容实现、工厂
│   ├── errors.py   # LLMError
│   ├── factory.py  # create_llm(settings)
│   └── provider.py # ChatResponse / OpenAICompatibleProvider
├── mcp/            # MCP 接入层
│   ├── config.py   # ServerSpec / load_server_specs（读 mcp.json）/ 禁用名单解析
│   ├── connection.py # connect_servers（连接 + 生命周期托管，原 loop_app.py）
│   ├── handler.py  # make_mcp_handler（远端调用 -> 内部 handler）
│   ├── normalize.py# provider_tool_name / normalize_mcp_result（结果归一化）
│   └── setup.py    # JsonSchemaInput / build_registry（远端工具 -> ToolDefinition）
├── runtime/        # 数据契约与异常（无运行时逻辑）
│   ├── contracts.py # StrictModel / ToolCall / ToolResultMessage / ExecutionContext / ToolSchema
│   ├── registry.py  # ToolDefinition / ToolRegistry / ToolSnapshot
│   └── executor.py  # ToolRuntime：六道闸门 + 执行阶段
├── tools/          # 工具实现
│   └── local.py    # 本地画像工具（build_local_tools）
├── config.py       # Settings（pydantic）+ .env 加载
├── permissions.py  # 权限白名单解析与授予（PermissionGrant）
├── toolchain.py    # 本地 + MCP 工具链装配与 MCP 连接会话
└── main.py         # 命令行入口：四种模式 / --check / --list-tools / --allow-permission
```