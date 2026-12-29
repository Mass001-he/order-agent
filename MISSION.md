# Mission: 掌控 order-agent 的治理、审计与追踪链路

## Why
用户正在独立维护 order-agent（基于 MCP 的点单助手）。上一单元已拿下"启动链路"；这一单元要拿下工具调用的"可解释与可追责"：一次工具结果在治理关卡被改写成什么、哪些事实被不可篡改地记进 audit、哪些时序摘要留在 trace，出问题时怎么按一条 trace_id 查回来。
真正的产出不是"读懂代码"，而是下次要加一条脱敏规则、多记一个审计点、多打一个 span，或者线上模型看到了不该看的东西时，能立刻说出查哪张表、看哪个文件、改哪一行。

## Success looks like
- 能亲手跑一轮带工具的会话，产出 `var/audit.db` 与 `--trace-dump` JSON，并指出治理 / audit / trace 各写了什么、存在哪
- 能用 SQL 或 `SqliteAuditStore.list_decisions / list_executions` 按 `trace_id` 回放一次调用的全部决策与执行记录
- 能解读 trace dump 的 span 序列（`SPAN_*` 常量），说出每个 span 的触发点与关键字段
- 能说出治理关卡 `ResultGovernor.govern()` 的固定步骤与治理三件套（raw / controlled / record），并能定位"加治理规则 / 加审计点 / 加 span"分别该改哪一行

## Constraints
- 起点校准：用户自评"三个都糊"，需要从全景图重来，不预设三层分工已懂
- 此前只在现行代码上跑过 `--check` / `--list-tools`，没有真实 audit / trace 数据 → 每课先实操造数据，再回读代码
- 产出偏好沿用第 1 课：函数级逐行追踪（file:line）+ 真实运行输出锚点，而非抽象时序图；但课件必须短小（本单元控制在 300–500 行）
- 术语纪律沿用 [GLOSSARY.md](./GLOSSARY.md)：闸门、策略表、快照等指代不可混用

## Out of scope
- 启动链路逐节点重讲（见第 1 课）
- LLM 重试网关、配额账本的内部算法
- 生产部署与 PostgreSQL 迁移实操（只讲选型理由）
