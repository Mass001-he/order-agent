# 任务转向：从启动链路到治理 / 审计 / 追踪

2026-12-29，用户在 /grill-me 访谈中确认新学习单元：工具治理环节、审计（audit）与追踪（trace）——怎么搭建、怎么存储、怎么分别查询。四个学习终点全选（造数据、查审计、查 trace、改代码），并自评"三个都糊，需要从全景图重来"。

**起点校准**：现行代码上用户只跑过 `--check` / `--list-tools`，没跑过会调工具的会话；核实现场 `var/` 只有 `approvals.db`（没有 `audit.db`），`.env` 无 `AUDIT_*` / `TRACE_*` 覆盖项，`config.py` 默认 `audit_enabled=True`、`trace_enabled=False`。据此定性：不先造出真实数据，"怎么存 / 怎么查"无从教起，推进方式定为**先实操造数据，再回读代码**。

**Evidence**：2026-12-29 助手代跑一轮最小会话 `uv run order-agent --local-only --trace-dump var/trace-dump.json`（触发 2 个本地只读工具），首次产出 `var/audit.db`（10 条决策、4 条执行记录）与 25 条 span 的 `var/trace-dump.json`，全部挂同一 trace_id `cbc49c80019d42a4a8f670b5da5a5aa3`。这批数字成为第 2 课的实测锚点。

**Implications**：第 2 课＝全景图 + 造第一份数据（不先钻代码）；第 3 课起按 audit 存储 → audit 查询 → trace 存储与查询 → 回连治理关卡的顺序推进，每课保持"真数据开场、file:line 收尾"。原启动链路 MISSION 已被本记录取代。
