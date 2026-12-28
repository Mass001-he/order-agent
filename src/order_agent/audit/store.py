"""审计存储：AuditStore 协议 + SQLite 实现（开发用）+ 内存实现（测试用）。

数据库选型说明（功能点：审计存储选型与边界）：
- 开发/教学默认使用 SQLite（标准库 sqlite3，零新依赖，单文件落盘，与审批库同风格）。
- **生产建议：PostgreSQL**，理由：
  1. 多实例无状态部署：SQLite 是本地单文件，多副本无法安全共享同一审计库；
  2. 原子追加与并发：SQLite 只有库级写锁，PostgreSQL 行级锁/序列可支撑
     高并发 append-only 写入且不互相阻塞；
  3. 审计合规：WAL 归档 + PITR、按时间分区归档、pgaudit 外部审计链路；
  4. 查询能力：jsonb 存 detail，可建 GIN 索引做审计检索；
  5. 约束表达力：CHECK / 触发规则 / 权限（REVOKE UPDATE, DELETE）更完整，
     能对审计表做数据库级 append-only 保护；
  6. 运维生态成熟（托管、备份、监控、高可用）。

append-only 强制：
- SQLite 侧在 schema.sql 里给两张表建了 BEFORE UPDATE / BEFORE DELETE 触发器，
  任何修改/删除都会 RAISE(ABORT)；
- 决策与执行同库分表（audit_decisions / audit_executions），查询互不干扰。
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .contracts import (
    DecisionRecord,
    ExecutionRecord,
)

# 与 store.py 同目录的建表脚本
_SCHEMA_PATH = Path(__file__).with_name("schema.sql")

# 决策表列清单（与 schema.sql 一一对应，不含 detail_json 之外的派生）
_DECISION_COLUMNS = (
    "decision_id, trace_id, round_no, user_id, tenant_id, tool_call_id, "
    "tool_name, tool_version, source, risk, effect, audit_level, "
    "decision_point, actor, verdict, reason_code, args_digest, before_digest, "
    "after_digest, policy_ref, approval_ref, created_at, detail_json"
)

# 执行表列清单（与 schema.sql 一一对应）
_EXECUTION_COLUMNS = (
    "execution_id, phase, decision_id, trace_id, round_no, user_id, tenant_id, "
    "tool_call_id, tool_name, tool_version, source, risk, effect, audit_level, "
    "attempt_no, args_digest, status, started_at, finished_at, duration_ms, "
    "raw_digest, raw_size, error_code, retry_scope, side_effect, raw_ref, "
    "detail_json"
)


def _decision_to_row(record: DecisionRecord) -> tuple[Any, ...]:
    """把 DecisionRecord 转成 SQLite 行参数（功能点：统一序列化口径）。"""
    return (
        record.decision_id,
        record.trace_id,
        record.round_no,
        record.user_id,
        record.tenant_id,
        record.tool_call_id,
        record.tool_name,
        record.tool_version,
        record.source,
        record.risk,
        record.effect,
        record.audit_level,
        record.decision_point,
        record.actor,
        record.verdict,
        record.reason_code,
        record.args_digest,
        record.before_digest,
        record.after_digest,
        record.policy_ref,
        record.approval_ref,
        record.created_at,
        json.dumps(record.detail, ensure_ascii=False, sort_keys=True, default=str),
    )


def _row_to_decision(row: sqlite3.Row) -> DecisionRecord:
    """把 SQLite 行还原为 DecisionRecord（功能点：反序列化 detail_json）。"""
    data = {key: row[key] for key in row.keys()}
    detail_json = data.pop("detail_json", "{}") or "{}"
    detail = json.loads(detail_json)
    data["detail"] = detail if isinstance(detail, dict) else {}
    return DecisionRecord(**data)


def _execution_to_row(record: ExecutionRecord) -> tuple[Any, ...]:
    """把 ExecutionRecord 转成 SQLite 行参数（side_effect 存 0/1）。"""
    return (
        record.execution_id,
        record.phase,
        record.decision_id,
        record.trace_id,
        record.round_no,
        record.user_id,
        record.tenant_id,
        record.tool_call_id,
        record.tool_name,
        record.tool_version,
        record.source,
        record.risk,
        record.effect,
        record.audit_level,
        record.attempt_no,
        record.args_digest,
        record.status,
        record.started_at,
        record.finished_at,
        record.duration_ms,
        record.raw_digest,
        record.raw_size,
        record.error_code,
        record.retry_scope,
        1 if record.side_effect else 0,
        record.raw_ref,
        json.dumps(record.detail, ensure_ascii=False, sort_keys=True, default=str),
    )


def _row_to_execution(row: sqlite3.Row) -> ExecutionRecord:
    """把 SQLite 行还原为 ExecutionRecord（side_effect 0/1 -> bool）。"""
    data = {key: row[key] for key in row.keys()}
    detail_json = data.pop("detail_json", "{}") or "{}"
    detail = json.loads(detail_json)
    data["detail"] = detail if isinstance(detail, dict) else {}
    data["side_effect"] = bool(data.get("side_effect", 0))
    return ExecutionRecord(**data)


@runtime_checkable
class AuditStore(Protocol):
    """审计存储协议（功能点：决策审计与执行审计同库分表的统一读写面）。"""

    def append_decision(self, record: DecisionRecord) -> None:
        """追加一条决策记录（append-only）。"""
        ...

    def append_execution(self, record: ExecutionRecord) -> None:
        """追加一条执行记录（append-only）。"""
        ...

    def get_decision(self, decision_id: str) -> DecisionRecord | None:
        """按主键取决策记录。"""
        ...

    def list_decisions(
        self,
        *,
        trace_id: str | None = None,
        tool_call_id: str | None = None,
        decision_point: str | None = None,
        limit: int = 200,
    ) -> list[DecisionRecord]:
        """按条件查询决策记录（按 created_at 升序）。"""
        ...

    def list_executions(
        self,
        *,
        trace_id: str | None = None,
        tool_call_id: str | None = None,
        decision_id: str | None = None,
        execution_id: str | None = None,
        limit: int = 500,
    ) -> list[ExecutionRecord]:
        """按条件查询执行记录（按 started_at 升序，start 在 end 前）。"""
        ...

    def close(self) -> None:
        """关闭存储。"""
        ...


class SqliteAuditStore:
    """SQLite 实现的审计存储（开发/教学用；生产见模块注释）。"""

    def __init__(self, db_path: str | Path) -> None:
        """打开（必要时创建）审计库并初始化表结构。

        Args:
            db_path: 数据库文件路径；":memory:" 为内存库（测试用）。
        """
        self._path = str(db_path)
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self._path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
            self._conn.commit()

    def close(self) -> None:
        """关闭数据库连接。"""
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------ 写入

    def append_decision(self, record: DecisionRecord) -> None:
        """追加一条决策记录（功能点：决策审计同步落证）。"""
        placeholders = ", ".join("?" for _ in _DECISION_COLUMNS.split(","))
        with self._lock, self._conn:
            self._conn.execute(
                f"INSERT INTO audit_decisions ({_DECISION_COLUMNS}) "
                f"VALUES ({placeholders})",
                _decision_to_row(record),
            )

    def append_execution(self, record: ExecutionRecord) -> None:
        """追加一条执行记录（功能点：执行审计生命周期落证）。"""
        placeholders = ", ".join("?" for _ in _EXECUTION_COLUMNS.split(","))
        with self._lock, self._conn:
            self._conn.execute(
                f"INSERT INTO audit_executions ({_EXECUTION_COLUMNS}) "
                f"VALUES ({placeholders})",
                _execution_to_row(record),
            )

    # ------------------------------------------------------------ 查询

    def get_decision(self, decision_id: str) -> DecisionRecord | None:
        """按主键取决策记录（功能点：按 decision_id 回查）。"""
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_DECISION_COLUMNS} FROM audit_decisions "
                "WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
        return _row_to_decision(row) if row is not None else None

    def list_decisions(
        self,
        *,
        trace_id: str | None = None,
        tool_call_id: str | None = None,
        decision_point: str | None = None,
        limit: int = 200,
    ) -> list[DecisionRecord]:
        """按条件查询决策记录（功能点：按 trace/tool_call/decision_point 回放）。

        排序：created_at ASC, decision_id ASC（同刻用主键兜底稳定序）。
        """
        clauses: list[str] = []
        params: list[Any] = []
        if trace_id is not None:
            clauses.append("trace_id = ?")
            params.append(trace_id)
        if tool_call_id is not None:
            clauses.append("tool_call_id = ?")
            params.append(tool_call_id)
        if decision_point is not None:
            clauses.append("decision_point = ?")
            params.append(decision_point)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(int(limit), 0))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_DECISION_COLUMNS} FROM audit_decisions {where} "
                "ORDER BY created_at ASC, decision_id ASC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [_row_to_decision(row) for row in rows]

    def list_executions(
        self,
        *,
        trace_id: str | None = None,
        tool_call_id: str | None = None,
        decision_id: str | None = None,
        execution_id: str | None = None,
        limit: int = 500,
    ) -> list[ExecutionRecord]:
        """按条件查询执行记录（功能点：执行时间线回放）。

        排序：started_at ASC，同时刻 phase=start 在 end 之前，再用主键兜底。
        """
        clauses: list[str] = []
        params: list[Any] = []
        if trace_id is not None:
            clauses.append("trace_id = ?")
            params.append(trace_id)
        if tool_call_id is not None:
            clauses.append("tool_call_id = ?")
            params.append(tool_call_id)
        if decision_id is not None:
            clauses.append("decision_id = ?")
            params.append(decision_id)
        if execution_id is not None:
            clauses.append("execution_id = ?")
            params.append(execution_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(int(limit), 0))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_EXECUTION_COLUMNS} FROM audit_executions {where} "
                "ORDER BY started_at ASC, "
                "CASE WHEN phase = 'start' THEN 0 ELSE 1 END ASC, "
                "execution_id ASC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [_row_to_execution(row) for row in rows]


class InMemoryAuditStore:
    """内存实现的审计存储（功能点：单测用，语义与 SQLite 版一致）。

    语义约束：
    - 决策记录按主键去重（重复则抛 ValueError）；
    - 执行记录按 (execution_id, phase) 去重（重复则抛 ValueError）；
    - 查询排序与 SQLite 版一致。
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._decisions: list[DecisionRecord] = []
        self._decision_ids: set[str] = set()
        self._executions: list[ExecutionRecord] = []
        self._execution_keys: set[tuple[str, str]] = set()

    def close(self) -> None:
        """无操作（协议对齐）。"""
        return None

    def append_decision(self, record: DecisionRecord) -> None:
        """追加一条决策记录（重复 decision_id 抛 ValueError）。"""
        with self._lock:
            if record.decision_id in self._decision_ids:
                raise ValueError(f"duplicate decision_id: {record.decision_id}")
            self._decision_ids.add(record.decision_id)
            self._decisions.append(record)

    def append_execution(self, record: ExecutionRecord) -> None:
        """追加一条执行记录（重复 (execution_id, phase) 抛 ValueError）。"""
        key = (record.execution_id, record.phase)
        with self._lock:
            if key in self._execution_keys:
                raise ValueError(f"duplicate execution record: {key}")
            self._execution_keys.add(key)
            self._executions.append(record)

    def get_decision(self, decision_id: str) -> DecisionRecord | None:
        """按主键取决策记录。"""
        with self._lock:
            for record in self._decisions:
                if record.decision_id == decision_id:
                    return record
        return None

    def list_decisions(
        self,
        *,
        trace_id: str | None = None,
        tool_call_id: str | None = None,
        decision_point: str | None = None,
        limit: int = 200,
    ) -> list[DecisionRecord]:
        """按条件查询决策记录（排序同 SQLite 版）。"""
        with self._lock:
            matched = [
                record
                for record in self._decisions
                if (trace_id is None or record.trace_id == trace_id)
                and (tool_call_id is None or record.tool_call_id == tool_call_id)
                and (
                    decision_point is None
                    or record.decision_point == decision_point
                )
            ]
        matched.sort(key=lambda item: (item.created_at, item.decision_id))
        return matched[: max(int(limit), 0)]

    def list_executions(
        self,
        *,
        trace_id: str | None = None,
        tool_call_id: str | None = None,
        decision_id: str | None = None,
        execution_id: str | None = None,
        limit: int = 500,
    ) -> list[ExecutionRecord]:
        """按条件查询执行记录（排序同 SQLite 版）。"""
        with self._lock:
            matched = [
                record
                for record in self._executions
                if (trace_id is None or record.trace_id == trace_id)
                and (tool_call_id is None or record.tool_call_id == tool_call_id)
                and (decision_id is None or record.decision_id == decision_id)
                and (execution_id is None or record.execution_id == execution_id)
            ]
        matched.sort(
            key=lambda item: (
                item.started_at,
                0 if item.phase == "start" else 1,
                item.execution_id,
            )
        )
        return matched[: max(int(limit), 0)]


class StoreDecisionAuditSink:
    """把 AuditStore 适配成 DecisionAuditSink（功能点：decision -> store 落库）。"""

    def __init__(self, store: AuditStore) -> None:
        self._store = store

    def record(self, record: DecisionRecord) -> None:
        """把决策记录追加到 store（异常透传给 DecisionAuditor 处理）。"""
        self._store.append_decision(record)


class StoreExecutionAuditSink:
    """把 AuditStore 适配成 ExecutionAuditSink（功能点：execution -> store 落库）。"""

    def __init__(self, store: AuditStore) -> None:
        self._store = store

    def record(self, record: ExecutionRecord) -> None:
        """把执行记录追加到 store（异常透传给 ExecutionAuditor 处理）。"""
        self._store.append_execution(record)


__all__ = [
    "AuditStore",
    "InMemoryAuditStore",
    "SqliteAuditStore",
    "StoreDecisionAuditSink",
    "StoreExecutionAuditSink",
]
