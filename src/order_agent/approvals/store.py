"""审批存储：ApprovalStore 协议 + SQLite 实现（开发用）+ 内存实现（测试用）。

数据库选型说明：
- 开发/教学默认使用 SQLite（标准库 sqlite3，零新依赖，单文件落盘）。
- **生产建议：PostgreSQL**，理由：
  1. 多实例无状态部署：SQLite 是本地单文件，容器多副本无法安全共享；
  2. 并发与原子消费：SQLite 只有库级写锁，PostgreSQL 行级锁 +
     `UPDATE ... WHERE status='approved'` 原子消费在多实例下天然安全；
  3. 审计合规：pgaudit、WAL 归档 + PITR、按时间分区归档；
  4. 查询能力：jsonb 存 args_json / context_json，可建 GIN 索引；
  5. 约束表达力：CHECK、部分唯一索引完整；
  6. 运维生态成熟（托管、备份、监控、高可用）。
  （MySQL 8 亦可，但 jsonb / 部分索引 / 审计与分区生态弱一档。）

防重放核心：consume() 的原子 UPDATE
    UPDATE ... SET status='consumed' WHERE id=? AND status='approved' AND expires_at > ?
只有 rowcount == 1 才算消费成功，并发双花或重复执行都被挡住。

凭证绑定键 = (tool_name, args_digest, channel, user_id, tenant_id, trace_id)：
参数防调包，身份防跨用户/跨租户串用，trace_id 防跨会话复用。
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .contracts import (
    ApprovalRecord,
    ApprovalRequest,
    ApprovalStoreError,
    ConsumeResult,
    utc_iso,
)
from .digest import args_digest, canonical_args_json

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")

_COLUMNS = (
    "id, trace_id, user_id, tenant_id, tool_call_id, tool_name, context_json, "
    "args_json, args_digest, status, expires_at, decided_by, created_at, "
    "decided_at, consumed_at, consumed_call_id, channel, risk_level, "
    "classification, matched_rule, decision_note"
)


def _ensure_utc(now: datetime | None) -> datetime:
    """把时间归一为带时区的 UTC datetime。"""
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _build_record(
    req: ApprovalRequest,
    *,
    now: datetime,
) -> ApprovalRecord:
    """由请求构造一条 pending 记录。"""
    return ApprovalRecord(
        id=uuid.uuid4().hex,
        trace_id=req.trace_id,
        user_id=req.user_id,
        tenant_id=req.tenant_id,
        tool_call_id=req.tool_call_id,
        tool_name=req.tool_name,
        context_json=json.dumps(
            req.context, ensure_ascii=False, sort_keys=True, default=str
        ),
        args_json=canonical_args_json(req.args),
        args_digest=args_digest(req.args),
        status="pending",
        expires_at=utc_iso(now + timedelta(seconds=req.ttl_s)),
        decided_by=None,
        created_at=utc_iso(now),
        channel=req.channel,
        risk_level=req.risk_level,
        classification=req.classification,
        matched_rule=req.matched_rule,
    )


@runtime_checkable
class ApprovalStore(Protocol):
    """审批存储协议（同步接口，SQLite / 内存实现均满足）。"""

    def request(
        self, req: ApprovalRequest, *, now: datetime | None = None
    ) -> ApprovalRecord:
        """写入一条 pending 审批请求。"""
        ...

    def decide(
        self,
        record_id: str,
        *,
        approved: bool,
        decided_by: str,
        note: str = "",
        now: datetime | None = None,
    ) -> ApprovalRecord:
        """对 pending 记录落决定：approved 或 rejected。"""
        ...

    def consume(
        self,
        *,
        tool_name: str,
        args_digest: str,
        channel: str,
        tool_call_id: str,
        user_id: str,
        tenant_id: str,
        trace_id: str,
        now: datetime | None = None,
    ) -> ConsumeResult:
        """原子消费一条 approved 且未过期的凭证。

        匹配键包含身份与会话：(tool_name, args_digest, channel,
        user_id, tenant_id, trace_id)，避免同参数凭证跨用户/跨会话串用。
        """
        ...

    def find_consumable(
        self,
        *,
        tool_name: str,
        args_digest: str,
        channel: str,
        user_id: str,
        tenant_id: str,
        trace_id: str,
        now: datetime | None = None,
    ) -> ApprovalRecord | None:
        """查询一条可用（approved 且未过期）的凭证，不消费。

        匹配键与 consume 一致，包含 user_id / tenant_id / trace_id。
        """
        ...

    def expire_due(self, now: datetime | None = None) -> int:
        """把所有到期的 pending/approved 记录标为 expired。"""
        ...

    def list_pending(self, *, trace_id: str | None = None) -> list[ApprovalRecord]:
        """列出 pending 记录（可按 trace_id 过滤）。"""
        ...

    def get(self, record_id: str) -> ApprovalRecord | None:
        """按主键取记录。"""
        ...


class SqliteApprovalStore:
    """SQLite 实现的审批存储（开发/教学用；生产见模块注释）。"""

    def __init__(self, db_path: str | Path) -> None:
        """打开（必要时创建）数据库并初始化表结构。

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
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
            self._migrate_schema()
            self._conn.commit()

    def close(self) -> None:
        """关闭数据库连接。"""
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------ 内部

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> ApprovalRecord:
        """把 SQLite 行转成 ApprovalRecord。"""
        return ApprovalRecord(**{key: row[key] for key in row.keys()})

    def _migrate_schema(self) -> None:
        """兼容旧库：给已有表补身份列，并重建新版凭证索引（幂等）。

        schema.sql 用的是 CREATE TABLE IF NOT EXISTS，不会给老库加列；
        这里用 PRAGMA 检查并 ALTER，同时把旧的四列索引换成包含
        user_id / tenant_id / trace_id 的新索引。
        """
        columns = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(tool_approvals)")
        }
        for column in ("user_id", "tenant_id"):
            if column not in columns:
                self._conn.execute(
                    f"ALTER TABLE tool_approvals ADD COLUMN {column} "
                    "TEXT NOT NULL DEFAULT ''"
                )

        expected = [
            "tool_name",
            "args_digest",
            "channel",
            "user_id",
            "tenant_id",
            "trace_id",
            "status",
        ]
        actual = [
            row["name"]
            for row in self._conn.execute(
                "PRAGMA index_info(idx_approvals_lookup)"
            )
        ]
        if actual != expected:
            self._conn.execute("DROP INDEX IF EXISTS idx_approvals_lookup")
            self._conn.execute(
                "CREATE INDEX idx_approvals_lookup ON tool_approvals "
                "(tool_name, args_digest, channel, user_id, tenant_id, "
                "trace_id, status)"
            )

    def _insert(self, record: ApprovalRecord) -> None:
        placeholders = ", ".join("?" for _ in range(len(_COLUMNS.split(","))))
        self._conn.execute(
            f"INSERT INTO tool_approvals ({_COLUMNS}) VALUES ({placeholders})",
            (
                record.id,
                record.trace_id,
                record.user_id,
                record.tenant_id,
                record.tool_call_id,
                record.tool_name,
                record.context_json,
                record.args_json,
                record.args_digest,
                record.status,
                record.expires_at,
                record.decided_by,
                record.created_at,
                record.decided_at,
                record.consumed_at,
                record.consumed_call_id,
                record.channel,
                record.risk_level,
                record.classification,
                record.matched_rule,
                record.decision_note,
            ),
        )

    def _fetch(self, record_id: str) -> ApprovalRecord | None:
        row = self._conn.execute(
            f"SELECT {_COLUMNS} FROM tool_approvals WHERE id = ?",
            (record_id,),
        ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def _expire_due_locked(self, now_iso: str) -> int:
        cursor = self._conn.execute(
            "UPDATE tool_approvals SET status = 'expired' "
            "WHERE status IN ('pending', 'approved') AND expires_at <= ?",
            (now_iso,),
        )
        return cursor.rowcount

    # ------------------------------------------------------------ 协议

    def request(
        self, req: ApprovalRequest, *, now: datetime | None = None
    ) -> ApprovalRecord:
        """写入一条 pending 审批请求。"""
        record = _build_record(req, now=_ensure_utc(now))
        with self._lock, self._conn:
            self._insert(record)
        return record

    def decide(
        self,
        record_id: str,
        *,
        approved: bool,
        decided_by: str,
        note: str = "",
        now: datetime | None = None,
    ) -> ApprovalRecord:
        """对 pending 记录落决定。

        Raises:
            ApprovalStoreError: 记录不存在或不是 pending 状态。
        """
        now_iso = utc_iso(now)
        new_status = "approved" if approved else "rejected"
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE tool_approvals SET status = ?, decided_by = ?, "
                "decided_at = ?, decision_note = ? "
                "WHERE id = ? AND status = 'pending'",
                (new_status, decided_by, now_iso, note, record_id),
            )
            if cursor.rowcount != 1:
                existing = self._fetch(record_id)
                if existing is None:
                    raise ApprovalStoreError(f"审批记录不存在: {record_id}")
                raise ApprovalStoreError(
                    f"审批记录状态不是 pending，无法决策: {existing.status}"
                )
            record = self._fetch(record_id)
        assert record is not None
        return record

    def consume(
        self,
        *,
        tool_name: str,
        args_digest: str,
        channel: str,
        tool_call_id: str,
        user_id: str,
        tenant_id: str,
        trace_id: str,
        now: datetime | None = None,
    ) -> ConsumeResult:
        """原子消费一条 approved 且未过期的凭证（防重放核心）。"""
        now_iso = utc_iso(now)
        with self._lock, self._conn:
            self._expire_due_locked(now_iso)
            row = self._conn.execute(
                f"SELECT {_COLUMNS} FROM tool_approvals "
                "WHERE tool_name = ? AND args_digest = ? AND channel = ? "
                "AND user_id = ? AND tenant_id = ? AND trace_id = ? "
                "AND status = 'approved' AND expires_at > ? "
                "ORDER BY created_at ASC, id ASC LIMIT 1",
                (
                    tool_name,
                    args_digest,
                    channel,
                    user_id,
                    tenant_id,
                    trace_id,
                    now_iso,
                ),
            ).fetchone()
            if row is None:
                consumed = self._conn.execute(
                    "SELECT 1 FROM tool_approvals "
                    "WHERE tool_name = ? AND args_digest = ? AND channel = ? "
                    "AND user_id = ? AND tenant_id = ? AND trace_id = ? "
                    "AND status = 'consumed' LIMIT 1",
                    (tool_name, args_digest, channel, user_id, tenant_id, trace_id),
                ).fetchone()
                reason = "consumed" if consumed is not None else "not_found"
                return ConsumeResult(ok=False, reason=reason)

            record_id = row["id"]
            cursor = self._conn.execute(
                "UPDATE tool_approvals SET status = 'consumed', consumed_at = ?, "
                "consumed_call_id = ? "
                "WHERE id = ? AND status = 'approved' AND expires_at > ?",
                (now_iso, tool_call_id, record_id, now_iso),
            )
            if cursor.rowcount != 1:
                return ConsumeResult(ok=False, reason="not_found")
            record = self._fetch(record_id)
        assert record is not None
        return ConsumeResult(ok=True, record=record)

    def find_consumable(
        self,
        *,
        tool_name: str,
        args_digest: str,
        channel: str,
        user_id: str,
        tenant_id: str,
        trace_id: str,
        now: datetime | None = None,
    ) -> ApprovalRecord | None:
        """查询一条可用凭证（不消费）；同样绑定身份与会话。"""
        now_iso = utc_iso(now)
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_COLUMNS} FROM tool_approvals "
                "WHERE tool_name = ? AND args_digest = ? AND channel = ? "
                "AND user_id = ? AND tenant_id = ? AND trace_id = ? "
                "AND status = 'approved' AND expires_at > ? "
                "ORDER BY created_at ASC, id ASC LIMIT 1",
                (
                    tool_name,
                    args_digest,
                    channel,
                    user_id,
                    tenant_id,
                    trace_id,
                    now_iso,
                ),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def expire_due(self, now: datetime | None = None) -> int:
        """把所有到期的 pending/approved 记录标为 expired。"""
        now_iso = utc_iso(now)
        with self._lock, self._conn:
            return self._expire_due_locked(now_iso)

    def list_pending(self, *, trace_id: str | None = None) -> list[ApprovalRecord]:
        """列出 pending 记录（可按 trace_id 过滤）。"""
        with self._lock:
            if trace_id is None:
                rows = self._conn.execute(
                    f"SELECT {_COLUMNS} FROM tool_approvals "
                    "WHERE status = 'pending' ORDER BY created_at ASC, id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"SELECT {_COLUMNS} FROM tool_approvals "
                    "WHERE status = 'pending' AND trace_id = ? "
                    "ORDER BY created_at ASC, id ASC",
                    (trace_id,),
                ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def get(self, record_id: str) -> ApprovalRecord | None:
        """按主键取记录。"""
        with self._lock:
            return self._fetch(record_id)


class InMemoryApprovalStore:
    """内存实现的审批存储（单测用，语义与 SQLite 版一致）。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: dict[str, ApprovalRecord] = {}

    def request(
        self, req: ApprovalRequest, *, now: datetime | None = None
    ) -> ApprovalRecord:
        record = _build_record(req, now=_ensure_utc(now))
        with self._lock:
            self._records[record.id] = record
        return record

    def _replace(self, record: ApprovalRecord) -> None:
        self._records[record.id] = record

    def decide(
        self,
        record_id: str,
        *,
        approved: bool,
        decided_by: str,
        note: str = "",
        now: datetime | None = None,
    ) -> ApprovalRecord:
        now_iso = utc_iso(now)
        from dataclasses import replace

        with self._lock:
            record = self._records.get(record_id)
            if record is None:
                raise ApprovalStoreError(f"审批记录不存在: {record_id}")
            if record.status != "pending":
                raise ApprovalStoreError(
                    f"审批记录状态不是 pending，无法决策: {record.status}"
                )
            updated = replace(
                record,
                status="approved" if approved else "rejected",
                decided_by=decided_by,
                decided_at=now_iso,
                decision_note=note,
            )
            self._replace(updated)
        return updated

    def _expire_due_locked(self, now_iso: str) -> int:
        from dataclasses import replace

        count = 0
        for record_id, record in list(self._records.items()):
            if record.status in ("pending", "approved") and record.expires_at <= now_iso:
                self._replace(replace(record, status="expired"))
                count += 1
        return count

    def consume(
        self,
        *,
        tool_name: str,
        args_digest: str,
        channel: str,
        tool_call_id: str,
        user_id: str,
        tenant_id: str,
        trace_id: str,
        now: datetime | None = None,
    ) -> ConsumeResult:
        from dataclasses import replace

        now_iso = utc_iso(now)
        with self._lock:
            self._expire_due_locked(now_iso)
            candidates = sorted(
                (
                    record
                    for record in self._records.values()
                    if record.tool_name == tool_name
                    and record.args_digest == args_digest
                    and record.channel == channel
                    and record.user_id == user_id
                    and record.tenant_id == tenant_id
                    and record.trace_id == trace_id
                    and record.status == "approved"
                    and record.expires_at > now_iso
                ),
                key=lambda item: (item.created_at, item.id),
            )
            if not candidates:
                already = any(
                    record.tool_name == tool_name
                    and record.args_digest == args_digest
                    and record.channel == channel
                    and record.user_id == user_id
                    and record.tenant_id == tenant_id
                    and record.trace_id == trace_id
                    and record.status == "consumed"
                    for record in self._records.values()
                )
                return ConsumeResult(
                    ok=False, reason="consumed" if already else "not_found"
                )
            updated = replace(
                candidates[0],
                status="consumed",
                consumed_at=now_iso,
                consumed_call_id=tool_call_id,
            )
            self._replace(updated)
        return ConsumeResult(ok=True, record=updated)

    def find_consumable(
        self,
        *,
        tool_name: str,
        args_digest: str,
        channel: str,
        user_id: str,
        tenant_id: str,
        trace_id: str,
        now: datetime | None = None,
    ) -> ApprovalRecord | None:
        now_iso = utc_iso(now)
        with self._lock:
            candidates = sorted(
                (
                    record
                    for record in self._records.values()
                    if record.tool_name == tool_name
                    and record.args_digest == args_digest
                    and record.channel == channel
                    and record.user_id == user_id
                    and record.tenant_id == tenant_id
                    and record.trace_id == trace_id
                    and record.status == "approved"
                    and record.expires_at > now_iso
                ),
                key=lambda item: (item.created_at, item.id),
            )
        return candidates[0] if candidates else None

    def expire_due(self, now: datetime | None = None) -> int:
        now_iso = utc_iso(now)
        with self._lock:
            return self._expire_due_locked(now_iso)

    def list_pending(self, *, trace_id: str | None = None) -> list[ApprovalRecord]:
        with self._lock:
            pending = [
                record
                for record in self._records.values()
                if record.status == "pending"
                and (trace_id is None or record.trace_id == trace_id)
            ]
        return sorted(pending, key=lambda item: (item.created_at, item.id))

    def get(self, record_id: str) -> ApprovalRecord | None:
        with self._lock:
            return self._records.get(record_id)
