"""审批存储测试：SqliteApprovalStore 与 InMemoryApprovalStore 同语义。"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from order_agent.approvals import (
    ApprovalRequest,
    ApprovalStore,
    ApprovalStoreError,
    InMemoryApprovalStore,
    SqliteApprovalStore,
    args_digest,
    canonical_args_json,
    utc_iso,
)

T0 = datetime(2026, 1, 1, 8, 0, 0, tzinfo=timezone.utc)

# 默认身份与会话：与 _request 写入的记录保持一致
_USER_ID = "cust-1001"
_TENANT_ID = "demo-tenant"
_TRACE_ID = "trace-1"


@pytest.fixture(params=["sqlite", "memory"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[ApprovalStore]:
    """两种存储实现跑同一套语义测试。"""
    if request.param == "sqlite":
        instance = SqliteApprovalStore(tmp_path / "approvals.db")
        yield instance
        instance.close()
    else:
        yield InMemoryApprovalStore()


def _request(**overrides) -> ApprovalRequest:
    """构造一份默认审批请求，可按需覆盖字段。"""
    defaults: dict = {
        "trace_id": _TRACE_ID,
        "user_id": _USER_ID,
        "tenant_id": _TENANT_ID,
        "tool_call_id": "call-1",
        "tool_name": "local_shell",
        "args": {"command": "echo hi"},
        "context": {"user_id": "cust-1001", "permissions": ["shell:exec"]},
        "channel": "approval",
        "ttl_s": 300.0,
        "risk_level": "high",
        "classification": "read",
        "matched_rule": "read-whitelist",
    }
    defaults.update(overrides)
    return ApprovalRequest(**defaults)


# ---------------------------------------------------------------- 摘要


def test_canonical_args_json_is_sorted_and_compact() -> None:
    assert canonical_args_json({"b": 1, "a": "中文"}) == '{"a":"中文","b":1}'


def test_args_digest_is_order_insensitive_but_value_sensitive() -> None:
    assert args_digest({"a": 1, "b": 2}) == args_digest({"b": 2, "a": 1})
    assert args_digest({"a": 1, "b": 2}) != args_digest({"a": 1, "b": 3})


# ---------------------------------------------------------------- 请求与决策


def test_store_satisfies_protocol(store: ApprovalStore) -> None:
    assert isinstance(store, ApprovalStore)


def test_request_creates_pending_record(store: ApprovalStore) -> None:
    """request 写入 pending 记录，11 个参考字段与审计字段齐全。"""
    req = _request()
    record = store.request(req, now=T0)

    assert record.id
    assert record.trace_id == "trace-1"
    assert record.user_id == "cust-1001"
    assert record.tenant_id == "demo-tenant"
    assert record.tool_call_id == "call-1"
    assert record.tool_name == "local_shell"
    assert json.loads(record.context_json) == req.context
    assert record.args_json == canonical_args_json(req.args)
    assert record.args_digest == args_digest(req.args)
    assert record.status == "pending"
    assert record.expires_at == utc_iso(T0 + timedelta(seconds=300))
    assert record.decided_by is None
    assert record.created_at == utc_iso(T0)
    assert record.decided_at is None
    assert record.risk_level == "high"
    assert record.classification == "read"
    assert record.matched_rule == "read-whitelist"
    assert record.channel == "approval"
    assert store.get(record.id) == record


def test_approve_then_consume_once(store: ApprovalStore) -> None:
    """批准后可消费一次；二次消费被拒（防重放）。"""
    record = store.request(_request(), now=T0)

    decided = store.decide(
        record.id,
        approved=True,
        decided_by="alice",
        note="ok",
        now=T0 + timedelta(seconds=5),
    )
    assert decided.status == "approved"
    assert decided.decided_by == "alice"
    assert decided.decided_at == utc_iso(T0 + timedelta(seconds=5))
    assert decided.decision_note == "ok"

    first = store.consume(
        tool_name="local_shell",
        args_digest=record.args_digest,
        channel="approval",
        tool_call_id="call-exec-1",
        user_id=_USER_ID,
        tenant_id=_TENANT_ID,
        trace_id=_TRACE_ID,
        now=T0 + timedelta(seconds=10),
    )
    assert first.ok is True
    assert first.record is not None
    assert first.record.id == record.id
    assert first.record.status == "consumed"
    assert first.record.consumed_call_id == "call-exec-1"
    assert first.record.consumed_at == utc_iso(T0 + timedelta(seconds=10))

    second = store.consume(
        tool_name="local_shell",
        args_digest=record.args_digest,
        channel="approval",
        tool_call_id="call-exec-2",
        user_id=_USER_ID,
        tenant_id=_TENANT_ID,
        trace_id=_TRACE_ID,
        now=T0 + timedelta(seconds=11),
    )
    assert second.ok is False
    assert second.reason == "consumed"
    assert store.get(record.id).status == "consumed"


def test_rejected_cannot_be_consumed(store: ApprovalStore) -> None:
    record = store.request(_request(), now=T0)

    rejected = store.decide(record.id, approved=False, decided_by="alice", now=T0)
    assert rejected.status == "rejected"

    result = store.consume(
        tool_name="local_shell",
        args_digest=record.args_digest,
        channel="approval",
        tool_call_id="call-1",
        user_id=_USER_ID,
        tenant_id=_TENANT_ID,
        trace_id=_TRACE_ID,
        now=T0,
    )
    assert result.ok is False
    assert result.reason == "not_found"

    with pytest.raises(ApprovalStoreError):
        store.decide(record.id, approved=True, decided_by="alice", now=T0)


def test_consume_before_decision_fails(store: ApprovalStore) -> None:
    record = store.request(_request(), now=T0)

    result = store.consume(
        tool_name="local_shell",
        args_digest=record.args_digest,
        channel="approval",
        tool_call_id="call-1",
        user_id=_USER_ID,
        tenant_id=_TENANT_ID,
        trace_id=_TRACE_ID,
        now=T0,
    )

    assert result.ok is False
    assert result.reason == "not_found"


def test_unknown_record_raises(store: ApprovalStore) -> None:
    assert store.get("missing") is None
    with pytest.raises(ApprovalStoreError):
        store.decide("missing", approved=True, decided_by="alice", now=T0)


def test_consume_requires_matching_digest_and_channel(store: ApprovalStore) -> None:
    """凭证绑定 (tool_name, args_digest, channel)：换参或换通道都不匹配。"""
    record = store.request(_request(), now=T0)
    store.decide(record.id, approved=True, decided_by="alice", now=T0)

    other_digest = args_digest({"command": "echo other"})
    wrong_args = store.consume(
        tool_name="local_shell",
        args_digest=other_digest,
        channel="approval",
        tool_call_id="call-1",
        user_id=_USER_ID,
        tenant_id=_TENANT_ID,
        trace_id=_TRACE_ID,
        now=T0,
    )
    assert wrong_args.ok is False
    assert wrong_args.reason == "not_found"

    wrong_channel = store.consume(
        tool_name="local_shell",
        args_digest=record.args_digest,
        channel="confirmation",
        tool_call_id="call-1",
        user_id=_USER_ID,
        tenant_id=_TENANT_ID,
        trace_id=_TRACE_ID,
        now=T0,
    )
    assert wrong_channel.ok is False
    assert wrong_channel.reason == "not_found"

    right = store.consume(
        tool_name="local_shell",
        args_digest=record.args_digest,
        channel="approval",
        tool_call_id="call-1",
        user_id=_USER_ID,
        tenant_id=_TENANT_ID,
        trace_id=_TRACE_ID,
        now=T0,
    )
    assert right.ok is True


# ---------------------------------------------------------------- 过期


def test_expired_credential_cannot_be_consumed(store: ApprovalStore) -> None:
    record = store.request(_request(ttl_s=10.0), now=T0)
    store.decide(record.id, approved=True, decided_by="alice", now=T0)

    result = store.consume(
        tool_name="local_shell",
        args_digest=record.args_digest,
        channel="approval",
        tool_call_id="call-1",
        user_id=_USER_ID,
        tenant_id=_TENANT_ID,
        trace_id=_TRACE_ID,
        now=T0 + timedelta(seconds=11),
    )

    assert result.ok is False
    assert result.reason == "not_found"
    assert store.get(record.id).status == "expired"


def test_expire_due_marks_pending_and_approved_expired(store: ApprovalStore) -> None:
    pending = store.request(_request(ttl_s=5.0), now=T0)
    approved = store.request(_request(ttl_s=5.0), now=T0)
    store.decide(approved.id, approved=True, decided_by="alice", now=T0 + timedelta(seconds=1))

    count = store.expire_due(now=T0 + timedelta(seconds=10))

    assert count == 2
    assert store.get(pending.id).status == "expired"
    assert store.get(approved.id).status == "expired"
    assert store.list_pending() == []


# ---------------------------------------------------------------- 查询


def test_list_pending_filters_by_trace(store: ApprovalStore) -> None:
    first = store.request(_request(trace_id="trace-a"), now=T0)
    store.request(_request(trace_id="trace-a"), now=T0)
    store.request(_request(trace_id="trace-b"), now=T0)

    assert len(store.list_pending()) == 3
    only_a = store.list_pending(trace_id="trace-a")
    assert len(only_a) == 2
    assert all(record.trace_id == "trace-a" for record in only_a)

    store.decide(first.id, approved=True, decided_by="alice", now=T0)
    remaining_a = store.list_pending(trace_id="trace-a")
    assert len(remaining_a) == 1
    assert remaining_a[0].id != first.id


def test_find_consumable_does_not_consume(store: ApprovalStore) -> None:
    record = store.request(_request(), now=T0)
    store.decide(record.id, approved=True, decided_by="alice", now=T0)

    found = store.find_consumable(
        tool_name="local_shell",
        args_digest=record.args_digest,
        channel="approval",
        user_id=_USER_ID,
        tenant_id=_TENANT_ID,
        trace_id=_TRACE_ID,
        now=T0,
    )
    assert found is not None
    assert found.id == record.id
    assert found.status == "approved"

    consumed = store.consume(
        tool_name="local_shell",
        args_digest=record.args_digest,
        channel="approval",
        tool_call_id="call-1",
        user_id=_USER_ID,
        tenant_id=_TENANT_ID,
        trace_id=_TRACE_ID,
        now=T0,
    )
    assert consumed.ok is True
    assert (
        store.find_consumable(
            tool_name="local_shell",
            args_digest=record.args_digest,
            channel="approval",
            user_id=_USER_ID,
            tenant_id=_TENANT_ID,
            trace_id=_TRACE_ID,
            now=T0,
        )
        is None
    )


# ---------------------------------------------------------------- 身份/会话隔离


def test_credentials_are_scoped_by_identity_and_trace(store: ApprovalStore) -> None:
    """凭证绑定 user_id / tenant_id / trace_id：跨用户、跨租户、跨会话都不命中。"""
    record = store.request(_request(), now=T0)
    store.decide(record.id, approved=True, decided_by="alice", now=T0)

    others = (
        (_USER_ID, _TENANT_ID, "trace-2"),
        (_USER_ID, "other-tenant", _TRACE_ID),
        ("cust-2002", _TENANT_ID, _TRACE_ID),
    )
    for user_id, tenant_id, trace_id in others:
        assert (
            store.find_consumable(
                tool_name="local_shell",
                args_digest=record.args_digest,
                channel="approval",
                user_id=user_id,
                tenant_id=tenant_id,
                trace_id=trace_id,
                now=T0,
            )
            is None
        )
        result = store.consume(
            tool_name="local_shell",
            args_digest=record.args_digest,
            channel="approval",
            tool_call_id="call-other",
            user_id=user_id,
            tenant_id=tenant_id,
            trace_id=trace_id,
            now=T0,
        )
        assert result.ok is False
        assert result.reason == "not_found"
        # 拒绝消费不能改变原凭证状态
        assert store.get(record.id).status == "approved"

    # 原身份（同用户/同租户/同会话）仍可正常消费
    ok = store.consume(
        tool_name="local_shell",
        args_digest=record.args_digest,
        channel="approval",
        tool_call_id="call-1",
        user_id=_USER_ID,
        tenant_id=_TENANT_ID,
        trace_id=_TRACE_ID,
        now=T0,
    )
    assert ok.ok is True
    assert ok.record is not None
    assert ok.record.id == record.id


def test_sqlite_store_migrates_legacy_table(tmp_path: Path) -> None:
    """旧库无 user_id/tenant_id 列时自动补列，并把旧索引换成新版凭证索引。"""
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE tool_approvals (
            id TEXT PRIMARY KEY,
            trace_id TEXT NOT NULL,
            tool_call_id TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            context_json TEXT NOT NULL,
            args_json TEXT NOT NULL,
            args_digest TEXT NOT NULL,
            status TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            decided_by TEXT,
            created_at TEXT NOT NULL,
            decided_at TEXT,
            consumed_at TEXT,
            consumed_call_id TEXT,
            channel TEXT NOT NULL DEFAULT 'approval',
            risk_level TEXT,
            classification TEXT,
            matched_rule TEXT,
            decision_note TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX idx_approvals_lookup
            ON tool_approvals (tool_name, args_digest, channel, status);
        """
    )
    conn.close()

    store = SqliteApprovalStore(db_path)
    try:
        record = store.request(_request(), now=T0)
        assert record.user_id == _USER_ID
        assert record.tenant_id == _TENANT_ID
        store.decide(record.id, approved=True, decided_by="alice", now=T0)
        found = store.find_consumable(
            tool_name="local_shell",
            args_digest=record.args_digest,
            channel="approval",
            user_id=_USER_ID,
            tenant_id=_TENANT_ID,
            trace_id=_TRACE_ID,
            now=T0,
        )
        assert found is not None
        assert found.id == record.id

        conn = sqlite3.connect(db_path)
        try:
            index_columns = [
                row[2]
                for row in conn.execute(
                    "PRAGMA index_info(idx_approvals_lookup)"
                )
            ]
        finally:
            conn.close()
        assert index_columns == [
            "tool_name",
            "args_digest",
            "channel",
            "user_id",
            "tenant_id",
            "trace_id",
            "status",
        ]
    finally:
        store.close()


# ---------------------------------------------------------------- 并发


def test_concurrent_consume_only_one_wins(store: ApprovalStore) -> None:
    """多线程同时消费同一凭证，只有一个成功（原子消费）。"""
    record = store.request(_request(), now=T0)
    store.decide(record.id, approved=True, decided_by="alice", now=T0 + timedelta(seconds=1))

    results = []
    barrier = threading.Barrier(4)

    def worker(index: int) -> None:
        barrier.wait()
        results.append(
            store.consume(
                tool_name="local_shell",
                args_digest=record.args_digest,
                channel="approval",
                tool_call_id=f"thread-{index}",
                user_id=_USER_ID,
                tenant_id=_TENANT_ID,
                trace_id=_TRACE_ID,
                now=T0 + timedelta(seconds=10),
            )
        )

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)

    assert len(results) == 4
    assert sum(1 for item in results if item.ok) == 1
    assert all(item.ok or item.reason == "consumed" for item in results)
