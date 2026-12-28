-- 审计数据库表结构（开发 SQLite / 生产建议 PostgreSQL，理由见 audit/store.py）

-- 决策审计：append-only（BEFORE UPDATE/DELETE 触发器直接 ABORT）
CREATE TABLE IF NOT EXISTS audit_decisions (
    decision_id   TEXT PRIMARY KEY,
    trace_id      TEXT NOT NULL DEFAULT '',
    round_no      INTEGER,
    user_id       TEXT NOT NULL DEFAULT '',
    tenant_id     TEXT NOT NULL DEFAULT '',
    tool_call_id  TEXT NOT NULL DEFAULT '',
    tool_name     TEXT NOT NULL DEFAULT '',
    tool_version  TEXT NOT NULL DEFAULT '',
    source        TEXT NOT NULL DEFAULT '',
    risk          TEXT NOT NULL DEFAULT '',
    effect        TEXT NOT NULL DEFAULT '',
    audit_level   TEXT NOT NULL DEFAULT '',
    decision_point TEXT NOT NULL,
    actor         TEXT NOT NULL,
    verdict       TEXT NOT NULL,
    reason_code   TEXT NOT NULL DEFAULT '',
    args_digest   TEXT NOT NULL DEFAULT '',
    before_digest TEXT NOT NULL DEFAULT '',
    after_digest  TEXT NOT NULL DEFAULT '',
    policy_ref    TEXT NOT NULL DEFAULT '',
    approval_ref  TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL,
    detail_json   TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_audit_decisions_trace
    ON audit_decisions (trace_id, created_at);
CREATE INDEX IF NOT EXISTS idx_audit_decisions_tool_call
    ON audit_decisions (tool_call_id);
CREATE INDEX IF NOT EXISTS idx_audit_decisions_point
    ON audit_decisions (decision_point, created_at);

-- 执行审计：append-only，一个 execution_id 固定两行（start / end）
CREATE TABLE IF NOT EXISTS audit_executions (
    execution_id TEXT NOT NULL,
    phase        TEXT NOT NULL CHECK (phase IN ('start', 'end')),
    decision_id  TEXT NOT NULL DEFAULT '',
    trace_id     TEXT NOT NULL DEFAULT '',
    round_no     INTEGER,
    user_id      TEXT NOT NULL DEFAULT '',
    tenant_id    TEXT NOT NULL DEFAULT '',
    tool_call_id TEXT NOT NULL DEFAULT '',
    tool_name    TEXT NOT NULL DEFAULT '',
    tool_version TEXT NOT NULL DEFAULT '',
    source       TEXT NOT NULL DEFAULT '',
    risk         TEXT NOT NULL DEFAULT '',
    effect       TEXT NOT NULL DEFAULT '',
    audit_level  TEXT NOT NULL DEFAULT '',
    attempt_no   INTEGER NOT NULL DEFAULT 1,
    args_digest  TEXT NOT NULL DEFAULT '',
    status       TEXT NOT NULL,
    started_at   TEXT NOT NULL,
    finished_at  TEXT,
    duration_ms  INTEGER NOT NULL DEFAULT 0,
    raw_digest   TEXT NOT NULL DEFAULT '',
    raw_size     INTEGER NOT NULL DEFAULT 0,
    error_code   TEXT NOT NULL DEFAULT '',
    retry_scope  TEXT NOT NULL DEFAULT '',
    side_effect  INTEGER NOT NULL DEFAULT 0,
    raw_ref      TEXT NOT NULL DEFAULT '',
    detail_json  TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (execution_id, phase)
);

CREATE INDEX IF NOT EXISTS idx_audit_executions_trace
    ON audit_executions (trace_id, started_at);
CREATE INDEX IF NOT EXISTS idx_audit_executions_decision
    ON audit_executions (decision_id);
CREATE INDEX IF NOT EXISTS idx_audit_executions_tool_call
    ON audit_executions (tool_call_id);

-- append-only 强制：禁止任何更新/删除（含误操作与篡改）
CREATE TRIGGER IF NOT EXISTS trg_audit_decisions_no_update
BEFORE UPDATE ON audit_decisions
BEGIN
    SELECT RAISE(ABORT, 'audit_decisions is append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_decisions_no_delete
BEFORE DELETE ON audit_decisions
BEGIN
    SELECT RAISE(ABORT, 'audit_decisions is append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_executions_no_update
BEFORE UPDATE ON audit_executions
BEGIN
    SELECT RAISE(ABORT, 'audit_executions is append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_executions_no_delete
BEFORE DELETE ON audit_executions
BEGIN
    SELECT RAISE(ABORT, 'audit_executions is append-only');
END;
