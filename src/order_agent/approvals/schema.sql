-- 审批记录表（SQLite 开发实现；生产建议 PostgreSQL，理由见 store.py 注释）
CREATE TABLE IF NOT EXISTS tool_approvals (
    id                TEXT PRIMARY KEY,
    trace_id          TEXT NOT NULL,
    user_id           TEXT NOT NULL DEFAULT '',
    tenant_id         TEXT NOT NULL DEFAULT '',
    tool_call_id      TEXT NOT NULL,
    tool_name         TEXT NOT NULL,
    context_json      TEXT NOT NULL,
    args_json         TEXT NOT NULL,
    args_digest       TEXT NOT NULL,
    status            TEXT NOT NULL
                      CHECK (status IN ('pending','approved','rejected','expired','consumed')),
    expires_at        TEXT NOT NULL,
    decided_by        TEXT,
    created_at        TEXT NOT NULL,
    decided_at        TEXT,
    consumed_at       TEXT,
    consumed_call_id  TEXT,
    channel           TEXT NOT NULL DEFAULT 'approval'
                      CHECK (channel IN ('approval','confirmation')),
    risk_level        TEXT,
    classification    TEXT,
    matched_rule      TEXT,
    decision_note     TEXT NOT NULL DEFAULT ''
);

-- 凭证消费/查可用凭证：按 (tool_name, args_digest, channel, user_id, tenant_id, trace_id, status) 查
-- 身份与会话同样进索引，避免同参数凭证跨用户/跨租户/跨会话串用
CREATE INDEX IF NOT EXISTS idx_approvals_lookup
    ON tool_approvals (tool_name, args_digest, channel, user_id, tenant_id, trace_id, status);

-- 审计回放：按 trace_id 串起一次会话
CREATE INDEX IF NOT EXISTS idx_approvals_trace
    ON tool_approvals (trace_id);

-- 过期清理：按 (status, expires_at) 扫
CREATE INDEX IF NOT EXISTS idx_approvals_expiry
    ON tool_approvals (status, expires_at);
