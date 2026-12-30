-- 计划存储表（SQLite 开发实现；生产建议 PostgreSQL，理由同 approvals/store.py）
-- plans：计划主记录（目标/约束/状态/版本/修订预算）
CREATE TABLE IF NOT EXISTS plans (
    plan_id          TEXT PRIMARY KEY,
    trace_id         TEXT NOT NULL DEFAULT '',
    user_id          TEXT NOT NULL DEFAULT '',
    tenant_id        TEXT NOT NULL DEFAULT '',
    goal             TEXT NOT NULL,
    constraints_json TEXT NOT NULL DEFAULT '[]',
    status           TEXT NOT NULL
                     CHECK (status IN ('active','completed','cancelled')),
    version          INTEGER NOT NULL DEFAULT 1,
    revision_count   INTEGER NOT NULL DEFAULT 0,
    max_revisions    INTEGER NOT NULL DEFAULT 2,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL
);

-- plan_steps：步骤依赖图与运行期状态（seq 保留展示/执行顺序）
CREATE TABLE IF NOT EXISTS plan_steps (
    plan_id               TEXT NOT NULL,
    step_id               TEXT NOT NULL,
    seq                   INTEGER NOT NULL,
    objective             TEXT NOT NULL,
    depends_on_json       TEXT NOT NULL DEFAULT '[]',
    success_criteria_json TEXT NOT NULL DEFAULT '[]',
    status                TEXT NOT NULL
                          CHECK (status IN ('pending','in_progress','completed',
                                            'blocked','failed','skipped')),
    attempts              INTEGER NOT NULL DEFAULT 0,
    last_error            TEXT,
    observations_json     TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (plan_id, step_id),
    FOREIGN KEY (plan_id) REFERENCES plans(plan_id) ON DELETE CASCADE
);

-- plan_events：append-only 修订/状态迁移历史（审计回放）
CREATE TABLE IF NOT EXISTS plan_events (
    event_id     TEXT PRIMARY KEY,
    plan_id      TEXT NOT NULL,
    version      INTEGER NOT NULL,
    event_type   TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at   TEXT NOT NULL,
    FOREIGN KEY (plan_id) REFERENCES plans(plan_id) ON DELETE CASCADE
);

-- 按会话取活跃计划（find_active）与列表查询
CREATE INDEX IF NOT EXISTS idx_plans_trace_status
    ON plans (trace_id, status, updated_at);

-- 审计回放：按 plan_id 串起一次计划的全部事件
CREATE INDEX IF NOT EXISTS idx_plan_events_plan
    ON plan_events (plan_id, created_at);
