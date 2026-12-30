"""pytest 公共 fixture。

所有测试都在隔离环境下运行：清空 LLM 相关环境变量，避免本机 .env 干扰，
并重置 Settings 的进程内缓存。
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from order_agent.config import get_settings

# 所有与 LLM 相关的环境变量，测试前统一清空
LLM_ENV_KEYS = (
    "LLM_PROVIDER",
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_BASE_URL",
    "DEEPSEEK_MODEL",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_MODEL",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_MODEL",
    "QWEN_API_KEY",
    "QWEN_BASE_URL",
    "QWEN_MODEL",
    "OLLAMA_API_KEY",
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    # Agent 会话相关，避免本机 .env 里的白名单影响测试
    "AGENT_PERMISSIONS",
    "AGENT_USER_ID",
    "AGENT_TENANT_ID",
    "MCP_DISABLED_SERVERS",
    "APPROVAL_DB_PATH",
    # 结果治理 / 观测 / 审计相关，避免本机配置污染测试
    "AGENT_RESULT_MAX_CHARS",
    "AGENT_RESULT_OVERFLOW",
    "AGENT_REDACT_SENSITIVE",
    "AGENT_CONTEXT_BUDGET_CHARS",
    "TRACE_ENABLED",
    "TRACE_RAW_PAYLOAD_ENABLED",
    "TRACE_RAW_PAYLOAD_TTL_S",
    "AUDIT_ENABLED",
    "AUDIT_DB_PATH",
    "AUDIT_LOW_RISK_DEGRADE",
    # 计划层 / 轮次配置相关，避免本机配置污染测试
    "AGENT_MAX_ROUNDS",
    "AGENT_PLAN_MAX_REVISIONS",
    "PLAN_DB_PATH",
)


@pytest.fixture(autouse=True)
def isolated_llm_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[None]:
    """隔离本机 .env：清空环境变量、重定向审批/审计库并重置 Settings 缓存。"""
    for key in LLM_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("APPROVAL_DB_PATH", str(tmp_path / "approvals.db"))
    monkeypatch.setenv("AUDIT_DB_PATH", str(tmp_path / "audit.db"))
    monkeypatch.setenv("PLAN_DB_PATH", str(tmp_path / "plans.db"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()