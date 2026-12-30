"""全局配置。

与 .env.example 一一对应：字段名大写后即为对应的环境变量名。

约束：本模块不 import 任何 llm/ 或 runtime/ 模块，保持配置层零依赖。
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict

# 允许的 LLM provider（与 .env.example 中 LLM_PROVIDER 的可选值一致）
SUPPORTED_PROVIDERS: tuple[str, ...] = (
    "deepseek",
    "openai",
    "anthropic",
    "qwen",
    "ollama",
)

# 项目根目录（src/order_agent/config.py 上溯两级），用于定位 .env
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# .env 位置：优先项目根目录，其次当前工作目录
ENV_FILE = PROJECT_ROOT / ".env"

# 本次实际加载的 .env 路径；运行中改这个文件才能被感知到
_ACTIVE_ENV_FILE: Path = ENV_FILE


def load_env_file(path: Path | None = None) -> bool:
    """加载 .env，把其中的值写入 os.environ。

    .env.example 只是模板、不会被加载，因此 .env 中的值就是实际配置，
    会覆盖 .env.example 里的默认值（override=True）。

    Args:
        path: 指定的 .env 路径；为 None 时使用默认的 ENV_FILE，
            若默认文件不存在则回退到当前工作目录下的 .env。

    Returns:
        是否成功加载到 .env 文件。
    """
    target = path if path is not None else ENV_FILE
    if path is None and not target.is_file():
        target = Path.cwd() / ".env"
    global _ACTIVE_ENV_FILE
    _ACTIVE_ENV_FILE = target
    return load_dotenv(dotenv_path=target, override=True)


def active_env_file() -> Path:
    """返回本次实际加载的 .env 路径。

    运行中修改这个文件，才能被运行时的禁用名单轮询感知到。

    Returns:
        .env 文件路径。
    """
    return _ACTIVE_ENV_FILE


# 导入本模块即加载 .env
load_env_file()


class ConfigurationError(RuntimeError):
    """配置缺失或非法时抛出。"""


class Settings(BaseModel):
    """应用配置，字段与 .env.example 中的变量一一对应。"""

    model_config = ConfigDict(extra="ignore")

    # ---- 当前使用的 LLM，切换这里即可 ----
    llm_provider: str = "deepseek"

    # ---- LLM 调用策略（网关层，全项目唯一的 LLM 重试决策点）----
    # 单次调用最多重试几次（不含首次尝试）
    llm_max_retries: int = 2
    # 整个会话允许的总重试次数；防"轮次循环 × 单次重试"相乘
    llm_retry_budget: int = 8
    # 重试退避基数（秒），指数增长
    llm_retry_backoff_s: float = 0.5
    # 单次调用（含全部重试）的墙钟上限（秒）
    llm_retry_deadline_s: float = 45.0
    # 单次尝试的超时上限（秒）
    llm_timeout_s: float = 20.0

    # ---- LLM token 配额（护栏，不是计费）----
    # 单次请求的最大输出 token；太小会截断 tool_call 的 JSON
    llm_max_tokens: int = 4096
    # 单次请求的最大上下文 token；超过就在发请求前本地拒绝
    llm_context_tokens: int = 60000
    # 一次用户输入（一个轮次）允许累计消耗的 token
    llm_turn_tokens: int = 120000
    # 整个会话允许累计消耗的 token
    llm_session_tokens: int = 500000

    # ---- DeepSeek ----
    deepseek_api_key: str | None = None
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"

    # ---- OpenAI ----
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    # ---- Anthropic ----
    anthropic_api_key: str | None = None
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    anthropic_model: str = "claude-3-5-sonnet-20241022"

    # ---- 通义千问（DashScope 兼容模式）----
    qwen_api_key: str | None = None
    qwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    qwen_model: str = "qwen-plus"

    # ---- 本地 Ollama（OpenAI 兼容）----
    ollama_api_key: str | None = "ollama"
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen2.5:7b"

    # ---- 点单 MCP ----
    luckin_mcp_url: str = "https://open.lkcoffee.com/mcp"
    luckin_token: str | None = None
    mcd_mcp_url: str = "https://open.mcd.cn/mcp"
    mcd_token: str | None = None
    # 被禁用的 MCP Server 名单（逗号分隔的 server 名），可额外禁用 mcp.json 里启用的 Server
    mcp_disabled_servers: str | None = None
    # 被策略拉黑的工具名单（逗号分隔的工具名），命中的工具不进快照、不可调用
    mcp_denied_tools: str | None = None

    # ---- Agent 会话 ----
    # 权限白名单（逗号分隔）；留空表示按已挂载工具的声明全量授予
    agent_permissions: str | None = None
    # 会话用户标识，决定本地画像工具查谁的画像
    agent_user_id: str = "cust-1001"
    # 会话租户标识，决定转账工具操作哪个租户的 mock 账户（如 tenant_a / tenant_b）
    agent_tenant_id: str = "tenant_a"
    # 同一 (工具, 参数) 在一次会话内最多执行几次；
    # 超过后模型再原样重调也不再执行，防止语义重试无限循环
    agent_call_retry_budget: int = 2
    # 无进展护栏：连续多少轮没有实质进展（新事实/文件变化/测试改善/计划推进）
    # 就判定为死循环并叫停
    agent_stagnation_window: int = 2
    # 单轮次最大推理轮数（MaxRoundsGuard 兜底；planning 场景需要更多轮）
    agent_max_rounds: int = 12
    # 审批记录库（SQLite 开发用；生产建议 PostgreSQL，理由见 approvals/store.py）
    # 留空则用项目根下的 var/approvals.db
    approval_db_path: str | None = None

    # ---- 计划层 planning（功能点：显式计划 / DAG 步骤 / 修订预算）----
    # 计划库路径（SQLite 开发用）；留空则用项目根下的 var/plans.db
    plan_db_path: str | None = None
    # 每个计划的默认修订预算（patch_plan / replan 次数上限，防止无限改计划）
    agent_plan_max_revisions: int = 2

    # ---- 结果治理（功能点：Raw -> Controlled 统一关卡默认值）----
    # 单条工具结果的字符预算默认上限（按工具可在 ToolPolicy 覆盖）
    agent_result_max_chars: int = 8000
    # 超限策略：truncate=截断打标记 / reject=拒收为可重试错误
    agent_result_overflow: str = "truncate"
    # 是否对工具结果做敏感信息脱敏
    agent_redact_sensitive: bool = True
    # 模型调用前 tool 消息 content 总字符预算；<=0 表示关闭上下文压缩
    agent_context_budget_chars: int = 48000

    # ---- 观测与审计（功能点：trace 观测 + 决策/执行双审计）----
    # 是否开启内存 trace 落点（默认关闭，用 NoopTraceSink）
    trace_enabled: bool = False
    # 是否暂存治理前原文（带 TTL，默认关闭；开启后执行审计记录 raw_ref）
    trace_raw_payload_enabled: bool = False
    # 原文暂存 TTL（秒）
    trace_raw_payload_ttl_s: float = 300.0
    # 是否开启审计落库（默认开启；SQLite 开发用，生产建议 PostgreSQL）
    audit_enabled: bool = True
    # 审计库路径；留空用项目根下的 var/audit.db
    audit_db_path: str | None = None
    # 低风险决策写审计失败时是否降级告警继续；False=全部 fail-closed
    audit_low_risk_degrade: bool = True

    # ---- 其他 ----
    default_lat: float = 39.9087
    default_lng: float = 116.3975

    @classmethod
    def from_env(cls) -> "Settings":
        """从环境变量构造 Settings。

        字段名大写后即为环境变量名（如 deepseek_api_key -> DEEPSEEK_API_KEY）；
        未设置的环境变量沿用默认值。
        """
        values: dict[str, Any] = {}
        for name in cls.model_fields:
            raw = os.getenv(name.upper())
            if raw is None:
                continue
            values[name] = raw
        return cls(**values)

    @property
    def provider(self) -> str:
        """归一化后的当前 provider 名（小写）。"""
        return self.llm_provider.strip().lower()

    def resolve_llm(self) -> tuple[str, str, str]:
        """按当前 provider 返回 (api_key, base_url, model)。

        Raises:
            ValueError: provider 不在 SUPPORTED_PROVIDERS 中。
            ConfigurationError: provider 合法但未配置对应的 api_key。
        """
        provider = self.provider
        if provider not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"未知的 LLM_PROVIDER={self.llm_provider!r}，"
                f"可选值：{' / '.join(SUPPORTED_PROVIDERS)}"
            )

        api_key = getattr(self, f"{provider}_api_key")
        base_url = getattr(self, f"{provider}_base_url")
        model = getattr(self, f"{provider}_model")

        if not api_key or not api_key.strip():
            raise ConfigurationError(
                f"LLM_PROVIDER={provider} 但未设置 {provider.upper()}_API_KEY，"
                f"请在 .env 中填写"
            )

        return api_key, base_url, model


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """返回进程内缓存的 Settings。"""
    return Settings.from_env()
