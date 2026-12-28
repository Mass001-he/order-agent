"""工具策略：副作用、风险、权限、审批、超时与重试规则。

一个工具的"怎么被允许、怎么被执行"集中在这里声明：

- ``effect``（副作用分类）是主轴——幂等性、重试资格、审批门槛、审计级别
  与并发锁需求全部由它派生，不单独声明，避免两个字段互相矛盾；
- ``risk`` 决定审计侧重，并为审批门槛提供下限；
- ``denied`` / ``requires_confirmation`` / ``requires_approval`` /
  ``timeout_s`` / ``retry_backoff_s`` / ``dependencies``
  是显式声明项；
- ``max_retries`` 默认不声明，按 ``effect`` 派生（只读与幂等写 1 次，
  其余 0 次）——需要特例时才显式传值。

派生语义一览：

=================  ==================  ==========  =========  ========
effect             idempotent          可自动重试  需审批    需用户确认
=================  ==================  ==========  =========  ========
read               是                  是          否        否
idempotent_write   是                  是          否        否
write              否                  否          是        否
commit             否                  否          是        是
unknown            否                  否          是        是
=================  ==================  ==========  =========  ========

约束：本模块只声明策略，不含任何执行逻辑，也不依赖 runtime 的其它模块。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# 副作用分类：决定幂等性、重试资格、审批门槛、审计级别与并发锁
Effect = Literal["read", "idempotent_write", "write", "commit", "unknown"]

# 风险等级：决定审计侧重，并为审批门槛提供下限
Risk = Literal["low", "medium", "high"]

# 结果治理默认体积预算（字符）：全局默认 8000 字符，按工具可覆盖
# （功能点：受控结果体积闸门，替代各工具/各来源各自为政的截断口径）
DEFAULT_MAX_RESULT_CHARS = 8000

# 单工具结果体积覆盖下限：再小就容不下受控信封本身
MIN_RESULT_CHARS = 512

# 结果超限策略：truncate=截断并打标记；reject=拒收为可重试错误
ResultOverflow = Literal["truncate", "reject"]

# 结果信任级别：trusted=本地可信；untrusted=外部数据（MCP / shell / 文件）
ResultTrust = Literal["trusted", "untrusted"]

# 可安全重放的副作用：纯读与覆盖写
_EFFECT_IDEMPOTENT = frozenset({"read", "idempotent_write"})

# 有副作用的动作：需要审批门槛，也需要串行化执行
_EFFECT_SIDE_EFFECT = frozenset({"write", "commit", "unknown"})

# 不可逆副作用的动作：除审批外还要用户当场点头
_EFFECT_IRREVERSIBLE = frozenset({"commit", "unknown"})

# 副作用分类 -> 允许的自动重试次数
#
# 只读与幂等写允许同参重试一次；写与提交类一律 0（重放会重复下单）。
# 这是全项目**唯一**的重试次数来源：本地工具与 MCP 工具都从这里派生，
# 不各自硬编码，避免两处写打架。
_MAX_RETRIES_BY_EFFECT: dict[Effect, int] = {
    "read": 1,
    "idempotent_write": 1,
    "write": 0,
    "commit": 0,
    "unknown": 0,
}


def default_max_retries(effect: Effect) -> int:
    """取某个副作用分类默认可用的重试次数。

    Args:
        effect: 副作用分类。

    Returns:
        允许的自动重试次数（不含首次执行）。
    """
    return _MAX_RETRIES_BY_EFFECT[effect]


@dataclass(frozen=True)
class ToolPolicy:
    """工具治理策略。

    Attributes:
        effect: 副作用分类。幂等性、重试资格、审批门槛、审计级别与并发锁
            需求全部由它派生，不单独声明。
        risk: 风险等级。决定审计侧重，并为审批门槛提供下限。
        permission: 该工具要求的业务权限键，需出现在 ``ctx.permissions`` 中。
        denied: 显式拉黑。命中即拒绝，优先级高于一切；装配阶段就不进快照。
        requires_confirmation: 需要用户当场确认才能执行（交互式，在 AgentLoop 层）。
        requires_approval: 需要一次性人工审批凭证才能执行（凭证校验，在 Runtime 闸门）。
        timeout_s: 单次执行的超时上限（秒）。
        max_retries: 瞬态故障的最大重试次数（不含首次执行）。
            为 None 时按 ``effect`` 派生（只读与幂等写 1 次，其余 0 次）；
            显式传值时以传入值为准，但非幂等工具仍然禁止 > 0。
        retry_backoff_s: 指数退避基数（秒）。
        dependencies: 前置依赖名，运行时闸门校验其健康状态。
        max_result_chars: 结果体积上限覆盖（字符）；None 表示沿用全局默认。
            显式传值必须 >= MIN_RESULT_CHARS（512）。
        result_overflow: 结果超限策略覆盖（truncate / reject）；None 沿用全局。
        redact_sensitive: 是否对结果做敏感信息脱敏；None 沿用全局开关。
        redact_fields: 额外需要脱敏的字段名（在默认敏感字段集合之上追加）。
        result_trust: 结果信任级别（trusted / untrusted）：外部数据固定 untrusted。
    """

    effect: Effect
    risk: Risk
    permission: str
    denied: bool = False
    requires_confirmation: bool = False
    requires_approval: bool = False
    timeout_s: float = 3.0
    max_retries: int | None = None
    retry_backoff_s: float = 0.5
    dependencies: tuple[str, ...] = ()
    # ---- 结果治理声明（功能点：按工具覆盖全局结果治理默认值）----
    max_result_chars: int | None = None
    result_overflow: ResultOverflow | None = None
    redact_sensitive: bool | None = None
    redact_fields: tuple[str, ...] = ()
    result_trust: ResultTrust = "trusted"

    @property
    def idempotent(self) -> bool:
        """失败后重放是否安全。只读副作用与幂等写副作用可重放。"""
        return self.effect in _EFFECT_IDEMPOTENT

    @property
    def retry_eligible(self) -> bool:
        """是否允许执行层做有限重试。"""
        return self.max_retries > 0 and self.idempotent

    @property
    def needs_approval(self) -> bool:
        """是否需要一次性人工审批凭证。

        审批门槛 = 显式声明 ∪ 高风险下限 ∪ 有副作用的副作用下限。
        """
        return (
            self.requires_approval
            or self.risk == "high"
            or self.effect in _EFFECT_SIDE_EFFECT
        )

    @property
    def needs_confirmation(self) -> bool:
        """是否需要用户当场确认。与审批凭证是两条独立通道。"""
        return self.requires_confirmation or self.effect in _EFFECT_IRREVERSIBLE

    @property
    def audit_level(self) -> str:
        """审计侧重级别。"""
        return self.risk

    @property
    def needs_lock(self) -> bool:
        """是否需要串行化执行（同一工具的并发调用要排队）。"""
        return self.effect in _EFFECT_SIDE_EFFECT

    def __post_init__(self) -> None:
        """校验策略自洽性，并把重试次数归一为具体数值。

        Raises:
            ValueError: 超时非正数、重试次数为负，或不可幂等的工具却允许自动重试。
        """
        if self.timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {self.timeout_s}")
        if self.max_retries is None:
            # 未声明时按副作用分类派生，派生表是唯一来源
            object.__setattr__(self, "max_retries", default_max_retries(self.effect))
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {self.max_retries}")
        if self.max_retries > 0 and not self.idempotent:
            raise ValueError(
                f"effect={self.effect} 不可幂等，禁止自动重试"
                f"（max_retries 必须为 0）"
            )
        # 结果治理声明校验（功能点：防止把体积上限配到连信封都放不下）
        if (
            self.max_result_chars is not None
            and self.max_result_chars < MIN_RESULT_CHARS
        ):
            raise ValueError(
                f"max_result_chars must be >= {MIN_RESULT_CHARS}, "
                f"got {self.max_result_chars}"
            )
        if self.result_overflow is not None and self.result_overflow not in (
            "truncate",
            "reject",
        ):
            raise ValueError(
                f"result_overflow must be 'truncate' or 'reject', "
                f"got {self.result_overflow!r}"
            )
