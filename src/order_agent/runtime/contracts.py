"""运行时数据契约与异常。

本模块只回答"长什么样"和"错成什么样"，不含任何执行逻辑：
- StrictModel 及其派生模型：工具入参/出参的结构约束
- ExecutionContext / ToolSchema：调用上下文与工具声明
- InputModel / Handler：协议（Protocol），供后续 registry 与 runtime 实现

约束：只依赖 pydantic 与标准库，不引入网络、LLM、MCP 相关逻辑。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from ..abort import AbortSignal


class StrictModel(BaseModel):
    """禁止额外字段的模型基类。

    所有数据契约都继承本类：出现未声明字段时直接报错，
    避免 LLM 多返回的字段被静默吞掉。
    """

    model_config = ConfigDict(extra="forbid")


# 重试作用域：这个错误该由谁、怎么重试
#
# - never：不可重试，直接拒绝并回填给模型或用户
# - same_args：同参重试，瞬时技术故障，由执行层做有限重试
# - new_args：必须换参数，由模型改参后重发
# - after_recovery：等状态恢复（依赖回连、限流窗口过去）后再试
RetryScope = Literal["never", "same_args", "new_args", "after_recovery"]


class EmptyInput(StrictModel):
    """无入参工具的空输入模型。"""


class UserLocationOutput(StrictModel):
    """用户位置。"""

    city: str
    area: str
    longitude: float
    latitude: float


class DrinkPreferenceOutput(StrictModel):
    """用户的饮品偏好。"""

    favorite_product: str
    cup_size: str
    temperature: Literal["热", "冰"]
    sweetness: str
    note: str | None = None


class McpToolOutput(StrictModel):
    """MCP 工具的统一返回结构。"""

    ok: Literal[True] = True
    data: Any = None


class ToolCall(StrictModel):
    """一次工具调用请求，对应 LLM 返回的 tool_call。"""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, Any]


class ToolError(StrictModel):
    """工具失败的结构化描述。

    Attributes:
        code: 机器可读的错误码。
        message: 面向用户/模型的可读描述。
        retry_scope: 重试作用域，决定这个错误该不该再试、谁来重试。
    """

    code: str
    message: str
    retry_scope: RetryScope = "never"

    @property
    def retryable(self) -> bool:
        """是否值得再试一次（派生，不存储）。"""
        return self.retry_scope != "never"


class ToolResultMessage(StrictModel):
    """工具执行结果，作为一条 message 回填给 LLM。"""

    tool_call_id: str
    tool_name: str
    content: str
    is_error: bool = False
    error: ToolError | None = None
    # 用 default_factory 保证每个实例拿到独立的 dict，而不是共享同一个可变对象
    details: dict[str, Any] = Field(default_factory=dict)


class ArgumentValidationError(ValueError):
    """工具入参不满足契约（类型不符、缺字段、含多余字段）。"""


class ToolBusinessError(Exception):
    """工具的业务失败，例如库存不足、门店已打烊。

    与技术性失败区分：这类错误通常需要把信息回填给模型，
    由模型决定下一步，而不是直接重试。

    Attributes:
        code: 机器可读的错误码。
        message: 面向用户/模型的可读描述。
        retry_scope: 重试作用域，默认不重试。
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retry_scope: RetryScope = "never",
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retry_scope = retry_scope

    @property
    def retryable(self) -> bool:
        """是否值得再试一次（派生，不存储）。"""
        return self.retry_scope != "never"


@dataclass(frozen=True)
class ExecutionContext:
    """一次执行链路的上下文。

    冻结为不可变对象，避免运行中被意外篡改（用户身份、权限、已授权调用）。

    Attributes:
        user_id: 会话用户标识。
        tenant_id: 会话租户标识。
        permissions: 本次授予的权限标识集合。
        approved_call_ids: 已获一次性人工审批凭证的调用 ID。
        confirmed_call_ids: 已获用户当场确认的调用 ID。
        trace_id: 会话/轮次追踪 ID，贯穿审批记录与审计日志。
        signal: 本轮中止信号；非空时 handler 可在检查点协作感知中止（见 order_agent.abort）。
    """

    user_id: str
    tenant_id: str
    permissions: frozenset[str]
    approved_call_ids: frozenset[str] = frozenset()
    confirmed_call_ids: frozenset[str] = frozenset()
    trace_id: str = ""
    signal: AbortSignal | None = None


@dataclass(frozen=True)
class ToolSchema:
    """工具声明，可转换为 LLM provider 的 function calling 格式。"""

    name: str
    description: str
    parameters: dict[str, Any]

    def to_provider_tool(self) -> dict[str, Any]:
        """转换为 OpenAI function calling 的 tools 元素。

        Returns:
            ``{"type": "function", "function": {...}}`` 形式的字典。
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@runtime_checkable
class InputModel(Protocol):
    """工具入参模型协议。

    pydantic 的 BaseModel（model_json_schema / model_validate 都是类方法）
    与远端 JSON Schema 包装出来的 JsonSchemaInput（实例方法）都能满足本协议，
    因此这里按实例方法声明，两种实现都兼容。
    """

    def model_json_schema(self) -> dict[str, Any]:
        """返回该模型的 JSON Schema。"""
        ...

    def model_validate(self, value: Any) -> "InputModel":
        """校验并返回模型实例。"""
        ...


@runtime_checkable
class Handler(Protocol):
    """工具处理函数协议。

    实现者可以是 async 函数，也可以是实现了 __call__ 的对象。
    """

    async def __call__(
        self,
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        """执行工具并返回结果映射。"""
        ...


@runtime_checkable
class BusinessPrecheck(Protocol):
    """工具业务预检查协议。

    在 RBAC 之后、审批/确认之前执行，只做判定，不产生副作用：
    - 返回 ``None`` 表示通过；
    - 抛 :class:`ToolBusinessError` 表示业务拒绝，保留其 code / message /
      retry_scope；
    - 抛其它异常、或返回非 ``None`` 值都按 fail-closed 处理。
    """

    async def __call__(
        self,
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> None:
        """校验业务前置条件，不通过时抛 ToolBusinessError。"""
        ...