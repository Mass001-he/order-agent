"""MCP 工具装配：把远端工具清单变成注册表里的 ToolDefinition。

装配要做三件事：
- 给远端工具起一个 provider 侧能用的名字（带 Server 前缀，避免撞名）；
- 决定它需要什么权限、风险等级多少（查策略表，未知工具 fail-closed）；
- 把远端给的 JSON Schema 包成入参模型，让闸门 3 依然能拦住非法参数。
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jsonschema
from pydantic import ValidationError
from pydantic_core import PydanticCustomError

from ..runtime.contracts import McpToolOutput
from ..runtime.registry import ToolDefinition, ToolRegistry
from ..tools.local import LOCAL_DEPENDENCY
from .config import ServerSpec
from .handler import make_mcp_handler
from .normalize import provider_tool_name

logger = logging.getLogger(__name__)

# MCP 工具的默认超时（秒）：远端比本地慢得多
MCP_TIMEOUT_S = 20.0

# MCP 工具的默认版本
MCP_TOOL_VERSION = "1.0.0"

# 已知远端工具的策略表：远端工具名 -> (权限, 风险)
#
# 键写远端 Server 的**真实工具名**（瑞幸是 camelCase，麦当劳是 kebab-case），
# 查表时两边都会归一化（camelCase/kebab-case -> snake_case）再比较，
# 所以这里可以按各家的原生写法登记，读起来最贴近服务端文档。
_TOOL_POLICY: dict[str, dict[str, tuple[str, str]]] = {
    "luckin": {
        # 瑞幸真实工具名
        "queryShopList": ("coffee:read", "low"),
        "searchProductForMcp": ("coffee:read", "low"),
        "queryProductDetailInfo": ("coffee:read", "low"),
        "queryOrderDetailInfo": ("coffee:read", "low"),
        "previewOrder": ("coffee:order", "medium"),
        "createOrder": ("coffee:order", "high"),
        "cancelOrder": ("coffee:order", "high"),
        "switchProduct": ("coffee:order", "medium"),
        # 兼容按通用写法登记的工具名
        "query-menu": ("coffee:read", "low"),
        "query-store": ("coffee:read", "low"),
        "query-orders": ("coffee:read", "low"),
        "query-coupons": ("coffee:coupon", "low"),
        "create-order": ("coffee:order", "high"),
        "update-profile": ("coffee:profile:write", "high"),
    },
    "mcd": {
        # 麦当劳真实工具名
        "auto-bind-coupons": ("mcd:coupon", "medium"),
        "available-coupons": ("mcd:coupon", "low"),
        "calculate-price": ("mcd:read", "low"),
        "campaign-calendar": ("mcd:read", "low"),
        "cancel-order": ("mcd:order", "high"),
        "claim-survey-coupon": ("mcd:coupon", "medium"),
        "create-order": ("mcd:order", "high"),
        "delivery-create-address": ("mcd:profile:write", "high"),
        "delivery-query-addresses": ("mcd:read", "low"),
        "delivery-query-stores": ("mcd:read", "low"),
        "draw-lottery": ("mcd:coupon", "medium"),
        "list-nutrition-foods": ("mcd:read", "low"),
        "list-survey-coupons": ("mcd:coupon", "low"),
        "mall-create-order": ("mcd:order", "high"),
        "mall-gift-products": ("mcd:read", "low"),
        "mall-order-detail": ("mcd:read", "low"),
        "mall-order-list": ("mcd:read", "low"),
        "mall-product-detail": ("mcd:read", "low"),
        "now-time-info": ("mcd:read", "low"),
        "order-list": ("mcd:read", "low"),
        "party-order-create": ("mcd:order", "high"),
        "query-csat-survey": ("mcd:read", "low"),
        "query-lottery-info": ("mcd:read", "low"),
        "query-mall-products": ("mcd:read", "low"),
        "query-meal-assistance": ("mcd:read", "low"),
        "query-meal-detail": ("mcd:read", "low"),
        "query-meals": ("mcd:read", "low"),
        "query-my-account": ("mcd:read", "low"),
        "query-my-coupons": ("mcd:coupon", "low"),
        "query-my-prizes": ("mcd:read", "low"),
        "query-nearby-stores": ("mcd:read", "low"),
        "query-order": ("mcd:read", "low"),
        "query-party-city": ("mcd:read", "low"),
        "query-party-store": ("mcd:read", "low"),
        "query-party-store-date": ("mcd:read", "low"),
        "query-party-store-session": ("mcd:read", "low"),
        "query-promotions": ("mcd:coupon", "low"),
        "query-store-coupons": ("mcd:coupon", "low"),
        "query-survey-coupon": ("mcd:coupon", "low"),
        "submit-csat-survey": ("mcd:profile:write", "medium"),
        # 兼容按通用写法登记的工具名
        "query-orders": ("mcd:read", "low"),
        "query-coupons": ("mcd:coupon", "low"),
        "update-profile": ("mcd:profile:write", "high"),
    },
}

# 权限词汇表：业务协议族 -> 动作 -> 权限标识
_PERMISSION_VOCAB: dict[str, dict[str, str]] = {
    "luckin": {
        "read": "coffee:read",
        "order": "coffee:order",
        "coupon": "coffee:coupon",
        "profile_write": "coffee:profile:write",
    },
    "mcd": {
        "read": "mcd:read",
        "order": "mcd:order",
        "coupon": "mcd:coupon",
        "profile_write": "mcd:profile:write",
    },
}

# 动作 -> 风险等级
_ACTION_RISK: dict[str, str] = {
    "read": "low",
    "coupon": "low",
    "order": "high",
    "profile_write": "high",
    "unknown": "high",
}

# 读动作的开头词
_READ_HEADS = frozenset(
    {"query", "get", "list", "search", "fetch", "read", "find", "show", "view", "describe"}
)
# 写动作的开头词
_WRITE_HEADS = frozenset(
    {
        "create",
        "submit",
        "pay",
        "checkout",
        "update",
        "set",
        "bind",
        "edit",
        "add",
        "delete",
        "remove",
        "cancel",
        "switch",
        "draw",
    }
)
# 只读动作里可能出现的名词
_READ_NOUNS = frozenset(
    {"menu", "meal", "product", "item", "store", "campaign", "price", "calendar", "list", "order"}
)
# 下单意图关键词
_ORDER_HINTS = ("order", "checkout", "pay", "purchase", "下单", "支付")
# 优惠券意图关键词
_COUPON_HINTS = ("coupon", "voucher", "promotion", "discount", "券", "优惠")
# 用户资料意图关键词
_PROFILE_HINTS = ("profile", "member", "user", "会员")

_TOKEN_SPLIT = re.compile(r"[^0-9a-z]+")

# camelCase 的词边界：queryShopList -> query_Shop_List
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def _normalize_tool_name(name: str) -> str:
    """把工具名归一化成可比较的形式。

    camelCase 与 kebab-case 统一成 snake_case 并转小写，
    这样 "queryShopList"、"query-shop-list"、"query_shop_list" 视为同一个工具名。

    Args:
        name: 远端工具名。

    Returns:
        归一化后的 snake_case 名字。
    """
    spaced = _CAMEL_BOUNDARY.sub("_", name.strip())
    return _TOKEN_SPLIT.sub("_", spaced.lower()).strip("_")


class JsonSchemaInput:
    """用远端 JSON Schema 表达的入参模型。

    远端 schema 是运行时才有的，没法生成 pydantic 模型，
    这里退化成"按 schema 校验、原样返回"的薄封装：
    校验失败时抛 pydantic 的 ValidationError，闸门 3 就能统一处理。
    """

    def __init__(self, name: str, schema: Mapping[str, Any] | None = None) -> None:
        """初始化入参模型。

        Args:
            name: 工具名，用于错误信息。
            schema: 远端给的 JSON Schema。
        """
        self.name = name
        self.schema: dict[str, Any] = dict(schema or {})
        self._value: dict[str, Any] = {}

    def model_json_schema(self) -> dict[str, Any]:
        """返回远端给的 JSON Schema。"""
        return dict(self.schema)

    def model_validate(self, value: Any) -> "JsonSchemaInput":
        """按远端 schema 校验入参。

        Args:
            value: LLM 给出的入参。

        Returns:
            校验通过后的入参模型（本身）。

        Raises:
            ValidationError: 入参不是对象，或不满足远端 schema。
        """
        if not isinstance(value, Mapping):
            raise ValidationError.from_exception_data(
                self.name,
                [{"type": "dict_type", "loc": (), "input": value}],
            )

        payload = dict(value)
        if self.schema:
            try:
                jsonschema.validate(payload, self.schema)
            except jsonschema.SchemaError:
                # 远端 schema 本身有问题，不该由我们的入参背锅
                logger.warning("远端 schema 非法，跳过本地校验: tool=%s", self.name)
            except jsonschema.ValidationError as exc:
                raise ValidationError.from_exception_data(
                    self.name,
                    [
                        {
                            "type": PydanticCustomError(
                                "json_schema",
                                "远端 schema 校验失败: {error}",
                                {"error": exc.message},
                            ),
                            "loc": ("arguments",),
                            "input": payload,
                        }
                    ],
                ) from exc

        validated = JsonSchemaInput(self.name, self.schema)
        validated._value = payload
        return validated

    def model_dump(self) -> dict[str, Any]:
        """返回校验通过的入参。"""
        return dict(self._value)


@dataclass(frozen=True)
class DiscoveredServer:
    """一个已连接的 MCP Server。

    Attributes:
        spec: Server 配置。
        client: MCP 会话客户端。
        tools: 远端工具清单。
    """

    spec: ServerSpec
    client: Any
    tools: tuple[Any, ...] = ()


def _as_discovered(item: DiscoveredServer | tuple[Any, ...]) -> DiscoveredServer:
    """把 (spec, client, tools) 元组统一成 DiscoveredServer。"""
    if isinstance(item, DiscoveredServer):
        return item
    spec, client, tools = item
    return DiscoveredServer(spec=spec, client=client, tools=tuple(tools or ()))


def _classify(name: str) -> str:
    """判断远端工具属于哪类动作。

    工具名先归一化（camelCase / kebab-case -> snake_case）再拆词，
    否则 "queryShopList" 会因为拆不出 "query" 而落到 unknown。

    Returns:
        read / order / coupon / profile_write / unknown。
    """
    tokens = [token for token in _normalize_tool_name(name).split("_") if token]
    if not tokens:
        return "unknown"

    head = tokens[0]
    joined = "_".join(tokens)
    is_write = head in _WRITE_HEADS
    is_read = head in _READ_HEADS

    if is_write and any(hint in joined for hint in _PROFILE_HINTS):
        return "profile_write"
    if any(hint in joined for hint in _COUPON_HINTS):
        return "coupon"
    if is_read:
        return "read"
    if is_write or any(hint in joined for hint in _ORDER_HINTS):
        return "order"
    if any(token in _READ_NOUNS for token in tokens):
        return "read"
    return "unknown"


def _vocab_for(spec: ServerSpec) -> dict[str, str]:
    """取该 Server 家族的权限词汇表。"""
    vocab = _PERMISSION_VOCAB.get(spec.api)
    if vocab is not None:
        return vocab
    return {
        "read": f"{spec.prefix}:read",
        "order": f"{spec.prefix}:order",
        "coupon": f"{spec.prefix}:coupon",
        "profile_write": f"{spec.prefix}:profile:write",
    }


def _policy_for(spec: ServerSpec, remote_name: str) -> tuple[str, str]:
    """查策略表决定 (权限, 风险)。

    已知工具直接查表（表里的键与远端工具名都会归一化后再比较）；
    查不到就按名字推断动作；推断不出来（unknown）则 fail-closed：
    默认没有权限 + 高风险。
    """
    table = _TOOL_POLICY.get(spec.api, {})
    target = _normalize_tool_name(remote_name)
    for name, policy in table.items():
        if _normalize_tool_name(name) == target:
            return policy

    action = _classify(remote_name)
    if action == "unknown":
        logger.warning(
            "mcp_tool_policy_unknown server=%s tool=%s -> fail-closed",
            spec.name,
            remote_name,
        )
        return f"{spec.prefix}:unknown", "high"

    permission = _vocab_for(spec).get(action, f"{spec.prefix}:read")
    return permission, _ACTION_RISK.get(action, "high")


def _remote_schema(remote: Any) -> dict[str, Any]:
    """取远端工具的入参 schema（兼容两种字段命名）。"""
    schema = getattr(remote, "input_schema", None)
    if schema is None:
        schema = getattr(remote, "inputSchema", None)
    return dict(schema or {})


def build_registry(
    discovered: Sequence[DiscoveredServer | tuple[Any, ...]],
) -> tuple[ToolRegistry, dict[str, str], set[str]]:
    """把已连接的 MCP Server 装配成工具注册表。

    Args:
        discovered: 已连接的服务列表，每项是 DiscoveredServer
            或 (spec, client, tools) 元组。

    Returns:
        (注册表, 路由表, 健康依赖集合)。
        路由表是 工具名 -> 版本；健康依赖集合含本地画像库与各 Server 的依赖名。

    Raises:
        ValueError: 出现重复的 (工具名, 版本)。
    """
    registry = ToolRegistry()
    routes: dict[str, str] = {}
    healthy_dependencies: set[str] = {LOCAL_DEPENDENCY}

    for item in discovered:
        server = _as_discovered(item)
        spec = server.spec
        if not spec.enabled:
            # 被禁用的 Server：连接层已跳过，这里再兜一次，保证它不进注册表
            logger.info("mcp_registry_skip_disabled server=%s", spec.name)
            continue
        healthy_dependencies.add(spec.dependency)

        for remote in server.tools:
            remote_name = str(getattr(remote, "name", "") or "")
            if not remote_name:
                logger.warning("跳过没有名字的远端工具: server=%s", spec.name)
                continue

            name = provider_tool_name(spec.prefix, remote_name)
            permission, risk = _policy_for(spec, remote_name)

            tool = ToolDefinition(
                name=name,
                version=MCP_TOOL_VERSION,
                description=str(getattr(remote, "description", "") or ""),
                input_model=JsonSchemaInput(name, _remote_schema(remote)),
                output_model=McpToolOutput,
                handler=make_mcp_handler(server.client, spec, remote_name),
                permission=permission,
                risk=risk,  # type: ignore[arg-type]
                timeout_s=MCP_TIMEOUT_S,
                dependencies=(spec.dependency,),
                source="mcp",
                server=spec.name,
            )
            registry.register(tool)
            routes[name] = tool.version

    logger.info(
        "mcp_registry_built tools=%d servers=%d",
        len(routes),
        len(healthy_dependencies) - 1,
    )
    return registry, routes, healthy_dependencies