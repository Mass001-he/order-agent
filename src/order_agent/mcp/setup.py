"""MCP 工具装配：把远端工具清单变成注册表里的 ToolDefinition。

装配要做三件事：
- 给远端工具起一个 provider 侧能用的名字（带 Server 前缀，避免撞名）；
- 决定它需要什么权限、风险等级多少（查策略表，未知工具 fail-closed）；
- 把远端给的 JSON Schema 包成入参模型，让闸门 4 依然能拦住非法参数。
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import jsonschema
from pydantic import ValidationError
from pydantic_core import PydanticCustomError

from ..runtime.contracts import McpToolOutput
from ..runtime.policy import Effect, Risk, ToolPolicy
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


class _RemotePolicy(NamedTuple):
    """远端工具的策略声明。

    Attributes:
        permission: 该工具需要的权限标识。
        risk: 风险等级，决定审计级别与"是否必须走审批通道"。
        effect: 副作用分类；幂等性、能否自动重试、是否需要用户确认都从它派生。
        requires_confirmation: 是否强制要求用户当场确认（不可逆操作）。
    """

    permission: str
    risk: Risk
    effect: Effect
    requires_confirmation: bool = False


# 已知远端工具的策略表：远端工具名 -> 策略声明
#
# 键写远端 Server 的**真实工具名**（瑞幸是 camelCase，麦当劳是 kebab-case），
# 查表时两边都会归一化（camelCase/kebab-case -> snake_case）再比较，
# 所以这里可以按各家的原生写法登记，读起来最贴近服务端文档。
#
# effect 是副作用分类，幂等性与"能不能自动重试"都由它派生，
# 这里不要再单独写 idempotent —— 两处写迟早打架。
_TOOL_POLICY: dict[str, dict[str, _RemotePolicy]] = {
    "luckin": {
        # 瑞幸真实工具名
        "queryShopList": _RemotePolicy("coffee:read", "low", "read"),
        "searchProductForMcp": _RemotePolicy("coffee:read", "low", "read"),
        "queryProductDetailInfo": _RemotePolicy("coffee:read", "low", "read"),
        "queryOrderDetailInfo": _RemotePolicy("coffee:read", "low", "read"),
        "previewOrder": _RemotePolicy("coffee:order", "medium", "idempotent_write"),
        "createOrder": _RemotePolicy("coffee:order", "high", "commit"),
        "cancelOrder": _RemotePolicy("coffee:order", "high", "write"),
        "switchProduct": _RemotePolicy("coffee:order", "medium", "write"),
        # 兼容按通用写法登记的工具名
        "query-menu": _RemotePolicy("coffee:read", "low", "read"),
        "query-store": _RemotePolicy("coffee:read", "low", "read"),
        "query-orders": _RemotePolicy("coffee:read", "low", "read"),
        "query-coupons": _RemotePolicy("coffee:coupon", "low", "read"),
        "create-order": _RemotePolicy("coffee:order", "high", "commit"),
        "update-profile": _RemotePolicy(
            "coffee:profile:write", "high", "idempotent_write"
        ),
    },
    "mcd": {
        # 麦当劳真实工具名
        "auto-bind-coupons": _RemotePolicy("mcd:coupon", "medium", "write"),
        "available-coupons": _RemotePolicy("mcd:coupon", "low", "read"),
        "calculate-price": _RemotePolicy("mcd:read", "low", "read"),
        "campaign-calendar": _RemotePolicy("mcd:read", "low", "read"),
        "cancel-order": _RemotePolicy("mcd:order", "high", "write"),
        "claim-survey-coupon": _RemotePolicy("mcd:coupon", "medium", "write"),
        "create-order": _RemotePolicy("mcd:order", "high", "commit"),
        "delivery-create-address": _RemotePolicy(
            "mcd:profile:write", "high", "write"
        ),
        "delivery-query-addresses": _RemotePolicy("mcd:read", "low", "read"),
        "delivery-query-stores": _RemotePolicy("mcd:read", "low", "read"),
        "draw-lottery": _RemotePolicy("mcd:coupon", "medium", "write"),
        "list-nutrition-foods": _RemotePolicy("mcd:read", "low", "read"),
        "list-survey-coupons": _RemotePolicy("mcd:coupon", "low", "read"),
        "mall-create-order": _RemotePolicy("mcd:order", "high", "commit"),
        "mall-gift-products": _RemotePolicy("mcd:read", "low", "read"),
        "mall-order-detail": _RemotePolicy("mcd:read", "low", "read"),
        "mall-order-list": _RemotePolicy("mcd:read", "low", "read"),
        "mall-product-detail": _RemotePolicy("mcd:read", "low", "read"),
        "now-time-info": _RemotePolicy("mcd:read", "low", "read"),
        "order-list": _RemotePolicy("mcd:read", "low", "read"),
        "party-order-create": _RemotePolicy("mcd:order", "high", "commit"),
        "query-csat-survey": _RemotePolicy("mcd:read", "low", "read"),
        "query-lottery-info": _RemotePolicy("mcd:read", "low", "read"),
        "query-mall-products": _RemotePolicy("mcd:read", "low", "read"),
        "query-meal-assistance": _RemotePolicy("mcd:read", "low", "read"),
        "query-meal-detail": _RemotePolicy("mcd:read", "low", "read"),
        "query-meals": _RemotePolicy("mcd:read", "low", "read"),
        "query-my-account": _RemotePolicy("mcd:read", "low", "read"),
        "query-my-coupons": _RemotePolicy("mcd:coupon", "low", "read"),
        "query-my-prizes": _RemotePolicy("mcd:read", "low", "read"),
        "query-nearby-stores": _RemotePolicy("mcd:read", "low", "read"),
        "query-order": _RemotePolicy("mcd:read", "low", "read"),
        "query-party-city": _RemotePolicy("mcd:read", "low", "read"),
        "query-party-store": _RemotePolicy("mcd:read", "low", "read"),
        "query-party-store-date": _RemotePolicy("mcd:read", "low", "read"),
        "query-party-store-session": _RemotePolicy("mcd:read", "low", "read"),
        "query-promotions": _RemotePolicy("mcd:coupon", "low", "read"),
        "query-store-coupons": _RemotePolicy("mcd:coupon", "low", "read"),
        "query-survey-coupon": _RemotePolicy("mcd:coupon", "low", "read"),
        "submit-csat-survey": _RemotePolicy("mcd:profile:write", "medium", "write"),
        # 兼容按通用写法登记的工具名
        "query-orders": _RemotePolicy("mcd:read", "low", "read"),
        "query-coupons": _RemotePolicy("mcd:coupon", "low", "read"),
        "update-profile": _RemotePolicy(
            "mcd:profile:write", "high", "idempotent_write"
        ),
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

# 动作 -> (风险等级, 副作用分类, 是否强制用户确认)
# 只用于"策略表里没有、靠名字推断"的动作；表里登记过的工具一律以表为准。
_ACTION_DEFAULTS: dict[str, tuple[Risk, Effect, bool]] = {
    "read": ("low", "read", False),
    "coupon": ("medium", "write", False),
    "order": ("high", "commit", True),
    "profile_write": ("high", "write", False),
    "unknown": ("high", "unknown", True),
}

# 副作用分类 -> 允许的自动重试次数
# 只读与幂等写允许同参重试一次；写与提交类一律 0（重放会重复下单）。
_MAX_RETRIES_BY_EFFECT: dict[Effect, int] = {
    "read": 1,
    "idempotent_write": 1,
    "write": 0,
    "commit": 0,
    "unknown": 0,
}

# 覆盖写（同样的参数重复执行结果一致）的开头词
_COVER_WRITE_HEADS = frozenset({"update", "edit", "set", "modify", "change"})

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


def normalize_tool_name(name: str) -> str:
    """把工具名归一化成可比较的形式（对外可用）。

    策略表查表、黑名单匹配都用它，保证 "createOrder"、"create-order"、
    "create_order" 指的是同一个工具。

    Args:
        name: 工具名。

    Returns:
        归一化后的 snake_case 名字。
    """
    return _normalize_tool_name(name)


class JsonSchemaInput:
    """用远端 JSON Schema 表达的入参模型。

    远端 schema 是运行时才有的，没法生成 pydantic 模型，
    这里退化成"按 schema 校验、原样返回"的薄封装：
    校验失败时抛 pydantic 的 ValidationError，闸门 4 就能统一处理。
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


def _is_cover_write(name: str) -> bool:
    """判断是不是"覆盖写"（同样的参数重复执行，结果一致）。

    Args:
        name: 远端工具名。

    Returns:
        True 表示这个写操作是覆盖式的，可以当作幂等写处理。
    """
    tokens = [token for token in _normalize_tool_name(name).split("_") if token]
    return bool(tokens) and tokens[0] in _COVER_WRITE_HEADS


def _policy_for(spec: ServerSpec, remote_name: str) -> _RemotePolicy:
    """查策略表决定远端工具的治理策略。

    已知工具直接查表（表里的键与远端工具名都会归一化后再比较）；
    查不到就按名字推断动作；推断不出来（unknown）则 fail-closed：
    默认没有权限 + 高风险 + 不可判定的副作用分类。

    Args:
        spec: Server 配置。
        remote_name: 远端工具的真实名字。

    Returns:
        远端工具的策略声明。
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
        return _RemotePolicy(f"{spec.prefix}:unknown", "high", "unknown", True)

    risk, effect, requires_confirmation = _ACTION_DEFAULTS.get(
        action, ("high", "unknown", True)
    )
    if action == "profile_write":
        # 覆盖写是幂等的（同样的参数写两次结果一样），新建不是
        effect = "idempotent_write" if _is_cover_write(remote_name) else "write"
        requires_confirmation = False
    permission = _vocab_for(spec).get(action, f"{spec.prefix}:read")
    return _RemotePolicy(permission, risk, effect, requires_confirmation)


def _is_denied(remote_name: str, denied_tools: frozenset[str]) -> bool:
    """判断远端工具是否在黑名单里。

    黑名单按工具名匹配（大小写与命名风格不敏感），
    这样 ``createOrder``、``create-order``、``create_order`` 拉黑的是同一个。

    Args:
        remote_name: 远端工具的真实名字。
        denied_tools: 被拉黑的工具名集合。

    Returns:
        True 表示这个工具被策略拉黑。
    """
    if not denied_tools:
        return False
    target = _normalize_tool_name(remote_name)
    return any(_normalize_tool_name(item) == target for item in denied_tools)


def _remote_schema(remote: Any) -> dict[str, Any]:
    """取远端工具的入参 schema（兼容两种字段命名）。"""
    schema = getattr(remote, "input_schema", None)
    if schema is None:
        schema = getattr(remote, "inputSchema", None)
    return dict(schema or {})


def build_registry(
    discovered: Sequence[DiscoveredServer | tuple[Any, ...]],
    denied_tools: frozenset[str] = frozenset(),
) -> tuple[ToolRegistry, dict[str, str], set[str]]:
    """把已连接的 MCP Server 装配成工具注册表。

    Args:
        discovered: 已连接的服务列表，每项是 DiscoveredServer
            或 (spec, client, tools) 元组。
        denied_tools: 被策略拉黑的远端工具名；命中的工具仍会注册，
            但策略上标成不可调用（闸门 2 会拦下）。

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
            remote_policy = _policy_for(spec, remote_name)

            policy = ToolPolicy(
                effect=remote_policy.effect,
                risk=remote_policy.risk,
                permission=remote_policy.permission,
                denied=_is_denied(remote_name, denied_tools),
                requires_confirmation=remote_policy.requires_confirmation,
                timeout_s=MCP_TIMEOUT_S,
                max_retries=_MAX_RETRIES_BY_EFFECT[remote_policy.effect],
                dependencies=(spec.dependency,),
            )

            tool = ToolDefinition(
                name=name,
                version=MCP_TOOL_VERSION,
                description=str(getattr(remote, "description", "") or ""),
                input_model=JsonSchemaInput(name, _remote_schema(remote)),
                output_model=McpToolOutput,
                handler=make_mcp_handler(server.client, spec, remote_name),
                policy=policy,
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