"""MCP Server 配置：把 mcp.json 里的原始配置解析成 ServerSpec。

配置文件格式（兼容常见的 mcp.json 写法）::

    {
      "mcpServers": {
        "my-coffee": {
          "type": "streamable-http",
          "url": "${LUCKIN_MCP_URL}",
          "headers": {"Authorization": "Bearer ${LUCKIN_TOKEN}"},
          "enabled": false
        }
      }
    }

约束：
- 本模块只读文件、不连网；
- ``${VAR}`` 会用环境变量展开（.env 里的值即可直接引用），未定义时保留原样；
- 任何"看不懂"的配置都直接抛 RuntimeError，不做静默兜底；
- ``enabled`` 是 Server 级开关，缺省为启用；禁用后连接前就跳过，注册时也不会有它的工具。
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from dotenv import dotenv_values

# 允许的传输类型（归一化后）：三种写法都指向 Streamable HTTP
ALLOWED_TYPES: frozenset[str] = frozenset({"streamablehttp", "streamable-http", "http"})

# 已知 Server 的画像：工具名前缀 / 业务协议 / 依赖名 / 结果体积上限
_SERVER_PROFILES: dict[str, dict[str, Any]] = {
    "my-coffee": {
        "prefix": "coffee",
        "api": "luckin",
        "dependency": "luckin-mcp",
        "max_chars": 8000,
    },
    "mcd-mcp": {
        "prefix": "mcd",
        "api": "mcd",
        "dependency": "mcd-mcp",
        "max_chars": 8000,
    },
}

# 未知 Server 的安全默认：中性 api、专用依赖名、统一体积上限
_DEFAULT_API = "generic"
_DEFAULT_MAX_CHARS = 8000

# ${VAR} 占位符
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

# 工具名前缀只允许字母数字下划线
_PREFIX_SAFE = re.compile(r"[^0-9A-Za-z_]")


@dataclass(frozen=True)
class ServerSpec:
    """一个 MCP Server 的规范化配置。

    Attributes:
        name: Server 名（配置文件里的 key）。
        url: MCP 服务地址。
        headers: 连接时附带的请求头（通常放鉴权 token）。
        prefix: 该 Server 工具在 provider 侧的前缀，避免不同 Server 撞名。
        api: 业务协议族，决定返回结果里的业务码怎么判（luckin / mcd / generic）。
        dependency: 该 Server 对应的健康依赖名，运行时的依赖闸门认它。
        max_chars: 单次工具结果的字符上限，超出即判定结果过大。
        enabled: 是否启用；禁用后不连接、不注册，该 Server 的工具完全不存在。
    """

    name: str
    url: str
    headers: Mapping[str, str]
    prefix: str
    api: str
    dependency: str
    max_chars: int
    enabled: bool = True

    def __post_init__(self) -> None:
        # frozen dataclass 仍可在 __post_init__ 里用 object.__setattr__ 改写字段
        object.__setattr__(self, "headers", MappingProxyType(dict(self.headers)))


def _clean_prefix(name: str) -> str:
    """把 Server 名清洗成可用的工具名前缀。"""
    cleaned = _PREFIX_SAFE.sub("_", name.strip().lower()).strip("_")
    return cleaned or "mcp"


def _expand_env(text: str) -> str:
    """把 ``${VAR}`` 展开成环境变量值；没有定义时保留占位符原样。"""
    return _ENV_PATTERN.sub(
        lambda match: os.getenv(match.group(1), match.group(0)),
        text,
    )


def _normalize_type(raw: Any, server_name: str) -> str:
    """归一化并校验传输类型。"""
    value = str(raw or "").strip().lower()
    if value not in ALLOWED_TYPES:
        raise RuntimeError(
            f"MCP Server {server_name!r} 的 type={value!r} 不支持，"
            f"可用值：{' / '.join(sorted(ALLOWED_TYPES))}"
        )
    return value


def _parse_headers(raw: Any, server_name: str) -> dict[str, str]:
    """把 headers 规整成 ``{str: str}``。"""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise RuntimeError(f"MCP Server {server_name!r} 的 headers 必须是对象")
    headers: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise RuntimeError(f"MCP Server {server_name!r} 的 headers 键必须是字符串")
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise RuntimeError(
                f"MCP Server {server_name!r} 的 headers 值必须是字符串: {key!r}"
            )
        headers[key] = str(value)
    return headers


def _parse_enabled(raw: Any, server_name: str) -> bool:
    """解析 Server 的 enabled 开关。

    除了 JSON 布尔，也接受 "true"/"false"/"1"/"0" 这类字符串写法——
    直接用 ``bool(raw)`` 会把字符串 "false" 判成 True，让禁用悄悄失效。

    Args:
        raw: 配置里的原始值；None 表示没写这一项，按启用处理。
        server_name: Server 名，用于错误信息。

    Returns:
        是否启用。

    Raises:
        RuntimeError: 取值无法解释。
    """
    if raw is None:
        return True
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        value = raw.strip().lower()
        if value in {"false", "0", "no", "off"}:
            return False
        if value in {"true", "1", "yes", "on"}:
            return True
    raise RuntimeError(
        f"MCP Server {server_name!r} 的 enabled 取值不合法: {raw!r}"
    )


def _profile_for(server_name: str) -> dict[str, Any]:
    """取 Server 的画像；未知 Server 用安全默认。"""
    profile = _SERVER_PROFILES.get(server_name)
    if profile is not None:
        return dict(profile)
    return {
        "prefix": _clean_prefix(server_name),
        "api": _DEFAULT_API,
        "dependency": f"mcp-{server_name}",
        "max_chars": _DEFAULT_MAX_CHARS,
    }


def _build_spec(server_name: str, raw: Any) -> ServerSpec:
    """把单个 Server 的原始配置解析成 ServerSpec。"""
    if not isinstance(raw, Mapping):
        raise RuntimeError(f"MCP Server {server_name!r} 的配置必须是对象")

    # type 只做校验：三种写法都指向 Streamable HTTP 传输
    _normalize_type(raw.get("type"), server_name)

    url = raw.get("url")
    if not isinstance(url, str) or not url.strip():
        raise RuntimeError(f"MCP Server {server_name!r} 缺少合法的 url")

    headers = _parse_headers(raw.get("headers"), server_name)
    headers = {key: _expand_env(value) for key, value in headers.items()}

    profile = _profile_for(server_name)
    return ServerSpec(
        name=server_name,
        url=_expand_env(url.strip()),
        headers=headers,
        prefix=str(profile["prefix"]),
        api=str(profile["api"]),
        dependency=str(profile["dependency"]),
        max_chars=int(profile["max_chars"]),
        enabled=_parse_enabled(raw.get("enabled"), server_name),
    )


def load_server_specs(path: str | Path) -> tuple[ServerSpec, ...]:
    """读取 MCP 配置文件，返回规范化后的 ServerSpec 列表。

    Args:
        path: 配置文件路径（JSON）。

    Returns:
        每个 Server 一个 ServerSpec。

    Raises:
        RuntimeError: 文件不存在、文件为空、不是合法 JSON、
            缺少非空的 mcpServers 节点，或单个 Server 的配置不合法。
    """
    target = Path(path)
    if not target.is_file():
        raise RuntimeError(f"MCP 配置文件不存在: {target}")

    # utf-8-sig：兼容 Windows 下被编辑器写成带 BOM 的 JSON
    raw_text = target.read_text(encoding="utf-8-sig")
    if not raw_text.strip():
        raise RuntimeError(f"MCP 配置文件为空: {target}")

    try:
        document = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"MCP 配置文件不是合法 JSON: {target} ({exc})") from exc

    if not isinstance(document, Mapping):
        raise RuntimeError(f"MCP 配置文件根节点必须是对象: {target}")

    servers = document.get("mcpServers")
    if not servers or not isinstance(servers, Mapping):
        raise RuntimeError(f"MCP 配置文件缺少非空的 mcpServers 节点: {target}")

    specs: list[ServerSpec] = []
    for server_name, server_config in servers.items():
        name = str(server_name)
        if not name.strip():
            raise RuntimeError(f"MCP 配置文件里存在空的 Server 名: {target}")
        specs.append(_build_spec(name, server_config))
    return tuple(specs)


def parse_disabled_servers(raw: str | None) -> frozenset[str]:
    """把环境变量里的禁用名单解析成 Server 名集合。

    Args:
        raw: 逗号分隔的 Server 名；为空或 None 表示不禁用任何 Server。

    Returns:
        Server 名集合（统一转小写，便于大小写不敏感地匹配）。
    """
    if not raw:
        return frozenset()
    items = [item.strip().lower() for item in raw.split(",")]
    return frozenset(item for item in items if item)


def apply_disabled_servers(
    specs: Sequence[ServerSpec],
    disabled: frozenset[str],
) -> tuple[ServerSpec, ...]:
    """把环境变量里的禁用名单应用到 Server 配置上。

    环境变量只能"额外禁用"，不能反过来启用配置文件里已显式禁用的 Server。

    Args:
        specs: 原始 Server 配置。
        disabled: 被禁用的 Server 名（小写）。

    Returns:
        应用禁用名单后的 Server 配置；被禁用的 Server 标记为 enabled=False。
    """
    if not disabled:
        return tuple(specs)

    result: list[ServerSpec] = []
    for spec in specs:
        if spec.enabled and spec.name.strip().lower() in disabled:
            result.append(replace(spec, enabled=False))
        else:
            result.append(spec)
    return tuple(result)


def read_disabled_servers(path: str | Path | None) -> frozenset[str]:
    """从 .env 文件里读禁用名单。

    直接读文件而不是读 os.environ：load_dotenv 只写不删，
    用户把某一行从 .env 里删掉后，os.environ 里的旧值还留着，
    只读环境变量会读到过期数据。

    文件里写了这一项时以文件为准（哪怕是空值），
    这样把 MCP_DISABLED_SERVERS 置空就能重新启用；
    文件里没有这一项时才回退到进程的环境变量。

    Args:
        path: .env 文件路径；None 表示只读进程的环境变量。

    Returns:
        被禁用的 Server 名集合。
    """
    if path is not None:
        target = Path(path)
        if target.is_file():
            raw = dotenv_values(target).get("MCP_DISABLED_SERVERS")
            if raw is not None:
                return parse_disabled_servers(raw)
    return parse_disabled_servers(os.getenv("MCP_DISABLED_SERVERS"))


def parse_denied_tools(raw: str | None) -> frozenset[str]:
    """把环境变量里的工具黑名单解析成工具名集合。

    黑名单是"按工具名拉黑"：命中的工具仍然注册，
    但策略上标成不可调用，运行时的闸门会直接拦下。

    Args:
        raw: 逗号分隔的工具名；为空或 None 表示不拉黑任何工具。

    Returns:
        工具名集合（保持原样，匹配时再归一化）。
    """
    if not raw:
        return frozenset()
    items = [item.strip() for item in raw.split(",")]
    return frozenset(item for item in items if item)


def read_denied_tools(path: str | Path | None) -> frozenset[str]:
    """从 .env 文件里读工具黑名单。

    与禁用名单同口径：文件里写了这一项时以文件为准（哪怕是空值），
    文件里没有这一项时才回退到进程的环境变量。

    Args:
        path: .env 文件路径；None 表示只读进程的环境变量。

    Returns:
        被拉黑的工具名集合。
    """
    if path is not None:
        target = Path(path)
        if target.is_file():
            raw = dotenv_values(target).get("MCP_DENIED_TOOLS")
            if raw is not None:
                return parse_denied_tools(raw)
    return parse_denied_tools(os.getenv("MCP_DENIED_TOOLS"))