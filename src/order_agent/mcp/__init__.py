"""MCP 接入层：配置、连接、结果归一化、工具装配。

分层约定：
- config：读 mcp.json，产出 ServerSpec（只读文件，不连网）
- connection：连上 MCP Server，托管连接生命周期
- normalize：把各家的返回体压成统一结构
- handler：把远端调用包成内部 handler
- setup：把远端工具装配成注册表里的 ToolDefinition
"""

from .config import ServerSpec, load_server_specs
from .connection import (
    DEFAULT_CONFIG_PATH,
    connect_servers,
    load_mcp_tools,
)
from .handler import make_mcp_handler
from .normalize import normalize_mcp_result, provider_tool_name
from .setup import DiscoveredServer, JsonSchemaInput, build_registry

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "DiscoveredServer",
    "JsonSchemaInput",
    "ServerSpec",
    "build_registry",
    "connect_servers",
    "load_mcp_tools",
    "load_server_specs",
    "make_mcp_handler",
    "normalize_mcp_result",
    "provider_tool_name",
]