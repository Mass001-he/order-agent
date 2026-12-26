"""工具注册与发现。

本模块只做两件事：
- ToolDefinition：一个工具的完整声明（入参/出参模型、处理器、权限与风险）
- ToolRegistry：按 (name, version) 去重注册，并按 routes + enabled 生成只读快照
- ToolSnapshot：一次执行可见的工具集合，可转成 provider 的 tools 参数

约束：source 字段只用于日志分类，本模块不按 source 做任何分支。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

from pydantic import BaseModel

from .contracts import BusinessPrecheck, Handler, InputModel, ToolSchema
from .policy import ToolPolicy


@dataclass(frozen=True)
class ToolDefinition:
    """一个工具的完整定义。

    Attributes:
        name: 工具名，唯一标识的一半。
        version: 工具版本，与 name 共同构成注册键。
        description: 给 LLM 看的功能描述。
        input_model: 入参模型，提供 model_json_schema() / model_validate()；
            可以是 pydantic 模型类，也可以是远端 schema 的包装实例。
        output_model: 出参模型类，用于校验处理器的返回值。
        handler: 处理器，async (params, context) -> Mapping。
        policy: 治理策略：权限、风险、审批、超时、重试与前置依赖。
        source: 工具来源，仅用于日志分类。
        server: 所属 MCP Server 名；本地工具为 None。
            运行时按 Server 整台禁用时，靠它把工具归到对应的 Server。
        precheck: 业务预检查；非空时 runtime 必须在 RBAC 之后、审批之前
            执行且验证通过，否则拒绝调用。None 表示该工具没有业务预检查。
        terminal: 是否为终止（完成宣告）工具。terminal 工具成功执行即
            显式宣告任务完成：只有整批工具结果全部为成功执行的 terminal
            工具时，loop 内核才终止并以最后一条的完成声明收束本轮。
    """

    name: str
    version: str
    description: str
    input_model: InputModel | type[InputModel]
    output_model: type[BaseModel]
    handler: Handler
    policy: ToolPolicy
    source: Literal["local", "mcp"] = "local"
    server: str | None = None
    precheck: BusinessPrecheck | None = None
    terminal: bool = False

    def schema(self) -> ToolSchema:
        """生成给 LLM provider 使用的工具声明。

        Returns:
            以入参模型的 JSON Schema 作为 parameters 的 ToolSchema。
        """
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters=self.input_model.model_json_schema(),
        )


@dataclass(frozen=True)
class ToolSnapshot:
    """一次执行可见的工具集合（只读）。

    Attributes:
        tools: 工具名 -> 工具定义，内部用 MappingProxyType 包住，不可修改。
    """

    tools: Mapping[str, ToolDefinition]

    def __post_init__(self) -> None:
        # frozen dataclass 仍可在 __post_init__ 里用 object.__setattr__ 改写字段
        object.__setattr__(self, "tools", MappingProxyType(dict(self.tools)))

    def provider_tools(self) -> list[dict[str, Any]]:
        """转换为 OpenAI function calling 的 tools 参数。

        Returns:
            ``[{"type": "function", "function": {...}}, ...]`` 形式的列表。
        """
        return [tool.schema().to_provider_tool() for tool in self.tools.values()]


class ToolRegistry:
    """工具注册表：按 (name, version) 去重注册，并产出只读快照。"""

    def __init__(self) -> None:
        self._tools: dict[tuple[str, str], ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        """注册一个工具。

        Args:
            tool: 工具定义。

        Raises:
            ValueError: name / version 为空、timeout_s 非正数，
                或 (name, version) 已注册过。
        """
        if not tool.name.strip():
            raise ValueError("tool name must not be empty")
        if not tool.version.strip():
            raise ValueError("tool version must not be empty")

        key = (tool.name, tool.version)
        if key in self._tools:
            raise ValueError(f"duplicate tool: {tool.name}@{tool.version}")

        self._tools[key] = tool

    def get(self, name: str, version: str) -> ToolDefinition:
        """按 name + version 取工具。

        Raises:
            KeyError: 工具未注册。
        """
        key = (name, version)
        if key not in self._tools:
            raise KeyError(f"tool not registered: {name}@{version}")
        return self._tools[key]

    def snapshot(
        self,
        routes: Mapping[str, str],
        enabled: Mapping[str, bool],
    ) -> ToolSnapshot:
        """按路由与开关生成工具快照。

        Args:
            routes: 工具名 -> 版本，决定本次暴露哪些版本。
            enabled: 工具名 -> 是否启用，未列出的工具视为未启用。

        Returns:
            只读的 ToolSnapshot。

        Raises:
            KeyError: routes 中启用的工具没有注册过。
        """
        selected: dict[str, ToolDefinition] = {}
        for name, version in routes.items():
            if not enabled.get(name, False):
                continue
            selected[name] = self.get(name, version)
        return ToolSnapshot(tools=selected)