"""运行中禁用 MCP Server 的测试。

验证"启动后改 .env 里的 MCP_DISABLED_SERVERS"能在会话中途生效：
工具从模型可见范围里消失，运行时开关同步关掉，已有连接不重连。
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from mcp.types import Tool

from order_agent.agent.loop import AgentLoop
from order_agent.agent.options import AgentLoopOptions
from order_agent.llm.contracts import (
    ChatDelta,
    ChatResponse,
    ChatStreamEnd,
    Message,
    StreamEvent,
)
from order_agent.mcp.config import ServerSpec, read_disabled_servers
from order_agent.mcp.setup import DiscoveredServer
from order_agent.runtime.contracts import ToolCall
from order_agent.toolchain import ToolchainOptions, build_toolchain


class FakeClient:
    """假的 MCP 客户端；本组用例不会真的调到远端。"""

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        raise NotImplementedError


def make_spec(name: str, prefix: str, api: str, dependency: str) -> ServerSpec:
    """构造测试用的 ServerSpec。"""
    return ServerSpec(
        name=name,
        url="https://example.test/mcp",
        headers={},
        prefix=prefix,
        api=api,
        dependency=dependency,
        max_chars=8000,
    )


def make_remote_tool(name: str) -> Tool:
    """构造远端工具描述。"""
    return Tool(
        name=name,
        description="远端工具",
        input_schema={"type": "object", "properties": {}},
    )


def write_env(path: Path, disabled: str, bump: float = 0.0) -> None:
    """写入 .env；bump 用于强制改变修改时间，避免同秒写入被当成没变。"""
    path.write_text(f"MCP_DISABLED_SERVERS={disabled}\n", encoding="utf-8")
    if bump:
        stat = path.stat()
        os.utime(path, (stat.st_atime + bump, stat.st_mtime + bump))


def build_chain(env_path: Path):
    """装配一条含瑞幸与麦当劳两个 Server 的工具链。"""
    discovered = [
        DiscoveredServer(
            spec=make_spec("my-coffee", "coffee", "luckin", "luckin-mcp"),
            client=FakeClient(),
            tools=(make_remote_tool("queryShopList"),),
        ),
        DiscoveredServer(
            spec=make_spec("mcd-mcp", "mcd", "mcd", "mcd-mcp"),
            client=FakeClient(),
            tools=(make_remote_tool("query-meals"),),
        ),
    ]
    return build_toolchain(
        discovered,
        options=ToolchainOptions(env_path=env_path),
    )


# ---------------------------------------------------------------- 读文件


def test_read_disabled_servers_reads_env_file(tmp_path: Path) -> None:
    """从 .env 文件里读出禁用名单。"""
    path = tmp_path / ".env"
    write_env(path, "mcd-mcp, my-coffee")

    assert read_disabled_servers(path) == frozenset({"mcd-mcp", "my-coffee"})


def test_read_disabled_servers_prefers_file_over_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """文件里有这一项时以文件为准，哪怕文件里是空值。"""
    monkeypatch.setenv("MCP_DISABLED_SERVERS", "my-coffee")
    path = tmp_path / ".env"
    write_env(path, "")

    assert read_disabled_servers(path) == frozenset()


def test_read_disabled_servers_falls_back_to_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """文件里没有这一项时才回退到进程的环境变量。"""
    monkeypatch.setenv("MCP_DISABLED_SERVERS", "mcd-mcp")
    path = tmp_path / ".env"
    path.write_text("LLM_PROVIDER=deepseek\n", encoding="utf-8")

    assert read_disabled_servers(path) == frozenset({"mcd-mcp"})


def test_read_disabled_servers_handles_missing_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """文件不存在时回退到环境变量，不报错。"""
    monkeypatch.delenv("MCP_DISABLED_SERVERS", raising=False)

    assert read_disabled_servers(tmp_path / "nope.env") == frozenset()


# ---------------------------------------------------------------- 运行时刷新


def test_refresh_removes_disabled_server_tools(tmp_path: Path) -> None:
    """改 .env 禁用 mcd 后，它的工具从快照里消失。"""
    env_path = tmp_path / ".env"
    write_env(env_path, "")
    chain = build_chain(env_path)
    assert "mcd_query_meals" in chain.tool_names

    write_env(env_path, "mcd-mcp", bump=10)
    snapshot = chain.refresh()

    assert "mcd_query_meals" not in snapshot.tools
    assert "mcd_query_meals" not in chain.tool_names
    assert "coffee_queryShopList" in chain.tool_names


def test_refresh_restores_tools_when_server_reenabled(tmp_path: Path) -> None:
    """把禁用名单清空后，工具重新回到快照里。"""
    env_path = tmp_path / ".env"
    write_env(env_path, "mcd-mcp")
    chain = build_chain(env_path)

    # 先禁用
    chain.refresh()
    assert "mcd_query_meals" not in chain.tool_names

    # 再解除
    write_env(env_path, "", bump=10)
    snapshot = chain.refresh()

    assert "mcd_query_meals" in snapshot.tools
    assert "mcd_query_meals" in chain.tool_names


def test_refresh_keeps_local_tools_untouched(tmp_path: Path) -> None:
    """禁用 MCP Server 不影响本地工具。"""
    env_path = tmp_path / ".env"
    write_env(env_path, "")
    chain = build_chain(env_path)

    write_env(env_path, "mcd-mcp", bump=10)
    chain.refresh()

    assert "local_get_user_location" in chain.tool_names
    assert "local_get_drink_preference" in chain.tool_names


def test_refresh_skips_reparse_when_env_unchanged(tmp_path: Path) -> None:
    """修改时间没变就不重新解析，禁用状态保持原样。"""
    env_path = tmp_path / ".env"
    write_env(env_path, "")
    chain = build_chain(env_path)
    chain.refresh()

    # 内容改了，但把修改时间改回去：按缓存语义不应重新解析
    write_env(env_path, "mcd-mcp")
    stat = env_path.stat()
    os.utime(env_path, (stat.st_atime, chain.live.env_mtime))
    snapshot = chain.refresh()

    assert "mcd_query_meals" in snapshot.tools


def test_refresh_closes_runtime_switch(tmp_path: Path) -> None:
    """禁用后运行时开关同步关掉，旧快照发起的调用会被闸门 2 拦下。"""
    env_path = tmp_path / ".env"
    write_env(env_path, "")
    chain = build_chain(env_path)
    old_snapshot = chain.snapshot

    write_env(env_path, "mcd-mcp", bump=10)
    chain.refresh()

    call = ToolCall(id="call-1", name="mcd_query_meals", arguments={})
    result = asyncio.run(chain.runtime.invoke(old_snapshot, call, chain.context))

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "TOOL_DISABLED"


def test_refresh_marks_dependency_unhealthy(tmp_path: Path) -> None:
    """被禁 Server 的依赖同时摘掉：就算开关被绕过，闸门 6 也会拦。"""
    env_path = tmp_path / ".env"
    write_env(env_path, "")
    chain = build_chain(env_path)
    old_snapshot = chain.snapshot

    write_env(env_path, "mcd-mcp", bump=10)
    chain.refresh()

    # 人为把开关拨回去，模拟绕过闸门 2 的极端情况
    chain.enabled["mcd_query_meals"] = True
    call = ToolCall(id="call-1", name="mcd_query_meals", arguments={})
    result = asyncio.run(chain.runtime.invoke(old_snapshot, call, chain.context))

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "DEPENDENCY_UNAVAILABLE"


def test_refresh_keeps_connection_alive(tmp_path: Path) -> None:
    """禁用只影响"能不能调"，不影响已建立的连接。"""
    env_path = tmp_path / ".env"
    write_env(env_path, "")
    chain = build_chain(env_path)

    write_env(env_path, "mcd-mcp", bump=10)
    chain.refresh()

    # 依赖被摘掉，但连接本身没有被重建或关闭
    assert "mcd-mcp" not in chain.runtime._healthy_dependencies
    assert chain.registry is not None


# ---------------------------------------------------------------- AgentLoop


class FakeLLM:
    """实现 LLMProvider 协议的假客户端。"""

    def __init__(
        self,
        responses: list[ChatResponse],
        model: str = "fake-model",
    ) -> None:
        self._responses = list(responses)
        self.model = model
        self.requests: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """按预设顺序返回响应，并记录请求参数。"""
        self.requests.append(
            {
                "messages": list(messages),
                "tools": tools,
                "tool_choice": tool_choice,
            }
        )
        return self._responses.pop(0)

    async def astream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """按预设顺序以流式事件返回响应，并记录请求参数。"""
        self.requests.append(
            {
                "messages": list(messages),
                "tools": tools,
                "tool_choice": tool_choice,
            }
        )
        response = self._responses.pop(0)
        if response.content:
            yield ChatDelta(content=response.content)
        yield ChatStreamEnd(response)

    async def aclose(self) -> None:
        """释放资源。"""
        return None


def _text_response(text: str) -> ChatResponse:
    """构造一个纯文本回复。"""
    return ChatResponse(content=text)


def test_agent_loop_hides_disabled_tools_from_model(tmp_path: Path) -> None:
    """改 .env 后，下一轮对话里模型就看不到被禁的工具了。"""
    env_path = tmp_path / ".env"
    write_env(env_path, "")
    chain = build_chain(env_path)
    llm = FakeLLM([_text_response("好的"), _text_response("还是好的")])

    agent = AgentLoop(
        llm,
        chain.snapshot,
        chain.runtime,
        chain.context,
        options=AgentLoopOptions(
            model="fake-model",
            snapshot_provider=chain.refresh,
        ),
    )

    asyncio.run(agent.run("推荐一杯咖啡"))

    first_tools = [item["function"]["name"] for item in llm.requests[0]["tools"]]
    assert "mcd_query_meals" in first_tools

    write_env(env_path, "mcd-mcp", bump=10)
    asyncio.run(agent.run("再来一杯"))

    second_tools = [item["function"]["name"] for item in llm.requests[1]["tools"]]
    assert "mcd_query_meals" not in second_tools
    assert "coffee_queryShopList" in second_tools
