"""MCP 配置解析的测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from order_agent.mcp.config import load_server_specs

VALID_CONFIG = {
    "mcpServers": {
        "my-coffee": {
            "type": "streamable-http",
            "url": "https://open.lkcoffee.com/mcp",
            "headers": {"Authorization": "Bearer abc"},
        },
        "mcd-mcp": {
            "type": "http",
            "url": "https://open.mcd.cn/mcp",
        },
    }
}


def write_config(tmp_path: Path, content: str, encoding: str = "utf-8") -> Path:
    """把配置文本写到临时文件。"""
    path = tmp_path / "mcp.json"
    path.write_text(content, encoding=encoding)
    return path


def test_load_server_specs_reads_known_profiles(tmp_path: Path) -> None:
    path = write_config(tmp_path, json.dumps(VALID_CONFIG))

    specs = load_server_specs(path)

    assert [spec.name for spec in specs] == ["my-coffee", "mcd-mcp"]

    coffee = specs[0]
    assert coffee.url == "https://open.lkcoffee.com/mcp"
    assert coffee.headers["Authorization"] == "Bearer abc"
    assert coffee.prefix == "coffee"
    assert coffee.api == "luckin"
    assert coffee.dependency == "luckin-mcp"
    assert coffee.max_chars == 8000

    mcd = specs[1]
    assert mcd.prefix == "mcd"
    assert mcd.api == "mcd"
    assert mcd.dependency == "mcd-mcp"
    assert mcd.headers == {}


def test_load_server_specs_supports_bom(tmp_path: Path) -> None:
    path = write_config(tmp_path, json.dumps(VALID_CONFIG), encoding="utf-8-sig")

    specs = load_server_specs(path)

    assert len(specs) == 2


def test_load_server_specs_expands_env_placeholders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LUCKIN_MCP_URL", "https://luckin.test/mcp")
    monkeypatch.setenv("LUCKIN_TOKEN", "token-123")
    config = {
        "mcpServers": {
            "my-coffee": {
                "type": "streamablehttp",
                "url": "${LUCKIN_MCP_URL}",
                "headers": {"Authorization": "Bearer ${LUCKIN_TOKEN}"},
            }
        }
    }
    path = write_config(tmp_path, json.dumps(config))

    spec = load_server_specs(path)[0]

    assert spec.url == "https://luckin.test/mcp"
    assert spec.headers["Authorization"] == "Bearer token-123"


def test_unknown_server_gets_safe_defaults(tmp_path: Path) -> None:
    config = {
        "mcpServers": {
            "Other Server": {
                "type": "streamable-http",
                "url": "https://other.test/mcp",
            }
        }
    }
    path = write_config(tmp_path, json.dumps(config))

    spec = load_server_specs(path)[0]

    assert spec.prefix == "other_server"
    assert spec.api == "generic"
    assert spec.dependency == "mcp-Other Server"
    assert spec.max_chars == 8000


def test_missing_file_raises_runtime_error(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="不存在"):
        load_server_specs(tmp_path / "nope.json")


def test_empty_file_raises_runtime_error(tmp_path: Path) -> None:
    path = write_config(tmp_path, "   \n")

    with pytest.raises(RuntimeError, match="为空"):
        load_server_specs(path)


def test_invalid_json_raises_runtime_error(tmp_path: Path) -> None:
    path = write_config(tmp_path, "{not json")

    with pytest.raises(RuntimeError, match="合法 JSON"):
        load_server_specs(path)


def test_missing_mcp_servers_raises_runtime_error(tmp_path: Path) -> None:
    path = write_config(tmp_path, json.dumps({"servers": {}}))

    with pytest.raises(RuntimeError, match="mcpServers"):
        load_server_specs(path)


def test_empty_mcp_servers_raises_runtime_error(tmp_path: Path) -> None:
    path = write_config(tmp_path, json.dumps({"mcpServers": {}}))

    with pytest.raises(RuntimeError, match="mcpServers"):
        load_server_specs(path)


def test_unsupported_type_raises_runtime_error(tmp_path: Path) -> None:
    config = {
        "mcpServers": {
            "my-coffee": {"type": "sse", "url": "https://luckin.test/mcp"}
        }
    }
    path = write_config(tmp_path, json.dumps(config))

    with pytest.raises(RuntimeError, match="type"):
        load_server_specs(path)


def test_missing_url_raises_runtime_error(tmp_path: Path) -> None:
    config = {"mcpServers": {"my-coffee": {"type": "http"}}}
    path = write_config(tmp_path, json.dumps(config))

    with pytest.raises(RuntimeError, match="url"):
        load_server_specs(path)


def test_non_string_header_value_raises_runtime_error(tmp_path: Path) -> None:
    config = {
        "mcpServers": {
            "my-coffee": {
                "type": "http",
                "url": "https://luckin.test/mcp",
                "headers": {"Authorization": ["a", "b"]},
            }
        }
    }
    path = write_config(tmp_path, json.dumps(config))

    with pytest.raises(RuntimeError, match="headers"):
        load_server_specs(path)