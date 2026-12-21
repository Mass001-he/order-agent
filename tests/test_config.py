"""config.Settings 与 resolve_llm() 的测试。"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from order_agent.config import ConfigurationError, Settings, load_env_file


def test_resolve_llm_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    """LLM_PROVIDER=openai 且配置了 key 时，返回该 provider 的三项配置。"""
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    settings = Settings.from_env()

    assert settings.resolve_llm() == (
        "sk-test",
        "https://api.openai.com/v1",
        "gpt-4o-mini",
    )


def test_resolve_llm_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """provider 合法但缺少 api_key 时，抛 ConfigurationError。"""
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")

    settings = Settings.from_env()

    with pytest.raises(ConfigurationError) as excinfo:
        settings.resolve_llm()
    assert "DEEPSEEK_API_KEY" in str(excinfo.value)


def test_resolve_llm_unknown_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """未知的 provider 抛 ValueError。"""
    monkeypatch.setenv("LLM_PROVIDER", "unknown")

    settings = Settings.from_env()

    with pytest.raises(ValueError):
        settings.resolve_llm()


def test_switch_provider_only_changes_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """切换 LLM_PROVIDER 只影响该字段，其他字段保持不变。"""
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")

    settings = Settings.from_env()
    switched = settings.model_copy(update={"llm_provider": "openai"})

    assert switched.llm_provider == "openai"
    for name in Settings.model_fields:
        if name == "llm_provider":
            continue
        assert getattr(switched, name) == getattr(settings, name)


def test_env_example_matches_settings_fields() -> None:
    """.env.example 中的变量与 Settings 字段一一对应。"""
    env_example = Path(__file__).resolve().parents[1] / ".env.example"
    keys = {
        line.split("=", 1)[0].strip()
        for line in env_example.read_text(encoding="utf-8").splitlines()
        if "=" in line and not line.strip().startswith("#")
    }

    assert keys == {name.upper() for name in Settings.model_fields}


def test_load_env_file_overrides_existing_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """.env 中的值覆盖同名环境变量，即覆盖 .env.example 的默认值。"""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=qwen\nQWEN_API_KEY=sk-qwen\n",
        encoding="utf-8",
    )

    # 先交给 monkeypatch 登记原值，测试结束后自动还原
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("QWEN_API_KEY", "sk-old")

    assert load_env_file(env_file) is True

    assert os.environ["LLM_PROVIDER"] == "qwen"

    settings = Settings.from_env()
    assert settings.provider == "qwen"
    assert settings.resolve_llm() == (
        "sk-qwen",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "qwen-plus",
    )
