"""Agent 使用的提示词。

单独成模块，便于后续按场景扩展不同 system prompt。
"""

from __future__ import annotations

# 当前阶段为纯对话预演：不接工具，用户说什么就简短回应。
SYSTEM_PROMPT = (
    "你是一个简洁的点单助手预演。用户说什么你就简短回应，不要调用工具。"
)