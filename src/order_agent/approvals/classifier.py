"""shell 命令分类器：仅做审计标注与交互提示，**不是安全边界**。

定位（对齐 pi 的 ToolAnnotations 哲学）：
- 分类结果只写入审批记录的 classification / matched_rule 字段，
  并驱动 CLI 审批提示的升级（dangerous 要求输入 YES）；
- 它**不改变** ToolPolicy 的任何闸门强度——shell 工具静态就是
  审批 + 确认的最严档，分类器被绕过也照样要过闸门。

三档：
- dangerous：命中危险规则（删除根、格式化磁盘、关机、远程脚本管道执行等）
- read：白名单首词 + 无 shell 元字符（无法链式执行写操作）
- write：其余一切
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Classification = Literal["read", "write", "dangerous"]

# shell 元字符：出现任意一个就不认为是"纯读"（可能在链式执行写操作）
_META_CHARS = re.compile(r"[;&|`$<>()\n\r]")

# 危险规则表：(规则名, 正则)。按顺序命中第一条。
_DANGEROUS_RULES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pattern, re.IGNORECASE))
    for name, pattern in (
        # rm -rf / 或 rm -rf ~ 或 rm -rf *
        ("rm-recursive-force-root", r"\brm\s+(-[a-z]*[rf][a-z]*\s+)+(/|~|\*|\$\{?home)"),
        ("mkfs-format", r"\bmkfs(\.\w+)?\b"),
        ("format-drive", r"\bformat\s+[a-z]:"),
        ("diskpart-fdisk", r"\b(diskpart|fdisk|gdisk)\b"),
        ("dd-write", r"\bdd\s+if="),
        ("shutdown-reboot", r"\b(shutdown|reboot|poweroff|halt)\b"),
        ("fork-bomb", r":\s*\(\s*\)\s*\{"),
        ("drop-database", r"\bdrop\s+(database|table)\b"),
        ("truncate-table", r"\btruncate\s+table\b"),
        ("del-force", r"\b(del\s+/[fsq]|rmdir\s+/s)\b"),
        ("remove-item-force", r"\bremove-item\b[^\n]*-recurse[^\n]*-force\b"),
        ("reg-delete", r"\breg\s+delete\b"),
        ("remote-exec-pipe", r"\b(curl|wget|invoke-webrequest|irm)\b[^\n]*\|\s*(sh|bash|zsh|pwsh|powershell|python)\b"),
        ("write-block-device", r">\s*/dev/sd[a-z]"),
    )
)

# 只读首词白名单：精确匹配命令的第一个 token
_READ_FIRST_TOKENS = frozenset(
    {
        "ls",
        "dir",
        "cat",
        "type",
        "head",
        "tail",
        "pwd",
        "echo",
        "whoami",
        "hostname",
        "uname",
        "date",
        "sort",
        "wc",
        "which",
    }
)


@dataclass(frozen=True)
class CommandClassification:
    """命令分类结果。

    Attributes:
        classification: read / write / dangerous。
        matched_rule: 命中的规则名；未命中危险规则时为 None。
    """

    classification: Classification
    matched_rule: str | None = None


def classify_shell_command(command: str) -> CommandClassification:
    """对一条 shell 命令做三档分类。

    Args:
        command: 原始 shell 命令字符串。

    Returns:
        CommandClassification。
    """
    text = command.strip()
    if not text:
        return CommandClassification(classification="write")

    for rule_name, pattern in _DANGEROUS_RULES:
        if pattern.search(text):
            return CommandClassification(classification="dangerous", matched_rule=rule_name)

    if not _META_CHARS.search(text):
        first_token = text.split(maxsplit=1)[0].lower()
        if first_token in _READ_FIRST_TOKENS:
            return CommandClassification(classification="read", matched_rule="read-whitelist")

    return CommandClassification(classification="write")
