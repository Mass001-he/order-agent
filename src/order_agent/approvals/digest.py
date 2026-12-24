"""参数摘要：把工具参数规范化后取 sha256。

用途：
- 凭证绑定键 = (tool_name, args_digest)。模型换 call_id 重调同参
  仍只能匹配同一凭证；换参数则摘要不同，必被拒绝（防调包）。
- 审批时落库的 args_json 与执行时重算的摘要比对，保证
  "审批看到什么，执行就是什么"。

规范化规则：键排序、紧凑分隔符、保留非 ASCII、default=str 兜底。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any


def canonical_args_json(args: Mapping[str, Any]) -> str:
    """把参数序列化成规范化 JSON 字符串。"""
    return json.dumps(
        dict(args),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def args_digest(args: Mapping[str, Any]) -> str:
    """计算参数的 sha256 十六进制摘要。"""
    payload = canonical_args_json(args).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
