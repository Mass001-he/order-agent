"""LLM 接入层的异常定义。"""

from __future__ import annotations


class LLMError(RuntimeError):
    """LLM 调用失败。

    涵盖三类情况：网络/超时异常、HTTP 错误状态码、响应结构异常。
    provider 层负责把底层 httpx 异常统一转换成本异常抛给调用方，
    调用方无需感知 httpx 的具体类型。
    """
