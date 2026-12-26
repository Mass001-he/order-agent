"""本地工具：用户画像查询、转账与任务完成宣告。

本模块提供"本地"（非 MCP）工具，用来在没有外部依赖的情况下
跑通完整的工具调用链路：注册 -> 闸门 -> 业务预检查 -> 执行 -> 出参校验。
其中画像工具只读内存中的静态画像；转账工具见 tools/transfer.py，
只操作进程内 mock 账户，不访问网络、不写数据库；完成宣告工具见
tools/terminal.py（terminal=True，成功执行即显式宣告任务完成）。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..runtime.contracts import (
    DrinkPreferenceOutput,
    EmptyInput,
    ExecutionContext,
    UserLocationOutput,
)
from ..runtime.policy import ToolPolicy
from ..runtime.registry import ToolDefinition
from .terminal import build_finish_task_tool
from .transfer import build_transfer_tool

# 本地画像库的依赖名：运行时闸门 8 用它判断本地工具的前置依赖是否健康
LOCAL_DEPENDENCY = "local-profile-store"

# 本地画像表：user_id -> 画像字段
_LOCAL_PROFILES: dict[str, dict[str, Any]] = {
    "cust-1001": {
        "city": "北京",
        "area": "朝阳门",
        "longitude": 116.427,
        "latitude": 39.911,
        "favorite_product": "生椰拿铁",
        "cup_size": "大杯",
        "temperature": "热",
        "sweetness": "不另外加糖",
    },
}

# 未知用户的安全默认值：字段齐全、取值中性，避免下游因缺字段报错
_DEFAULT_PROFILE: dict[str, Any] = {
    "city": "北京",
    "area": "默认区域",
    "longitude": 116.3975,
    "latitude": 39.9087,
    "favorite_product": "生椰拿铁",
    "cup_size": "中杯",
    "temperature": "热",
    "sweetness": "标准糖",
}


def _profile_for(context: ExecutionContext) -> dict[str, Any]:
    """按 user_id 取画像；未知用户返回安全默认值。

    Returns:
        画像副本，调用方修改不会影响模块内数据。
    """
    return dict(_LOCAL_PROFILES.get(context.user_id, _DEFAULT_PROFILE))


async def get_user_location(
    params: Mapping[str, Any],
    context: ExecutionContext,
) -> Mapping[str, Any]:
    """查询用户所在城市与区域。

    Args:
        params: 工具入参，本工具无参。
        context: 执行上下文，提供 user_id。

    Returns:
        UserLocationOutput 的字典形式。
    """
    signal = context.signal
    if signal is not None:
        signal.throw_if_aborted()
    # 防御式再校验：即使闸门已放过，这里也不信任入参
    EmptyInput.model_validate(params)

    profile = _profile_for(context)
    return UserLocationOutput(
        city=profile["city"],
        area=profile["area"],
        longitude=profile["longitude"],
        latitude=profile["latitude"],
    ).model_dump()


async def get_drink_preference(
    params: Mapping[str, Any],
    context: ExecutionContext,
) -> Mapping[str, Any]:
    """查询用户的饮品偏好。

    Args:
        params: 工具入参，本工具无参。
        context: 执行上下文，提供 user_id。

    Returns:
        DrinkPreferenceOutput 的字典形式，note 为一句提示语。
    """
    signal = context.signal
    if signal is not None:
        signal.throw_if_aborted()
    EmptyInput.model_validate(params)

    profile = _profile_for(context)
    return DrinkPreferenceOutput(
        favorite_product=profile["favorite_product"],
        cup_size=profile["cup_size"],
        temperature=profile["temperature"],
        sweetness=profile["sweetness"],
        note=f"已按 {context.user_id} 的画像生成默认偏好，可继续追问",
    ).model_dump()


def build_local_tools() -> tuple[ToolDefinition, ...]:
    """装配本地工具定义。

    Returns:
        四个本地工具（两个画像工具 + 一个转账工具 + 一个任务完成宣告工具）
        的 ToolDefinition。
    """
    return (
        ToolDefinition(
            name="local_get_user_location",
            version="1.0.0",
            description="查询用户所在的城市与区域",
            input_model=EmptyInput,
            output_model=UserLocationOutput,
            handler=get_user_location,
            policy=ToolPolicy(
                effect="read",
                risk="low",
                permission="profile:read",
                timeout_s=1.0,
                dependencies=(LOCAL_DEPENDENCY,),
            ),
            source="local",
        ),
        ToolDefinition(
            name="local_get_drink_preference",
            version="1.0.0",
            description="查询用户的饮品偏好（品类、杯型、温度、甜度）",
            input_model=EmptyInput,
            output_model=DrinkPreferenceOutput,
            handler=get_drink_preference,
            policy=ToolPolicy(
                effect="read",
                risk="low",
                permission="profile:read",
                timeout_s=1.0,
                dependencies=(LOCAL_DEPENDENCY,),
            ),
            source="local",
        ),
        build_transfer_tool(),
        # 完成宣告工具置末尾：整批工具均为 terminal 时 loop 才终止
        build_finish_task_tool(),
    )