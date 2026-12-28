"""转账工具 local_transfer 与业务预检查的测试。

覆盖：
- mock 账户数据与入参契约（账户正则、金额范围）；
- transfer_precheck 的两条业务规则与租户隔离；
- runtime 业务预检查的顺序（RBAC 之后、审批之前）、fail-closed 与凭证不消费；
- handler 的余额更新；
- AgentLoop 在审批前先预检：预检失败不触发审批交互。
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from order_agent.agent.loop import AgentLoop
from order_agent.agent.options import AgentLoopOptions
from order_agent.llm.contracts import (
    ChatDelta,
    ChatResponse,
    ChatStreamEnd,
    Message,
    StreamEvent,
    ToolCallRequest,
)
from order_agent.runtime.contracts import (
    EmptyInput,
    ExecutionContext,
    McpToolOutput,
    ToolBusinessError,
    ToolCall,
)
from order_agent.runtime.executor import ToolRuntime
from order_agent.runtime.policy import ToolPolicy
from order_agent.runtime.registry import ToolDefinition, ToolRegistry, ToolSnapshot
from order_agent.tools.transfer import (
    ACCOUNTS,
    TRANSFER_TOOL_NAME,
    TransferInput,
    build_transfer_tool,
    local_transfer,
    reset_accounts,
    transfer_precheck,
)

# ---------------------------------------------------------------- 夹具与辅助


@pytest.fixture(autouse=True)
def _reset_mock_accounts() -> Iterator[None]:
    """每个用例前后都恢复 mock 账户余额，避免用例间互相污染。"""
    reset_accounts()
    yield
    reset_accounts()


def _context(
    tenant_id: str = "tenant_a",
    permissions: frozenset[str] = frozenset({"transfer:execute"}),
    **overrides: Any,
) -> ExecutionContext:
    return ExecutionContext(
        user_id="cust-1001",
        tenant_id=tenant_id,
        permissions=permissions,
        **overrides,
    )


def _params(
    from_account: str = "ACC-A-123456",
    to_account: str = "ACC-A-654321",
    amount: float = 1000.0,
) -> dict[str, Any]:
    return {
        "from_account": from_account,
        "to_account": to_account,
        "amount": amount,
    }


def _transfer_call(
    call_id: str = "call-transfer-1",
    from_account: str = "ACC-A-123456",
    to_account: str = "ACC-A-654321",
    amount: float = 1000.0,
) -> ToolCall:
    return ToolCall(
        id=call_id,
        name=TRANSFER_TOOL_NAME,
        arguments=_params(from_account, to_account, amount),
    )


def _transfer_runtime(
    approval_store: Any = None,
) -> tuple[ToolRuntime, ToolSnapshot]:
    """装配只挂 local_transfer 的运行时与快照。"""
    tool = build_transfer_tool()
    registry = ToolRegistry()
    registry.register(tool)
    enabled = {tool.name: True}
    snapshot = registry.snapshot({tool.name: tool.version}, enabled)
    runtime = ToolRuntime(
        enabled,
        healthy_dependencies=set(),
        approval_store=approval_store,
    )
    return runtime, snapshot


def _invoke(
    runtime: ToolRuntime,
    snapshot: ToolSnapshot,
    call: ToolCall,
    context: ExecutionContext,
):
    return asyncio.run(runtime.invoke(snapshot, call, context))


def _run_precheck(
    params: Mapping[str, Any] | None = None,
    context: ExecutionContext | None = None,
) -> None:
    return asyncio.run(
        transfer_precheck(params or _params(), context or _context())
    )


class FakeApprovalStore:
    """记录 consume 调用的假审批存储。"""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def consume(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(ok=True)


class _FakeLLM:
    """实现 LLMProvider 协议的最小假客户端。"""

    def __init__(self, responses: list[ChatResponse]) -> None:
        self._responses = list(responses)
        self.model = "fake-model"
        self.requests: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        self.requests.append({"messages": list(messages), "tools": tools})
        return self._responses.pop(0)

    async def astream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        self.requests.append({"messages": list(messages), "tools": tools})
        result = self._responses.pop(0)
        if result.content:
            yield ChatDelta(content=result.content)
        yield ChatStreamEnd(result)

    async def aclose(self) -> None:
        return None


def _transfer_tool_response(
    call_id: str,
    arguments: Mapping[str, Any],
) -> ChatResponse:
    return ChatResponse(
        content=None,
        tool_calls=(
            ToolCallRequest(
                id=call_id,
                name=TRANSFER_TOOL_NAME,
                arguments=json.dumps(arguments),
            ),
        ),
    )


def _tool_payloads(llm: _FakeLLM, request_index: int) -> list[dict[str, Any]]:
    """取某次请求消息历史里的 tool 回执，解析为 JSON。"""
    messages = llm.requests[request_index]["messages"]
    return [
        json.loads(message["content"])
        for message in messages
        if message.get("role") == "tool"
    ]


# ---------------------------------------------------------------- mock 数据与契约


def test_accounts_initial_snapshot_matches_spec() -> None:
    """mock 账户的租户、账号与初始余额符合约定。"""
    snapshot = {
        key: account.balance for key, account in ACCOUNTS.items()
    }

    assert snapshot == {
        ("tenant_a", "ACC-A-123456"): 100000.0,
        ("tenant_a", "ACC-A-654321"): 5000.0,
        ("tenant_a", "ACC-A-888888"): 20000.0,
        ("tenant_b", "ACC-B-111111"): 50000.0,
    }


def test_transfer_input_accepts_valid_payload() -> None:
    """合法入参通过校验。"""
    payload = TransferInput.model_validate(_params())

    assert payload.from_account == "ACC-A-123456"
    assert payload.to_account == "ACC-A-654321"
    assert payload.amount == 1000.0


@pytest.mark.parametrize(
    "bad_account",
    [
        "",
        "ACC-a-123456",
        "ACC-A-12345",
        "ACC-A-1234567",
        "ACC-AB-123456",
        "ACC-1-123456",
        "ACC-A-12345a",
        " XC-ACC-A-123456",
        "ACC-A-123456 ",
    ],
)
def test_transfer_input_rejects_bad_account_format(bad_account: str) -> None:
    """from_account / to_account 必须匹配 ^ACC-[A-Z]-[0-9]{6}$。"""
    with pytest.raises(ValidationError):
        TransferInput.model_validate(
            _params(from_account=bad_account)
        )
    with pytest.raises(ValidationError):
        TransferInput.model_validate(_params(to_account=bad_account))


@pytest.mark.parametrize(
    "amount",
    [0, -1, -0.01, 100000.01, float("inf"), float("nan")],
)
def test_transfer_input_rejects_out_of_range_amount(amount: float) -> None:
    """amount 必须在 (0, 100000] 内。"""
    with pytest.raises(ValidationError):
        TransferInput.model_validate(_params(amount=amount))


@pytest.mark.parametrize("amount", [0.01, 50000.0, 80000.0, 100000.0])
def test_transfer_input_accepts_amount_boundaries(amount: float) -> None:
    """边界值 50000 / 80000 / 100000 在契约层都是合法金额。"""
    payload = TransferInput.model_validate(_params(amount=amount))

    assert payload.amount == amount


# ---------------------------------------------------------------- 业务预检查


@pytest.mark.parametrize("amount", [50000.01, 60000.0, 80000.0])
def test_precheck_rejects_amount_in_teaching_range(amount: float) -> None:
    """50000 < amount <= 80000 -> EXCEED_LIMIT（教学专用规则）。"""
    with pytest.raises(ToolBusinessError) as excinfo:
        _run_precheck(_params(amount=amount))

    assert excinfo.value.code == "EXCEED_LIMIT"
    assert excinfo.value.retry_scope == "new_args"


@pytest.mark.parametrize(
    "amount",
    [0.01, 50000.0, 80000.01, 90000.0, 100000.0],
)
def test_precheck_allows_amounts_outside_teaching_range(amount: float) -> None:
    """<= 50000 与 > 80000 的金额都不被区间规则拦截（余额充足时通过）。"""
    assert _run_precheck(_params(amount=amount)) is None


def test_precheck_allows_exact_balance() -> None:
    """余额刚好等于转账金额时通过（规则是 balance < amount 才拒绝）。"""
    params = _params(
        from_account="ACC-A-654321",
        to_account="ACC-A-123456",
        amount=5000.0,
    )

    assert _run_precheck(params) is None


def test_precheck_rejects_insufficient_balance() -> None:
    """转出账户余额小于 amount -> INSUFFICIENT_BALANCE。"""
    params = _params(
        from_account="ACC-A-654321",
        to_account="ACC-A-123456",
        amount=5000.01,
    )

    with pytest.raises(ToolBusinessError) as excinfo:
        _run_precheck(params)

    assert excinfo.value.code == "INSUFFICIENT_BALANCE"
    assert excinfo.value.retry_scope == "new_args"


def test_precheck_exceed_limit_takes_precedence_over_balance() -> None:
    """同时命中两条规则时按规则顺序先报 EXCEED_LIMIT。"""
    params = _params(
        from_account="ACC-A-654321",
        to_account="ACC-A-123456",
        amount=60000.0,
    )

    with pytest.raises(ToolBusinessError) as excinfo:
        _run_precheck(params)

    assert excinfo.value.code == "EXCEED_LIMIT"


def test_precheck_rejects_same_account() -> None:
    """转出与转入账户相同 -> SAME_ACCOUNT。"""
    params = _params(to_account="ACC-A-123456")

    with pytest.raises(ToolBusinessError) as excinfo:
        _run_precheck(params)

    assert excinfo.value.code == "SAME_ACCOUNT"


def test_precheck_is_tenant_isolated() -> None:
    """账户查询键包含 tenant_id：跨租户账户或未知账户都报 ACCOUNT_NOT_FOUND。"""
    # tenant_a 不能操作 tenant_b 的账户
    with pytest.raises(ToolBusinessError) as excinfo:
        _run_precheck(
            _params(from_account="ACC-B-111111", to_account="ACC-A-654321"),
            _context(tenant_id="tenant_a"),
        )
    assert excinfo.value.code == "ACCOUNT_NOT_FOUND"

    # tenant_b 不能操作 tenant_a 的账户
    with pytest.raises(ToolBusinessError) as excinfo:
        _run_precheck(
            _params(from_account="ACC-B-111111", to_account="ACC-A-123456"),
            _context(tenant_id="tenant_b"),
        )
    assert excinfo.value.code == "ACCOUNT_NOT_FOUND"

    # 完全未知的账户
    with pytest.raises(ToolBusinessError) as excinfo:
        _run_precheck(
            _params(to_account="ACC-A-999999"),
            _context(),
        )
    assert excinfo.value.code == "ACCOUNT_NOT_FOUND"


# ---------------------------------------------------------------- runtime 闸门与预检查


def test_precheck_runs_after_rbac() -> None:
    """缺权限时先报 PERMISSION_DENIED，不暴露业务预检查结果。"""
    runtime, snapshot = _transfer_runtime()
    # amount 命中 EXCEED_LIMIT，但调用方没有 transfer:execute 权限
    call = _transfer_call(amount=60000.0)

    denied = _invoke(runtime, snapshot, call, _context(permissions=frozenset()))
    assert denied.error is not None
    assert denied.error.code == "PERMISSION_DENIED"

    # 同参（换 call_id）有权限时才走到预检查，报 EXCEED_LIMIT
    allowed = _invoke(
        runtime,
        snapshot,
        _transfer_call(call_id="call-transfer-2", amount=60000.0),
        _context(),
    )
    assert allowed.error is not None
    assert allowed.error.code == "EXCEED_LIMIT"


def test_invalid_argument_rejected_before_precheck() -> None:
    """闸门 4 先于预检查：账号格式非法 -> INVALID_ARGUMENT。"""
    runtime, snapshot = _transfer_runtime()
    call = ToolCall(
        id="call-bad",
        name=TRANSFER_TOOL_NAME,
        arguments=_params(from_account="BAD-ACCOUNT", amount=60000.0),
    )

    result = _invoke(runtime, snapshot, call, _context())

    assert result.error is not None
    assert result.error.code == "INVALID_ARGUMENT"


def test_precheck_failure_preserves_code_and_scope() -> None:
    """预检查抛 ToolBusinessError 时保留 code / message / retry_scope。"""
    runtime, snapshot = _transfer_runtime()

    result = _invoke(
        runtime,
        snapshot,
        _transfer_call(amount=60000.0),
        _context(),
    )

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "EXCEED_LIMIT"
    assert result.error.retry_scope == "new_args"
    assert result.error.retryable is True
    assert ACCOUNTS[("tenant_a", "ACC-A-123456")].balance == 100000.0


def test_precheck_failure_does_not_consume_credentials() -> None:
    """预检查失败时不会消费审批/确认凭证，也不会执行 handler。"""
    store = FakeApprovalStore()
    runtime, snapshot = _transfer_runtime(approval_store=store)

    result = _invoke(
        runtime,
        snapshot,
        _transfer_call(amount=60000.0),
        _context(),
    )

    assert result.error is not None
    assert result.error.code == "EXCEED_LIMIT"
    assert store.calls == []
    assert ACCOUNTS[("tenant_a", "ACC-A-123456")].balance == 100000.0
    assert ACCOUNTS[("tenant_a", "ACC-A-654321")].balance == 5000.0


def test_preflight_returns_precheck_error_without_credentials() -> None:
    """preflight 只跑闸门 1-5 与预检查：不校验审批、不消费凭证、不执行。"""
    store = FakeApprovalStore()
    runtime, snapshot = _transfer_runtime(approval_store=store)
    context = _context()

    failed = asyncio.run(
        runtime.preflight(snapshot, _transfer_call(amount=60000.0), context)
    )
    assert failed is not None
    assert failed.error is not None
    assert failed.error.code == "EXCEED_LIMIT"
    assert store.calls == []

    passed = asyncio.run(
        runtime.preflight(snapshot, _transfer_call(amount=50000.0), context)
    )
    assert passed is None
    assert store.calls == []
    assert ACCOUNTS[("tenant_a", "ACC-A-123456")].balance == 100000.0


def test_precheck_exception_is_fail_closed() -> None:
    """预检查抛非业务异常 -> PRECHECK_FAILED，handler 不执行。"""
    called = False

    async def handler(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        nonlocal called
        called = True
        return {"ok": True}

    async def broken_precheck(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> None:
        raise RuntimeError("预检查挂了")

    tool = ToolDefinition(
        name="custom_precheck",
        version="1.0.0",
        description="测试用工具",
        input_model=EmptyInput,
        output_model=McpToolOutput,
        handler=handler,
        policy=ToolPolicy(
            effect="read",
            risk="low",
            permission="profile:read",
            timeout_s=1.0,
        ),
        precheck=broken_precheck,
    )
    registry = ToolRegistry()
    registry.register(tool)
    enabled = {tool.name: True}
    snapshot = registry.snapshot({tool.name: tool.version}, enabled)
    runtime = ToolRuntime(enabled, healthy_dependencies=set())

    result = _invoke(
        runtime,
        snapshot,
        ToolCall(id="call-1", name=tool.name, arguments={}),
        ExecutionContext(
            user_id="cust-1001",
            tenant_id="tenant_a",
            permissions=frozenset({"profile:read"}),
        ),
    )

    assert result.error is not None
    assert result.error.code == "PRECHECK_FAILED"
    assert called is False


def test_precheck_non_none_result_is_fail_closed() -> None:
    """预检查返回非 None 值 -> PRECHECK_FAILED，handler 不执行。"""
    called = False

    async def handler(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        nonlocal called
        called = True
        return {"ok": True}

    async def weird_precheck(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Any:
        return True

    tool = ToolDefinition(
        name="custom_precheck",
        version="1.0.0",
        description="测试用工具",
        input_model=EmptyInput,
        output_model=McpToolOutput,
        handler=handler,
        policy=ToolPolicy(
            effect="read",
            risk="low",
            permission="profile:read",
            timeout_s=1.0,
        ),
        precheck=weird_precheck,
    )
    registry = ToolRegistry()
    registry.register(tool)
    enabled = {tool.name: True}
    snapshot = registry.snapshot({tool.name: tool.version}, enabled)
    runtime = ToolRuntime(enabled, healthy_dependencies=set())

    result = _invoke(
        runtime,
        snapshot,
        ToolCall(id="call-1", name=tool.name, arguments={}),
        ExecutionContext(
            user_id="cust-1001",
            tenant_id="tenant_a",
            permissions=frozenset({"profile:read"}),
        ),
    )

    assert result.error is not None
    assert result.error.code == "PRECHECK_FAILED"
    assert called is False


def test_invoke_success_updates_balances_after_credentials() -> None:
    """凭证齐全时执行 handler：余额原子更新，返回出参契约。"""
    runtime, snapshot = _transfer_runtime()
    call = _transfer_call(amount=50000.0)
    context = _context(
        approved_call_ids=frozenset({call.id}),
        confirmed_call_ids=frozenset({call.id}),
    )

    result = _invoke(runtime, snapshot, call, context)

    assert result.is_error is False
    assert result.error is None
    # 功能点：runtime.invoke 返回 RawToolResult，业务负载在 payload、策略元数据在顶层字段
    assert result.payload == {
        "from_account": "ACC-A-123456",
        "to_account": "ACC-A-654321",
        "amount": 50000.0,
        "from_balance_after": 50000.0,
        "to_balance_after": 55000.0,
    }
    assert result.effect == "commit"
    assert result.risk == "high"
    assert result.details == {}
    assert ACCOUNTS[("tenant_a", "ACC-A-123456")].balance == 50000.0
    assert ACCOUNTS[("tenant_a", "ACC-A-654321")].balance == 55000.0


def test_invoke_allows_amount_above_80000_with_credentials() -> None:
    """超过 80000 的金额不被 EXCEED_LIMIT 拦截，通过余额检查与凭证后执行。"""
    runtime, snapshot = _transfer_runtime()
    call = _transfer_call(amount=90000.0)
    context = _context(
        approved_call_ids=frozenset({call.id}),
        confirmed_call_ids=frozenset({call.id}),
    )

    result = _invoke(runtime, snapshot, call, context)

    assert result.is_error is False
    assert result.payload["from_balance_after"] == 10000.0


def test_handler_updates_balances_directly() -> None:
    """local_transfer handler 直接调用时同样校验并更新余额。"""
    context = _context()

    output = asyncio.run(
        local_transfer(_params(amount=20000.0), context)
    )

    assert output["from_balance_after"] == 80000.0
    assert output["to_balance_after"] == 25000.0


def test_handler_is_tenant_isolated() -> None:
    """handler 也按 context.tenant_id 查账户，跨租户直接拒绝。"""
    context = _context(tenant_id="tenant_b")

    with pytest.raises(ToolBusinessError) as excinfo:
        asyncio.run(local_transfer(_params(), context))

    assert excinfo.value.code == "ACCOUNT_NOT_FOUND"


# ---------------------------------------------------------------- AgentLoop 审批前预检


def test_agent_loop_preflight_skips_approval_on_precheck_failure() -> None:
    """预检失败时直接回填错误，不触发审批/确认交互，也不改余额。"""
    llm = _FakeLLM(
        [
            _transfer_tool_response("call-1", _params(amount=60000.0)),
            ChatResponse(content="金额不符合规则，已取消。"),
        ]
    )
    runtime, snapshot = _transfer_runtime()
    approvals: list[str] = []
    confirmations: list[str] = []

    def approver(call: ToolCall, tool: ToolDefinition) -> bool:
        approvals.append(call.id)
        return True

    def confirmer(call: ToolCall, tool: ToolDefinition) -> bool:
        confirmations.append(call.id)
        return True

    agent = AgentLoop(
        llm,
        snapshot,
        runtime,
        _context(),
        options=AgentLoopOptions(approver=approver, confirmer=confirmer),
    )

    answer = asyncio.run(agent.run("转 60000")).text

    assert answer == "金额不符合规则，已取消。"
    assert approvals == []
    assert confirmations == []
    payloads = _tool_payloads(llm, 1)
    # 功能点：工具回执是受控失败信封（status/error/meta）
    assert payloads[0]["status"] == "error"
    assert payloads[0]["error"]["code"] == "EXCEED_LIMIT"
    assert ACCOUNTS[("tenant_a", "ACC-A-123456")].balance == 100000.0


def test_agent_loop_preflight_passes_then_approves_and_executes() -> None:
    """预检通过后照常走审批/确认，凭证齐全才执行转账。"""
    llm = _FakeLLM(
        [
            _transfer_tool_response("call-1", _params(amount=50000.0)),
            ChatResponse(content="转账完成。"),
        ]
    )
    runtime, snapshot = _transfer_runtime()
    approvals: list[str] = []
    confirmations: list[str] = []

    def approver(call: ToolCall, tool: ToolDefinition) -> bool:
        approvals.append(call.id)
        return True

    def confirmer(call: ToolCall, tool: ToolDefinition) -> bool:
        confirmations.append(call.id)
        return True

    agent = AgentLoop(
        llm,
        snapshot,
        runtime,
        _context(),
        options=AgentLoopOptions(approver=approver, confirmer=confirmer),
    )

    answer = asyncio.run(agent.run("转 50000")).text

    assert answer == "转账完成。"
    assert approvals == ["call-1"]
    assert confirmations == ["call-1"]
    payloads = _tool_payloads(llm, 1)
    assert payloads[0]["status"] == "ok"
    assert payloads[0]["data"]["from_balance_after"] == 50000.0
    assert ACCOUNTS[("tenant_a", "ACC-A-123456")].balance == 50000.0
    assert ACCOUNTS[("tenant_a", "ACC-A-654321")].balance == 55000.0


def test_agent_loop_preflight_failure_counts_toward_retry_budget() -> None:
    """预检失败与执行失败同一口径计入同参重调预算。"""
    arguments = _params(amount=60000.0)
    llm = _FakeLLM(
        [
            _transfer_tool_response("call-1", arguments),
            _transfer_tool_response("call-2", arguments),
            ChatResponse(content="不再重试。"),
        ]
    )
    runtime, snapshot = _transfer_runtime()
    approvals: list[str] = []

    agent = AgentLoop(
        llm,
        snapshot,
        runtime,
        _context(),
        options=AgentLoopOptions(
            approver=lambda call, tool: approvals.append(call.id) or True,
            confirmer=lambda call, tool: True,
            call_retry_budget=1,
        ),
    )

    asyncio.run(agent.run("转 60000"))

    second = _tool_payloads(llm, 2)[-1]
    assert second["status"] == "error"
    assert second["error"]["code"] == "RETRY_BUDGET_EXCEEDED"
    assert approvals == []
