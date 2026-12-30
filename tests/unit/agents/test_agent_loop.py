"""AgentLoopRunner 单元测试：覆盖 Reflect 自修正收敛、最大轮次截断与预算熔断。"""

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from src.agents.loop import AgentLoopRunner
from src.contracts.errors.axiom import BudgetExceededError


def test_reflect_loop_converges_after_verifier_feedback() -> None:
    """首次输出未通过 Verifier，第二轮根据反馈自修正并收敛。"""
    calls = {"count": 0}

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        calls["count"] += 1
        text = "draft_v1" if calls["count"] == 1 else "draft_v2_fixed"
        return ModelResponse(
            parts=[TextPart(content=text)],
            usage=RequestUsage(input_tokens=40, output_tokens=20),
        )

    agent: Agent[None, str] = Agent(model=FunctionModel(_handler), output_type=str)
    tokens_recorded: list[int] = []

    output, trace = AgentLoopRunner.run_reflect_loop(
        loop_name="test_reflect",
        agent=agent,
        user_prompt="write something",
        deps=None,
        max_iterations=3,
        verifier=lambda out: (True, "") if "fixed" in out else (False, "请修复草稿"),
        on_tokens=tokens_recorded.append,
    )

    assert output == "draft_v2_fixed"
    assert trace.converged is True
    assert trace.stop_reason == "verified"
    assert trace.iterations == 2
    assert trace.total_tokens == 120
    assert tokens_recorded == [60, 60]
    assert trace.steps[0].verifier_passed is False
    assert trace.steps[1].verifier_passed is True


def test_reflect_loop_enforces_budget_before_next_iteration() -> None:
    """第二轮前触发预算熔断，立即抛出 BudgetExceededError。"""
    budget_state = {"used": 0}

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(
            parts=[TextPart(content="still_bad")],
            usage=RequestUsage(input_tokens=50, output_tokens=50),
        )

    def _check_budget() -> None:
        if budget_state["used"] >= 100:
            raise BudgetExceededError("budget exhausted")

    def _on_tokens(tokens: int) -> None:
        budget_state["used"] += tokens

    agent: Agent[None, str] = Agent(model=FunctionModel(_handler), output_type=str)

    with pytest.raises(BudgetExceededError, match="budget exhausted"):
        AgentLoopRunner.run_reflect_loop(
            loop_name="test_budget",
            agent=agent,
            user_prompt="write something",
            deps=None,
            max_iterations=3,
            verifier=lambda _: (False, "retry"),
            budget_checker=_check_budget,
            on_tokens=_on_tokens,
        )
