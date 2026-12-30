"""基于 pydantic-ai Agent Loop 的顶层自然语言总控编排 Agent（AxiomOrchestrator）。"""

from collections.abc import Callable

from pydantic_ai import Agent
from pydantic_ai.models import Model

from src.agents.loop import AgentLoopRunner
from src.agents.prompts.template import PromptTemplateManager
from src.agents.tools.orchestrator_tools import OrchestratorToolDeps, OrchestratorToolset
from src.contracts.domains.agent_loop import AgentLoopTrace, OrchestratorRunSummary
from src.contracts.ports.pipeline import PipelinePort


class AxiomOrchestratorAgent:
    """接收自然语言目标，通过 PipelinePort 受控工具自主规划并编排查询、编译与深挖闭环。"""

    _SYSTEM_PROMPT_NAME: str = "orchestrator_system"
    _USER_PROMPT_NAME: str = "orchestrator_user"

    def __init__(self, model: Model, max_requests: int = 8) -> None:
        self._max_requests = max_requests
        self._agent: Agent[OrchestratorToolDeps, str] = Agent(
            model=model,
            deps_type=OrchestratorToolDeps,
            output_type=str,
            instructions=PromptTemplateManager.apply_prompt_template(self._SYSTEM_PROMPT_NAME),
            name="axiom_orchestrator_agent",
        )
        OrchestratorToolset.register(self._agent)

    def run_goal(
        self,
        goal: str,
        pipeline: PipelinePort,
        budget_checker: Callable[[], None] | None = None,
        on_tokens: Callable[[int], None] | None = None,
    ) -> tuple[OrchestratorRunSummary, AgentLoopTrace]:
        """根据自然语言目标自主规划并执行工具链，返回执行摘要与完整轨迹。"""
        deps = OrchestratorToolDeps(pipeline=pipeline)
        user_prompt = PromptTemplateManager.apply_prompt_template(
            self._USER_PROMPT_NAME,
            goal=goal,
        )
        answer, trace = AgentLoopRunner.run_reflect_loop(
            loop_name="axiom_orchestrator_loop",
            subject_key=goal[:64],
            agent=self._agent,
            user_prompt=user_prompt,
            deps=deps,
            max_iterations=1,
            max_requests_per_iteration=self._max_requests,
            budget_checker=budget_checker,
            on_tokens=on_tokens,
        )
        summary = OrchestratorRunSummary(
            goal=goal,
            final_answer=answer.strip(),
            actions_taken=deps.actions_taken,
            tool_calls=trace.tool_call_count,
            iterations=trace.iterations,
            total_tokens=trace.total_tokens,
            converged=trace.converged,
        )
        return summary, trace
