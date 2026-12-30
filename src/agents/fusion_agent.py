"""基于 pydantic-ai Agent Loop 的 L3 增量知识融合状态机 Agent（MemOps）。"""

from collections.abc import Callable

from pydantic_ai import Agent
from pydantic_ai.models import Model

from src.agents.loop import AgentLoopRunner
from src.agents.prompts.template import PromptTemplateManager
from src.agents.tools.fusion_tools import FusionToolDeps, FusionToolset
from src.contracts.domains.agent_loop import AgentLoopTrace
from src.contracts.domains.document import AtomicProposition, FusionDecision
from src.contracts.enums.pipeline import EpistemicStatus, FusionAction
from src.contracts.schemas.agent_outputs import FusionOutput
from src.repositories.state_repository import StateRepository


class KnowledgeFusionAgent:
    """将候选原子命题与同主题既有活跃命题比对，通过工具检索与外层校验闭环判定增量融合操作。"""

    _SYSTEM_PROMPT_NAME: str = "fusion_system"
    _USER_PROMPT_NAME: str = "fusion_user"

    def __init__(
        self,
        model: Model,
        max_requests: int = 8,
        max_iterations: int = 2,
    ) -> None:
        self._max_requests = max_requests
        self._max_iterations = max_iterations
        self._agent: Agent[FusionToolDeps, FusionOutput] = Agent(
            model=model,
            deps_type=FusionToolDeps,
            output_type=FusionOutput,
            instructions=PromptTemplateManager.apply_prompt_template(self._SYSTEM_PROMPT_NAME),
            name="knowledge_fusion_agent",
        )
        FusionToolset.register(self._agent)

    @staticmethod
    def _verify_output(out: FusionOutput, active_ids: set[str]) -> tuple[bool, str]:
        if out.action in {FusionAction.UPDATE, FusionAction.CONFLICT, FusionAction.NOOP}:
            if not out.target_prop_id or out.target_prop_id not in active_ids:
                valid_list = ", ".join(sorted(active_ids)) or "无"
                return (
                    False,
                    f"校验未通过：动作 {out.action.value} 指定的 target_prop_id='{out.target_prop_id}' "
                    f"不存在或已过时。请从合法活跃 ID [{valid_list}] 中重新选择，或改判为 ADD。",
                )
        return True, ""

    def decide(
        self,
        candidate: AtomicProposition,
        existing: list[AtomicProposition],
        state_repo: StateRepository | None = None,
        budget_checker: Callable[[], None] | None = None,
        on_tokens: Callable[[int], None] | None = None,
    ) -> tuple[FusionDecision, str | None, AgentLoopTrace]:
        """运行 MemOps Agent Loop 判定候选命题融合动作，返回 (FusionDecision, merged_statement, AgentLoopTrace)。"""
        active_existing = [p for p in existing if p.epistemic_status != EpistemicStatus.SUPERSEDED]
        if not active_existing:
            return (
                FusionDecision(
                    candidate_prop_id=candidate.prop_id,
                    target_prop_id=None,
                    action=FusionAction.ADD,
                    reason="主题下暂无活跃命题，直接新增",
                ),
                None,
                AgentLoopTrace(
                    loop_name="knowledge_fusion_loop",
                    subject_key=candidate.prop_id,
                    iterations=0,
                    tool_call_count=0,
                    total_tokens=0,
                    converged=True,
                    stop_reason="empty_topic_fast_path",
                ),
            )

        active_ids = {p.prop_id for p in active_existing}
        existing_lines = "\n".join(
            f"- [{p.prop_id}] ({p.published_at.strftime('%Y-%m-%d')}): {p.statement}" for p in active_existing[-20:]
        )
        user_prompt = PromptTemplateManager.apply_prompt_template(
            self._USER_PROMPT_NAME,
            topic=candidate.topic,
            candidate_prop_id=candidate.prop_id,
            candidate_date=candidate.published_at.strftime("%Y-%m-%d"),
            candidate_statement=candidate.statement,
            existing_lines=existing_lines,
        )
        deps = FusionToolDeps(
            candidate=candidate,
            existing=existing,
            state_repo=state_repo,
        )
        out, trace = AgentLoopRunner.run_reflect_loop(
            loop_name="knowledge_fusion_loop",
            subject_key=candidate.prop_id,
            agent=self._agent,
            user_prompt=user_prompt,
            deps=deps,
            max_iterations=self._max_iterations,
            max_requests_per_iteration=self._max_requests,
            verifier=lambda result: self._verify_output(result, active_ids),
            budget_checker=budget_checker,
            on_tokens=on_tokens,
        )
        decision = FusionDecision(
            candidate_prop_id=candidate.prop_id,
            target_prop_id=out.target_prop_id,
            action=out.action,
            reason=out.reason,
        )
        return decision, out.merged_statement, trace
