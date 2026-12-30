"""基于 pydantic-ai 的 L5 主题概念重塑、问题定界与跨领域同构迁移 Agent。"""

from pydantic_ai import Agent
from pydantic_ai.models import Model

from src.agents.prompts.template import PromptTemplateManager
from src.contracts.domains.document import AtomicProposition
from src.contracts.domains.synthesis import TopicReframe
from src.contracts.enums.pipeline import EpistemicStatus
from src.contracts.schemas.agent_outputs import TopicReframeOutput


class TopicReframeAgent:
    """将二手碎片知识重塑为标准学术/工程术语体系，并挖掘相邻领域同构解与未言明风险。"""

    _SYSTEM_PROMPT_NAME: str = "reframe_system"
    _USER_PROMPT_NAME: str = "reframe_user"

    def __init__(self, model: Model) -> None:
        self._agent: Agent[None, TopicReframeOutput] = Agent(
            model=model,
            output_type=TopicReframeOutput,
            instructions=PromptTemplateManager.apply_prompt_template(self._SYSTEM_PROMPT_NAME),
            name="topic_reframe_agent",
        )

    def reframe(self, topic: str, propositions: list[AtomicProposition]) -> tuple[TopicReframe, int]:
        """对 Wiki 主题执行概念重塑与跨领域迁移分析，返回 (TopicReframe, total_tokens)。"""
        active = [p for p in propositions if p.epistemic_status != EpistemicStatus.SUPERSEDED]
        superseded = [p for p in propositions if p.epistemic_status == EpistemicStatus.SUPERSEDED]

        active_lines = "\n".join(f"- [{p.prop_id}] {p.statement}" for p in active)
        superseded_lines = "\n".join(f"- [{p.prop_id}] {p.statement}" for p in superseded)

        user_prompt = PromptTemplateManager.apply_prompt_template(
            self._USER_PROMPT_NAME,
            topic=topic,
            active_lines=active_lines or "无",
            superseded_lines=superseded_lines or "无",
        )
        result = self._agent.run_sync(user_prompt)
        out = result.output

        reframe = TopicReframe(
            topic=topic,
            core_problem_archetype=out.core_problem_archetype.strip() or topic,
            candidate_problems=out.candidate_problems,
            canonical_terms=out.canonical_terms,
            adjacent_domains=out.adjacent_domains,
            unstated_risks=out.unstated_risks,
            reframed_thesis=out.reframed_thesis.strip(),
        )
        return reframe, result.usage.total_tokens
