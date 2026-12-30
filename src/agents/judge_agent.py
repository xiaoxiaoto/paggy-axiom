"""基于 pydantic-ai 的 L2 Rubric-Based LLM-as-a-Judge 质量评估 Agent。"""

from pydantic_ai import Agent
from pydantic_ai.models import Model

from src.agents.prompts.template import PromptTemplateManager
from src.contracts.domains.document import DocumentEnvelope, QualityScore
from src.contracts.schemas.agent_outputs import JudgeOutput


class RubricJudgeAgent:
    """按 4 个正交技术维度量表评估文章质量并输出强类型结构化评分。"""

    _SYSTEM_PROMPT_NAME: str = "judge_system"
    _USER_PROMPT_NAME: str = "judge_user"

    def __init__(self, model: Model, pass_score: float = 3.5) -> None:
        self._pass_score = pass_score
        self._agent: Agent[None, JudgeOutput] = Agent(
            model=model,
            output_type=JudgeOutput,
            instructions=PromptTemplateManager.apply_prompt_template(self._SYSTEM_PROMPT_NAME),
            name="rubric_judge_agent",
        )

    def evaluate(self, doc: DocumentEnvelope, body_markdown: str) -> tuple[QualityScore, int]:
        """对候选文档执行 Rubric 打分，返回 (QualityScore, total_tokens)。"""
        user_prompt = PromptTemplateManager.apply_prompt_template(
            self._USER_PROMPT_NAME,
            title=doc.title,
            source_name=doc.source_name,
            body_markdown=body_markdown[:6000],
        )
        result = self._agent.run_sync(user_prompt)
        out = result.output
        overall = round(
            (out.technical_depth + out.primary_evidence + out.reproducibility + out.information_gain) / 4.0,
            2,
        )
        score = QualityScore(
            technical_depth=out.technical_depth,
            primary_evidence=out.primary_evidence,
            reproducibility=out.reproducibility,
            information_gain=out.information_gain,
            overall_score=overall,
            passed=overall >= self._pass_score,
            rationale=out.rationale,
        )
        return score, result.usage.total_tokens
