"""供 pydantic-ai Agent 使用的强类型结构化输出 Schema（Pydantic v2）。"""

from pydantic import BaseModel, Field

from src.contracts.domains.synthesis import (
    AdjacentDomainAnalogy,
    CandidateProblem,
    ReframedTerm,
)
from src.contracts.enums.pipeline import FusionAction


class JudgeOutput(BaseModel):
    """L2 Rubric-Based LLM-as-a-Judge 结构化输出。"""

    technical_depth: float = Field(ge=1.0, le=5.0)
    primary_evidence: float = Field(ge=1.0, le=5.0)
    reproducibility: float = Field(ge=1.0, le=5.0)
    information_gain: float = Field(ge=1.0, le=5.0)
    rationale: str = ""


class ExtractedPropositionItem(BaseModel):
    """单条抽取出的原始原子命题项。"""

    topic: str
    statement: str
    quote: str = ""


class PropositionExtractionOutput(BaseModel):
    """L3 原子命题抽取结构化输出。"""

    propositions: list[ExtractedPropositionItem] = Field(default_factory=list)


class FusionOutput(BaseModel):
    """L3 MemOps 增量融合判定结构化输出。"""

    action: FusionAction
    target_prop_id: str | None = None
    merged_statement: str | None = None
    reason: str = ""


class TopicReframeOutput(BaseModel):
    """L5 主题概念重塑与跨领域同构迁移结构化输出。"""

    core_problem_archetype: str
    candidate_problems: list[CandidateProblem] = Field(default_factory=list)
    canonical_terms: list[ReframedTerm] = Field(default_factory=list)
    adjacent_domains: list[AdjacentDomainAnalogy] = Field(default_factory=list)
    unstated_risks: list[str] = Field(default_factory=list)
    reframed_thesis: str = ""


class GapItemOutput(BaseModel):
    """单条知识缺口项。"""

    question: str
    rationale: str = ""
    suggested_queries: list[str] = Field(default_factory=list)


class GapAnalysisOutput(BaseModel):
    """L5 知识缺口分析结构化输出。"""

    gaps: list[GapItemOutput] = Field(default_factory=list)


class ResearchLoopOutput(BaseModel):
    """L5 一手源自主研究 Agent Loop 的收敛总结输出。"""

    summary: str = ""
    queries_executed: list[str] = Field(default_factory=list)
    sufficient: bool = True


class CitationNliVerdict(BaseModel):
    """单条断言与其所引原文片段的语义蕴含核验判定。"""

    claim: str
    ref_id: str
    verdict: str = Field(description="SUPPORTED | UNSUPPORTED | CONTRADICTED")
    reason: str = ""


class CitationNliOutput(BaseModel):
    """L5 批量引用语义蕴含（NLI）核验结构化输出。"""

    verdicts: list[CitationNliVerdict] = Field(default_factory=list)
