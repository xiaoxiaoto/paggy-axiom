"""编译、重塑深挖（Reframe）与引用核验领域模型（Pydantic v2）。"""

from datetime import datetime

from pydantic import BaseModel, Field


class LlmResponse(BaseModel):
    """统一 LLM 调用响应与 Token 用量统计。"""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class PrimarySourceEvidence(BaseModel):
    """从一手外部源（arXiv / GitHub / RFC / 官方文档）抓取的核验片段。"""

    anchor_type: str
    url: str
    title: str = ""
    excerpt: str = ""
    fetched_at: datetime


class ReframedTerm(BaseModel):
    """将二手俗称/模糊表述重塑为工业界与学术界标准专业术语。"""

    term: str
    plain_meaning: str
    replaces_vague_phrase: str = ""
    real_world_example: str = ""
    primary_search_queries: list[str] = Field(default_factory=list)


class CandidateProblem(BaseModel):
    """问题定界阶段的候选问题原型与判别信号。"""

    name: str
    distinguishing_signal: str = ""


class AdjacentDomainAnalogy(BaseModel):
    """解决同构问题的相邻领域迁移分析。"""

    domain_name: str
    transferable_ideas: str
    where_analogy_breaks: str
    borrowed_terms: list[str] = Field(default_factory=list)


class TopicReframe(BaseModel):
    """主题概念重塑、问题定界、相邻领域同构迁移与盲区诊断结果。"""

    topic: str
    core_problem_archetype: str
    candidate_problems: list[CandidateProblem] = Field(default_factory=list)
    canonical_terms: list[ReframedTerm] = Field(default_factory=list)
    adjacent_domains: list[AdjacentDomainAnalogy] = Field(default_factory=list)
    unstated_risks: list[str] = Field(default_factory=list)
    reframed_thesis: str = ""


class KnowledgeGap(BaseModel):
    """Wiki 主题中识别出的知识缺口与待验证追问。"""

    topic: str
    question: str
    rationale: str = ""
    suggested_queries: list[str] = Field(default_factory=list)


class CitationEntry(BaseModel):
    """博文内联引用条目（[^id]）。"""

    ref_id: str
    source_type: str
    title: str
    url: str


class CitationCheckResult(BaseModel):
    """类似 FActScore 的引用落地率核验结果。"""

    total_claims: int
    grounded_claims: int
    grounding_rate: float = Field(ge=0.0, le=1.0)
    ungrounded_claims: list[str] = Field(default_factory=list)


class SynthesizedArticle(BaseModel):
    """一手源深挖合成的技术博文（强制 derived=True，禁止反向污染事实层）。"""

    slug: str
    topic: str
    title: str
    markdown_body: str
    citations: list[CitationEntry] = Field(default_factory=list)
    reframe: TopicReframe | None = None
    grounding_check: CitationCheckResult | None = None
    derived: bool = True
    generated_at: datetime


class CompileSummary(BaseModel):
    """L2 质量评估 + L3 命题融合 + L4 Wiki 编译的执行摘要。"""

    evaluated_docs: int = 0
    quality_rejected_docs: int = 0
    compiled_docs: int = 0
    propositions_added: int = 0
    propositions_updated: int = 0
    propositions_conflicted: int = 0
    propositions_noop: int = 0
    fusion_tool_calls: int = 0
    fusion_loop_iterations: int = 0
    updated_topics: list[str] = Field(default_factory=list)
    git_committed: bool = False


class SynthesisSummary(BaseModel):
    """L5 Reframe 深挖与博文沉淀的执行摘要。"""

    topic: str
    reframed_terms_count: int = 0
    adjacent_domains_count: int = 0
    gaps_found: int = 0
    primary_sources_fetched: int = 0
    research_tool_calls: int = 0
    write_iterations: int = 0
    loop_converged: bool = True
    article_path: str = ""
    grounding_rate: float = 0.0
    git_committed: bool = False
