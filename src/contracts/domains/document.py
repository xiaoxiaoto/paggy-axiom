"""公理引擎核心领域模型（Pydantic v2）。"""

from datetime import datetime

from pydantic import BaseModel, Field

from src.contracts.enums.pipeline import DocStatus, EpistemicStatus, FusionAction, SourceType


class DocumentEnvelope(BaseModel):
    """所有可插拔信源适配器输出的统一文档信封。"""

    doc_id: str = Field(description="基于规范化 URL 或内容哈希生成的稳定文档 ID")
    source_type: SourceType = Field(description="信源类型")
    source_name: str = Field(description="具体信源名称，如公众号名称或 Feed 名称")
    query_key: str = Field(default="default", description="触发采集的关键词或订阅标识")
    title: str = Field(description="文章标题")
    url: str = Field(description="原始链接")
    canonical_url: str = Field(description="剥离追踪参数后的规范化链接")
    author: str = Field(default="", description="作者或公众号主体")
    published_at: datetime = Field(description="有效时间（Valid Time）：文章发布时间")
    ingested_at: datetime = Field(description="事务时间（Transaction Time）：入库采集时间")
    content_markdown: str = Field(description="清洗后的正文 Markdown")
    content_hash: str = Field(description="正文 SHA-256 哈希")
    status: DocStatus = Field(default=DocStatus.FETCHED, description="流水线当前状态")
    tags: list[str] = Field(default_factory=list, description="原始标签或命中关键词")


class Watermark(BaseModel):
    """按 (source_key, query_key) 持久化的增量采集水位线。"""

    source_key: str
    query_key: str
    last_published_at: datetime
    updated_at: datetime


class HeuristicDecision(BaseModel):
    """L1 启发式过滤判定结果。"""

    passed: bool
    reason: str = ""
    char_count: int = 0
    ad_hits: int = 0


class QualityScore(BaseModel):
    """L2 Rubric-Based LLM-as-a-Judge 评分结果。"""

    technical_depth: float = Field(ge=1.0, le=5.0)
    primary_evidence: float = Field(ge=1.0, le=5.0)
    reproducibility: float = Field(ge=1.0, le=5.0)
    information_gain: float = Field(ge=1.0, le=5.0)
    overall_score: float = Field(ge=1.0, le=5.0)
    passed: bool
    rationale: str = ""


class Provenance(BaseModel):
    """来源溯源绑定。"""

    doc_id: str
    source_url: str
    source_name: str
    quote: str = ""
    published_at: datetime


class PrimaryAnchor(BaseModel):
    """从二手文章中提取的一手技术锚点（arXiv / GitHub / RFC / 官方文档）。"""

    anchor_type: str = Field(description="arxiv / github / docs / rfc")
    url: str
    identifier: str = ""


class AtomicProposition(BaseModel):
    """自包含的原子命题单元（双时态 + 溯源）。"""

    prop_id: str
    topic: str
    statement: str
    provenance: Provenance
    published_at: datetime
    ingested_at: datetime
    epistemic_status: EpistemicStatus = EpistemicStatus.SEEDLING
    superseded_by: str | None = None
    primary_anchors: list[PrimaryAnchor] = Field(default_factory=list)


class FusionDecision(BaseModel):
    """增量融合状态机对单条候选命题的判定。"""

    candidate_prop_id: str
    target_prop_id: str | None = None
    action: FusionAction
    reason: str = ""


class IngestSummary(BaseModel):
    """单次摄取流水线执行的统计摘要。"""

    source_key: str
    query_key: str
    fetched_count: int = 0
    skipped_existing_count: int = 0
    dedup_rejected_count: int = 0
    heuristic_rejected_count: int = 0
    accepted_count: int = 0
    failed_count: int = 0
    error: str = ""


class SourceSpec(BaseModel):
    """声明式多数据源配置条目（用于配置文件与批量异步采集）。"""

    enabled: bool = True
    source_type: SourceType
    source_name: str = ""
    query_key: str = "default"
    keywords: list[str] = Field(default_factory=list)
    feed_url: str = ""
    opml_path: str = "configs/curated_feeds.opml"
    arxiv_category: str = "cs.AI"
    hf_date: str = ""
    repo: str = ""
    include_readme: bool = False
    min_points: int = 30
    tag: str = ""
    subreddit: str = "LocalLLaMA"
    reddit_sort: str = "hot"
    status_urls: list[str] = Field(default_factory=list)
    channel_id: str = ""
    video_ids: list[str] = Field(default_factory=list)
    spec_source: str = "ietf"
    spec_urls: list[str] = Field(default_factory=list)
    max_results: int = 10
    min_citations: int = 5
    min_stars: int = 100
    enrich_full_text: bool = True
    timeout_seconds: float = 15.0


class BatchIngestSummary(BaseModel):
    """多数据源异步并发收集的汇总统计摘要。"""

    query_key: str = "default"
    total_sources: int = 0
    succeeded_sources: int = 0
    failed_sources: int = 0
    fetched_count: int = 0
    skipped_existing_count: int = 0
    dedup_rejected_count: int = 0
    heuristic_rejected_count: int = 0
    accepted_count: int = 0
    failed_count: int = 0
    source_summaries: list[IngestSummary] = Field(default_factory=list)
