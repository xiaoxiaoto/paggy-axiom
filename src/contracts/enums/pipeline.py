"""流水线核心枚举定义。"""

from enum import StrEnum


class SourceType(StrEnum):
    """可插拔信源类型。"""

    WECHAT_RSS = "wechat_rss"
    WECHAT_SEARCH = "wechat_search"
    RSS = "rss"
    OPML = "opml"
    ARXIV = "arxiv"
    ARXIV_SEARCH = "arxiv_search"
    SEMANTIC_SCHOLAR = "semantic_scholar"
    HF_PAPERS = "hf_papers"
    GITHUB = "github"
    GITHUB_SEARCH = "github_search"
    HACKER_NEWS = "hacker_news"
    LOBSTERS = "lobsters"
    REDDIT = "reddit"
    X = "x"
    YOUTUBE = "youtube"
    PODCAST = "podcast"
    RFC = "rfc"


class DocStatus(StrEnum):
    """文档在流水线中的处理状态机。"""

    FETCHED = "fetched"
    DEDUP_REJECTED = "dedup_rejected"
    QUALITY_REJECTED = "quality_rejected"
    ACCEPTED = "accepted"
    EXTRACTED = "extracted"
    COMPILED = "compiled"


class FusionAction(StrEnum):
    """增量知识融合状态机操作类型（MemOps）。"""

    ADD = "ADD"
    UPDATE = "UPDATE"
    CONFLICT = "CONFLICT"
    NOOP = "NOOP"


class EpistemicStatus(StrEnum):
    """知识节点的认知与来源状态。"""

    SEEDLING = "seedling"
    VERIFIED = "verified"
    SUPERSEDED = "superseded"
    DERIVED = "derived"
