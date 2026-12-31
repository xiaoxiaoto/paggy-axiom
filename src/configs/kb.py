"""知识库与流水线阈值配置。"""

from pathlib import Path

from pydantic_settings import BaseSettings


class KnowledgeBaseSettings(BaseSettings):
    """知识库存储路径与 L1/L2 过滤默认参数。"""

    kb_root: Path = Path("data/kb")
    state_db_path: Path = Path("data/state.db")
    minhash_threshold: float = 0.72
    minhash_num_perm: int = 128
    minhash_ngram: int = 3
    min_char_count: int = 300
    max_ad_hits: int = 2
    quality_pass_score: float = 4.0
    quality_min_dimension_score: float = 3.0
    wiki_min_active_propositions: int = 1
    wiki_require_primary_anchor: bool = False
    sources_config_path: Path = Path("configs/sources.json")
    ingest_max_concurrency: int = 6
    ingest_source_timeout_seconds: float = 30.0
