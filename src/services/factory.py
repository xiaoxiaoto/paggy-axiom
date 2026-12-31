"""统一服务组合根（Composition Root）：消除 CLI 与 HTTP 路由间的重复装配逻辑。"""

import threading
from pathlib import Path
from typing import ClassVar

from pydantic_ai.models import Model

from src.agents.fusion_agent import KnowledgeFusionAgent
from src.agents.judge_agent import RubricJudgeAgent
from src.agents.orchestrator_agent import AxiomOrchestratorAgent
from src.agents.proposition_agent import PropositionExtractorAgent
from src.agents.reframe_agent import TopicReframeAgent
from src.agents.synthesis_agent import DeepSynthesisAgent
from src.clients.llm_client import LlmModelFactory
from src.clients.primary_source_client import PrimarySourceClient
from src.commons.dedup import ChineseMinHashDeduplicator
from src.commons.heuristics import HeuristicQualityFilter
from src.configs.settings import Settings
from src.repositories.kb_repository import KnowledgeBaseRepository
from src.repositories.state_repository import StateRepository
from src.services.compile_wiki_service import CompileWikiService
from src.services.deep_synthesis_service import DeepSynthesisService
from src.services.ingest_service import IngestService
from src.services.orchestrator_service import OrchestratorService


class PipelineFactory:
    """按 Settings 统一装配仓储、Agent 与业务编排服务，确保 CLI 与 HTTP 行为完全一致。"""

    _STATE_REPO_CACHE: ClassVar[dict[Path, tuple[int, StateRepository]]] = {}
    _CACHE_LOCK: ClassVar[threading.Lock] = threading.Lock()
    _SHARED_PRIMARY_CLIENT: ClassVar[PrimarySourceClient | None] = None

    @classmethod
    def _build_llm_model(cls, cfg: Settings) -> Model:
        return LlmModelFactory.create_openai_model(
            api_base=cfg.llm_api_base,
            api_key=cfg.llm_api_key,
            model_name=cfg.llm_model,
            timeout_seconds=cfg.llm_timeout_seconds,
        )

    @classmethod
    def _get_primary_source_client(cls) -> PrimarySourceClient:
        if cls._SHARED_PRIMARY_CLIENT is None:
            with cls._CACHE_LOCK:
                if cls._SHARED_PRIMARY_CLIENT is None:
                    cls._SHARED_PRIMARY_CLIENT = PrimarySourceClient()
        return cls._SHARED_PRIMARY_CLIENT

    @classmethod
    def build_state_repo(cls, cfg: Settings) -> StateRepository:
        """构建或复用按路径缓存的 SQLite 状态仓储实例。"""
        resolved = cfg.state_db_path.resolve()
        with cls._CACHE_LOCK:
            cached = cls._STATE_REPO_CACHE.get(resolved)
            if cached is not None and resolved.exists():
                cached_ino, repo = cached
                if resolved.stat().st_ino == cached_ino:
                    return repo
            repo = StateRepository(cfg.state_db_path)
            if resolved.exists():
                cls._STATE_REPO_CACHE[resolved] = (resolved.stat().st_ino, repo)
            return repo

    @classmethod
    def build_ingest_service(cls, cfg: Settings) -> IngestService:
        """构建 L1 采集与漏斗过滤服务。"""
        return IngestService(
            state_repo=cls.build_state_repo(cfg),
            kb_repo=KnowledgeBaseRepository(cfg.kb_root),
            deduplicator=ChineseMinHashDeduplicator(
                threshold=cfg.minhash_threshold,
                num_perm=cfg.minhash_num_perm,
                ngram=cfg.minhash_ngram,
            ),
            heuristic_filter=HeuristicQualityFilter(
                min_char_count=cfg.min_char_count,
                max_ad_hits=cfg.max_ad_hits,
            ),
            allowed_lateness_hours=24,
        )

    @classmethod
    def build_compile_service(
        cls,
        cfg: Settings,
        model: Model | None = None,
        state_repo: StateRepository | None = None,
        kb_repo: KnowledgeBaseRepository | None = None,
    ) -> CompileWikiService:
        """构建 L2–L4 质量评估、MemOps 融合与 Git Wiki 编译服务。"""
        resolved_model = model or cls._build_llm_model(cfg)
        return CompileWikiService(
            state_repo=state_repo or cls.build_state_repo(cfg),
            kb_repo=kb_repo or KnowledgeBaseRepository(cfg.kb_root),
            judge_agent=RubricJudgeAgent(
                resolved_model,
                pass_score=cfg.quality_pass_score,
                min_dimension_score=cfg.quality_min_dimension_score,
            ),
            extractor_agent=PropositionExtractorAgent(resolved_model, cls._get_primary_source_client()),
            fusion_agent=KnowledgeFusionAgent(resolved_model, max_requests=cfg.agent_loop_max_requests),
            daily_token_budget=cfg.daily_token_budget,
            git_auto_commit=cfg.wiki_git_auto_commit,
            wiki_min_active_propositions=cfg.wiki_min_active_propositions,
            wiki_require_primary_anchor=cfg.wiki_require_primary_anchor,
        )

    @classmethod
    def build_synthesis_service(
        cls,
        cfg: Settings,
        model: Model | None = None,
        state_repo: StateRepository | None = None,
        kb_repo: KnowledgeBaseRepository | None = None,
    ) -> DeepSynthesisService:
        """构建 L5 概念重塑、一手源自主研究与 Draft-Verify-Revise 博文合成服务。"""
        resolved_model = model or cls._build_llm_model(cfg)
        return DeepSynthesisService(
            state_repo=state_repo or cls.build_state_repo(cfg),
            kb_repo=kb_repo or KnowledgeBaseRepository(cfg.kb_root),
            primary_source_client=cls._get_primary_source_client(),
            reframe_agent=TopicReframeAgent(resolved_model),
            synthesis_agent=DeepSynthesisAgent(
                resolved_model,
                max_requests=cfg.agent_loop_max_requests,
                max_revisions=cfg.synthesis_max_revisions,
                min_grounding_rate=cfg.synthesis_min_grounding_rate,
                enable_semantic_nli=True,
            ),
            daily_token_budget=cfg.daily_token_budget,
            git_auto_commit=cfg.wiki_git_auto_commit,
        )

    @classmethod
    def build_orchestrator_service(
        cls,
        cfg: Settings,
        model: Model | None = None,
    ) -> OrchestratorService:
        """构建顶层自然语言总控编排服务（共享同一仓储与模型实例）。"""
        resolved_model = model or cls._build_llm_model(cfg)
        state_repo = cls.build_state_repo(cfg)
        kb_repo = KnowledgeBaseRepository(cfg.kb_root)
        return OrchestratorService(
            state_repo=state_repo,
            compile_service=cls.build_compile_service(
                cfg, model=resolved_model, state_repo=state_repo, kb_repo=kb_repo
            ),
            synthesis_service=cls.build_synthesis_service(
                cfg, model=resolved_model, state_repo=state_repo, kb_repo=kb_repo
            ),
            orchestrator_agent=AxiomOrchestratorAgent(resolved_model, max_requests=cfg.agent_loop_max_requests),
            ingest_service=cls.build_ingest_service(cfg),
            sources_config_path=cfg.sources_config_path,
            ingest_max_concurrency=cfg.ingest_max_concurrency,
            daily_token_budget=cfg.daily_token_budget,
        )
