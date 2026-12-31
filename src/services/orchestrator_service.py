"""顶层自然语言总控编排服务（实现 PipelinePort 依赖反转并落盘总控轨迹）。"""

from pathlib import Path

from src.agents.orchestrator_agent import AxiomOrchestratorAgent
from src.contracts.domains.agent_loop import AgentLoopTrace, OrchestratorRunSummary
from src.contracts.domains.document import BatchIngestSummary
from src.contracts.domains.synthesis import CompileSummary, SynthesisSummary
from src.contracts.errors.axiom import BudgetExceededError
from src.repositories.state_repository import StateRepository
from src.services.compile_wiki_service import CompileWikiService
from src.services.deep_synthesis_service import DeepSynthesisService
from src.services.ingest_service import IngestService


class PipelinePortAdapter:
    """实现 contracts.ports.PipelinePort，将受控流水线操作委托给既有 Service 与仓储。"""

    def __init__(
        self,
        state_repo: StateRepository,
        compile_service: CompileWikiService,
        synthesis_service: DeepSynthesisService,
        ingest_service: IngestService | None = None,
        sources_config_path: Path = Path("configs/sources.json"),
        ingest_max_concurrency: int = 6,
        daily_token_budget: int = 500_000,
    ) -> None:
        self._state_repo = state_repo
        self._compile_service = compile_service
        self._synthesis_service = synthesis_service
        self._ingest_service = ingest_service
        self._sources_config_path = sources_config_path
        self._ingest_max_concurrency = ingest_max_concurrency
        self._daily_token_budget = daily_token_budget

    def get_status(self) -> dict[str, object]:
        """返回各状态文档统计与当日 Token 消耗。"""
        return {
            "documents_by_status": self._state_repo.count_by_status(),
            "daily_tokens_used": self._state_repo.get_daily_token_usage(),
            "daily_token_budget": self._daily_token_budget,
        }

    def list_topics(self) -> list[dict[str, int | str]]:
        """返回所有 Wiki 主题命题统计。"""
        return self._state_repo.list_topic_stats()

    def list_loop_traces(self, loop_name: str | None = None, limit: int = 20) -> list[AgentLoopTrace]:
        """返回最近的 Agent Loop 持久化轨迹。"""
        return self._state_repo.list_loop_traces(loop_name=loop_name, limit=limit)

    async def run_ingest_all(
        self,
        keywords: list[str] | None = None,
        query_key: str | None = None,
    ) -> BatchIngestSummary:
        """触发多数据源异步并发采集。"""
        if self._ingest_service is None:
            return BatchIngestSummary(query_key=query_key or "default")
        return await self._ingest_service.run_from_config_async(
            config_path=self._sources_config_path,
            query_key_override=query_key,
            keywords_override=keywords,
            max_concurrency=self._ingest_max_concurrency,
        )

    def run_compile(self, limit: int = 20) -> CompileSummary:
        """触发 L2–L4 编译。"""
        return self._compile_service.run(limit=limit)

    def run_synthesize(self, topic: str) -> SynthesisSummary:
        """触发 L5 主题深挖合成。"""
        return self._synthesis_service.run(topic=topic)


class OrchestratorService:
    """接收自然语言目标，运行顶层 AxiomOrchestratorAgent 并记录预算与轨迹。"""

    def __init__(
        self,
        state_repo: StateRepository,
        compile_service: CompileWikiService,
        synthesis_service: DeepSynthesisService,
        orchestrator_agent: AxiomOrchestratorAgent,
        ingest_service: IngestService | None = None,
        sources_config_path: Path = Path("configs/sources.json"),
        ingest_max_concurrency: int = 6,
        daily_token_budget: int = 500_000,
    ) -> None:
        self._state_repo = state_repo
        self._orchestrator_agent = orchestrator_agent
        self._daily_token_budget = daily_token_budget
        self._port = PipelinePortAdapter(
            state_repo=state_repo,
            compile_service=compile_service,
            synthesis_service=synthesis_service,
            ingest_service=ingest_service,
            sources_config_path=sources_config_path,
            ingest_max_concurrency=ingest_max_concurrency,
            daily_token_budget=daily_token_budget,
        )

    def _check_budget(self) -> None:
        if self._daily_token_budget < 0:
            return
        used = self._state_repo.get_daily_token_usage()
        if used >= self._daily_token_budget:
            raise BudgetExceededError(f"已达当日 Token 预算上限（{used} >= {self._daily_token_budget}）。")

    def _record_tokens(self, tokens: int) -> None:
        self._state_repo.add_token_usage(tokens)

    def run(self, goal: str) -> OrchestratorRunSummary:
        """执行顶层自然语言编排目标并持久化总控轨迹。"""
        self._check_budget()
        summary, trace = self._orchestrator_agent.run_goal(
            goal=goal,
            pipeline=self._port,
            budget_checker=self._check_budget,
            on_tokens=self._record_tokens,
        )
        self._state_repo.save_loop_trace(trace)
        return summary
