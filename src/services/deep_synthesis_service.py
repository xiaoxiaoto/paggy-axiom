"""L5 主题概念重塑、一手源自主研究 Agent Loop、Draft-Verify-Revise 博文合成与单向回链服务。"""

from concurrent.futures import Future, ThreadPoolExecutor

from src.agents.reframe_agent import TopicReframeAgent
from src.agents.synthesis_agent import DeepSynthesisAgent
from src.clients.primary_source_client import PrimarySourceClient
from src.contracts.domains.synthesis import SynthesisSummary
from src.contracts.errors.axiom import BudgetExceededError
from src.repositories.kb_repository import KnowledgeBaseRepository
from src.repositories.state_repository import StateRepository


class DeepSynthesisService:
    """编排 L5 术语重塑、知识缺口识别、一手源自主研究循环与引用核验自修正写作循环。"""

    def __init__(
        self,
        state_repo: StateRepository,
        kb_repo: KnowledgeBaseRepository,
        primary_source_client: PrimarySourceClient,
        reframe_agent: TopicReframeAgent,
        synthesis_agent: DeepSynthesisAgent,
        daily_token_budget: int = 500_000,
        git_auto_commit: bool = True,
    ) -> None:
        self._state_repo = state_repo
        self._kb_repo = kb_repo
        self._primary_source_client = primary_source_client
        self._reframe_agent = reframe_agent
        self._synthesis_agent = synthesis_agent
        self._daily_token_budget = daily_token_budget
        self._git_auto_commit = git_auto_commit

    def _check_budget(self) -> None:
        if self._daily_token_budget < 0:
            return
        used = self._state_repo.get_daily_token_usage()
        if used >= self._daily_token_budget:
            raise BudgetExceededError(f"已达当日 Token 预算上限（{used} >= {self._daily_token_budget}）。")

    def _record_tokens(self, tokens: int) -> None:
        self._state_repo.add_token_usage(tokens)

    def run(self, topic: str) -> SynthesisSummary:
        """对指定主题执行 Reframe || Gap -> Research Loop -> Draft-Verify-Revise Loop -> 单向回链。"""
        self._check_budget()
        propositions = self._state_repo.list_propositions_by_topic(topic)
        if not propositions:
            return SynthesisSummary(topic=topic)

        # 1 & 2. 概念重塑与知识缺口识别无数据依赖，并发执行；同时对真实 HTTP 客户端预热已知一手锚点缓存
        known_anchors = [a for prop in propositions for a in prop.primary_anchors]
        should_prefetch = type(self._primary_source_client) is PrimarySourceClient and bool(known_anchors)

        with ThreadPoolExecutor(max_workers=3 if should_prefetch else 2) as pool:
            reframe_future = pool.submit(self._reframe_agent.reframe, topic, propositions)
            gap_future = pool.submit(self._synthesis_agent.analyze_gaps, topic, propositions)
            prefetch_future: Future[None] | None = (
                pool.submit(self._primary_source_client.prefetch_anchors, known_anchors) if should_prefetch else None
            )
            reframe, reframe_tokens = reframe_future.result()
            gaps, gap_tokens = gap_future.result()
            if prefetch_future is not None:
                prefetch_future.result()

        self._record_tokens(reframe_tokens + gap_tokens)

        # 3. L5 一手源自主研究 Agent Loop（自主抓取锚点 + 按重塑术语检索 arXiv）
        evidences, research_trace = self._synthesis_agent.research_primary_sources(
            topic=topic,
            propositions=propositions,
            reframe=reframe,
            gaps=gaps,
            primary_source_client=self._primary_source_client,
            budget_checker=self._check_budget,
            on_tokens=self._record_tokens,
        )

        # 4. L5 Draft-Verify-Revise 写作循环（直至引用落地率达标或达到修订上限）
        article, write_trace = self._synthesis_agent.synthesize_article(
            topic=topic,
            propositions=propositions,
            gaps=gaps,
            evidences=evidences,
            reframe=reframe,
            budget_checker=self._check_budget,
            on_tokens=self._record_tokens,
        )

        # 5. 落盘至 articles/（强制 derived: true），并单向回链至 wiki/topics/<topic>.md
        article_path = self._kb_repo.save_derived_article(article)
        rel_path = f"articles/{article_path.name}"
        grounding_rate = article.grounding_check.grounding_rate if article.grounding_check else 0.0

        with self._state_repo.transaction():
            self._state_repo.save_loop_trace(research_trace)
            self._state_repo.save_loop_trace(write_trace)
            self._state_repo.save_derived_article_record(
                slug=article_path.stem,
                topic=topic,
                title=article.title,
                rel_path=rel_path,
                grounding_rate=grounding_rate,
                generated_at=article.generated_at,
            )
        derived_records = self._state_repo.list_derived_articles_by_topic(topic)
        self._kb_repo.write_wiki_topic(topic, propositions, derived_records)

        committed = False
        if self._git_auto_commit:
            committed = self._kb_repo.git_commit_if_changed(
                f"docs(articles): synthesize reframed article for topic '{topic}'"
            )

        return SynthesisSummary(
            topic=topic,
            reframed_terms_count=len(reframe.canonical_terms),
            adjacent_domains_count=len(reframe.adjacent_domains),
            gaps_found=len(gaps),
            primary_sources_fetched=len(evidences),
            research_tool_calls=research_trace.tool_call_count,
            write_iterations=write_trace.iterations,
            loop_converged=write_trace.converged,
            article_path=rel_path,
            grounding_rate=grounding_rate,
            git_committed=committed,
        )
