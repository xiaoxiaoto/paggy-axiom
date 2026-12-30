"""L2 质量评估 + L3 原子命题增量融合 + L4 Git LLM Wiki 编译服务。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import starmap

from src.agents.fusion_agent import KnowledgeFusionAgent
from src.agents.judge_agent import RubricJudgeAgent
from src.agents.proposition_agent import PropositionExtractorAgent
from src.contracts.domains.document import AtomicProposition, DocumentEnvelope, QualityScore
from src.contracts.domains.synthesis import CompileSummary
from src.contracts.enums.pipeline import DocStatus, EpistemicStatus, FusionAction
from src.contracts.errors.axiom import BudgetExceededError
from src.repositories.kb_repository import KnowledgeBaseRepository
from src.repositories.state_repository import StateRepository


@dataclass(slots=True)
class DocStageResult:
    """单篇文档并发执行 L2 Judge + L3 Extract 的阶段结果。"""

    doc: DocumentEnvelope
    score: QualityScore
    judge_tokens: int
    propositions: list[AtomicProposition]
    extract_tokens: int


@dataclass(slots=True)
class TopicFusionResult:
    """单个主题增量融合后的聚合统计与最新命题列表。"""

    topic: str
    propositions: list[AtomicProposition]
    added: int = 0
    updated: int = 0
    conflicted: int = 0
    noop: int = 0
    tool_calls: int = 0
    loop_iterations: int = 0
    touched: bool = False


class CompileWikiService:
    """编排 ACCEPTED 文档的质量裁判、命题抽取、MemOps 融合与 Git Wiki 增量编译。"""

    def __init__(
        self,
        state_repo: StateRepository,
        kb_repo: KnowledgeBaseRepository,
        judge_agent: RubricJudgeAgent,
        extractor_agent: PropositionExtractorAgent,
        fusion_agent: KnowledgeFusionAgent,
        daily_token_budget: int = 500_000,
        git_auto_commit: bool = True,
        max_concurrency: int = 8,
    ) -> None:
        self._state_repo = state_repo
        self._kb_repo = kb_repo
        self._judge_agent = judge_agent
        self._extractor_agent = extractor_agent
        self._fusion_agent = fusion_agent
        self._daily_token_budget = daily_token_budget
        self._git_auto_commit = git_auto_commit
        self._max_concurrency = max(1, max_concurrency)

    def _check_budget(self) -> None:
        used = self._state_repo.get_daily_token_usage()
        if used >= self._daily_token_budget:
            raise BudgetExceededError(f"已达当日 Token 预算上限（{used} >= {self._daily_token_budget}）。")

    def _record_tokens(self, tokens: int) -> None:
        self._state_repo.add_token_usage(tokens)

    def _evaluate_and_extract(self, doc: DocumentEnvelope) -> DocStageResult:
        self._check_budget()
        body = self._kb_repo.read_raw_body(doc)

        # 1. L2 Rubric-Based LLM-as-a-Judge
        score, judge_tokens = self._judge_agent.evaluate(doc, body)
        if not score.passed:
            return DocStageResult(
                doc=doc,
                score=score,
                judge_tokens=judge_tokens,
                propositions=[],
                extract_tokens=0,
            )

        # 2. L3 原子命题与一手锚点抽取
        propositions, extract_tokens = self._extractor_agent.extract(doc, body)
        return DocStageResult(
            doc=doc,
            score=score,
            judge_tokens=judge_tokens,
            propositions=propositions,
            extract_tokens=extract_tokens,
        )

    def _fuse_topic_propositions(
        self,
        topic: str,
        candidates: list[AtomicProposition],
    ) -> TopicFusionResult:
        existing = self._state_repo.list_propositions_by_topic(topic)
        res = TopicFusionResult(topic=topic, propositions=existing)

        for candidate in candidates:
            self._check_budget()
            decision, merged_statement, trace = self._fusion_agent.decide(
                candidate,
                existing,
                state_repo=self._state_repo,
                budget_checker=self._check_budget,
                on_tokens=self._record_tokens,
            )
            res.tool_calls += trace.tool_call_count
            res.loop_iterations += trace.iterations

            with self._state_repo.transaction():
                if trace.iterations > 0:
                    self._state_repo.save_loop_trace(trace)
                self._state_repo.record_fusion(decision)

                if decision.action == FusionAction.NOOP:
                    res.noop += 1
                    continue

                if decision.action == FusionAction.ADD:
                    self._state_repo.save_proposition(candidate)
                    existing.append(candidate)
                    res.added += 1
                    res.touched = True
                    continue

                if decision.action == FusionAction.UPDATE and decision.target_prop_id:
                    target_idx = next(
                        (idx for idx, p in enumerate(existing) if p.prop_id == decision.target_prop_id),
                        None,
                    )
                    if target_idx is not None:
                        target = existing[target_idx]
                        updated = target.model_copy(
                            update={
                                "statement": merged_statement or f"{target.statement}；补充：{candidate.statement}",
                                "epistemic_status": EpistemicStatus.VERIFIED,
                                "primary_anchors": list(
                                    {a.url: a for a in (*target.primary_anchors, *candidate.primary_anchors)}.values()
                                ),
                            }
                        )
                        self._state_repo.save_proposition(updated)
                        existing[target_idx] = updated
                        res.updated += 1
                        res.touched = True
                        continue

                if decision.action == FusionAction.CONFLICT and decision.target_prop_id:
                    self._state_repo.mark_proposition_superseded(decision.target_prop_id, candidate.prop_id)
                    self._state_repo.save_proposition(candidate)
                    for idx, prop in enumerate(existing):
                        if prop.prop_id == decision.target_prop_id:
                            existing[idx] = prop.model_copy(
                                update={
                                    "epistemic_status": EpistemicStatus.SUPERSEDED,
                                    "superseded_by": candidate.prop_id,
                                }
                            )
                            break
                    existing.append(candidate)
                    res.conflicted += 1
                    res.touched = True
                    continue

                # 兜底：若目标 ID 未命中则按 ADD 安全保留，防止静默丢信息
                self._state_repo.save_proposition(candidate)
                existing.append(candidate)
                res.added += 1
                res.touched = True

        return res

    def run(self, limit: int = 20) -> CompileSummary:
        """处理待编译文档，刷新受影响主题的 Wiki 页面并按需提交 Git commit。"""
        docs = self._state_repo.list_documents_by_status(DocStatus.ACCEPTED, limit=limit)
        summary = CompileSummary()
        if not docs:
            return summary

        # 阶段 1–2：并发执行各文档的 L2 Judge + L3 Extract（保持原始文档顺序）
        if len(docs) > 1 and self._max_concurrency > 1:
            workers = min(self._max_concurrency, len(docs))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                stage_results = list(pool.map(self._evaluate_and_extract, docs))
        else:
            stage_results = [self._evaluate_and_extract(doc) for doc in docs]

        extracted_docs: list[DocumentEnvelope] = []
        propositions_by_topic: dict[str, list[AtomicProposition]] = {}

        with self._state_repo.transaction():
            total_stage_tokens = 0
            for item in stage_results:
                total_stage_tokens += item.judge_tokens
                summary.evaluated_docs += 1

                if not item.score.passed:
                    reason = f"rubric_score={item.score.overall_score} ({item.score.rationale})"
                    self._state_repo.update_document_status(item.doc.doc_id, DocStatus.QUALITY_REJECTED, reason)
                    self._kb_repo.save_rejected(item.doc, stage="l2_rubric_judge", reason=reason)
                    summary.quality_rejected_docs += 1
                    continue

                total_stage_tokens += item.extract_tokens
                self._state_repo.update_document_status(item.doc.doc_id, DocStatus.EXTRACTED)
                extracted_docs.append(item.doc)
                for prop in item.propositions:
                    propositions_by_topic.setdefault(prop.topic, []).append(prop)

            if total_stage_tokens > 0:
                self._state_repo.add_token_usage(total_stage_tokens)

        # 阶段 3：按主题分组并发执行 L3 MemOps 增量融合（同主题内严格保持文档时间序）
        touched_topics: set[str] = set()
        topic_propositions_cache: dict[str, list[AtomicProposition]] = {}

        if len(propositions_by_topic) > 1 and self._max_concurrency > 1:
            topic_items = list(propositions_by_topic.items())
            workers = min(self._max_concurrency, len(topic_items))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fusion_results = list(pool.map(lambda kv: self._fuse_topic_propositions(kv[0], kv[1]), topic_items))
        else:
            fusion_results = list(starmap(self._fuse_topic_propositions, propositions_by_topic.items()))

        for fres in fusion_results:
            summary.fusion_tool_calls += fres.tool_calls
            summary.fusion_loop_iterations += fres.loop_iterations
            summary.propositions_added += fres.added
            summary.propositions_updated += fres.updated
            summary.propositions_conflicted += fres.conflicted
            summary.propositions_noop += fres.noop
            if fres.touched:
                touched_topics.add(fres.topic)
                topic_propositions_cache[fres.topic] = fres.propositions

        if extracted_docs:
            with self._state_repo.transaction():
                for doc in extracted_docs:
                    self._state_repo.update_document_status(doc.doc_id, DocStatus.COMPILED)
            summary.compiled_docs += len(extracted_docs)

        # 阶段 4：刷新受影响主题的 Git LLM Wiki 页面并按需提交 commit
        if touched_topics:
            for topic in sorted(touched_topics):
                props = topic_propositions_cache.get(topic) or self._state_repo.list_propositions_by_topic(topic)
                derived = self._state_repo.list_derived_articles_by_topic(topic)
                self._kb_repo.write_wiki_topic(topic, props, derived)

            self._kb_repo.write_wiki_index(self._state_repo.list_topic_stats())
            stamp = datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
            self._kb_repo.append_wiki_log(
                f"{stamp} | compiled={summary.compiled_docs} "
                f"add={summary.propositions_added} upd={summary.propositions_updated} "
                f"conflict={summary.propositions_conflicted} noop={summary.propositions_noop}"
            )
            summary.updated_topics = sorted(touched_topics)

            if self._git_auto_commit:
                summary.git_committed = self._kb_repo.git_commit_if_changed(
                    f"chore(wiki): compile {summary.compiled_docs} docs across {len(touched_topics)} topics"
                )

        return summary
