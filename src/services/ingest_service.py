"""L1 采集 + Bronze 落盘 + L1 去重、防自噬守卫与启发式过滤编排服务（支持多数据源异步并发收集）。"""

import asyncio
import re
import threading
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.clients.adapter_factory import SourceAdapterFactory
from src.clients.base_adapter import SourceAdapter
from src.commons.dedup import ChineseMinHashDeduplicator
from src.commons.heuristics import HeuristicQualityFilter
from src.contracts.domains.document import BatchIngestSummary, DocumentEnvelope, IngestSummary, Watermark
from src.contracts.enums.pipeline import DocStatus
from src.repositories.kb_repository import KnowledgeBaseRepository
from src.repositories.state_repository import StateRepository


class IngestService:
    """编排可插拔信源的幂等增量摄取、raw 落盘、防自噬守卫与 L1 过滤漏斗。"""

    _DERIVED_FRONTMATTER_RE: re.Pattern[str] = re.compile(
        r"\A---\s*\n.*?\bderived\s*:\s*true\b.*?\n---",
        re.IGNORECASE | re.DOTALL,
    )

    def __init__(
        self,
        state_repo: StateRepository,
        kb_repo: KnowledgeBaseRepository,
        deduplicator: ChineseMinHashDeduplicator,
        heuristic_filter: HeuristicQualityFilter,
        allowed_lateness_hours: int = 0,
    ) -> None:
        self._state_repo = state_repo
        self._kb_repo = kb_repo
        self._deduplicator = deduplicator
        self._heuristic_filter = heuristic_filter
        self._allowed_lateness = timedelta(hours=max(0, allowed_lateness_hours))
        self._hydrated = False

    @classmethod
    def _is_derived_artifact(cls, doc: DocumentEnvelope) -> bool:
        """MAD 防自噬红线：拦截任何 derived: true 派生博文回流事实层。"""
        if any(tag.strip().lower() == "derived" for tag in doc.tags):
            return True
        lowered_url = doc.canonical_url.lower()
        if "/articles/" in lowered_url or doc.url.lower().startswith("articles/"):
            return True
        return cls._DERIVED_FRONTMATTER_RE.search(doc.content_markdown.lstrip()) is not None

    def _hydrate_dedup_index(self) -> None:
        if self._hydrated:
            return
        for doc_id, hashvalues in self._state_repo.load_all_minhash_signatures():
            sig = self._deduplicator.deserialize_signature(hashvalues)
            self._deduplicator.add(doc_id, sig)
        self._hydrated = True

    def _process_document(
        self,
        doc: DocumentEnvelope,
        summary: IngestSummary,
        existing_doc_ids: set[str] | None = None,
        existing_content_hashes: dict[str, str] | None = None,
    ) -> None:
        if existing_doc_ids is not None:
            if doc.doc_id in existing_doc_ids:
                summary.skipped_existing_count += 1
                return
        elif self._state_repo.exists_by_doc_id(doc.doc_id):
            summary.skipped_existing_count += 1
            return

        # 0. MAD 防自噬红线：派生博文严禁进入 raw/、MinHash 索引与事实层
        if self._is_derived_artifact(doc):
            reason = "mad_autophagy_guard:derived_content_blocked"
            doc.status = DocStatus.QUALITY_REJECTED
            self._state_repo.save_document(doc, reject_reason=reason)
            self._kb_repo.save_rejected(doc, stage="l1_mad_guard", reason=reason)
            if existing_doc_ids is not None:
                existing_doc_ids.add(doc.doc_id)
            summary.heuristic_rejected_count += 1
            return

        # 1. Bronze 原始层只增不改，便于后续回填重编译
        self._kb_repo.save_raw(doc)

        # 2. L1 精确内容哈希去重（同文换号转载）
        if existing_content_hashes is not None:
            exact_dup = existing_content_hashes.get(doc.content_hash)
        else:
            exact_dup = self._state_repo.find_by_content_hash(doc.content_hash)
        if exact_dup is not None:
            reason = f"exact_content_duplicate:{exact_dup}"
            doc.status = DocStatus.DEDUP_REJECTED
            self._state_repo.save_document(doc, reject_reason=reason)
            self._kb_repo.save_rejected(doc, stage="l1_exact_dedup", reason=reason)
            if existing_doc_ids is not None:
                existing_doc_ids.add(doc.doc_id)
            summary.dedup_rejected_count += 1
            return

        # 3. L1 中文 n-gram MinHash LSH 近重复检测（洗稿/微调转载）
        signature = self._deduplicator.build_signature(doc.content_markdown)
        near_dups = self._deduplicator.query_near_duplicates(signature)
        if near_dups:
            reason = f"near_duplicate:{','.join(near_dups[:3])}"
            doc.status = DocStatus.DEDUP_REJECTED
            self._state_repo.save_document(doc, reject_reason=reason)
            self._kb_repo.save_rejected(doc, stage="l1_minhash_dedup", reason=reason)
            if existing_doc_ids is not None:
                existing_doc_ids.add(doc.doc_id)
            if existing_content_hashes is not None:
                existing_content_hashes.setdefault(doc.content_hash, doc.doc_id)
            summary.dedup_rejected_count += 1
            return

        # 4. L1 启发式质量过滤（Zero-LLM 砍掉短水文与软文）
        verdict = self._heuristic_filter.evaluate(doc.title, doc.content_markdown)
        if not verdict.passed:
            doc.status = DocStatus.QUALITY_REJECTED
            self._state_repo.save_document(doc, reject_reason=verdict.reason)
            self._kb_repo.save_rejected(doc, stage="l1_heuristic", reason=verdict.reason)
            if existing_doc_ids is not None:
                existing_doc_ids.add(doc.doc_id)
            if existing_content_hashes is not None:
                existing_content_hashes.setdefault(doc.content_hash, doc.doc_id)
            summary.heuristic_rejected_count += 1
            return

        # 5. 通过 L1 漏斗：持久化 ACCEPTED 状态并注册 MinHash 签名
        doc.status = DocStatus.ACCEPTED
        self._state_repo.save_document(doc)
        self._state_repo.save_minhash_signature(
            doc.doc_id,
            self._deduplicator.serialize_signature(signature),
        )
        self._deduplicator.add(doc.doc_id, signature)
        if existing_doc_ids is not None:
            existing_doc_ids.add(doc.doc_id)
        if existing_content_hashes is not None:
            existing_content_hashes.setdefault(doc.content_hash, doc.doc_id)
        summary.accepted_count += 1

    def _ingest_fetched_documents(
        self,
        source_key: str,
        query_key: str,
        docs: list[DocumentEnvelope],
    ) -> IngestSummary:
        """将单个信源拉取的文档送入 L1 漏斗（去重/防自噬/启发式）并更新水位线。"""
        summary = IngestSummary(
            source_key=source_key,
            query_key=query_key,
            fetched_count=len(docs),
        )
        if not docs:
            return summary

        existing_doc_ids = self._state_repo.get_existing_doc_ids([doc.doc_id for doc in docs])
        existing_content_hashes = self._state_repo.get_existing_content_hashes([doc.content_hash for doc in docs])

        max_published_at: datetime | None = None
        with self._state_repo.transaction():
            for doc in docs:
                self._process_document(doc, summary, existing_doc_ids, existing_content_hashes)
                if max_published_at is None or doc.published_at > max_published_at:
                    max_published_at = doc.published_at

            if max_published_at is not None:
                self._state_repo.upsert_watermark(
                    Watermark(
                        source_key=source_key,
                        query_key=query_key,
                        last_published_at=max_published_at,
                        updated_at=datetime.now(tz=UTC),
                    )
                )
        return summary

    @staticmethod
    def _run_sync_in_daemon_thread(
        adapter: SourceAdapter,
        query_key: str,
        keywords: list[str],
        since: datetime | None,
    ) -> asyncio.Future[list[DocumentEnvelope]]:
        """在 daemon 线程中执行同步适配器，避免超时后阻塞事件循环与 CLI 进程退出。"""
        loop = asyncio.get_running_loop()
        future: asyncio.Future[list[DocumentEnvelope]] = loop.create_future()

        def _worker() -> None:
            try:
                docs = adapter.fetch_since(query_key=query_key, keywords=keywords, since=since)
            except BaseException as exc:
                if not loop.is_closed() and not future.done():
                    loop.call_soon_threadsafe(future.set_exception, exc)
                return
            if not loop.is_closed() and not future.done():
                loop.call_soon_threadsafe(future.set_result, docs)

        thread = threading.Thread(
            target=_worker,
            name=f"axiom-ingest-{adapter.source_key()[:24]}",
            daemon=True,
        )
        thread.start()
        return future

    async def _fetch_one_async(
        self,
        semaphore: asyncio.Semaphore,
        adapter: SourceAdapter,
        query_key: str,
        keywords: list[str],
        since: datetime | None,
        per_source_timeout_seconds: float | None = None,
    ) -> tuple[str, str, list[DocumentEnvelope] | None, str]:
        """在并发信号量与单源超时保护下异步拉取单个信源，异常隔离并返回错误信息。"""
        source_key = adapter.source_key()
        has_native_async = type(adapter).fetch_since_async is not SourceAdapter.fetch_since_async
        async with semaphore:
            try:
                if has_native_async:
                    awaitable = adapter.fetch_since_async(
                        query_key=query_key,
                        keywords=keywords,
                        since=since,
                    )
                else:
                    awaitable = self._run_sync_in_daemon_thread(
                        adapter=adapter,
                        query_key=query_key,
                        keywords=keywords,
                        since=since,
                    )
                if per_source_timeout_seconds is not None and per_source_timeout_seconds > 0:
                    docs = await asyncio.wait_for(awaitable, timeout=per_source_timeout_seconds)
                else:
                    docs = await awaitable
                return source_key, query_key, docs, ""
            except TimeoutError:
                return source_key, query_key, None, f"source fetch timeout after {per_source_timeout_seconds:.1f}s"
            except Exception as exc:
                return source_key, query_key, None, str(exc)

    def run(
        self,
        adapter: SourceAdapter,
        query_key: str,
        keywords: list[str],
    ) -> IngestSummary:
        """按水位线拉取增量文档并执行 L1 过滤漏斗，返回统计摘要。"""
        self._hydrate_dedup_index()
        source_key = adapter.source_key()
        watermark = self._state_repo.get_watermark(source_key, query_key)
        since = (watermark.last_published_at - self._allowed_lateness) if watermark is not None else None

        docs = adapter.fetch_since(query_key=query_key, keywords=keywords, since=since)
        return self._ingest_fetched_documents(source_key=source_key, query_key=query_key, docs=docs)

    async def run_batch_async(
        self,
        targets: Sequence[tuple[SourceAdapter, str, list[str]]],
        max_concurrency: int = 6,
        summary_query_key: str = "default",
        per_source_timeout_seconds: float | None = 30.0,
    ) -> BatchIngestSummary:
        """异步并发采集多个数据源（网络 I/O 并发，去重落库与水位线更新有序安全执行，单源故障与超时隔离）。"""
        self._hydrate_dedup_index()
        batch = BatchIngestSummary(
            query_key=summary_query_key,
            total_sources=len(targets),
        )
        if not targets:
            return batch

        semaphore = asyncio.Semaphore(max(1, max_concurrency))
        tasks: list[asyncio.Task[tuple[str, str, list[DocumentEnvelope] | None, str]]] = []
        for adapter, query_key, keywords in targets:
            watermark = self._state_repo.get_watermark(adapter.source_key(), query_key)
            since = (watermark.last_published_at - self._allowed_lateness) if watermark is not None else None
            tasks.append(
                asyncio.create_task(
                    self._fetch_one_async(
                        semaphore=semaphore,
                        adapter=adapter,
                        query_key=query_key,
                        keywords=keywords,
                        since=since,
                        per_source_timeout_seconds=per_source_timeout_seconds,
                    )
                )
            )

        fetched_results = await asyncio.gather(*tasks)

        for source_key, query_key, docs, error_msg in fetched_results:
            if docs is None:
                source_summary = IngestSummary(
                    source_key=source_key,
                    query_key=query_key,
                    failed_count=1,
                    error=error_msg,
                )
                batch.failed_sources += 1
            else:
                source_summary = self._ingest_fetched_documents(
                    source_key=source_key,
                    query_key=query_key,
                    docs=docs,
                )
                batch.succeeded_sources += 1

            batch.source_summaries.append(source_summary)
            batch.fetched_count += source_summary.fetched_count
            batch.skipped_existing_count += source_summary.skipped_existing_count
            batch.dedup_rejected_count += source_summary.dedup_rejected_count
            batch.heuristic_rejected_count += source_summary.heuristic_rejected_count
            batch.accepted_count += source_summary.accepted_count
            batch.failed_count += source_summary.failed_count

        return batch

    def run_batch(
        self,
        targets: Sequence[tuple[SourceAdapter, str, list[str]]],
        max_concurrency: int = 6,
        summary_query_key: str = "default",
        per_source_timeout_seconds: float | None = 30.0,
    ) -> BatchIngestSummary:
        """多数据源异步并发采集的同步便捷入口。"""
        return asyncio.run(
            self.run_batch_async(
                targets=targets,
                max_concurrency=max_concurrency,
                summary_query_key=summary_query_key,
                per_source_timeout_seconds=per_source_timeout_seconds,
            )
        )

    async def run_from_config_async(
        self,
        config_path: Path,
        query_key_override: str | None = None,
        keywords_override: list[str] | None = None,
        max_concurrency: int = 6,
        per_source_timeout_seconds: float | None = 30.0,
    ) -> BatchIngestSummary:
        """从声明式 JSON 配置文件加载全部启用的信源并异步并发采集。"""
        built = SourceAdapterFactory.build_from_config(config_path, only_enabled=True)
        targets: list[tuple[SourceAdapter, str, list[str]]] = []
        for spec, adapter in built:
            resolved_query_key = query_key_override or spec.query_key
            resolved_keywords = list(keywords_override) if keywords_override else list(spec.keywords)
            targets.append((adapter, resolved_query_key, resolved_keywords))
        return await self.run_batch_async(
            targets=targets,
            max_concurrency=max_concurrency,
            summary_query_key=query_key_override or "default",
            per_source_timeout_seconds=per_source_timeout_seconds,
        )

    def run_from_config(
        self,
        config_path: Path,
        query_key_override: str | None = None,
        keywords_override: list[str] | None = None,
        max_concurrency: int = 6,
        per_source_timeout_seconds: float | None = 30.0,
    ) -> BatchIngestSummary:
        """从配置文件加载全部启用的信源并异步并发采集的同步入口。"""
        return asyncio.run(
            self.run_from_config_async(
                config_path=config_path,
                query_key_override=query_key_override,
                keywords_override=keywords_override,
                max_concurrency=max_concurrency,
                per_source_timeout_seconds=per_source_timeout_seconds,
            )
        )
