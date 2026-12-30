"""L1 采集 + Bronze 落盘 + L1 去重与启发式过滤编排服务。"""

from datetime import UTC, datetime

from src.clients.base_adapter import SourceAdapter
from src.commons.dedup import ChineseMinHashDeduplicator
from src.commons.heuristics import HeuristicQualityFilter
from src.contracts.domains.document import DocumentEnvelope, IngestSummary, Watermark
from src.contracts.enums.pipeline import DocStatus
from src.repositories.kb_repository import KnowledgeBaseRepository
from src.repositories.state_repository import StateRepository


class IngestService:
    """编排可插拔信源的幂等增量摄取、raw 落盘与 L1 过滤漏斗。"""

    def __init__(
        self,
        state_repo: StateRepository,
        kb_repo: KnowledgeBaseRepository,
        deduplicator: ChineseMinHashDeduplicator,
        heuristic_filter: HeuristicQualityFilter,
    ) -> None:
        self._state_repo = state_repo
        self._kb_repo = kb_repo
        self._deduplicator = deduplicator
        self._heuristic_filter = heuristic_filter
        self._hydrated = False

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
        since = watermark.last_published_at if watermark is not None else None

        docs = adapter.fetch_since(query_key=query_key, keywords=keywords, since=since)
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
