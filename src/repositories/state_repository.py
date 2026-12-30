"""SQLite 状态库仓储：持久化水位线、文档状态机、MinHash 签名、原子命题与 Token 预算。"""

import json
import sqlite3
import threading
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

from src.contracts.domains.agent_loop import AgentLoopTrace, LoopStepRecord
from src.contracts.domains.document import (
    AtomicProposition,
    DocumentEnvelope,
    FusionDecision,
    PrimaryAnchor,
    Provenance,
    Watermark,
)
from src.contracts.enums.pipeline import DocStatus, EpistemicStatus, SourceType


class StateRepository:
    """管理 state.db 的持久化、双时态命题表与幂等查询。"""

    _INITIALIZED_DBS: ClassVar[set[tuple[Path, int]]] = set()
    _INIT_LOCK: ClassVar[threading.Lock] = threading.Lock()
    _SCHEMA_SQL: str = """
    CREATE TABLE IF NOT EXISTS watermarks (
        source_key TEXT NOT NULL,
        query_key TEXT NOT NULL,
        last_published_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (source_key, query_key)
    );

    CREATE TABLE IF NOT EXISTS documents (
        doc_id TEXT PRIMARY KEY,
        source_type TEXT NOT NULL,
        source_name TEXT NOT NULL,
        query_key TEXT NOT NULL,
        title TEXT NOT NULL,
        url TEXT NOT NULL,
        canonical_url TEXT NOT NULL UNIQUE,
        author TEXT NOT NULL,
        published_at TEXT NOT NULL,
        ingested_at TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        status TEXT NOT NULL,
        reject_reason TEXT NOT NULL DEFAULT '',
        tags_json TEXT NOT NULL DEFAULT '[]'
    );

    CREATE TABLE IF NOT EXISTS minhash_signatures (
        doc_id TEXT PRIMARY KEY,
        hashvalues_json TEXT NOT NULL,
        FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
    );

    CREATE TABLE IF NOT EXISTS propositions (
        prop_id TEXT PRIMARY KEY,
        topic TEXT NOT NULL,
        statement TEXT NOT NULL,
        doc_id TEXT NOT NULL,
        source_url TEXT NOT NULL,
        source_name TEXT NOT NULL,
        quote TEXT NOT NULL DEFAULT '',
        published_at TEXT NOT NULL,
        ingested_at TEXT NOT NULL,
        epistemic_status TEXT NOT NULL,
        superseded_by TEXT,
        primary_anchors_json TEXT NOT NULL DEFAULT '[]'
    );

    CREATE TABLE IF NOT EXISTS fusion_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        candidate_prop_id TEXT NOT NULL,
        target_prop_id TEXT,
        action TEXT NOT NULL,
        reason TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS derived_articles (
        slug TEXT PRIMARY KEY,
        topic TEXT NOT NULL,
        title TEXT NOT NULL,
        rel_path TEXT NOT NULL,
        grounding_rate REAL NOT NULL DEFAULT 0.0,
        generated_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS token_usage (
        usage_date TEXT PRIMARY KEY,
        total_tokens INTEGER NOT NULL DEFAULT 0
    );

    CREATE TABLE IF NOT EXISTS agent_loop_traces (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        loop_name TEXT NOT NULL,
        subject_key TEXT NOT NULL DEFAULT '',
        iterations INTEGER NOT NULL,
        tool_call_count INTEGER NOT NULL,
        total_tokens INTEGER NOT NULL,
        converged INTEGER NOT NULL,
        stop_reason TEXT NOT NULL,
        steps_json TEXT NOT NULL DEFAULT '[]',
        created_at TEXT NOT NULL
    );

    CREATE INDEX IF NOT EXISTS idx_documents_content_hash ON documents(content_hash);
    CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);
    CREATE INDEX IF NOT EXISTS idx_documents_status_published ON documents(status, published_at);
    CREATE INDEX IF NOT EXISTS idx_propositions_topic ON propositions(topic);
    CREATE INDEX IF NOT EXISTS idx_propositions_topic_published ON propositions(topic, published_at, prop_id);
    CREATE INDEX IF NOT EXISTS idx_derived_articles_topic_gen ON derived_articles(topic, generated_at);
    CREATE INDEX IF NOT EXISTS idx_loop_traces_name ON agent_loop_traces(loop_name);
    """

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._tx_depth = 0
        self._conn = self._open_connection()
        self._init_schema()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self._db_path,
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA cache_size=-65536")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA mmap_size=268435456")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_schema(self) -> None:
        resolved = self._db_path.resolve()
        with self._INIT_LOCK:
            if resolved.exists():
                stat = resolved.stat()
                if stat.st_size > 0 and (resolved, stat.st_ino) in self._INITIALIZED_DBS:
                    return
            with self._lock:
                self._conn.executescript(self._SCHEMA_SQL)
            if resolved.exists():
                self._INITIALIZED_DBS.add((resolved, resolved.stat().st_ino))

    @contextmanager
    def _write_tx(self) -> Generator[sqlite3.Connection]:
        with self._lock:
            is_outer = self._tx_depth == 0
            if is_outer:
                self._conn.execute("BEGIN")
            self._tx_depth += 1
            try:
                yield self._conn
            except Exception:
                self._tx_depth -= 1
                if is_outer and self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
            else:
                self._tx_depth -= 1
                if is_outer and self._conn.in_transaction:
                    self._conn.execute("COMMIT")

    def _row_to_proposition(self, row: sqlite3.Row) -> AtomicProposition:
        anchors_raw = json.loads(str(row["primary_anchors_json"]))
        anchors = [PrimaryAnchor.model_validate(item) for item in anchors_raw]
        published_at = datetime.fromisoformat(str(row["published_at"]))
        ingested_at = datetime.fromisoformat(str(row["ingested_at"]))
        return AtomicProposition(
            prop_id=str(row["prop_id"]),
            topic=str(row["topic"]),
            statement=str(row["statement"]),
            provenance=Provenance(
                doc_id=str(row["doc_id"]),
                source_url=str(row["source_url"]),
                source_name=str(row["source_name"]),
                quote=str(row["quote"]),
                published_at=published_at,
            ),
            published_at=published_at,
            ingested_at=ingested_at,
            epistemic_status=EpistemicStatus(str(row["epistemic_status"])),
            superseded_by=str(row["superseded_by"]) if row["superseded_by"] is not None else None,
            primary_anchors=anchors,
        )

    def close(self) -> None:
        """显式关闭底层 SQLite 连接。"""
        with self._lock:
            self._conn.close()

    @contextmanager
    def transaction(self) -> Generator[None]:
        """将多次写操作合并为单次 SQLite 事务提交，显著降低 fsync 开销。"""
        with self._write_tx():
            yield

    def get_watermark(self, source_key: str, query_key: str) -> Watermark | None:
        """读取指定 (source_key, query_key) 的增量水位线。"""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT source_key, query_key, last_published_at, updated_at
                FROM watermarks
                WHERE source_key = ? AND query_key = ?
                """,
                (source_key, query_key),
            ).fetchone()
        if row is None:
            return None
        return Watermark(
            source_key=str(row["source_key"]),
            query_key=str(row["query_key"]),
            last_published_at=datetime.fromisoformat(str(row["last_published_at"])),
            updated_at=datetime.fromisoformat(str(row["updated_at"])),
        )

    def upsert_watermark(self, watermark: Watermark) -> None:
        """仅当新水位线前进时更新持久化游标。"""
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO watermarks (source_key, query_key, last_published_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(source_key, query_key) DO UPDATE SET
                    last_published_at = excluded.last_published_at,
                    updated_at = excluded.updated_at
                WHERE excluded.last_published_at > watermarks.last_published_at
                """,
                (
                    watermark.source_key,
                    watermark.query_key,
                    watermark.last_published_at.isoformat(),
                    watermark.updated_at.isoformat(),
                ),
            )

    def exists_by_doc_id(self, doc_id: str) -> bool:
        """判断文档是否已入库（按规范化 URL 生成的稳定 doc_id）。"""
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM documents WHERE doc_id = ? LIMIT 1",
                (doc_id,),
            ).fetchone()
        return row is not None

    def get_existing_doc_ids(self, doc_ids: list[str]) -> set[str]:
        """批量查询已入库的 doc_id 集合。"""
        if not doc_ids:
            return set()
        unique_ids = list(dict.fromkeys(doc_ids))
        found: set[str] = set()
        with self._lock:
            for start in range(0, len(unique_ids), 500):
                chunk = unique_ids[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"SELECT doc_id FROM documents WHERE doc_id IN ({placeholders})",
                    chunk,
                ).fetchall()
                found.update(str(r["doc_id"]) for r in rows)
        return found

    def find_by_content_hash(self, content_hash: str) -> str | None:
        """按正文精确哈希查找已存在文档 ID。"""
        with self._lock:
            row = self._conn.execute(
                "SELECT doc_id FROM documents WHERE content_hash = ? LIMIT 1",
                (content_hash,),
            ).fetchone()
        return str(row["doc_id"]) if row is not None else None

    def get_existing_content_hashes(self, content_hashes: list[str]) -> dict[str, str]:
        """批量按正文哈希查找已存在文档 ID 映射（content_hash -> doc_id）。"""
        if not content_hashes:
            return {}
        unique_hashes = list(dict.fromkeys(content_hashes))
        found: dict[str, str] = {}
        with self._lock:
            for start in range(0, len(unique_hashes), 500):
                chunk = unique_hashes[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"SELECT content_hash, doc_id FROM documents WHERE content_hash IN ({placeholders})",
                    chunk,
                ).fetchall()
                for r in rows:
                    h = str(r["content_hash"])
                    if h not in found:
                        found[h] = str(r["doc_id"])
        return found

    def save_document(self, doc: DocumentEnvelope, reject_reason: str = "") -> None:
        """幂等保存文档元数据与流水线状态。"""
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, source_type, source_name, query_key, title, url,
                    canonical_url, author, published_at, ingested_at,
                    content_hash, status, reject_reason, tags_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    status = excluded.status,
                    reject_reason = excluded.reject_reason
                """,
                (
                    doc.doc_id,
                    doc.source_type.value,
                    doc.source_name,
                    doc.query_key,
                    doc.title,
                    doc.url,
                    doc.canonical_url,
                    doc.author,
                    doc.published_at.isoformat(),
                    doc.ingested_at.isoformat(),
                    doc.content_hash,
                    doc.status.value,
                    reject_reason,
                    json.dumps(doc.tags, ensure_ascii=False),
                ),
            )

    def update_document_status(self, doc_id: str, status: DocStatus, reject_reason: str = "") -> None:
        """更新文档在流水线中的状态。"""
        with self._write_tx() as conn:
            conn.execute(
                "UPDATE documents SET status = ?, reject_reason = ? WHERE doc_id = ?",
                (status.value, reject_reason, doc_id),
            )

    def list_documents_by_status(self, status: DocStatus, limit: int = 50) -> list[DocumentEnvelope]:
        """按状态列出待处理文档（不含正文，正文由 KnowledgeBaseRepository 从 raw/ 读取）。"""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT doc_id, source_type, source_name, query_key, title, url,
                       canonical_url, author, published_at, ingested_at,
                       content_hash, status, tags_json
                FROM documents
                WHERE status = ?
                ORDER BY published_at ASC
                LIMIT ?
                """,
                (status.value, limit),
            ).fetchall()
        return [
            DocumentEnvelope(
                doc_id=str(r["doc_id"]),
                source_type=SourceType(str(r["source_type"])),
                source_name=str(r["source_name"]),
                query_key=str(r["query_key"]),
                title=str(r["title"]),
                url=str(r["url"]),
                canonical_url=str(r["canonical_url"]),
                author=str(r["author"]),
                published_at=datetime.fromisoformat(str(r["published_at"])),
                ingested_at=datetime.fromisoformat(str(r["ingested_at"])),
                content_markdown="",
                content_hash=str(r["content_hash"]),
                status=DocStatus(str(r["status"])),
                tags=[str(t) for t in json.loads(str(r["tags_json"]))],
            )
            for r in rows
        ]

    def save_minhash_signature(self, doc_id: str, hashvalues: list[int]) -> None:
        """持久化文档的 MinHash 签名用于后续增量近重复检索。"""
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO minhash_signatures (doc_id, hashvalues_json)
                VALUES (?, ?)
                """,
                (doc_id, json.dumps(hashvalues)),
            )

    def load_all_minhash_signatures(self) -> list[tuple[str, list[int]]]:
        """加载所有已通过文档的 MinHash 签名以重建内存 LSH 索引。"""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT m.doc_id, m.hashvalues_json
                FROM minhash_signatures m
                JOIN documents d ON d.doc_id = m.doc_id
                WHERE d.status IN (?, ?, ?)
                """,
                (
                    DocStatus.ACCEPTED.value,
                    DocStatus.EXTRACTED.value,
                    DocStatus.COMPILED.value,
                ),
            ).fetchall()
        return [(str(r["doc_id"]), json.loads(str(r["hashvalues_json"]))) for r in rows]

    def save_proposition(self, prop: AtomicProposition) -> None:
        """持久化或更新原子命题（严禁写入 derived 状态命题到事实层）。"""
        if prop.epistemic_status == EpistemicStatus.DERIVED:
            raise ValueError("防自噬红线：禁止将 derived 派生内容写入事实命题层。")
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO propositions (
                    prop_id, topic, statement, doc_id, source_url, source_name,
                    quote, published_at, ingested_at, epistemic_status,
                    superseded_by, primary_anchors_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(prop_id) DO UPDATE SET
                    statement = excluded.statement,
                    epistemic_status = excluded.epistemic_status,
                    superseded_by = excluded.superseded_by,
                    primary_anchors_json = excluded.primary_anchors_json
                """,
                (
                    prop.prop_id,
                    prop.topic,
                    prop.statement,
                    prop.provenance.doc_id,
                    prop.provenance.source_url,
                    prop.provenance.source_name,
                    prop.provenance.quote,
                    prop.published_at.isoformat(),
                    prop.ingested_at.isoformat(),
                    prop.epistemic_status.value,
                    prop.superseded_by,
                    json.dumps([a.model_dump() for a in prop.primary_anchors], ensure_ascii=False),
                ),
            )

    def mark_proposition_superseded(self, old_prop_id: str, new_prop_id: str) -> None:
        """双时态冲突处理：标记旧命题为 SUPERSEDED 并指向新命题，不物理删除。"""
        with self._write_tx() as conn:
            conn.execute(
                """
                UPDATE propositions
                SET epistemic_status = ?, superseded_by = ?
                WHERE prop_id = ?
                """,
                (EpistemicStatus.SUPERSEDED.value, new_prop_id, old_prop_id),
            )

    def list_propositions_by_topic(self, topic: str) -> list[AtomicProposition]:
        """按主题列出全部原子命题（按发布时间升序）。"""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM propositions
                WHERE topic = ?
                ORDER BY published_at ASC, prop_id ASC
                """,
                (topic,),
            ).fetchall()
        return [self._row_to_proposition(r) for r in rows]

    def record_fusion(self, decision: FusionDecision) -> None:
        """记录 MemOps 融合审计日志。"""
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO fusion_logs (candidate_prop_id, target_prop_id, action, reason, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    decision.candidate_prop_id,
                    decision.target_prop_id,
                    decision.action.value,
                    decision.reason,
                    datetime.now(tz=UTC).isoformat(),
                ),
            )

    def save_derived_article_record(
        self,
        slug: str,
        topic: str,
        title: str,
        rel_path: str,
        grounding_rate: float,
        generated_at: datetime,
    ) -> None:
        """记录派生技术博文元数据（仅用于 Wiki 反向链接，不入事实命题层）。"""
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO derived_articles (slug, topic, title, rel_path, grounding_rate, generated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(slug) DO UPDATE SET
                    title = excluded.title,
                    rel_path = excluded.rel_path,
                    grounding_rate = excluded.grounding_rate,
                    generated_at = excluded.generated_at
                """,
                (slug, topic, title, rel_path, grounding_rate, generated_at.isoformat()),
            )

    def list_derived_articles_by_topic(self, topic: str) -> list[dict[str, str]]:
        """列出某主题下已沉淀的派生技术博文。"""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT slug, title, rel_path, generated_at
                FROM derived_articles
                WHERE topic = ?
                ORDER BY generated_at DESC
                """,
                (topic,),
            ).fetchall()
        return [
            {
                "slug": str(r["slug"]),
                "title": str(r["title"]),
                "rel_path": str(r["rel_path"]),
                "generated_at": str(r["generated_at"]),
            }
            for r in rows
        ]

    def list_topic_stats(self) -> list[dict[str, int | str]]:
        """汇总所有主题的活跃命题数与过时命题数。"""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    topic,
                    SUM(CASE WHEN epistemic_status != 'superseded' THEN 1 ELSE 0 END) AS active_count,
                    SUM(CASE WHEN epistemic_status = 'superseded' THEN 1 ELSE 0 END) AS superseded_count
                FROM propositions
                GROUP BY topic
                ORDER BY active_count DESC, topic ASC
                """
            ).fetchall()
        return [
            {
                "topic": str(r["topic"]),
                "active_count": int(r["active_count"] or 0),
                "superseded_count": int(r["superseded_count"] or 0),
            }
            for r in rows
        ]

    def add_token_usage(self, tokens: int) -> int:
        """累加当日 Token 消耗并返回最新总量。"""
        today = datetime.now(tz=UTC).strftime("%Y-%m-%d")
        with self._write_tx() as conn:
            row = conn.execute(
                """
                INSERT INTO token_usage (usage_date, total_tokens)
                VALUES (?, ?)
                ON CONFLICT(usage_date) DO UPDATE SET
                    total_tokens = token_usage.total_tokens + excluded.total_tokens
                RETURNING total_tokens
                """,
                (today, max(tokens, 0)),
            ).fetchone()
        return int(row["total_tokens"]) if row is not None else 0

    def get_daily_token_usage(self) -> int:
        """查询当日已消耗 Token 总量。"""
        today = datetime.now(tz=UTC).strftime("%Y-%m-%d")
        with self._lock:
            row = self._conn.execute(
                "SELECT total_tokens FROM token_usage WHERE usage_date = ?",
                (today,),
            ).fetchone()
        return int(row["total_tokens"]) if row is not None else 0

    def count_by_status(self) -> dict[str, int]:
        """统计各状态文档数量。"""
        with self._lock:
            rows = self._conn.execute("SELECT status, COUNT(*) AS cnt FROM documents GROUP BY status").fetchall()
        return {str(r["status"]): int(r["cnt"]) for r in rows}

    def save_loop_trace(self, trace: AgentLoopTrace) -> None:
        """持久化 Agent Loop 执行轨迹用于审计与问题排查。"""
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO agent_loop_traces (
                    loop_name, subject_key, iterations, tool_call_count,
                    total_tokens, converged, stop_reason, steps_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.loop_name,
                    trace.subject_key,
                    trace.iterations,
                    trace.tool_call_count,
                    trace.total_tokens,
                    1 if trace.converged else 0,
                    trace.stop_reason,
                    json.dumps([step.model_dump() for step in trace.steps], ensure_ascii=False),
                    trace.created_at.isoformat(),
                ),
            )

    def list_loop_traces(self, loop_name: str | None = None, limit: int = 20) -> list[AgentLoopTrace]:
        """按时间倒序查询最近的 Agent Loop 执行轨迹。"""
        bounded_limit = max(1, min(limit, 200))
        with self._lock:
            if loop_name:
                rows = self._conn.execute(
                    """
                    SELECT * FROM agent_loop_traces
                    WHERE loop_name = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (loop_name, bounded_limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM agent_loop_traces
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (bounded_limit,),
                ).fetchall()
        traces: list[AgentLoopTrace] = []
        for row in rows:
            steps_raw = json.loads(str(row["steps_json"]))
            traces.append(
                AgentLoopTrace(
                    loop_name=str(row["loop_name"]),
                    subject_key=str(row["subject_key"]),
                    iterations=int(row["iterations"]),
                    tool_call_count=int(row["tool_call_count"]),
                    total_tokens=int(row["total_tokens"]),
                    converged=bool(row["converged"]),
                    stop_reason=str(row["stop_reason"]),
                    steps=[LoopStepRecord.model_validate(item) for item in steps_raw],
                    created_at=datetime.fromisoformat(str(row["created_at"])),
                )
            )
        return traces
