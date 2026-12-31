"""多数据源异步并发收集与高质量 LLM Wiki 准入门禁单元测试。"""

import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from src.agents.fusion_agent import KnowledgeFusionAgent
from src.agents.judge_agent import RubricJudgeAgent
from src.agents.proposition_agent import PropositionExtractorAgent
from src.clients.academic_search_adapter import AcademicSearchAdapter
from src.clients.adapter_factory import SourceAdapterFactory
from src.clients.arxiv_search_adapter import ArxivSearchAdapter
from src.clients.base_adapter import SourceAdapter
from src.clients.github_search_adapter import GithubSearchAdapter
from src.clients.primary_source_client import PrimarySourceClient
from src.clients.reddit_adapter import RedditAdapter
from src.commons.canonicalizer import UrlCanonicalizer
from src.commons.dedup import ChineseMinHashDeduplicator
from src.commons.heuristics import HeuristicQualityFilter
from src.contracts.domains.document import DocumentEnvelope
from src.contracts.enums.pipeline import DocStatus, SourceType
from src.contracts.errors.axiom import AdapterFetchError
from src.repositories.kb_repository import KnowledgeBaseRepository
from src.repositories.state_repository import StateRepository
from src.services.compile_wiki_service import CompileWikiService
from src.services.ingest_service import IngestService


class AsyncDelayedAdapter(SourceAdapter):
    """用于验证异步并发拉取与跨源去重的测试适配器。"""

    def __init__(
        self,
        key: str,
        docs: list[DocumentEnvelope],
        delay_seconds: float = 0.08,
        should_fail: bool = False,
    ) -> None:
        self._key = key
        self._docs = docs
        self._delay_seconds = delay_seconds
        self._should_fail = should_fail

    def source_key(self) -> str:
        return self._key

    def fetch_since(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        if self._should_fail:
            raise AdapterFetchError(f"{self._key} network timeout")
        return list(self._docs)

    async def fetch_since_async(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        await asyncio.sleep(self._delay_seconds)
        if self._should_fail:
            raise AdapterFetchError(f"{self._key} network timeout")
        return list(self._docs)


def _make_doc(
    url: str,
    title: str,
    body: str,
    source_type: SourceType = SourceType.HACKER_NEWS,
    source_name: str = "hn",
    published_at: datetime | None = None,
) -> DocumentEnvelope:
    canon = UrlCanonicalizer.canonicalize_url(url)
    now = published_at or datetime(2026, 12, 30, 8, 0, tzinfo=UTC)
    return DocumentEnvelope(
        doc_id=UrlCanonicalizer.make_doc_id(canon),
        source_type=source_type,
        source_name=source_name,
        query_key="default",
        title=title,
        url=url,
        canonical_url=canon,
        author="tester",
        published_at=now,
        ingested_at=datetime.now(tz=UTC),
        content_markdown=body,
        content_hash=UrlCanonicalizer.content_hash(body),
    )


def test_async_batch_ingest_runs_concurrently_dedups_and_isolates_failures(tmp_path: Path) -> None:
    """多数据源应异步并发拉取、跨源去重，且单源故障不影响其他信源落库。"""
    body_a = (
        "在大模型推理系统中，PagedAttention 通过非连续物理块显著降低 KV Cache 显存碎片率，"
        "并在高并发前缀缓存与 Chunked Prefill 场景下提升吞吐超过 1.6 倍。"
        "结合 FP8 量化与异步调度，生产集群首字延迟下降 38%，论文见 arXiv:2309.06180。"
    )
    body_b = (
        "分布式存储引擎 Raft 共识协议通过 Leader 选举、日志复制与任期号单调递增保证线性一致性。"
        "在多副本写入路径上，批量提交与 Pipeline 复制可把尾延迟从 45ms 降至 12ms，"
        "并利用 PreVote 机制避免网络分区节点重连触发无谓选举风暴，详见 RFC 9000 与论文实践。"
    )

    doc_src1 = _make_doc("https://example.com/a1", "PagedAttention 架构实践", body_a, SourceType.HACKER_NEWS, "hn")
    # 不同 URL 但正文完全一致，用于验证跨源去重
    doc_src2_dup = _make_doc(
        "https://mirror.example.org/a1-repost",
        "转载 PagedAttention",
        body_a,
        SourceType.REDDIT,
        "reddit",
    )
    doc_src2_new = _make_doc("https://example.com/b1", "Raft 尾延迟优化", body_b, SourceType.REDDIT, "reddit")

    adapter_ok_1 = AsyncDelayedAdapter("hacker_news:hn", [doc_src1], delay_seconds=0.08)
    adapter_ok_2 = AsyncDelayedAdapter("reddit:r_systems", [doc_src2_dup, doc_src2_new], delay_seconds=0.08)
    adapter_fail = AsyncDelayedAdapter("lobsters:systems", [], delay_seconds=0.08, should_fail=True)

    state_repo = StateRepository(tmp_path / "state.db")
    kb_repo = KnowledgeBaseRepository(tmp_path / "kb")
    service = IngestService(
        state_repo=state_repo,
        kb_repo=kb_repo,
        deduplicator=ChineseMinHashDeduplicator(threshold=0.72, num_perm=128, ngram=3),
        heuristic_filter=HeuristicQualityFilter(min_char_count=80, max_ad_hits=2),
    )

    started = time.perf_counter()
    batch = service.run_batch(
        targets=[
            (adapter_ok_1, "default", []),
            (adapter_ok_2, "default", []),
            (adapter_fail, "default", []),
        ],
        max_concurrency=3,
    )
    elapsed = time.perf_counter() - started

    # 3 个 0.08s 的异步源并发执行，总耗时应远低于串行 0.24s
    assert elapsed < 0.20
    assert batch.total_sources == 3
    assert batch.succeeded_sources == 2
    assert batch.failed_sources == 1
    assert batch.fetched_count == 3
    assert batch.accepted_count == 2
    assert batch.dedup_rejected_count == 1
    assert any("network timeout" in s.error for s in batch.source_summaries)


def test_source_adapter_factory_loads_default_and_filtered_config(tmp_path: Path) -> None:
    """SourceAdapterFactory 应能解析默认 sources.json 并跳过 enabled=false 的信源。"""
    default_cfg = Path("configs/sources.json")
    assert default_cfg.is_file()
    default_built = SourceAdapterFactory.build_from_config(default_cfg)
    assert len(default_built) >= 5

    custom_cfg = tmp_path / "sources.json"
    custom_cfg.write_text(
        json.dumps(
            [
                {"enabled": True, "source_type": "hacker_news", "source_name": "hn_top", "min_points": 40},
                {"enabled": False, "source_type": "lobsters", "source_name": "disabled_lobsters"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    built = SourceAdapterFactory.build_from_config(custom_cfg, only_enabled=True)
    assert len(built) == 1
    assert built[0][1].source_key() == "hacker_news:hn_top"


def test_rubric_judge_blocks_high_average_with_low_single_dimension() -> None:
    """即使四维均分 >= 4.0，只要任一维度低于底线（3.0）也应拒绝进入 LLM Wiki。"""

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={
                        "technical_depth": 4.8,
                        "primary_evidence": 2.0,
                        "reproducibility": 4.6,
                        "information_gain": 4.6,
                        "rationale": "缺少一手证据支撑",
                    },
                )
            ],
            usage=RequestUsage(input_tokens=30, output_tokens=20),
        )

    doc = _make_doc("https://example.com/no-primary", "无一手依据文章", "这是一篇缺少论文与数据依据的文章。")
    judge = RubricJudgeAgent(model=FunctionModel(_handler), pass_score=4.0, min_dimension_score=3.0)
    score, _ = judge.evaluate(doc, doc.content_markdown)

    assert score.overall_score == 4.0
    assert score.passed is False
    assert "低于底线" in score.rationale


def test_compile_wiki_quality_gate_holds_low_evidence_topic_until_promoted(tmp_path: Path) -> None:
    """启用高质量落盘门禁时，未达标的主题先留孵化池不落 Wiki，补充一手锚点与命题后自动晋升落盘。"""
    state_repo = StateRepository(tmp_path / "state.db")
    kb_repo = KnowledgeBaseRepository(tmp_path / "kb")

    doc_1 = _make_doc(
        "https://example.com/kv-1",
        "KV Cache 观察笔记",
        "在长上下文推理中，KV Cache 显存占用随序列长度线性增长。",
        published_at=datetime(2026, 12, 29, 8, 0, tzinfo=UTC),
    )
    doc_1.status = DocStatus.ACCEPTED
    kb_repo.save_raw(doc_1)
    state_repo.save_document(doc_1)

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        instructions = info.instructions or ""
        out_name = info.output_tools[0].name

        def _out(payload: dict[str, Any]) -> ModelResponse:
            return ModelResponse(
                parts=[ToolCallPart(tool_name=out_name, args=payload)],
                usage=RequestUsage(input_tokens=30, output_tokens=20),
            )

        if "Rubric-Based LLM-as-a-Judge" in instructions:
            return _out(
                {
                    "technical_depth": 4.5,
                    "primary_evidence": 4.0,
                    "reproducibility": 4.0,
                    "information_gain": 4.5,
                    "rationale": "高质量硬核文章",
                }
            )
        if "Atomic Proposition Extractor" in instructions:
            return _out(
                {
                    "propositions": [
                        {
                            "topic": "KV Cache",
                            "statement": "KV Cache 显存占用随上下文长度线性增长。",
                            "quote": "KV Cache 显存占用随序列长度线性增长。",
                        }
                    ]
                }
            )
        return _out({"action": "ADD", "target_prop_id": None, "merged_statement": "", "reason": "新增命题"})

    model = FunctionModel(_handler)
    service = CompileWikiService(
        state_repo=state_repo,
        kb_repo=kb_repo,
        judge_agent=RubricJudgeAgent(model, pass_score=4.0, min_dimension_score=3.0),
        extractor_agent=PropositionExtractorAgent(model, PrimarySourceClient()),
        fusion_agent=KnowledgeFusionAgent(model),
        git_auto_commit=False,
        wiki_min_active_propositions=2,
        wiki_require_primary_anchor=True,
    )

    # 第 1 篇：仅有 1 条命题且无一手锚点 -> 留在 SQLite 孵化池，不落盘 wiki/topics/
    first = service.run(limit=10)
    assert first.compiled_docs == 1
    assert first.propositions_added == 1
    assert first.updated_topics == []
    assert not (tmp_path / "kb" / "wiki" / "topics" / "kv-cache.md").exists()

    # 第 2 篇：包含 arXiv 一手锚点 -> 达到 2 条命题 + 一手锚点门槛，自动晋升落盘 LLM Wiki
    doc_2 = _make_doc(
        "https://example.com/kv-2",
        "PagedAttention 一手论文解读",
        "论文 arXiv:2309.06180 提出 PagedAttention 分页管理 KV Cache，消除显存碎片。",
        published_at=datetime(2026, 12, 30, 8, 0, tzinfo=UTC),
    )
    doc_2.status = DocStatus.ACCEPTED
    kb_repo.save_raw(doc_2)
    state_repo.save_document(doc_2)

    second = service.run(limit=10)
    assert second.compiled_docs == 1
    assert second.updated_topics == ["KV Cache"]
    assert (tmp_path / "kb" / "wiki" / "topics" / "kv-cache.md").exists()
    assert (tmp_path / "kb" / "wiki" / "index.md").exists()


def test_active_search_adapters_and_reddit_rss_fallback() -> None:
    """验证 arXiv Search、OpenAlex 学术图谱、GitHub Search 适配器与 Reddit 403 RSS 回退。"""
    arxiv_atom = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2601.12345v1</id>
        <link href="https://arxiv.org/abs/2601.12345" rel="alternate" type="text/html"/>
        <title>Personal LLM Agents with Long-Term Episodic Memory</title>
        <summary>
          We present a personal agent architecture with hierarchical episodic memory and tool verification.
        </summary>
        <published>2026-12-20T00:00:00Z</published>
        <author><name>Alice Smith</name></author>
        <category term="cs.AI"/>
      </entry>
    </feed>"""

    arxiv_client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, text=arxiv_atom)))
    arxiv_docs = ArxivSearchAdapter(http_client=arxiv_client).fetch_since("personal_agent", ["personal agent"])
    assert len(arxiv_docs) == 1
    assert arxiv_docs[0].source_type == SourceType.ARXIV_SEARCH
    assert "arxiv.org/abs/2601.12345" in arxiv_docs[0].content_markdown

    openalex_payload = {
        "results": [
            {
                "id": "https://openalex.org/W12345",
                "doi": "https://doi.org/10.1000/personal-agent",
                "display_name": "Benchmarking Personal AI Agents",
                "cited_by_count": 42,
                "publication_date": "2026-11-15",
                "authorships": [{"author": {"display_name": "Bob Lee"}}],
                "abstract_inverted_index": {
                    "Personal": [0],
                    "agents": [1],
                    "require": [2],
                    "reliable": [3],
                    "memory,": [4],
                    "tool": [5],
                    "use,": [6],
                    "privacy": [7],
                    "isolation,": [8],
                    "and": [9, 16],
                    "long-horizon": [10],
                    "planning": [11],
                    "benchmarks": [12],
                    "across": [13],
                    "real": [14],
                    "desktop": [15],
                    "mobile": [17],
                    "environments": [18],
                    "with": [19],
                    "verifiable": [20],
                    "execution": [21],
                    "traces.": [22],
                },
            }
        ]
    }
    oa_client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=openalex_payload)))
    oa_docs = AcademicSearchAdapter(http_client=oa_client, min_citations=10).fetch_since(
        "personal_agent", ["personal agent"]
    )
    assert len(oa_docs) == 1
    assert oa_docs[0].source_type == SourceType.SEMANTIC_SCHOLAR
    assert "Citations**: 42" in oa_docs[0].content_markdown

    def _gh_transport(req: httpx.Request) -> httpx.Response:
        if "api.github.com/search/repositories" in str(req.url):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "full_name": "acme/personal-agent",
                            "html_url": "https://github.com/acme/personal-agent",
                            "description": "Local-first personal agent runtime with sandboxed tool execution",
                            "stargazers_count": 1500,
                            "language": "Python",
                            "default_branch": "main",
                            "pushed_at": "2026-12-28T00:00:00Z",
                            "topics": ["personal-agent", "llm"],
                        }
                    ]
                },
            )
        return httpx.Response(200, text="# Personal Agent\n\n" + ("Architecture details and benchmarks. " * 20))

    gh_client = httpx.Client(transport=httpx.MockTransport(_gh_transport))
    gh_docs = GithubSearchAdapter(http_client=gh_client, min_stars=100).fetch_since(
        "personal_agent", ["personal agent"]
    )
    assert len(gh_docs) == 1
    assert gh_docs[0].source_type == SourceType.GITHUB_SEARCH
    assert "Stars**: 1500" in gh_docs[0].content_markdown

    reddit_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <title>Personal Agent memory benchmark</title>
        <link href="https://www.reddit.com/r/LocalLLaMA/comments/abc/personal_agent/"/>
        <updated>2026-12-29T10:00:00+00:00</updated>
        <summary>Detailed benchmark of local personal agent frameworks with memory persistence.</summary>
      </entry>
    </feed>"""

    def _reddit_transport(req: httpx.Request) -> httpx.Response:
        if str(req.url).endswith(".json?limit=25"):
            return httpx.Response(403, text="Blocked")
        return httpx.Response(200, text=reddit_rss)

    reddit_client = httpx.Client(transport=httpx.MockTransport(_reddit_transport))
    reddit_docs = RedditAdapter(subreddit="LocalLLaMA", http_client=reddit_client).fetch_since(
        "personal_agent", ["personal agent"]
    )
    assert len(reddit_docs) == 1
    assert reddit_docs[0].source_type == SourceType.REDDIT
