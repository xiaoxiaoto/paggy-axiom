"""P0–P4 质量修复专项单元测试：HTML 主正文提取、多平台全文补全、引用核验与 NLI、Topic 注入与去重。"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from src.agents.proposition_agent import PropositionExtractorAgent
from src.agents.synthesis_agent import DeepSynthesisAgent
from src.clients.base_adapter import SourceAdapter
from src.clients.primary_source_client import PrimarySourceClient
from src.clients.wechat_rss_adapter import WechatRssAdapter
from src.commons.canonicalizer import UrlCanonicalizer
from src.commons.dedup import ChineseMinHashDeduplicator
from src.commons.heuristics import HeuristicQualityFilter
from src.commons.html_extractor import HtmlContentExtractor
from src.contracts.domains.document import AtomicProposition, DocumentEnvelope, PrimaryAnchor, Provenance
from src.contracts.domains.synthesis import CitationEntry, PrimarySourceEvidence
from src.contracts.enums.pipeline import DocStatus, EpistemicStatus, SourceType
from src.repositories.kb_repository import KnowledgeBaseRepository
from src.repositories.state_repository import StateRepository
from src.services.compile_wiki_service import CompileWikiService
from src.services.ingest_service import IngestService


def test_html_content_extractor_strips_scripts_styles_and_extracts_article() -> None:
    """HtmlContentExtractor 应剥离 script/style/nav 样板并优先提取 article 主正文。"""
    raw_html = """
    <html>
      <head>
        <title>Test Tech Post</title>
        <style>.nav { color: red; } :root { --bg: #000; }</style>
        <script type="importmap">{"imports":{"react":"https://cdn.example/react.js"}}</script>
      </head>
      <body>
        <nav>Skip to content Sign in Navigation Menu</nav>
        <article>
          <h1>PagedAttention Deep Dive</h1>
          <p>PagedAttention partitions KV Cache into fixed-size physical blocks to eliminate memory fragmentation
          and enable prefix sharing across concurrent LLM serving requests with measurable TTFT reductions.</p>
        </article>
      </body>
    </html>
    """
    title, text = HtmlContentExtractor.extract_title_and_text(raw_html, max_chars=500)
    assert title == "Test Tech Post"
    assert "PagedAttention partitions KV Cache" in text
    assert "importmap" not in text
    assert "--bg" not in text
    assert "Skip to content" not in text


def test_canonical_source_key_deduplicates_arxiv_variants() -> None:
    """同一篇 arXiv 论文的 abs/html/pdf/版本号/query 变体应归一为同一去重键。"""
    urls = [
        "https://arxiv.org/abs/2612.46279v1",
        "https://arxiv.org/html/2612.46279v1",
        "https://arxiv.org/abs/2612.46279v1?format=abstract",
        "https://arxiv.org/abs/2612.46279",
    ]
    keys = {UrlCanonicalizer.canonical_source_key(u) for u in urls}
    assert keys == {"arxiv:2612.46279"}


def test_rss_adapter_enriches_github_x_arxiv_and_blog_sources() -> None:
    """L1 RSS 适配器在开启全文补全时，应覆盖 GitHub、X/Twitter、arXiv 与博客站点。"""

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://raw.githubusercontent.com/org/repo/HEAD/README.md":
            return httpx.Response(200, text="# Repo README\n" + "Detailed architecture benchmark. " * 20)
        if url == "https://api.github.com/repos/org/repo/issues/42":
            return httpx.Response(200, json={"body": "Full GitHub issue reproduction steps. " * 15})
        if url == "https://api.fxtwitter.com/alice/status/12345":
            return httpx.Response(
                200,
                json={
                    "tweet": {
                        "text": "Deep dive on KV cache quantization in production.",
                        "article": {"title": "KV Cache Notes", "preview_text": "FP8 cuts memory by 50%. " * 10},
                    }
                },
            )
        if url == "https://arxiv.org/html/2612.46279":
            body = "Full arXiv HTML methodology and tables. " * 20
            return httpx.Response(200, text=f"<html><body><article>{body}</article></body></html>")
        if url == "https://blog.example.com/post-1":
            body = "Full blog technical deep dive. " * 20
            return httpx.Response(200, text=f"<html><body><nav>menu</nav><article>{body}</article></body></html>")
        return httpx.Response(404)

    xml_feed = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Multi Source Feed</title>
      <item><title>GH Repo</title><link>https://github.com/org/repo</link><description>short</description></item>
      <item><title>GH Issue</title><link>https://github.com/org/repo/issues/42</link><description>short</description></item>
      <item><title>X Thread</title><link>https://x.com/alice/status/12345</link><description>short</description></item>
      <item><title>arXiv Paper</title><link>https://arxiv.org/abs/2612.46279</link><description>short</description></item>
      <item><title>Tech Blog</title><link>https://blog.example.com/post-1</link><description>short</description></item>
    </channel></rss>
    """

    client = httpx.Client(transport=httpx.MockTransport(_mock_handler))
    adapter = WechatRssAdapter(
        feed_url="https://example.invalid/feed.xml",
        source_name="multi_source",
        http_client=client,
        enrich_full_text=True,
    )
    docs = adapter.parse_feed_xml(xml_text=xml_feed, query_key="all", keywords=[], enrich_full_text=True)
    by_title = {d.title: d.content_markdown for d in docs}

    assert "Detailed architecture benchmark." in by_title["GH Repo"]
    assert "Full GitHub issue reproduction steps." in by_title["GH Issue"]
    assert "FP8 cuts memory by 50%." in by_title["X Thread"]
    assert "Full arXiv HTML methodology and tables." in by_title["arXiv Paper"]
    assert "Full blog technical deep dive." in by_title["Tech Blog"]


def test_primary_source_client_filters_irrelevant_arxiv_acronym_hits() -> None:
    """arXiv 检索应过滤仅命中缩写词（如 HERD）但与查询无关的跨领域论文。"""
    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <title>The High Energy cosmic-Radiation Detection (HERD) Facility onboard Space Station</title>
        <link href="https://arxiv.org/abs/1407.4866v1" />
        <summary>Cosmic ray physics detector on China Space Station.</summary>
      </entry>
      <entry>
        <title>Mitigating Thundering Herd Synchronization in Distributed Clients</title>
        <link href="https://arxiv.org/abs/2401.00001v1" />
        <summary>Randomized jitter breaks thundering herd synchronization spikes.</summary>
      </entry>
    </feed>
    """
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, text=atom_xml)))
    primary = PrimarySourceClient(http_client=client)
    hits = primary.search_arxiv("thundering herd jitter synchronization", max_results=5)

    assert len(hits) == 1
    assert "Thundering Herd" in hits[0].title


def test_verify_citations_ignores_markdown_tables_strips_preamble_and_dedups() -> None:
    """verify_citations 应忽略表格结构行、剥离元话术前缀，并合并重复 arXiv 引用。"""
    dummy_model = FunctionModel(
        lambda _msgs, _info: ModelResponse(
            parts=[TextPart(content="ok")],
            usage=RequestUsage(input_tokens=1, output_tokens=1),
        )
    )
    agent = DeepSynthesisAgent(model=dummy_model)

    now = datetime.now(tz=UTC)
    evidences = [
        PrimarySourceEvidence(
            anchor_type="arxiv",
            url="https://arxiv.org/abs/2612.46279v1",
            title="P1",
            excerpt="e1",
            fetched_at=now,
        ),
        PrimarySourceEvidence(
            anchor_type="arxiv",
            url="https://arxiv.org/html/2612.46279v1",
            title="P1 HTML",
            excerpt="e2",
            fetched_at=now,
        ),
        PrimarySourceEvidence(
            anchor_type="arxiv",
            url="https://arxiv.org/abs/2612.46279v1?format=abstract",
            title="P1 Abs",
            excerpt="e3",
            fetched_at=now,
        ),
    ]
    props = [
        AtomicProposition(
            prop_id="p-1",
            topic="LLM Scheduling Agent",
            statement="LLM 调度代理在四户回放中提高了共启动水平。",
            provenance=Provenance(
                doc_id="d1",
                source_url="https://arxiv.org/abs/2612.46279",
                source_name="arxiv_cs_ai",
                quote="co-starting",
                published_at=now,
            ),
            published_at=now,
            ingested_at=now,
            epistemic_status=EpistemicStatus.SEEDLING,
        )
    ]
    citations = agent._build_citations(props, evidences)
    assert len(citations) == 1
    assert citations[0].ref_id == "p1"

    draft_with_table_and_preamble = (
        "核验通过（100%）。以下为修订后全文，已补齐全部引用。\n\n"
        "---\n\n"
        "# 核心机制分析\n\n"
        "| 标准术语 | 定义要点 | 被替代的模糊表述 | 证据 |\n"
        "|---|---|---|---|\n"
        "| 同时系数 | 群体聚合峰值与个体峰值之和的比值，越低越分散 [^p1] | 共启动增加 | [^p1] |\n\n"
        "```python\nprint('this long code line without citation should be ignored completely')\n```\n\n"
        "在四户家庭 312 条充电任务回放中，LLM 调度代理显著提高了共启动水平[^p1]。"
    )
    cleaned = DeepSynthesisAgent.strip_meta_preamble(draft_with_table_and_preamble)
    assert cleaned.startswith("# 核心机制分析")
    assert "核验通过" not in cleaned

    check = agent.verify_citations(draft_with_table_and_preamble, citations)
    assert check.grounding_rate == 1.0
    assert check.ungrounded_claims == []


def test_semantic_nli_flags_unsupported_citation() -> None:
    """开启 enable_semantic_nli 时，应识别形式贴了引用但原文未支撑的断言。"""

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        tool_name = info.output_tools[0].name
        payload: dict[str, Any] = {
            "verdicts": [
                {
                    "claim": "该方案将延迟降低了 99.9%[^p1]",
                    "ref_id": "p1",
                    "verdict": "UNSUPPORTED",
                    "reason": "原文摘要未提及 99.9% 延迟降幅",
                }
            ]
        }
        return ModelResponse(
            parts=[ToolCallPart(tool_name=tool_name, args=payload)],
            usage=RequestUsage(input_tokens=30, output_tokens=20),
        )

    agent = DeepSynthesisAgent(model=FunctionModel(_handler), enable_semantic_nli=True)
    tokens: list[int] = []
    issues = agent.verify_citations_semantic(
        markdown_body="# 分析\n\n该方案在生产集群中将尾延迟降低了 99.9% 并彻底消除排队[^p1]。",
        ref_to_evidence={"p1": "This paper studies EV charging co-starting without reporting latency."},
        on_tokens=tokens.append,
    )
    assert len(issues) == 1
    assert "UNSUPPORTED" in issues[0]
    assert tokens == [50]


def test_proposition_extractor_injects_existing_topics_into_prompt() -> None:
    """PropositionExtractorAgent 应把已有规范主题列表注入 Prompt，抑制 Topic 碎片化。"""
    captured_prompts: list[str] = []

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for msg in messages:
            if hasattr(msg, "parts"):
                for part in msg.parts:
                    if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                        captured_prompts.append(part.content)
        tool_name = info.output_tools[0].name
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=tool_name,
                    args={"propositions": [{"topic": "LLM Scheduling Agent", "statement": "S1", "quote": "Q1"}]},
                )
            ],
            usage=RequestUsage(input_tokens=20, output_tokens=10),
        )

    extractor = PropositionExtractorAgent(
        model=FunctionModel(_handler),
        primary_source_client=PrimarySourceClient(),
    )
    now = datetime.now(tz=UTC)
    doc = DocumentEnvelope(
        doc_id="d1",
        source_type=SourceType.WECHAT_RSS,
        source_name="arxiv_cs_ai",
        query_key="q1",
        title="Test Paper",
        url="https://arxiv.org/abs/2612.46279",
        canonical_url="https://arxiv.org/abs/2612.46279",
        published_at=now,
        ingested_at=now,
        content_markdown="Body text",
        content_hash="abc",
    )
    props, _ = extractor.extract(doc, "Body text", existing_topics=["LLM Scheduling Agent", "PagedAttention"])
    assert len(props) == 1
    assert "LLM Scheduling Agent" in captured_prompts[0]
    assert "PagedAttention" in captured_prompts[0]
    assert "已有规范主题列表" in captured_prompts[0]


def test_circular_reporting_guard_requires_independent_corroboration() -> None:
    """同文档或仅引用同一篇 arXiv 的二手转述不应触发独立交叉印证升级为 VERIFIED。"""
    now = datetime.now(tz=UTC)
    anchor_v1 = PrimaryAnchor(anchor_type="arxiv", url="https://arxiv.org/abs/2612.46279v1", identifier="2612.46279v1")
    anchor_html = PrimaryAnchor(
        anchor_type="arxiv", url="https://arxiv.org/html/2612.46279v1", identifier="2612.46279v1"
    )
    anchor_other = PrimaryAnchor(
        anchor_type="arxiv", url="https://arxiv.org/abs/2401.00001v1", identifier="2401.00001v1"
    )

    base_prop = AtomicProposition(
        prop_id="p-1",
        topic="LLM Scheduling Agent",
        statement="原命题",
        provenance=Provenance(
            doc_id="doc-a",
            source_url="https://blog-a.example/post",
            source_name="blog_a",
            published_at=now,
        ),
        published_at=now,
        ingested_at=now,
        primary_anchors=[anchor_v1],
    )
    same_doc_prop = base_prop.model_copy(update={"prop_id": "p-2"})
    circular_prop = base_prop.model_copy(
        update={
            "prop_id": "p-3",
            "provenance": Provenance(
                doc_id="doc-b",
                source_url="https://blog-b.example/post",
                source_name="blog_b",
                published_at=now,
            ),
            "primary_anchors": [anchor_html],
        }
    )
    independent_prop = base_prop.model_copy(
        update={
            "prop_id": "p-4",
            "provenance": Provenance(
                doc_id="doc-c",
                source_url="https://blog-c.example/post",
                source_name="blog_c",
                published_at=now,
            ),
            "primary_anchors": [anchor_other],
        }
    )

    assert CompileWikiService._has_independent_corroboration(base_prop, same_doc_prop) is False
    assert CompileWikiService._has_independent_corroboration(base_prop, circular_prop) is False
    assert CompileWikiService._has_independent_corroboration(base_prop, independent_prop) is True


def test_mad_guard_blocks_derived_articles_and_lateness_catches_delayed_docs(tmp_path: Path) -> None:
    """MAD 守卫应拦截 derived: true 派生博文回流；迟到容忍窗口应捕获乱序补发文档且幂等。"""
    now = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
    delayed_time = datetime(2026, 12, 30, 10, 0, tzinfo=UTC)

    derived_doc = DocumentEnvelope(
        doc_id="doc-derived",
        source_type=SourceType.WECHAT_RSS,
        source_name="local_feed",
        query_key="q1",
        title="Derived Synthesis",
        url="https://example.com/post-derived",
        canonical_url="https://example.com/post-derived",
        published_at=now,
        ingested_at=now,
        content_markdown="---\ntitle: Test\nderived: true\n---\n# Synthetic Article\n" + "内容" * 200,
        content_hash="h-derived",
    )
    normal_doc = DocumentEnvelope(
        doc_id="doc-normal",
        source_type=SourceType.WECHAT_RSS,
        source_name="local_feed",
        query_key="q1",
        title="Normal Tech Post",
        url="https://example.com/post-normal",
        canonical_url="https://example.com/post-normal",
        published_at=now,
        ingested_at=now,
        content_markdown="深入剖析 KV Cache 分页内存管理与前缀缓存机制的实测数据与架构权衡。" * 10,
        content_hash="h-normal",
    )
    delayed_doc = DocumentEnvelope(
        doc_id="doc-delayed",
        source_type=SourceType.WECHAT_RSS,
        source_name="local_feed",
        query_key="q1",
        title="Delayed Out-of-Order Post",
        url="https://example.com/post-delayed",
        canonical_url="https://example.com/post-delayed",
        published_at=delayed_time,
        ingested_at=now,
        content_markdown="分布式拥塞控制中的随机化退避机制与多智能体同步外部性实证研究。" * 10,
        content_hash="h-delayed",
    )

    class ListSourceAdapter(SourceAdapter):
        def __init__(self, items: list[DocumentEnvelope]) -> None:
            self._items = items

        def source_key(self) -> str:
            return "test:lateness"

        def fetch_since(
            self,
            query_key: str,
            keywords: list[str],
            since: datetime | None = None,
        ) -> list[DocumentEnvelope]:
            del query_key, keywords
            if since is None:
                return list(self._items)
            return [d for d in self._items if d.published_at > since]

    state_repo = StateRepository(tmp_path / "state.db")
    kb_repo = KnowledgeBaseRepository(tmp_path / "kb")
    service = IngestService(
        state_repo=state_repo,
        kb_repo=kb_repo,
        deduplicator=ChineseMinHashDeduplicator(threshold=0.72),
        heuristic_filter=HeuristicQualityFilter(min_char_count=50),
        allowed_lateness_hours=24,
    )

    # 第一轮：derived_doc 被 MAD 守卫硬拦截（不进 raw/），normal_doc 正常通过
    s1 = service.run(ListSourceAdapter([derived_doc, normal_doc]), query_key="q1", keywords=[])
    assert s1.accepted_count == 1
    assert s1.heuristic_rejected_count == 1
    assert state_repo.count_by_status()[DocStatus.QUALITY_REJECTED.value] == 1
    assert len(list((tmp_path / "kb" / "raw").rglob("*.md"))) == 1

    # 第二轮：乱序补发一篇发布时间早于水位线 2 小时的文档，迟到窗口成功捕获且不重复写入旧文档
    s2 = service.run(ListSourceAdapter([normal_doc, delayed_doc]), query_key="q1", keywords=[])
    assert s2.skipped_existing_count == 1
    assert s2.accepted_count == 1
