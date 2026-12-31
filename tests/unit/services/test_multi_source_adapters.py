"""多平台信源适配器（GitHub/HN/X/Lobste.rs/Reddit/HF/OPML/YouTube/Podcast/RFC）离线单元测试。"""

from datetime import UTC, datetime
from pathlib import Path

import httpx

from src.apps.clis.__main__ import build_adapter, build_parser
from src.clients.github_adapter import GithubAdapter
from src.clients.hackernews_adapter import HackerNewsAdapter
from src.clients.hf_papers_adapter import HuggingFacePapersAdapter
from src.clients.lobsters_adapter import LobstersAdapter
from src.clients.opml_adapter import OpmlRssAdapter
from src.clients.podcast_adapter import PodcastAdapter
from src.clients.primary_source_client import PrimarySourceClient
from src.clients.reddit_adapter import RedditAdapter
from src.clients.rfc_adapter import RfcSpecAdapter
from src.clients.x_adapter import XAdapter
from src.clients.youtube_adapter import YouTubeAdapter
from src.contracts.enums.pipeline import SourceType


def test_github_adapter_fetches_releases_atom_and_readme() -> None:
    """GithubAdapter 应通过免限流 Releases Atom 与 Raw README 构造 DocumentEnvelope。"""
    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <title>v0.7.0 V1 Engine Release</title>
        <link href="https://github.com/vllm-project/vllm/releases/tag/v0.7.0" />
        <updated>2026-12-30T08:00:00Z</updated>
        <content type="html">&lt;p&gt;vLLM V1 engine introduces zero-overhead scheduling.&lt;/p&gt;</content>
      </entry>
    </feed>
    """

    def _handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/releases.atom"):
            return httpx.Response(200, text=atom_xml)
        if str(request.url).endswith("/README.md"):
            return httpx.Response(200, text="# vLLM\nFast and easy LLM serving with PagedAttention.")
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    adapter = GithubAdapter(repo="vllm-project/vllm", include_readme=True, http_client=client)
    docs = adapter.fetch_since(query_key="llm_infra", keywords=["vLLM"])

    assert adapter.source_key() == "github:vllm-project/vllm"
    assert len(docs) == 2
    assert all(d.source_type == SourceType.GITHUB for d in docs)
    assert any("zero-overhead scheduling" in d.content_markdown for d in docs)
    assert any("PagedAttention" in d.content_markdown for d in docs)


def test_hackernews_adapter_fetches_and_enriches_linked_page() -> None:
    """HackerNewsAdapter 应调用 Algolia API 并补全目标链接的主正文。"""

    def _handler(request: httpx.Request) -> httpx.Response:
        if "hn.algolia.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "objectID": "999",
                            "title": "Deep Dive into KV Cache Quantization",
                            "url": "https://blog.example.com/kv-cache",
                            "author": "alice",
                            "points": 120,
                            "num_comments": 45,
                            "created_at_i": int(datetime(2026, 12, 30, 9, 0, tzinfo=UTC).timestamp()),
                        }
                    ]
                },
            )
        if str(request.url) == "https://blog.example.com/kv-cache":
            return httpx.Response(
                200,
                text="<html><body><article>" + "FP8 KV cache reduces VRAM by 50%. " * 12 + "</article></body></html>",
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    adapter = HackerNewsAdapter(min_points=50, http_client=client)
    docs = adapter.fetch_since(query_key="llm", keywords=["KV Cache"])

    assert adapter.source_key() == "hacker_news:hacker_news"
    assert len(docs) == 1
    assert docs[0].source_type == SourceType.HACKER_NEWS
    assert "FP8 KV cache reduces VRAM by 50%." in docs[0].content_markdown


def test_x_adapter_fetches_status_and_article_via_fxtwitter() -> None:
    """XAdapter 应通过 fxtwitter API 提取公开帖子正文与 X Article 预览。"""

    def _handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://api.fxtwitter.com/karpathy/status/1886192184808149383":
            return httpx.Response(
                200,
                json={
                    "code": 200,
                    "tweet": {
                        "created_at": "Mon Feb 03 00:00:00 +0000 2025",
                        "text": "Deep dive on LLM post-training and RLHF.",
                        "author": {"screen_name": "karpathy"},
                        "article": {"title": "Post-Training Notes", "preview_text": "Reward models and GRPO details."},
                    },
                },
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    adapter = XAdapter(
        status_urls=["https://x.com/karpathy/status/1886192184808149383"],
        http_client=client,
    )
    docs = adapter.fetch_since(query_key="ai", keywords=["LLM"])

    assert adapter.source_key() == "x:x_status"
    assert len(docs) == 1
    assert docs[0].source_type == SourceType.X
    assert "GRPO details" in docs[0].content_markdown


def test_lobsters_adapter_filters_score_and_enriches_link() -> None:
    """LobstersAdapter 应按热度阈值过滤并补全外链技术文章正文。"""

    def _handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://lobste.rs/t/systems.json":
            return httpx.Response(
                200,
                json=[
                    {
                        "title": "Low score noise",
                        "url": "https://example.com/noise",
                        "score": 5,
                        "comment_count": 1,
                        "created_at": "2026-12-30T08:00:00Z",
                        "submitter_user": "bob",
                        "tags": ["systems"],
                    },
                    {
                        "title": "io_uring Zero-Copy Networking Internals",
                        "url": "https://blog.example.com/io-uring",
                        "score": 42,
                        "comment_count": 18,
                        "created_at": "2026-12-30T09:00:00Z",
                        "submitter_user": "alice",
                        "tags": ["systems", "linux"],
                    },
                ],
            )
        if str(request.url) == "https://blog.example.com/io-uring":
            body_html = "io_uring registered buffers eliminate syscall copies. " * 8
            return httpx.Response(200, text=f"<html><body><article>{body_html}</article></body></html>")
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    adapter = LobstersAdapter(tag="systems", min_score=20, http_client=client)
    docs = adapter.fetch_since(query_key="sys", keywords=["io_uring"])

    assert adapter.source_key() == "lobsters:lobsters_systems"
    assert len(docs) == 1
    assert docs[0].source_type == SourceType.LOBSTERS
    assert "registered buffers" in docs[0].content_markdown
    assert "linux" in docs[0].tags


def test_reddit_adapter_handles_selftext_and_external_links() -> None:
    """RedditAdapter 应支持自发长帖与外链正文补全，同时跳过置顶和低赞帖。"""

    def _handler(request: httpx.Request) -> httpx.Response:
        if "reddit.com/r/LocalLLaMA/hot.json" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "children": [
                            {
                                "data": {
                                    "title": "Weekly megathread",
                                    "stickied": True,
                                    "score": 500,
                                    "url": "https://www.reddit.com/r/LocalLLaMA/comments/1/mega/",
                                    "created_utc": datetime(2026, 12, 30, 8, 0, tzinfo=UTC).timestamp(),
                                }
                            },
                            {
                                "data": {
                                    "title": "FP8 Quantization Benchmark on Blackwell",
                                    "stickied": False,
                                    "score": 210,
                                    "num_comments": 64,
                                    "author": "ml_eng",
                                    "url": "https://bench.example.com/fp8",
                                    "selftext": "",
                                    "link_flair_text": "Benchmark",
                                    "created_utc": datetime(2026, 12, 30, 10, 0, tzinfo=UTC).timestamp(),
                                }
                            },
                        ]
                    }
                },
            )
        if str(request.url) == "https://bench.example.com/fp8":
            body_html = "FP8 achieves 1.8x throughput with <0.2% perplexity drop. " * 10
            return httpx.Response(200, text=f"<html><body><main>{body_html}</main></body></html>")
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    adapter = RedditAdapter(subreddit="r/LocalLLaMA", min_score=50, http_client=client)
    docs = adapter.fetch_since(query_key="llm", keywords=["FP8"])

    assert adapter.source_key() == "reddit:r_localllama"
    assert len(docs) == 1
    assert docs[0].source_type == SourceType.REDDIT
    assert "1.8x throughput" in docs[0].content_markdown
    assert "Benchmark" in docs[0].tags


def test_hf_papers_adapter_fetches_daily_papers_and_enriches_arxiv_html() -> None:
    """HuggingFacePapersAdapter 应拉取社区精选论文并补全 arXiv HTML 全文。"""

    def _handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://huggingface.co/api/daily_papers":
            return httpx.Response(
                200,
                json=[
                    {
                        "title": "Sparse Attention at 1M Context",
                        "publishedAt": "2026-12-30T06:00:00Z",
                        "paper": {
                            "id": "2612.12345",
                            "upvotes": 88,
                            "summary": "Short abstract.",
                            "authors": [{"name": "Jane Doe"}, {"name": "John Smith"}],
                        },
                    }
                ],
            )
        if str(request.url) == "https://arxiv.org/html/2612.12345":
            body_html = "Block-sparse attention achieves sub-quadratic scaling. " * 10
            return httpx.Response(200, text=f"<html><body><article>{body_html}</article></body></html>")
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    adapter = HuggingFacePapersAdapter(min_upvotes=20, http_client=client)
    docs = adapter.fetch_since(query_key="papers", keywords=["Sparse Attention"])

    assert adapter.source_key() == "hf_papers:hf_daily_papers"
    assert len(docs) == 1
    assert docs[0].source_type == SourceType.HF_PAPERS
    assert docs[0].canonical_url == "https://arxiv.org/abs/2612.12345"
    assert "sub-quadratic scaling" in docs[0].content_markdown
    assert "Jane Doe" in docs[0].author


def test_opml_adapter_parses_local_opml_and_skips_failed_feeds(tmp_path: Path) -> None:
    """OpmlRssAdapter 应解析 OPML 批量抓取多个 Feed，并在个别 Feed 失败时继续完成其余源。"""
    opml_file = tmp_path / "feeds.opml"
    opml_file.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
        <opml version="2.0">
          <body>
            <outline text="Good Blog" xmlUrl="https://good.example.com/rss.xml" />
            <outline text="Dead Blog" xmlUrl="https://dead.example.com/rss.xml" />
          </body>
        </opml>
        """,
        encoding="utf-8",
    )
    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>Good Blog</title>
        <item>
          <title>Distributed Consensus in Production</title>
          <link>https://good.example.com/raft</link>
          <pubDate>Wed, 30 Dec 2026 08:00:00 +0000</pubDate>
          <description>Raft leader election lease optimizations.</description>
        </item>
      </channel>
    </rss>
    """

    def _handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://good.example.com/rss.xml":
            return httpx.Response(200, text=rss_xml)
        return httpx.Response(503)

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    adapter = OpmlRssAdapter(opml_source=opml_file, max_workers=2, enrich_full_text=False, http_client=client)
    docs = adapter.fetch_since(query_key="blogs", keywords=["Raft"])

    assert adapter.source_key() == "opml:opml_curated"
    assert len(docs) == 1
    assert docs[0].source_type == SourceType.RSS
    assert "Raft leader election" in docs[0].content_markdown


def test_youtube_adapter_extracts_atom_feed_and_transcript() -> None:
    """YouTubeAdapter 应解析频道 Atom Feed 并从 watch 页面提取公开字幕 Transcript。"""
    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns:yt="http://www.youtube.com/xml/schemas/2015" xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <yt:videoId>abc12345678</yt:videoId>
        <title>Deep Dive into Transformer Inference</title>
        <link rel="alternate" href="https://www.youtube.com/watch?v=abc12345678" />
        <author><name>Karpathy</name></author>
        <published>2026-12-30T07:00:00+00:00</published>
        <summary>Overview of KV cache.</summary>
      </entry>
    </feed>
    """
    watch_html = (
        '<script>var ytInitialPlayerResponse = {"captions":{"playerCaptionsTracklistRenderer":'
        '{"captionTracks":[{"baseUrl":"https://www.youtube.com/api/timedtext?v=abc12345678","languageCode":"en"}]}}};</script>'
    )
    timedtext_xml = """<?xml version="1.0" encoding="utf-8"?>
    <transcript>
      <text start="0.0" dur="3.0">Welcome to transformer inference optimization.</text>
      <text start="3.0" dur="4.0">PagedAttention eliminates external fragmentation.</text>
    </transcript>
    """

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "feeds/videos.xml?channel_id=UCtest" in url:
            return httpx.Response(200, text=atom_xml)
        if url == "https://www.youtube.com/watch?v=abc12345678":
            return httpx.Response(200, text=watch_html)
        if "api/timedtext" in url:
            return httpx.Response(200, text=timedtext_xml)
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    adapter = YouTubeAdapter(channel_id="UCtest", http_client=client)
    docs = adapter.fetch_since(query_key="yt", keywords=["PagedAttention"])

    assert adapter.source_key() == "youtube:yt_UCtest"
    assert len(docs) == 1
    assert docs[0].source_type == SourceType.YOUTUBE
    assert "PagedAttention eliminates external fragmentation." in docs[0].content_markdown


def test_podcast_adapter_fetches_podcast_transcript_and_show_notes() -> None:
    """PodcastAdapter 应解析 Podcasting 2.0 <podcast:transcript> 字幕并清洗时间码。"""
    podcast_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0" xmlns:podcast="https://podcastindex.org/namespace/1.0">
      <channel>
        <title>Latent Space</title>
        <item>
          <title>Episode 100: Agentic Memory Architectures</title>
          <link>https://latent.space/ep100</link>
          <pubDate>Wed, 30 Dec 2026 09:00:00 +0000</pubDate>
          <description>&lt;p&gt;Show notes on episodic vs semantic memory.&lt;/p&gt;</description>
          <podcast:transcript url="https://latent.space/ep100.vtt" type="text/vtt" />
        </item>
      </channel>
    </rss>
    """
    vtt_text = """WEBVTT

00:00:01.000 --> 00:00:04.000
Bitemporal knowledge graphs track valid_from and ingested_at.
"""

    def _handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://latent.space/feed":
            return httpx.Response(200, text=podcast_rss)
        if str(request.url) == "https://latent.space/ep100.vtt":
            return httpx.Response(200, text=vtt_text)
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    adapter = PodcastAdapter(feed_url="https://latent.space/feed", source_name="latent_space", http_client=client)
    docs = adapter.fetch_since(query_key="pod", keywords=["Bitemporal"])

    assert adapter.source_key() == "podcast:latent_space"
    assert len(docs) == 1
    assert docs[0].source_type == SourceType.PODCAST
    assert "Bitemporal knowledge graphs" in docs[0].content_markdown
    assert "00:00:01.000" not in docs[0].content_markdown


def test_rfc_spec_adapter_fetches_direct_spec_urls() -> None:
    """RfcSpecAdapter 应支持直接抓取 RFC / PEP / 事故复盘等一手规范文档。"""

    def _handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://datatracker.ietf.org/doc/html/rfc9110":
            return httpx.Response(
                200,
                text="<html><head><title>RFC 9110: HTTP Semantics</title></head><body><main>"
                + "HTTP Semantics defines idempotent methods and caching semantics. " * 6
                + "</main></body></html>",
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    adapter = RfcSpecAdapter(
        spec_source="urls",
        spec_urls=["https://datatracker.ietf.org/doc/html/rfc9110"],
        http_client=client,
    )
    docs = adapter.fetch_since(query_key="specs", keywords=["HTTP Semantics"])

    assert adapter.source_key() == "rfc:spec_urls"
    assert len(docs) == 1
    assert docs[0].source_type == SourceType.RFC
    assert "idempotent methods" in docs[0].content_markdown


def test_primary_source_client_semantic_scholar_openalex_and_anchors() -> None:
    """PrimarySourceClient 应支持 Semantic Scholar / OpenAlex 检索及 PEP/DOI 锚点提取。"""

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.semanticscholar.org" in url:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "title": "FlashAttention: Fast and Memory-Efficient Exact Attention",
                            "abstract": "IO-aware exact attention algorithm.",
                            "year": 2022,
                            "citationCount": 4200,
                            "externalIds": {"ArXiv": "2205.14135"},
                        }
                    ]
                },
            )
        if "api.openalex.org" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W123",
                            "display_name": "Attention Is All You Need",
                            "doi": "https://doi.org/10.48550/arXiv.1706.03762",
                            "publication_year": 2017,
                            "cited_by_count": 120000,
                            "abstract_inverted_index": {"The": [0], "dominant": [1], "sequence": [2], "models": [3]},
                        }
                    ]
                },
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    psc = PrimarySourceClient(http_client=client)

    anchors = psc.extract_anchors(
        "See https://peps.python.org/pep-0703/ and https://doi.org/10.1145/123456.789012 for details."
    )
    anchor_types = {a.anchor_type for a in anchors}
    assert {"pep", "doi"}.issubset(anchor_types)

    s2_hits = psc.search_semantic_scholar("FlashAttention", max_results=2)
    assert len(s2_hits) == 1
    assert s2_hits[0].url == "https://arxiv.org/abs/2205.14135"
    assert "citations=4200" in s2_hits[0].excerpt

    oa_hits = psc.search_openalex("Attention Is All You Need", max_results=2)
    assert len(oa_hits) == 1
    assert "The dominant sequence models" in oa_hits[0].excerpt
    assert "citations=120000" in oa_hits[0].excerpt


def test_cli_build_adapter_supports_all_new_source_types() -> None:
    """CLI build_adapter 应能正确实例化全部新增信源适配器。"""
    parser = build_parser()
    cases = [
        (["ingest", "--source-type", "opml"], OpmlRssAdapter),
        (["ingest", "--source-type", "lobsters", "--tag", "rust"], LobstersAdapter),
        (["ingest", "--source-type", "reddit", "--subreddit", "LocalLLaMA"], RedditAdapter),
        (["ingest", "--source-type", "hf_papers"], HuggingFacePapersAdapter),
        (["ingest", "--source-type", "youtube", "--channel-id", "UCtest"], YouTubeAdapter),
        (["ingest", "--source-type", "podcast", "--feed-url", "https://example.com/pod.rss"], PodcastAdapter),
        (["ingest", "--source-type", "rfc", "--spec-source", "pep"], RfcSpecAdapter),
    ]
    for argv, expected_cls in cases:
        args = parser.parse_args(argv)
        adapter = build_adapter(parser, args)
        assert isinstance(adapter, expected_cls)
