"""L1 采集、去重、启发式过滤与幂等重跑端到端单元测试。"""

from datetime import UTC, datetime
from pathlib import Path

from src.clients.base_adapter import SourceAdapter
from src.clients.wechat_rss_adapter import WechatRssAdapter
from src.commons.canonicalizer import UrlCanonicalizer
from src.commons.dedup import ChineseMinHashDeduplicator
from src.commons.heuristics import HeuristicQualityFilter
from src.contracts.domains.document import DocumentEnvelope
from src.contracts.enums.pipeline import DocStatus
from src.repositories.kb_repository import KnowledgeBaseRepository
from src.repositories.state_repository import StateRepository
from src.services.ingest_service import IngestService


class StubXmlAdapter(SourceAdapter):
    """基于内存 RSS XML 的离线测试适配器。"""

    def __init__(self, xml_text: str, source_name: str = "test_wechat") -> None:
        self._xml_text = xml_text
        self._parser = WechatRssAdapter(feed_url="https://example.invalid/feed.xml", source_name=source_name)

    def source_key(self) -> str:
        return self._parser.source_key()

    def fetch_since(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        return self._parser.parse_feed_xml(
            xml_text=self._xml_text,
            query_key=query_key,
            keywords=keywords,
            since=since,
        )


def _sample_article(topic_detail: str) -> str:
    base = (
        "在大模型推理系统中，KV Cache 显存占用往往成为吞吐瓶颈。"
        "PagedAttention 通过将连续的键值缓存切分为固定大小的物理块，实现了非连续显存分配，"
        "显著降低了内存碎片率并支持多请求之间的前缀共享。"
        "在实际生产基准测试中，开启 Prefix Caching 与 Chunked Prefill 后，"
        "长上下文场景下的首字延迟（TTFT）下降约 38%，同时批处理吞吐提升超过 1.6 倍。"
        "此外，结合 FP8 KV Cache 量化与 FlashAttention-3 内核优化，可以在几乎不损失精度的前提下"
        "把单卡并发请求数再提升一倍，为高并发 Agent 工作流提供稳定的底层推理支撑。"
    )
    return base + topic_detail


def test_url_canonicalizer_strips_wechat_tracking_params() -> None:
    """规范化 URL 应剥离微信追踪参数并保留核心文章参数。"""
    url_a = "https://mp.weixin.qq.com/s?__biz=MzA1&mid=1001&idx=1&sn=abc&chksm=999&scene=21#wechat_redirect"
    url_b = "https://mp.weixin.qq.com/s?sn=abc&idx=1&mid=1001&__biz=MzA1&utm_source=test"

    canon_a = UrlCanonicalizer.canonicalize_url(url_a)
    canon_b = UrlCanonicalizer.canonicalize_url(url_b)

    assert canon_a == canon_b
    assert "chksm" not in canon_a
    assert "utm_source" not in canon_a
    assert UrlCanonicalizer.make_doc_id(canon_a) == UrlCanonicalizer.make_doc_id(canon_b)


def test_minhash_detects_paraphrased_copy_and_keeps_distinct_article() -> None:
    """中文 MinHash LSH 应识别洗稿微调文，同时放行同主题但内容不同的新文章。"""
    dedup = ChineseMinHashDeduplicator(threshold=0.65, num_perm=128, ngram=3)
    original = _sample_article("本文附带 vLLM 0.6.x 实测脚本与压测参数配置。")
    repost = _sample_article("【转载推荐】本文附带 vLLM 0.6.x 实测脚本与压测参数配置，欢迎收藏。")
    distinct = (
        "增量编译型个人知识库（LLM Wiki）与传统查询期 RAG 的核心差异在于编译时机。"
        "通过把文档拆解为带来源溯源与双时态时间戳的原子命题（Atomic Propositions），"
        "系统在入库阶段即执行 ADD、UPDATE、CONFLICT 与 NOOP 四类状态机操作，"
        "避免检索阶段重复拼接碎片，并通过 Git 版本管理保障每次增量更新可审计、可回滚。"
        "结合一手源锚点（arXiv、GitHub Release、RFC），能有效杜绝二手转译失真与模型自噬。"
    )

    sig_orig = dedup.build_signature(original)
    dedup.add("doc_orig", sig_orig)

    hits_repost = dedup.query_near_duplicates(dedup.build_signature(repost))
    hits_distinct = dedup.query_near_duplicates(dedup.build_signature(distinct))

    assert "doc_orig" in hits_repost
    assert hits_distinct == []


def test_heuristic_filter_blocks_short_and_ad_articles() -> None:
    """L1 启发式过滤器应拦截过短水文与软文引流。"""
    filt = HeuristicQualityFilter(min_char_count=120, max_ad_hits=1)

    short_verdict = filt.evaluate("短讯", "今天发布了一个新模型，非常厉害。")
    assert not short_verdict.passed

    ad_body = _sample_article("扫码领取资料，加微信领取全套课件，原价 999 限时免费领，训练营报名中！")
    ad_verdict = filt.evaluate("大模型训练营", ad_body)
    assert not ad_verdict.passed

    good_verdict = filt.evaluate("PagedAttention 显存优化实践", _sample_article(""))
    assert good_verdict.passed


def test_ingest_service_end_to_end_funnel_and_idempotency(tmp_path: Path) -> None:
    """验证完整摄取漏斗（通过/去重/启发式拒绝）及连续重跑的幂等性。"""
    good_text = _sample_article("实测环境为 8xH100，使用开源基准数据集复现。")
    near_dup_text = _sample_article("【每日精选】实测环境为 8xH100，使用开源基准数据集复现。")
    ad_text = (
        "这是一篇关于大模型推理优化与 Agent 开发的推广软文。" * 6
        + "扫码领取全部源码，加微信领取内部讲义，点击下方名片关注，训练营报名享早鸟价！"
    )

    xml_feed = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Test Tech WeChat</title>
      <item>
        <title>深入理解 PagedAttention 与大模型推理吞吐优化</title>
        <link>https://mp.weixin.qq.com/s?__biz=1&amp;mid=101&amp;chksm=aaa</link>
        <pubDate>Tue, 29 Dec 2026 08:00:00 GMT</pubDate>
        <description><![CDATA[<p>{good_text}</p>]]></description>
      </item>
      <item>
        <title>【转载】深入理解 PagedAttention 与大模型推理优化</title>
        <link>https://mp.weixin.qq.com/s?__biz=2&amp;mid=202&amp;scene=21</link>
        <pubDate>Tue, 29 Dec 2026 09:00:00 GMT</pubDate>
        <description><![CDATA[<p>{near_dup_text}</p>]]></description>
      </item>
      <item>
        <title>大模型推理实战训练营限时开放</title>
        <link>https://mp.weixin.qq.com/s?__biz=3&amp;mid=303</link>
        <pubDate>Tue, 29 Dec 2026 10:00:00 GMT</pubDate>
        <description><![CDATA[<p>{ad_text}</p>]]></description>
      </item>
    </channel></rss>
    """

    state_repo = StateRepository(tmp_path / "state.db")
    kb_repo = KnowledgeBaseRepository(tmp_path / "kb")
    dedup = ChineseMinHashDeduplicator(threshold=0.65, num_perm=128, ngram=3)
    filt = HeuristicQualityFilter(min_char_count=150, max_ad_hits=2)
    service = IngestService(
        state_repo=state_repo,
        kb_repo=kb_repo,
        deduplicator=dedup,
        heuristic_filter=filt,
    )
    adapter = StubXmlAdapter(xml_text=xml_feed)

    # 首次运行：1 篇通过、1 篇近重复拦截、1 篇软文拦截
    first = service.run(adapter=adapter, query_key="llm_infra", keywords=["大模型"])
    assert first.fetched_count == 3
    assert first.accepted_count == 1
    assert first.dedup_rejected_count == 1
    assert first.heuristic_rejected_count == 1

    counts = state_repo.count_by_status()
    assert counts[DocStatus.ACCEPTED.value] == 1
    assert counts[DocStatus.DEDUP_REJECTED.value] == 1
    assert counts[DocStatus.QUALITY_REJECTED.value] == 1

    raw_files = list((tmp_path / "kb" / "raw").rglob("*.md"))
    rejected_files = list((tmp_path / "kb" / "rejected").glob("*.json"))
    assert len(raw_files) == 3
    assert len(rejected_files) == 2

    # 第二次运行（水位线生效）：0 篇新拉取，完全幂等
    second = service.run(adapter=adapter, query_key="llm_infra", keywords=["大模型"])
    assert second.fetched_count == 0
    assert second.accepted_count == 0
    assert state_repo.count_by_status() == counts
    assert state_repo.get_watermark(adapter.source_key(), "llm_infra") is not None
    assert state_repo.get_watermark(adapter.source_key(), "llm_infra").last_published_at == datetime(  # type: ignore[union-attr]
        2026, 12, 29, 10, 0, tzinfo=UTC
    )
