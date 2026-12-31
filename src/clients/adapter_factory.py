"""多数据源适配器统一工厂：将声明式 SourceSpec 配置转换为可插拔 SourceAdapter 实例。"""

import json
from pathlib import Path

from src.clients.academic_search_adapter import AcademicSearchAdapter
from src.clients.arxiv_search_adapter import ArxivSearchAdapter
from src.clients.base_adapter import SourceAdapter
from src.clients.github_adapter import GithubAdapter
from src.clients.github_search_adapter import GithubSearchAdapter
from src.clients.hackernews_adapter import HackerNewsAdapter
from src.clients.hf_papers_adapter import HuggingFacePapersAdapter
from src.clients.lobsters_adapter import LobstersAdapter
from src.clients.opml_adapter import OpmlRssAdapter
from src.clients.podcast_adapter import PodcastAdapter
from src.clients.reddit_adapter import RedditAdapter
from src.clients.rfc_adapter import RfcSpecAdapter
from src.clients.wechat_rss_adapter import WechatRssAdapter
from src.clients.x_adapter import XAdapter
from src.clients.youtube_adapter import YouTubeAdapter
from src.contracts.domains.document import SourceSpec
from src.contracts.enums.pipeline import SourceType


class SourceAdapterFactory:
    """统一管理全部外部信源适配器的实例化与配置文件加载。"""

    @classmethod
    def build(cls, spec: SourceSpec) -> SourceAdapter:
        """根据声明式 SourceSpec 构建对应的 SourceAdapter 实例。"""
        source_type = spec.source_type
        source_name = spec.source_name.strip()

        if source_type == SourceType.GITHUB:
            repo = spec.repo.strip()
            if not repo:
                raise ValueError("github 信源缺少必填参数 repo")
            return GithubAdapter(repo=repo, include_readme=spec.include_readme)

        if source_type == SourceType.GITHUB_SEARCH:
            return GithubSearchAdapter(
                source_name=source_name or "github_search",
                max_results=spec.max_results,
                min_stars=spec.min_stars,
                timeout_seconds=spec.timeout_seconds,
            )

        if source_type == SourceType.ARXIV_SEARCH:
            return ArxivSearchAdapter(
                category=spec.arxiv_category,
                source_name=source_name or "arxiv_search",
                max_results=spec.max_results,
                timeout_seconds=spec.timeout_seconds,
            )

        if source_type == SourceType.SEMANTIC_SCHOLAR:
            return AcademicSearchAdapter(
                source_name=source_name or "academic_graph",
                max_results=spec.max_results,
                min_citations=spec.min_citations,
                timeout_seconds=spec.timeout_seconds,
            )

        if source_type == SourceType.HACKER_NEWS:
            return HackerNewsAdapter(
                source_name=source_name or "hacker_news",
                min_points=spec.min_points,
            )

        if source_type == SourceType.LOBSTERS:
            return LobstersAdapter(
                tag=spec.tag,
                source_name=source_name,
                min_score=spec.min_points,
            )

        if source_type == SourceType.REDDIT:
            subreddit = spec.subreddit.strip()
            if not subreddit:
                raise ValueError("reddit 信源缺少必填参数 subreddit")
            return RedditAdapter(
                subreddit=subreddit,
                sort=spec.reddit_sort,
                min_score=spec.min_points,
            )

        if source_type == SourceType.HF_PAPERS:
            return HuggingFacePapersAdapter(
                date=spec.hf_date,
                source_name=source_name or "hf_daily_papers",
                min_upvotes=spec.min_points,
            )

        if source_type == SourceType.OPML:
            opml_path = spec.opml_path.strip()
            if not opml_path:
                raise ValueError("opml 信源缺少必填参数 opml_path")
            return OpmlRssAdapter(
                opml_source=opml_path,
                source_name=source_name or "opml_curated",
                enrich_full_text=spec.enrich_full_text,
                timeout_seconds=spec.timeout_seconds,
            )

        if source_type == SourceType.YOUTUBE:
            channel_id = spec.channel_id.strip()
            video_ids = [v.strip() for v in spec.video_ids if v.strip()]
            if not channel_id and not video_ids:
                raise ValueError("youtube 信源必须提供 channel_id 或 video_ids")
            return YouTubeAdapter(
                channel_id=channel_id,
                video_ids=video_ids,
                source_name=source_name,
            )

        if source_type == SourceType.PODCAST:
            feed_url = spec.feed_url.strip()
            if not feed_url:
                raise ValueError("podcast 信源缺少必填参数 feed_url")
            return PodcastAdapter(
                feed_url=feed_url,
                source_name=source_name or "podcast_rss",
            )

        if source_type == SourceType.RFC:
            spec_urls = [u.strip() for u in spec.spec_urls if u.strip()]
            spec_source = spec.spec_source.strip() or "ietf"
            if spec_source == "urls" and not spec_urls:
                raise ValueError("rfc 信源在 spec_source=urls 时必须提供 spec_urls")
            return RfcSpecAdapter(
                spec_source=spec_source,
                spec_urls=spec_urls,
                source_name=source_name,
            )

        if source_type == SourceType.X:
            status_urls = [u.strip() for u in spec.status_urls if u.strip()]
            feed_url = spec.feed_url.strip()
            if status_urls:
                return XAdapter(status_urls=status_urls, source_name=source_name or "x_status")
            if feed_url:
                return WechatRssAdapter(
                    feed_url=feed_url,
                    source_name=source_name or "x_rss",
                    source_type=SourceType.X,
                )
            raise ValueError("x 信源必须提供 status_urls 或 feed_url")

        if source_type == SourceType.ARXIV:
            category = spec.arxiv_category.strip() or "cs.AI"
            feed_url = spec.feed_url.strip() or f"https://rss.arxiv.org/rss/{category}"
            return WechatRssAdapter(
                feed_url=feed_url,
                source_name=source_name or f"arxiv_{category.lower().replace('.', '_')}",
                source_type=SourceType.ARXIV,
            )

        if source_type in {SourceType.RSS, SourceType.WECHAT_RSS}:
            feed_url = spec.feed_url.strip()
            if not feed_url:
                raise ValueError(f"{source_type.value} 信源缺少必填参数 feed_url")
            return WechatRssAdapter(
                feed_url=feed_url,
                source_name=source_name or source_type.value,
                source_type=source_type,
            )

        raise ValueError(f"暂不支持的信源类型: {source_type.value}")

    @classmethod
    def load_specs(cls, config_path: Path) -> list[SourceSpec]:
        """从 JSON 配置文件加载声明式多数据源配置列表。"""
        if not config_path.is_file():
            raise FileNotFoundError(f"多数据源配置文件不存在: {config_path}")
        raw_payload = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(raw_payload, list):
            raise ValueError(f"多数据源配置文件必须是 JSON 数组: {config_path}")
        return [SourceSpec.model_validate(item) for item in raw_payload]

    @classmethod
    def build_from_config(
        cls,
        config_path: Path,
        only_enabled: bool = True,
    ) -> list[tuple[SourceSpec, SourceAdapter]]:
        """从配置文件加载并实例化所有启用的信源适配器。"""
        specs = cls.load_specs(config_path)
        items: list[tuple[SourceSpec, SourceAdapter]] = []
        for spec in specs:
            if only_enabled and not spec.enabled:
                continue
            items.append((spec, cls.build(spec)))
        return items
