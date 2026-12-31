"""OPML 批量订阅源适配器：解析本地或远程 OPML 清单并并发采集大厂工程博客、Substack 与独立技术博客。"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

import httpx

from src.clients.base_adapter import SourceAdapter
from src.clients.wechat_rss_adapter import WechatRssAdapter
from src.contracts.domains.document import DocumentEnvelope
from src.contracts.enums.pipeline import SourceType
from src.contracts.errors.axiom import AdapterFetchError


class OpmlRssAdapter(SourceAdapter):
    """解析 OPML 2.0 订阅清单，容错并发拉取全部子 Feed 并按 canonical_url 去重合并。"""

    def __init__(
        self,
        opml_source: str | Path,
        source_name: str = "opml_curated",
        max_workers: int = 6,
        max_feeds: int = 50,
        enrich_full_text: bool = True,
        timeout_seconds: float = 20.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._opml_source = str(opml_source).strip()
        self._source_name = source_name
        self._max_workers = max(1, min(max_workers, 12))
        self._max_feeds = max(1, max_feeds)
        self._enrich_full_text = enrich_full_text
        self._timeout_seconds = timeout_seconds
        self._http_client = http_client
        self._owned_http_client: httpx.Client | None = None

    def _get_http_client(self) -> httpx.Client:
        if self._http_client is not None:
            return self._http_client
        if self._owned_http_client is None:
            self._owned_http_client = httpx.Client(
                follow_redirects=True,
                timeout=self._timeout_seconds,
                headers={"User-Agent": "paggy-axiom"},
            )
        return self._owned_http_client

    def _load_opml_xml(self) -> str:
        if self._opml_source.startswith(("http://", "https://")):
            try:
                resp = self._get_http_client().get(self._opml_source, timeout=self._timeout_seconds)
                resp.raise_for_status()
                return resp.text
            except httpx.HTTPError as exc:
                raise AdapterFetchError(f"拉取远程 OPML 失败 ({self._opml_source}): {exc}") from exc

        path = Path(self._opml_source)
        if not path.is_file():
            raise AdapterFetchError(f"本地 OPML 文件不存在: {path}")
        return path.read_text(encoding="utf-8")

    def _fetch_single_feed(
        self,
        title: str,
        xml_url: str,
        query_key: str,
        keywords: list[str],
        since: datetime | None,
    ) -> list[DocumentEnvelope]:
        adapter = WechatRssAdapter(
            feed_url=xml_url,
            source_name=title or xml_url,
            timeout_seconds=self._timeout_seconds,
            http_client=self._http_client,
            enrich_full_text=self._enrich_full_text,
            source_type=SourceType.RSS,
        )
        try:
            return adapter.fetch_since(query_key=query_key, keywords=keywords, since=since)
        except AdapterFetchError:
            return []

    def parse_opml_feeds(self, xml_text: str) -> list[tuple[str, str]]:
        """解析 OPML XML，返回去重后的 (feed_title, xml_url) 列表。"""
        try:
            root = ElementTree.fromstring(xml_text)
        except ElementTree.ParseError as exc:
            raise AdapterFetchError(f"OPML XML 解析失败: {exc}") from exc

        feeds: list[tuple[str, str]] = []
        seen_urls: set[str] = set()
        for outline in root.iter("outline"):
            xml_url = (outline.attrib.get("xmlUrl") or outline.attrib.get("xmlurl") or "").strip()
            if not xml_url or xml_url in seen_urls:
                continue
            seen_urls.add(xml_url)
            title = (outline.attrib.get("title") or outline.attrib.get("text") or xml_url).strip()
            feeds.append((title, xml_url))
            if len(feeds) >= self._max_feeds:
                break
        return feeds

    def source_key(self) -> str:
        """返回规范化的 OPML 批量信源标识。"""
        return f"opml:{self._source_name}"

    def fetch_since(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        """加载 OPML 清单并并发拉取所有子 RSS/Atom 源，单个源失败时静默跳过。"""
        xml_text = self._load_opml_xml()
        feeds = self.parse_opml_feeds(xml_text)
        if not feeds:
            return []

        deduped: dict[str, DocumentEnvelope] = {}
        worker_count = min(self._max_workers, len(feeds))
        if worker_count == 1:
            batches = [self._fetch_single_feed(title, url, query_key, keywords, since) for title, url in feeds]
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                batches = list(
                    pool.map(
                        lambda pair: self._fetch_single_feed(pair[0], pair[1], query_key, keywords, since),
                        feeds,
                    )
                )

        for batch in batches:
            for env in batch:
                deduped.setdefault(env.canonical_url, env)

        results = list(deduped.values())
        results.sort(key=lambda item: item.published_at)
        return results
