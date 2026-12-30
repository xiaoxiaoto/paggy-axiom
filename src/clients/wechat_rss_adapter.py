"""微信公众号 RSS 适配器（兼容 WeWe-RSS / RSSHub / 标准 Atom 与 RSS）。"""

import html
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import feedparser
import httpx

from src.clients.base_adapter import SourceAdapter
from src.commons.canonicalizer import UrlCanonicalizer
from src.contracts.domains.document import DocumentEnvelope
from src.contracts.enums.pipeline import SourceType
from src.contracts.errors.axiom import AdapterFetchError


class WechatRssAdapter(SourceAdapter):
    """通过标准 RSS/Atom Feed 采集微信公众号文章，并支持关键词与水位线增量过滤。"""

    _HTML_TAG_RE: re.Pattern[str] = re.compile(r"<[^>]+>")
    _MULTI_NL_RE: re.Pattern[str] = re.compile(r"\n{3,}")

    def __init__(
        self,
        feed_url: str,
        source_name: str = "wechat_rss",
        timeout_seconds: float = 20.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._feed_url = feed_url
        self._source_name = source_name
        self._timeout_seconds = timeout_seconds
        self._http_client = http_client
        self._owned_http_client: httpx.Client | None = None

    def _download_feed(self) -> str:
        try:
            if self._http_client is not None:
                resp = self._http_client.get(self._feed_url, timeout=self._timeout_seconds)
                resp.raise_for_status()
                return resp.text
            if self._owned_http_client is None:
                self._owned_http_client = httpx.Client(follow_redirects=True, timeout=self._timeout_seconds)
            resp = self._owned_http_client.get(self._feed_url)
            resp.raise_for_status()
            return resp.text
        except httpx.HTTPError as exc:
            raise AdapterFetchError(f"拉取 Feed 失败 ({self._feed_url}): {exc}") from exc

    def _parse_published_at(self, entry: Mapping[str, Any]) -> datetime:
        published_raw = entry.get("published") or entry.get("updated")
        if isinstance(published_raw, str) and published_raw.strip():
            try:
                parsed = parsedate_to_datetime(published_raw)
                return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
            except (TypeError, ValueError):
                try:
                    iso = datetime.fromisoformat(published_raw)
                    return iso if iso.tzinfo is not None else iso.replace(tzinfo=UTC)
                except ValueError:
                    pass
        return datetime.now(tz=UTC)

    def _extract_markdown(self, entry: Mapping[str, Any]) -> str:
        raw_html = ""
        content_list = entry.get("content")
        if isinstance(content_list, list) and content_list:
            first = content_list[0]
            if isinstance(first, Mapping):
                raw_html = str(first.get("value", ""))
        if not raw_html:
            raw_html = str(entry.get("summary", ""))
        text = html.unescape(self._HTML_TAG_RE.sub("\n", raw_html))
        return self._MULTI_NL_RE.sub("\n\n", text).strip()

    def _matches_keywords(self, title: str, body: str, lowered_keywords: list[tuple[str, str]]) -> list[str]:
        if not lowered_keywords:
            return []
        haystack = f"{title}\n{body}".lower()
        return [orig for orig, lowered in lowered_keywords if lowered in haystack]

    def source_key(self) -> str:
        """返回规范化的信源标识。"""
        return f"wechat_rss:{self._source_name}"

    def fetch_since(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        """拉取 Feed、按水位线与关键词过滤并构造统一 DocumentEnvelope。"""
        xml_text = self._download_feed()
        return self.parse_feed_xml(xml_text=xml_text, query_key=query_key, keywords=keywords, since=since)

    def parse_feed_xml(
        self,
        xml_text: str,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        """解析 RSS/Atom XML 文本（便于离线单元测试与回填）。"""
        parsed = feedparser.parse(xml_text)
        now = datetime.now(tz=UTC)
        envelopes: list[DocumentEnvelope] = []
        lowered_keywords = [(kw, kw.lower()) for kw in keywords]

        for entry in parsed.entries:
            published_at = self._parse_published_at(entry)
            if since is not None and published_at <= since:
                continue

            raw_url = str(entry.get("link", "")).strip()
            title = str(entry.get("title", "")).strip()
            if not raw_url or not title:
                continue

            content_md = self._extract_markdown(entry)
            matched = self._matches_keywords(title, content_md, lowered_keywords)
            if lowered_keywords and not matched:
                continue

            canonical_url = UrlCanonicalizer.canonicalize_url(raw_url)
            envelopes.append(
                DocumentEnvelope(
                    doc_id=UrlCanonicalizer.make_doc_id(canonical_url),
                    source_type=SourceType.WECHAT_RSS,
                    source_name=self._source_name,
                    query_key=query_key,
                    title=title,
                    url=raw_url,
                    canonical_url=canonical_url,
                    author=str(entry.get("author", self._source_name)),
                    published_at=published_at,
                    ingested_at=now,
                    content_markdown=content_md,
                    content_hash=UrlCanonicalizer.content_hash(content_md),
                    tags=matched,
                )
            )

        envelopes.sort(key=lambda item: item.published_at)
        return envelopes
