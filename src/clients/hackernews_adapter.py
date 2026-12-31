"""Hacker News Algolia API 适配器（支持按关键词、热度阈值与目标页面正文补全）。"""

from collections.abc import Mapping
from datetime import UTC, datetime
from urllib.parse import urlencode

import httpx

from src.clients.base_adapter import SourceAdapter
from src.commons.canonicalizer import UrlCanonicalizer
from src.commons.html_extractor import HtmlContentExtractor
from src.contracts.domains.document import DocumentEnvelope
from src.contracts.enums.pipeline import SourceType
from src.contracts.errors.axiom import AdapterFetchError


class HackerNewsAdapter(SourceAdapter):
    """基于 Algolia HN API 增量采集高热度技术讨论并自动补全目标链接正文。"""

    _API_BASE: str = "https://hn.algolia.com/api/v1/search_by_date"

    def __init__(
        self,
        source_name: str = "hacker_news",
        min_points: int = 30,
        hits_per_page: int = 20,
        enrich_full_text: bool = True,
        timeout_seconds: float = 15.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._source_name = source_name
        self._min_points = max(0, min_points)
        self._hits_per_page = max(1, min(hits_per_page, 50))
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

    def _enrich_target_url(self, url: str, fallback: str) -> str:
        if not self._enrich_full_text or not url.startswith(("http://", "https://")):
            return fallback
        try:
            resp = self._get_http_client().get(url, timeout=self._timeout_seconds)
            resp.raise_for_status()
        except httpx.HTTPError:
            return fallback
        _, text = HtmlContentExtractor.extract_title_and_text(resp.text, max_chars=12000)
        return text if len(text) > len(fallback) else fallback

    def source_key(self) -> str:
        """返回规范化的 Hacker News 信源标识。"""
        return f"hacker_news:{self._source_name}"

    def fetch_since(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        """按关键词、热度阈值与水位线拉取 Hacker News 技术条目。"""
        filters = [f"points>={self._min_points}"]
        if since is not None:
            filters.append(f"created_at_i>{int(since.timestamp())}")

        params = {
            "query": " ".join(keywords).strip(),
            "tags": "story",
            "hitsPerPage": str(self._hits_per_page),
            "numericFilters": ",".join(filters),
        }
        url = f"{self._API_BASE}?{urlencode(params)}"
        try:
            resp = self._get_http_client().get(url, timeout=self._timeout_seconds)
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise AdapterFetchError(f"拉取 Hacker News API 失败 ({url}): {exc}") from exc

        hits = payload.get("hits", []) if isinstance(payload, Mapping) else []
        now = datetime.now(tz=UTC)
        envelopes: list[DocumentEnvelope] = []

        for item in hits:
            if not isinstance(item, Mapping):
                continue
            title = str(item.get("title") or "").strip()
            target_url = str(item.get("url") or "").strip()
            object_id = str(item.get("objectID") or "").strip()
            if not title:
                continue
            if not target_url and object_id:
                target_url = f"https://news.ycombinator.com/item?id={object_id}"
            if not target_url:
                continue

            created_ts = item.get("created_at_i")
            published_at = (
                datetime.fromtimestamp(int(created_ts), tz=UTC) if isinstance(created_ts, (int, float)) else now
            )
            if since is not None and published_at <= since:
                continue

            story_text = str(item.get("story_text") or "").strip()
            points = item.get("points", 0)
            num_comments = item.get("num_comments", 0)
            fallback_body = story_text or f"{title} (HN points={points}, comments={num_comments})"
            body = self._enrich_target_url(target_url, fallback_body)

            canonical_url = UrlCanonicalizer.canonicalize_url(target_url)
            envelopes.append(
                DocumentEnvelope(
                    doc_id=UrlCanonicalizer.make_doc_id(canonical_url),
                    source_type=SourceType.HACKER_NEWS,
                    source_name=self._source_name,
                    query_key=query_key,
                    title=title,
                    url=target_url,
                    canonical_url=canonical_url,
                    author=str(item.get("author") or "hn"),
                    published_at=published_at,
                    ingested_at=now,
                    content_markdown=body,
                    content_hash=UrlCanonicalizer.content_hash(body),
                    tags=list(keywords),
                )
            )

        envelopes.sort(key=lambda item: item.published_at)
        return envelopes
