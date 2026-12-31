"""Lobste.rs 硬核技术社区 JSON API 适配器（支持按标签、热度阈值与目标页面正文补全）。"""

from collections.abc import Mapping
from datetime import UTC, datetime

import httpx

from src.clients.base_adapter import SourceAdapter
from src.commons.canonicalizer import UrlCanonicalizer
from src.commons.html_extractor import HtmlContentExtractor
from src.contracts.domains.document import DocumentEnvelope
from src.contracts.enums.pipeline import SourceType
from src.contracts.errors.axiom import AdapterFetchError


class LobstersAdapter(SourceAdapter):
    """通过 Lobste.rs 公开 JSON 接口采集高信噪比工程技术讨论并自动补全目标链接正文。"""

    _BASE_URL: str = "https://lobste.rs"

    def __init__(
        self,
        tag: str = "",
        source_name: str = "",
        min_score: int = 15,
        enrich_full_text: bool = True,
        timeout_seconds: float = 15.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._tag = tag.strip().lower()
        self._source_name = source_name.strip() or (f"lobsters_{self._tag}" if self._tag else "lobsters_hottest")
        self._min_score = max(0, min_score)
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

    def _parse_created_at(self, raw: object) -> datetime:
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = datetime.fromisoformat(raw.strip())
                return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
            except ValueError:
                pass
        return datetime.now(tz=UTC)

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
        """返回规范化的 Lobste.rs 信源标识。"""
        return f"lobsters:{self._source_name}"

    def fetch_since(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        """拉取 Lobste.rs 热门或指定标签条目，按水位线、热度与关键词过滤。"""
        endpoint = f"{self._BASE_URL}/t/{self._tag}.json" if self._tag else f"{self._BASE_URL}/hottest.json"
        try:
            resp = self._get_http_client().get(endpoint, timeout=self._timeout_seconds)
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise AdapterFetchError(f"拉取 Lobste.rs API 失败 ({endpoint}): {exc}") from exc

        items = payload if isinstance(payload, list) else []
        now = datetime.now(tz=UTC)
        envelopes: list[DocumentEnvelope] = []
        lowered_keywords = [(kw, kw.lower()) for kw in keywords]

        for item in items:
            if not isinstance(item, Mapping):
                continue
            score = item.get("score", 0)
            if isinstance(score, (int, float)) and score < self._min_score:
                continue

            title = str(item.get("title") or "").strip()
            target_url = str(item.get("url") or item.get("comments_url") or "").strip()
            if not title or not target_url:
                continue

            published_at = self._parse_created_at(item.get("created_at"))
            if since is not None and published_at <= since:
                continue

            description = str(item.get("description_plain") or item.get("description") or "").strip()
            comment_count = item.get("comment_count", 0)
            fallback_body = description or f"{title} (Lobsters score={score}, comments={comment_count})"
            body = self._enrich_target_url(target_url, fallback_body)

            haystack = f"{title}\n{body}".lower()
            matched = [orig for orig, low in lowered_keywords if low in haystack]
            if lowered_keywords and not matched:
                continue

            raw_tags = item.get("tags")
            item_tags = [str(t) for t in raw_tags if isinstance(t, str)] if isinstance(raw_tags, list) else []
            merged_tags = list(dict.fromkeys([*matched, *item_tags]))

            canonical_url = UrlCanonicalizer.canonicalize_url(target_url)
            envelopes.append(
                DocumentEnvelope(
                    doc_id=UrlCanonicalizer.make_doc_id(canonical_url),
                    source_type=SourceType.LOBSTERS,
                    source_name=self._source_name,
                    query_key=query_key,
                    title=title,
                    url=target_url,
                    canonical_url=canonical_url,
                    author=str(item.get("submitter_user") or "lobsters"),
                    published_at=published_at,
                    ingested_at=now,
                    content_markdown=body,
                    content_hash=UrlCanonicalizer.content_hash(body),
                    tags=merged_tags,
                )
            )

        envelopes.sort(key=lambda item: item.published_at)
        return envelopes
