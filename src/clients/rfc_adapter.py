"""工程标准、RFC、Python PEP 与生产事故复盘（Postmortems）一手文档适配器。"""

from datetime import UTC, datetime

import httpx

from src.clients.base_adapter import SourceAdapter
from src.clients.wechat_rss_adapter import WechatRssAdapter
from src.commons.canonicalizer import UrlCanonicalizer
from src.commons.html_extractor import HtmlContentExtractor
from src.contracts.domains.document import DocumentEnvelope
from src.contracts.enums.pipeline import SourceType
from src.contracts.errors.axiom import AdapterFetchError


class RfcSpecAdapter(SourceAdapter):
    """采集 IETF RFC RSS、Python PEP RSS 或指定一手规范/事故复盘 URL 的完整技术正文。"""

    _PRESET_FEEDS: dict[str, str] = {
        "ietf": "https://www.rfc-editor.org/rfcrss.xml",
        "pep": "https://peps.python.org/peps.rss",
    }

    def __init__(
        self,
        spec_source: str = "ietf",
        spec_urls: list[str] | None = None,
        source_name: str = "",
        timeout_seconds: float = 20.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._spec_source = spec_source.strip().lower()
        self._spec_urls = [u.strip() for u in (spec_urls or []) if u.strip()]
        self._source_name = source_name.strip() or f"spec_{self._spec_source}"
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

    def _fetch_direct_urls(
        self,
        query_key: str,
        keywords: list[str],
    ) -> list[DocumentEnvelope]:
        client = self._get_http_client()
        now = datetime.now(tz=UTC)
        envelopes: list[DocumentEnvelope] = []
        lowered_keywords = [(kw, kw.lower()) for kw in keywords]

        for url in self._spec_urls:
            try:
                resp = client.get(url, timeout=self._timeout_seconds)
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                raise AdapterFetchError(f"拉取一手规范文档失败 ({url}): {exc}") from exc

            content_type = resp.headers.get("content-type", "").lower()
            if "text/plain" in content_type or url.endswith((".md", ".txt", ".rst")):
                body = resp.text.strip()[:12000]
                first_line = next((ln.strip("# ").strip() for ln in body.splitlines() if ln.strip()), url)
                title = first_line[:120]
            else:
                title, body = HtmlContentExtractor.extract_title_and_text(resp.text, max_chars=12000)
                title = title or url

            if not body:
                continue

            haystack = f"{title}\n{body}".lower()
            matched = [orig for orig, low in lowered_keywords if low in haystack]
            if lowered_keywords and not matched:
                continue

            canonical_url = UrlCanonicalizer.canonicalize_url(url)
            envelopes.append(
                DocumentEnvelope(
                    doc_id=UrlCanonicalizer.make_doc_id(canonical_url),
                    source_type=SourceType.RFC,
                    source_name=self._source_name,
                    query_key=query_key,
                    title=title,
                    url=url,
                    canonical_url=canonical_url,
                    author=self._source_name,
                    published_at=now,
                    ingested_at=now,
                    content_markdown=body,
                    content_hash=UrlCanonicalizer.content_hash(body),
                    tags=list(dict.fromkeys([*matched, self._spec_source])),
                )
            )
        return envelopes

    def source_key(self) -> str:
        """返回规范化的标准文档信源标识。"""
        return f"rfc:{self._source_name}"

    def fetch_since(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        """按预设（ietf / pep）拉取标准 RSS 并补全正文，或直接抓取指定规范/复盘 URL。"""
        if self._spec_urls:
            return self._fetch_direct_urls(query_key=query_key, keywords=keywords)

        feed_url = self._PRESET_FEEDS.get(self._spec_source)
        if not feed_url:
            valid = ", ".join(sorted(self._PRESET_FEEDS))
            raise AdapterFetchError(f"未知的 spec_source='{self._spec_source}'，可选值：{valid} 或提供 spec_urls")

        rss_adapter = WechatRssAdapter(
            feed_url=feed_url,
            source_name=self._source_name,
            timeout_seconds=self._timeout_seconds,
            http_client=self._http_client,
            enrich_full_text=True,
            source_type=SourceType.RFC,
        )
        return rss_adapter.fetch_since(query_key=query_key, keywords=keywords, since=since)
