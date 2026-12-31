"""arXiv Search API 主动检索适配器：按话题关键词直接检索高相关度一手论文与完整摘要。"""

import re
from datetime import UTC, datetime
from urllib.parse import quote_plus

import feedparser
import httpx

from src.clients.base_adapter import SourceAdapter
from src.commons.canonicalizer import UrlCanonicalizer
from src.commons.html_extractor import HtmlContentExtractor
from src.contracts.domains.document import DocumentEnvelope
from src.contracts.enums.pipeline import SourceType
from src.contracts.errors.axiom import AdapterFetchError


class ArxivSearchAdapter(SourceAdapter):
    """通过 arXiv Export Search API 按话题关键词检索一手学术论文，返回标准化文档信封。"""

    _API_BASE: str = "https://export.arxiv.org/api/query"
    _WS_RE: re.Pattern[str] = re.compile(r"\s+")
    _ARXIV_ID_RE: re.Pattern[str] = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5}(?:v\d+)?)", re.IGNORECASE)

    def __init__(
        self,
        category: str = "cs.AI",
        source_name: str = "arxiv_search",
        max_results: int = 10,
        timeout_seconds: float = 15.0,
        enrich_full_text: bool = True,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._category = category.strip() or "cs.AI"
        self._source_name = source_name.strip() or "arxiv_search"
        self._max_results = max(1, min(max_results, 30))
        self._timeout_seconds = timeout_seconds
        self._enrich_full_text = enrich_full_text
        self._http_client = http_client
        self._owned_http_client: httpx.Client | None = None

    def _get_http_client(self) -> httpx.Client:
        if self._http_client is not None:
            return self._http_client
        if self._owned_http_client is None:
            self._owned_http_client = httpx.Client(
                follow_redirects=True,
                timeout=self._timeout_seconds,
                headers={"User-Agent": "paggy-axiom/1.0"},
            )
        return self._owned_http_client

    def _parse_datetime(self, raw_value: object, fallback: datetime) -> datetime:
        text = str(raw_value or "").strip()
        if not text:
            return fallback
        try:
            dt = datetime.fromisoformat(text)
            return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
        except ValueError:
            return fallback

    def _fetch_arxiv_html_excerpt(self, link: str) -> str:
        if not self._enrich_full_text:
            return ""
        match = self._ARXIV_ID_RE.search(link)
        if match is None:
            return ""
        arxiv_id = match.group(1)
        html_url = f"https://arxiv.org/html/{arxiv_id}"
        try:
            resp = self._get_http_client().get(html_url, timeout=min(8.0, self._timeout_seconds))
            if resp.status_code != 200:
                return ""
            _, extracted = HtmlContentExtractor.extract_title_and_text(resp.text, max_chars=9000)
            return extracted if len(extracted) >= 800 else ""
        except httpx.HTTPError:
            return ""

    def _build_query(self, keywords: list[str]) -> tuple[str, str]:
        cleaned = [kw.strip() for kw in keywords if kw.strip()]
        if not cleaned:
            return f"cat:{self._category}", "submittedDate"
        terms: list[str] = []
        for kw in cleaned:
            if " " in kw:
                terms.append(f'all:"{kw}"')
            else:
                terms.append(f"all:{kw}")
        return " OR ".join(terms), "relevance"

    def source_key(self) -> str:
        """返回规范化的 arXiv 主动搜索信源标识。"""
        return f"arxiv_search:{self._source_name}"

    def fetch_since(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        """按关键词或默认分类主动检索 arXiv 论文并生成带完整摘要与一手锚点的文档信封。"""
        search_expr, sort_by = self._build_query(keywords)
        url = (
            f"{self._API_BASE}?search_query={quote_plus(search_expr)}"
            f"&start=0&max_results={self._max_results}&sortBy={sort_by}&sortOrder=descending"
        )
        try:
            resp = self._get_http_client().get(url, timeout=self._timeout_seconds)
            resp.raise_for_status()
            xml_text = resp.text
        except httpx.HTTPError as exc:
            raise AdapterFetchError(f"拉取 arXiv Search API 失败 ({url}): {exc}") from exc

        parsed = feedparser.parse(xml_text)
        now = datetime.now(tz=UTC)
        envelopes: list[DocumentEnvelope] = []

        for entry in parsed.entries:
            link = str(entry.get("link") or "").strip()
            title = self._WS_RE.sub(" ", str(entry.get("title") or "")).strip()
            summary = self._WS_RE.sub(" ", str(entry.get("summary") or "")).strip()
            if not link or not title or not summary:
                continue

            published_at = self._parse_datetime(entry.get("published") or entry.get("updated"), now)
            if since is not None and published_at <= since:
                continue

            authors_raw = entry.get("authors") or []
            author_names = [
                str(a.get("name") or "").strip()
                for a in authors_raw
                if isinstance(a, dict) and str(a.get("name") or "").strip()
            ]
            author_str = ", ".join(author_names[:6]) or "arXiv"

            tags_raw = entry.get("tags") or []
            categories = [
                str(t.get("term") or "").strip()
                for t in tags_raw
                if isinstance(t, dict) and str(t.get("term") or "").strip()
            ]

            pdf_url = link.replace("/abs/", "/pdf/") if "/abs/" in link else ""
            body_parts = [
                f"**Source**: arXiv Primary Paper ({link})",
                f"**Authors**: {author_str}",
                f"**Published**: {published_at.strftime('%Y-%m-%d')}",
            ]
            if categories:
                body_parts.append(f"**Categories**: {', '.join(categories[:5])}")
            if pdf_url:
                body_parts.append(f"**PDF**: {pdf_url}")
            body_parts.extend(["", "## Abstract", "", summary])
            full_text = self._fetch_arxiv_html_excerpt(link)
            if full_text:
                body_parts.extend(["", "## Paper Full Text Excerpt (arXiv HTML)", "", full_text])
            body = "\n".join(body_parts)

            canonical_url = UrlCanonicalizer.canonicalize_url(link)
            envelopes.append(
                DocumentEnvelope(
                    doc_id=UrlCanonicalizer.make_doc_id(canonical_url),
                    source_type=SourceType.ARXIV_SEARCH,
                    source_name=self._source_name,
                    query_key=query_key,
                    title=title,
                    url=link,
                    canonical_url=canonical_url,
                    author=author_str,
                    published_at=published_at,
                    ingested_at=now,
                    content_markdown=body,
                    content_hash=UrlCanonicalizer.content_hash(body),
                    tags=list(dict.fromkeys([*keywords, *categories[:3]])),
                )
            )

        envelopes.sort(key=lambda item: item.published_at)
        return envelopes
