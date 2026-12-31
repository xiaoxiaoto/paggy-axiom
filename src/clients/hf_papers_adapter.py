"""Hugging Face Daily Papers 适配器（社区精选论文 API + arXiv HTML 全文补全）。"""

from collections.abc import Mapping
from datetime import UTC, datetime

import httpx

from src.clients.base_adapter import SourceAdapter
from src.commons.canonicalizer import UrlCanonicalizer
from src.commons.html_extractor import HtmlContentExtractor
from src.contracts.domains.document import DocumentEnvelope
from src.contracts.enums.pipeline import SourceType
from src.contracts.errors.axiom import AdapterFetchError


class HuggingFacePapersAdapter(SourceAdapter):
    """通过 Hugging Face Daily Papers API 采集高赞社区精选论文，并可选补全 arXiv HTML 全文。"""

    _API_URL: str = "https://huggingface.co/api/daily_papers"

    def __init__(
        self,
        date: str = "",
        source_name: str = "hf_daily_papers",
        min_upvotes: int = 10,
        enrich_arxiv_html: bool = True,
        timeout_seconds: float = 20.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._date = date.strip()
        self._source_name = source_name
        self._min_upvotes = max(0, min_upvotes)
        self._enrich_arxiv_html = enrich_arxiv_html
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

    def _parse_published_at(self, raw: object) -> datetime:
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = datetime.fromisoformat(raw.strip())
                return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
            except ValueError:
                pass
        return datetime.now(tz=UTC)

    def _enrich_paper_body(self, arxiv_id: str, fallback: str) -> str:
        if not self._enrich_arxiv_html or not arxiv_id:
            return fallback
        try:
            resp = self._get_http_client().get(
                f"https://arxiv.org/html/{arxiv_id}",
                timeout=self._timeout_seconds,
            )
            resp.raise_for_status()
        except httpx.HTTPError:
            return fallback
        _, text = HtmlContentExtractor.extract_title_and_text(resp.text, max_chars=12000)
        return text if len(text) > len(fallback) else fallback

    def source_key(self) -> str:
        """返回规范化的 Hugging Face Daily Papers 信源标识。"""
        return f"hf_papers:{self._source_name}"

    def fetch_since(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        """拉取 Hugging Face Daily Papers 精选论文并按点赞数、水位线与关键词过滤。"""
        endpoint = f"{self._API_URL}?date={self._date}" if self._date else self._API_URL
        try:
            resp = self._get_http_client().get(endpoint, timeout=self._timeout_seconds)
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise AdapterFetchError(f"拉取 Hugging Face Daily Papers 失败 ({endpoint}): {exc}") from exc

        items = payload if isinstance(payload, list) else []
        now = datetime.now(tz=UTC)
        envelopes: list[DocumentEnvelope] = []
        lowered_keywords = [(kw, kw.lower()) for kw in keywords]

        for entry in items:
            if not isinstance(entry, Mapping):
                continue
            paper = entry.get("paper")
            if not isinstance(paper, Mapping):
                continue

            upvotes = paper.get("upvotes", 0)
            if isinstance(upvotes, (int, float)) and upvotes < self._min_upvotes:
                continue

            arxiv_id = str(paper.get("id") or "").strip()
            title = str(entry.get("title") or paper.get("title") or "").strip()
            if not arxiv_id or not title:
                continue

            published_at = self._parse_published_at(entry.get("publishedAt") or paper.get("publishedAt"))
            if since is not None and published_at <= since:
                continue

            summary = str(entry.get("summary") or paper.get("summary") or "").strip()
            ai_summary = str(paper.get("ai_summary") or "").strip()
            fallback_parts = [p for p in (ai_summary, summary) if p]
            fallback_body = "\n\n".join(fallback_parts) or f"{title} (HF upvotes={upvotes})"
            body = self._enrich_paper_body(arxiv_id, fallback_body)

            haystack = f"{title}\n{body}".lower()
            matched = [orig for orig, low in lowered_keywords if low in haystack]
            if lowered_keywords and not matched:
                continue

            raw_authors = paper.get("authors")
            author_names: list[str] = []
            if isinstance(raw_authors, list):
                for author_item in raw_authors[:5]:
                    if isinstance(author_item, Mapping) and author_item.get("name"):
                        author_names.append(str(author_item["name"]))
            author_str = ", ".join(author_names) if author_names else "arxiv"

            arxiv_url = f"https://arxiv.org/abs/{arxiv_id}"
            canonical_url = UrlCanonicalizer.canonicalize_url(arxiv_url)
            envelopes.append(
                DocumentEnvelope(
                    doc_id=UrlCanonicalizer.make_doc_id(canonical_url),
                    source_type=SourceType.HF_PAPERS,
                    source_name=self._source_name,
                    query_key=query_key,
                    title=title,
                    url=arxiv_url,
                    canonical_url=canonical_url,
                    author=author_str,
                    published_at=published_at,
                    ingested_at=now,
                    content_markdown=body,
                    content_hash=UrlCanonicalizer.content_hash(body),
                    tags=list(dict.fromkeys([*matched, "hf_daily_papers"])),
                )
            )

        envelopes.sort(key=lambda item: item.published_at)
        return envelopes
