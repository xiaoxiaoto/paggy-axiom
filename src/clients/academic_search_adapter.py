"""开放学术图谱（OpenAlex + Semantic Scholar）按话题主动检索高引一手论文适配器。"""

import operator
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from urllib.parse import quote_plus

import httpx

from src.clients.base_adapter import SourceAdapter
from src.commons.canonicalizer import UrlCanonicalizer
from src.commons.html_extractor import HtmlContentExtractor
from src.contracts.domains.document import DocumentEnvelope
from src.contracts.enums.pipeline import SourceType
from src.contracts.errors.axiom import AdapterFetchError


class AcademicSearchAdapter(SourceAdapter):
    """通过 OpenAlex（主）与 Semantic Scholar（备）按话题关键词检索高引用一手学术论文。"""

    _OPENALEX_API: str = "https://api.openalex.org/works"
    _SEMANTIC_SCHOLAR_API: str = "https://api.semanticscholar.org/graph/v1/paper/search"
    _ARXIV_ID_RE: re.Pattern[str] = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5}(?:v\d+)?)", re.IGNORECASE)
    _ARXIV_DOI_RE: re.Pattern[str] = re.compile(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})", re.IGNORECASE)

    def __init__(
        self,
        source_name: str = "academic_graph",
        max_results: int = 10,
        min_citations: int = 5,
        timeout_seconds: float = 15.0,
        enrich_full_text: bool = True,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._source_name = source_name.strip() or "academic_graph"
        self._max_results = max(1, min(max_results, 25))
        self._min_citations = max(0, min_citations)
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
                headers={"User-Agent": "paggy-axiom/1.0 (mailto:axiom@local)"},
            )
        return self._owned_http_client

    @staticmethod
    def _reconstruct_abstract(inverted_index: object) -> str:
        if not isinstance(inverted_index, Mapping):
            return ""
        positions: list[tuple[int, str]] = []
        for word, idxs in inverted_index.items():
            if not isinstance(word, str) or not isinstance(idxs, list):
                continue
            for pos in idxs:
                if isinstance(pos, int):
                    positions.append((pos, word))
        positions.sort(key=operator.itemgetter(0))
        return " ".join(word for _, word in positions)

    def _extract_arxiv_id(self, work: Mapping[str, object]) -> str:
        candidates: list[str] = [str(work.get("doi") or "")]
        primary_loc = work.get("primary_location")
        if isinstance(primary_loc, Mapping):
            candidates.append(str(primary_loc.get("landing_page_url") or ""))
            candidates.append(str(primary_loc.get("pdf_url") or ""))
        locations = work.get("locations")
        if isinstance(locations, list):
            for loc in locations:
                if isinstance(loc, Mapping):
                    candidates.append(str(loc.get("landing_page_url") or ""))
                    candidates.append(str(loc.get("pdf_url") or ""))
        for text in candidates:
            m = self._ARXIV_ID_RE.search(text) or self._ARXIV_DOI_RE.search(text)
            if m is not None:
                return m.group(1)
        return ""

    def _fetch_paper_full_text(self, work: Mapping[str, object]) -> tuple[str, str]:
        """优先尝试从 arXiv HTML 拉取论文方法与实验正文，返回 (arxiv_url, full_text)。"""
        arxiv_id = self._extract_arxiv_id(work)
        arxiv_url = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else ""
        if not self._enrich_full_text or not arxiv_id:
            return arxiv_url, ""
        try:
            resp = self._get_http_client().get(
                f"https://arxiv.org/html/{arxiv_id}",
                timeout=min(8.0, self._timeout_seconds),
            )
            if resp.status_code != 200:
                return arxiv_url, ""
            _, extracted = HtmlContentExtractor.extract_title_and_text(resp.text, max_chars=9000)
            return arxiv_url, extracted if len(extracted) >= 800 else ""
        except httpx.HTTPError:
            return arxiv_url, ""

    def _parse_date(self, date_str: str, year: object, fallback: datetime) -> datetime:
        if date_str:
            try:
                return datetime.fromisoformat(date_str).replace(tzinfo=UTC)
            except ValueError:
                pass
        if isinstance(year, int) and 1990 <= year <= 2100:
            return datetime(year, 1, 1, tzinfo=UTC)
        return fallback

    def _fetch_openalex(
        self,
        query: str,
        query_key: str,
        keywords: list[str],
        since: datetime | None,
    ) -> list[DocumentEnvelope]:
        url = f"{self._OPENALEX_API}?search={quote_plus(query)}&per-page={self._max_results}&sort=relevance_score:desc"
        try:
            resp = self._get_http_client().get(url, timeout=self._timeout_seconds)
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise AdapterFetchError(f"拉取 OpenAlex 学术图谱失败 ({url}): {exc}") from exc

        works = payload.get("results", []) if isinstance(payload, Mapping) else []
        now = datetime.now(tz=UTC)
        envelopes: list[DocumentEnvelope] = []

        for work in works:
            if not isinstance(work, Mapping):
                continue
            citations = int(work.get("cited_by_count") or 0)
            if citations < self._min_citations:
                continue

            title = str(work.get("display_name") or work.get("title") or "").strip()
            doi = str(work.get("doi") or "").strip()
            work_id = str(work.get("id") or "").strip()
            link = doi or work_id
            abstract = self._reconstruct_abstract(work.get("abstract_inverted_index"))
            if not title or not link or len(abstract) < 120:
                continue

            published_at = self._parse_date(
                str(work.get("publication_date") or "").strip(),
                work.get("publication_year"),
                now,
            )
            if since is not None and published_at <= since:
                continue

            authorships = work.get("authorships") or []
            authors: list[str] = []
            if isinstance(authorships, list):
                for item in authorships[:6]:
                    if isinstance(item, Mapping):
                        author_obj = item.get("author")
                        if isinstance(author_obj, Mapping):
                            name = str(author_obj.get("display_name") or "").strip()
                            if name:
                                authors.append(name)
            author_str = ", ".join(authors) or "OpenAlex"

            venue = ""
            primary_loc = work.get("primary_location")
            if isinstance(primary_loc, Mapping):
                src = primary_loc.get("source")
                if isinstance(src, Mapping):
                    venue = str(src.get("display_name") or "").strip()

            arxiv_url, full_text = self._fetch_paper_full_text(work)
            resolved_link = arxiv_url or link

            body_lines = [
                f"**Source**: OpenAlex Academic Paper ({resolved_link})",
                f"**Citations**: {citations}",
                f"**Published**: {published_at.strftime('%Y-%m-%d')}",
                f"**Authors**: {author_str}",
            ]
            if venue:
                body_lines.append(f"**Venue**: {venue}")
            body_lines.extend(["", "## Abstract", "", abstract])
            if full_text:
                body_lines.extend(["", "## Paper Full Text Excerpt (arXiv HTML)", "", full_text])
            body = "\n".join(body_lines)

            canonical_url = UrlCanonicalizer.canonicalize_url(resolved_link)
            envelopes.append(
                DocumentEnvelope(
                    doc_id=UrlCanonicalizer.make_doc_id(canonical_url),
                    source_type=SourceType.SEMANTIC_SCHOLAR,
                    source_name=self._source_name,
                    query_key=query_key,
                    title=title,
                    url=resolved_link,
                    canonical_url=canonical_url,
                    author=author_str,
                    published_at=published_at,
                    ingested_at=now,
                    content_markdown=body,
                    content_hash=UrlCanonicalizer.content_hash(body),
                    tags=list(dict.fromkeys([*keywords, "academic_paper"])),
                )
            )
        return envelopes

    def source_key(self) -> str:
        """返回规范化的开放学术图谱信源标识。"""
        return f"semantic_scholar:{self._source_name}"

    def fetch_since(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        """按话题关键词检索高引用一手学术论文（无关键词时返回空列表避免泛拉）。"""
        query = " ".join(kw.strip() for kw in keywords if kw.strip()).strip()
        if not query:
            return []
        envelopes = self._fetch_openalex(query=query, query_key=query_key, keywords=keywords, since=since)
        envelopes.sort(key=lambda item: item.published_at)
        return envelopes
