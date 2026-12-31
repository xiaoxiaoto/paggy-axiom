"""一手技术源（arXiv / GitHub / RFC / 官方文档）锚点抽取、检索与抓取客户端。"""

import operator
import re
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from urllib.parse import quote_plus

import feedparser
import httpx

from src.commons.html_extractor import HtmlContentExtractor
from src.contracts.domains.document import PrimaryAnchor
from src.contracts.domains.synthesis import PrimarySourceEvidence


class PrimarySourceClient:
    """从二手文章中提取一手锚点，并基于重塑后的标准术语主动检索 arXiv 等一手源。"""

    _ARXIV_API_BASE: str = "https://export.arxiv.org/api/query"
    _SEMANTIC_SCHOLAR_API: str = "https://api.semanticscholar.org/graph/v1/paper/search"
    _OPENALEX_API: str = "https://api.openalex.org/works"
    _ARXIV_RE: re.Pattern[str] = re.compile(
        r"(?:arxiv\.org/(?:abs|pdf)/|arXiv:)(\d{4}\.\d{4,5}(?:v\d+)?)",
        re.IGNORECASE,
    )
    _GITHUB_RE: re.Pattern[str] = re.compile(
        r"https?://github\.com/([\w.-]+/[\w.-]+(?:/(?:issues|pull|releases)/[\w./-]+)?)",
        re.IGNORECASE,
    )
    _GITHUB_REPO_ROOT_RE: re.Pattern[str] = re.compile(
        r"^https?://github\.com/([\w.-]+/[\w.-]+)/?$",
        re.IGNORECASE,
    )
    _RFC_RE: re.Pattern[str] = re.compile(
        r"https?://(?:datatracker\.ietf\.org/doc/html/|www\.rfc-editor\.org/rfc/)(rfc\d+)",
        re.IGNORECASE,
    )
    _PEP_RE: re.Pattern[str] = re.compile(
        r"https?://peps\.python\.org/(pep-\d+)",
        re.IGNORECASE,
    )
    _DOI_RE: re.Pattern[str] = re.compile(
        r"https?://(?:dx\.)?doi\.org/(10\.\d{4,9}/[^\s\"'<>)\]]+)",
        re.IGNORECASE,
    )
    _WS_RE: re.Pattern[str] = re.compile(r"\s+")
    _QUERY_TOKEN_RE: re.Pattern[str] = re.compile(r"[a-z0-9]{3,}")
    _QUERY_STOPWORDS: frozenset[str] = frozenset(
        {
            "the",
            "and",
            "for",
            "with",
            "from",
            "that",
            "this",
            "into",
            "over",
            "under",
            "using",
            "based",
            "via",
            "llm",
            "agent",
            "agents",
            "model",
            "models",
        }
    )

    def __init__(self, timeout_seconds: float = 15.0, http_client: httpx.Client | None = None) -> None:
        self._timeout_seconds = timeout_seconds
        self._external_http_client = http_client
        self._owned_http_client: httpx.Client | None = None
        self._client_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._anchor_cache: dict[str, PrimarySourceEvidence | None] = {}
        self._arxiv_cache: dict[tuple[str, int], list[PrimarySourceEvidence]] = {}
        self._s2_cache: dict[tuple[str, int], list[PrimarySourceEvidence]] = {}
        self._openalex_cache: dict[tuple[str, int], list[PrimarySourceEvidence]] = {}

    def _get_http_client(self) -> httpx.Client:
        if self._external_http_client is not None:
            return self._external_http_client
        if self._owned_http_client is None:
            with self._client_lock:
                if self._owned_http_client is None:
                    self._owned_http_client = httpx.Client(
                        follow_redirects=True,
                        timeout=self._timeout_seconds,
                        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                    )
        return self._owned_http_client

    def _get_text(self, url: str) -> str | None:
        try:
            client = self._get_http_client()
            resp = client.get(url, timeout=self._timeout_seconds)
            resp.raise_for_status()
            return resp.text
        except httpx.HTTPError:
            return None

    def _get_json(self, url: str) -> object | None:
        try:
            client = self._get_http_client()
            resp = client.get(url, timeout=self._timeout_seconds)
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPError, ValueError):
            return None

    def _reconstruct_openalex_abstract(self, inverted_index: object) -> str:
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

    def _clean_html(self, raw_html: str, max_chars: int = 2400) -> tuple[str, str]:
        return HtmlContentExtractor.extract_title_and_text(raw_html, max_chars=max_chars)

    def _is_relevant_arxiv_hit(self, query: str, title: str, summary: str) -> bool:
        tokens = [t for t in self._QUERY_TOKEN_RE.findall(query.lower()) if t not in self._QUERY_STOPWORDS]
        unique_tokens = list(dict.fromkeys(tokens))
        if len(unique_tokens) < 2:
            return True
        haystack = f"{title} {summary}".lower()
        hits = sum(1 for tok in unique_tokens if tok in haystack)
        return hits >= 2

    def close(self) -> None:
        """关闭内部复用的 HTTP 连接池客户端。"""
        with self._client_lock:
            if self._owned_http_client is not None:
                self._owned_http_client.close()
                self._owned_http_client = None

    def extract_anchors(self, text: str) -> list[PrimaryAnchor]:
        """从文本中确定性抽取 arXiv、GitHub 与 RFC 一手技术锚点。"""
        anchors: list[PrimaryAnchor] = []
        seen: set[str] = set()

        for match in self._ARXIV_RE.finditer(text):
            arxiv_id = match.group(1)
            url = f"https://arxiv.org/abs/{arxiv_id}"
            if url not in seen:
                seen.add(url)
                anchors.append(PrimaryAnchor(anchor_type="arxiv", url=url, identifier=arxiv_id))

        for match in self._GITHUB_RE.finditer(text):
            repo_path = match.group(1).rstrip(").,;\"'")
            url = f"https://github.com/{repo_path}"
            if url not in seen:
                seen.add(url)
                anchors.append(PrimaryAnchor(anchor_type="github", url=url, identifier=repo_path))

        for match in self._RFC_RE.finditer(text):
            rfc_id = match.group(1).lower()
            url = f"https://datatracker.ietf.org/doc/html/{rfc_id}"
            if url not in seen:
                seen.add(url)
                anchors.append(PrimaryAnchor(anchor_type="rfc", url=url, identifier=rfc_id))

        for match in self._PEP_RE.finditer(text):
            pep_id = match.group(1).lower()
            url = f"https://peps.python.org/{pep_id}/"
            if url not in seen:
                seen.add(url)
                anchors.append(PrimaryAnchor(anchor_type="pep", url=url, identifier=pep_id))

        for match in self._DOI_RE.finditer(text):
            doi_id = match.group(1).rstrip(".,;)")
            url = f"https://doi.org/{doi_id}"
            if url not in seen:
                seen.add(url)
                anchors.append(PrimaryAnchor(anchor_type="doi", url=url, identifier=doi_id))

        return anchors

    def fetch_anchor(self, anchor: PrimaryAnchor) -> PrimarySourceEvidence | None:
        """安全抓取单个一手锚点的标题与摘要片段；网络失败时返回 None 而非中断整批。"""
        with self._cache_lock:
            if anchor.url in self._anchor_cache:
                return self._anchor_cache[anchor.url]

        # GitHub 仓库根地址优先直拉 raw README.md，避免被网页 JS importmap 噪声占满窗口
        gh_match = self._GITHUB_REPO_ROOT_RE.match(anchor.url)
        if gh_match is not None:
            repo_slug = gh_match.group(1)
            raw_readme = self._get_text(f"https://raw.githubusercontent.com/{repo_slug}/HEAD/README.md")
            if raw_readme is not None and len(raw_readme.strip()) >= 80:
                evidence = PrimarySourceEvidence(
                    anchor_type=anchor.anchor_type,
                    url=anchor.url,
                    title=f"{repo_slug} README",
                    excerpt=self._WS_RE.sub(" ", raw_readme).strip()[:2400],
                    fetched_at=datetime.now(tz=UTC),
                )
                with self._cache_lock:
                    self._anchor_cache[anchor.url] = evidence
                return evidence

        raw_html = self._get_text(anchor.url)
        if raw_html is None:
            with self._cache_lock:
                self._anchor_cache[anchor.url] = None
            return None
        title, excerpt = self._clean_html(raw_html)
        evidence = PrimarySourceEvidence(
            anchor_type=anchor.anchor_type,
            url=anchor.url,
            title=title or anchor.identifier or anchor.url,
            excerpt=excerpt,
            fetched_at=datetime.now(tz=UTC),
        )
        with self._cache_lock:
            self._anchor_cache[anchor.url] = evidence
        return evidence

    def prefetch_anchors(self, anchors: list[PrimaryAnchor]) -> None:
        """并发预热一批一手锚点的 HTTP 缓存，避免研究阶段串行等待网络往返。"""
        with self._cache_lock:
            uncached = [a for a in anchors if a.url not in self._anchor_cache]
        if not uncached:
            return
        deduped = list({a.url: a for a in uncached}.values())
        if len(deduped) == 1:
            self.fetch_anchor(deduped[0])
            return
        with ThreadPoolExecutor(max_workers=min(6, len(deduped))) as pool:
            list(pool.map(self.fetch_anchor, deduped))

    def search_arxiv(self, query: str, max_results: int = 2) -> list[PrimarySourceEvidence]:
        """使用重塑后的标准学术/工程术语检索 arXiv 一手论文摘要。"""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []
        cache_key = (cleaned_query, max_results)
        with self._cache_lock:
            if cache_key in self._arxiv_cache:
                return list(self._arxiv_cache[cache_key])
        url = f"{self._ARXIV_API_BASE}?search_query=all:{quote_plus(cleaned_query)}&start=0&max_results={max_results}"
        xml_text = self._get_text(url)
        if xml_text is None:
            return []

        parsed = feedparser.parse(xml_text)
        now = datetime.now(tz=UTC)
        results: list[PrimarySourceEvidence] = []
        for entry in parsed.entries:
            link = str(entry.get("link", "")).strip()
            title = self._WS_RE.sub(" ", str(entry.get("title", ""))).strip()
            summary = self._WS_RE.sub(" ", str(entry.get("summary", ""))).strip()
            if not link or not title:
                continue
            if not self._is_relevant_arxiv_hit(cleaned_query, title, summary):
                continue
            results.append(
                PrimarySourceEvidence(
                    anchor_type="arxiv",
                    url=link,
                    title=title,
                    excerpt=summary[:2000],
                    fetched_at=now,
                )
            )
        with self._cache_lock:
            self._arxiv_cache[cache_key] = results
        return list(results)

    def search_semantic_scholar(self, query: str, max_results: int = 3) -> list[PrimarySourceEvidence]:
        """检索 Semantic Scholar 学术图谱，返回带引用数与年份的一手论文证据。"""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []
        cache_key = (cleaned_query, max_results)
        with self._cache_lock:
            if cache_key in self._s2_cache:
                return list(self._s2_cache[cache_key])

        fields = "title,abstract,url,year,citationCount,externalIds"
        url = f"{self._SEMANTIC_SCHOLAR_API}?query={quote_plus(cleaned_query)}&limit={max_results}&fields={fields}"
        payload = self._get_json(url)
        data = payload.get("data", []) if isinstance(payload, Mapping) else []
        now = datetime.now(tz=UTC)
        results: list[PrimarySourceEvidence] = []

        for item in data:
            if not isinstance(item, Mapping):
                continue
            title = str(item.get("title") or "").strip()
            abstract = str(item.get("abstract") or "").strip()
            ext_ids = item.get("externalIds")
            arxiv_id = str(ext_ids.get("ArXiv") or "").strip() if isinstance(ext_ids, Mapping) else ""
            link = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else str(item.get("url") or "").strip()
            if not title or not link:
                continue

            citations = item.get("citationCount", 0)
            year = item.get("year") or ""
            prefix = f"[citations={citations}, year={year}] " if year else f"[citations={citations}] "
            excerpt = f"{prefix}{abstract or title}"[:2000]
            results.append(
                PrimarySourceEvidence(
                    anchor_type="semantic_scholar",
                    url=link,
                    title=title,
                    excerpt=excerpt,
                    fetched_at=now,
                )
            )

        with self._cache_lock:
            self._s2_cache[cache_key] = results
        return list(results)

    def search_openalex(self, query: str, max_results: int = 3) -> list[PrimarySourceEvidence]:
        """检索 OpenAlex 开放学术图谱，重建摘要并返回带引用数的一手文献证据。"""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []
        cache_key = (cleaned_query, max_results)
        with self._cache_lock:
            if cache_key in self._openalex_cache:
                return list(self._openalex_cache[cache_key])

        url = f"{self._OPENALEX_API}?search={quote_plus(cleaned_query)}&per-page={max_results}"
        payload = self._get_json(url)
        works = payload.get("results", []) if isinstance(payload, Mapping) else []
        now = datetime.now(tz=UTC)
        results: list[PrimarySourceEvidence] = []

        for work in works:
            if not isinstance(work, Mapping):
                continue
            title = str(work.get("display_name") or work.get("title") or "").strip()
            doi = str(work.get("doi") or "").strip()
            work_id = str(work.get("id") or "").strip()
            link = doi or work_id
            if not title or not link:
                continue

            abstract = self._reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
            citations = work.get("cited_by_count", 0)
            year = work.get("publication_year") or ""
            prefix = f"[citations={citations}, year={year}] " if year else f"[citations={citations}] "
            excerpt = f"{prefix}{abstract or title}"[:2000]
            results.append(
                PrimarySourceEvidence(
                    anchor_type="openalex",
                    url=link,
                    title=title,
                    excerpt=excerpt,
                    fetched_at=now,
                )
            )

        with self._cache_lock:
            self._openalex_cache[cache_key] = results
        return list(results)
