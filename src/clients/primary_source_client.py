"""一手技术源（arXiv / GitHub / RFC / 官方文档）锚点抽取、检索与抓取客户端。"""

import html
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from urllib.parse import quote_plus

import feedparser
import httpx

from src.contracts.domains.document import PrimaryAnchor
from src.contracts.domains.synthesis import PrimarySourceEvidence


class PrimarySourceClient:
    """从二手文章中提取一手锚点，并基于重塑后的标准术语主动检索 arXiv 等一手源。"""

    _ARXIV_API_BASE: str = "https://export.arxiv.org/api/query"
    _ARXIV_RE: re.Pattern[str] = re.compile(
        r"(?:arxiv\.org/(?:abs|pdf)/|arXiv:)(\d{4}\.\d{4,5}(?:v\d+)?)",
        re.IGNORECASE,
    )
    _GITHUB_RE: re.Pattern[str] = re.compile(
        r"https?://github\.com/([\w.-]+/[\w.-]+(?:/(?:issues|pull|releases)/[\w./-]+)?)",
        re.IGNORECASE,
    )
    _RFC_RE: re.Pattern[str] = re.compile(
        r"https?://(?:datatracker\.ietf\.org/doc/html/|www\.rfc-editor\.org/rfc/)(rfc\d+)",
        re.IGNORECASE,
    )
    _HTML_TAG_RE: re.Pattern[str] = re.compile(r"<[^>]+>")
    _TITLE_RE: re.Pattern[str] = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
    _WS_RE: re.Pattern[str] = re.compile(r"\s+")

    def __init__(self, timeout_seconds: float = 15.0, http_client: httpx.Client | None = None) -> None:
        self._timeout_seconds = timeout_seconds
        self._external_http_client = http_client
        self._owned_http_client: httpx.Client | None = None
        self._client_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._anchor_cache: dict[str, PrimarySourceEvidence | None] = {}
        self._arxiv_cache: dict[tuple[str, int], list[PrimarySourceEvidence]] = {}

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

    def _clean_html(self, raw_html: str, max_chars: int = 2400) -> tuple[str, str]:
        title_match = self._TITLE_RE.search(raw_html)
        title = html.unescape(self._WS_RE.sub(" ", title_match.group(1)).strip()) if title_match else ""
        text = html.unescape(self._HTML_TAG_RE.sub(" ", raw_html))
        excerpt = self._WS_RE.sub(" ", text).strip()[:max_chars]
        return title, excerpt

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

        return anchors

    def fetch_anchor(self, anchor: PrimaryAnchor) -> PrimarySourceEvidence | None:
        """安全抓取单个一手锚点的标题与摘要片段；网络失败时返回 None 而非中断整批。"""
        with self._cache_lock:
            if anchor.url in self._anchor_cache:
                return self._anchor_cache[anchor.url]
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
