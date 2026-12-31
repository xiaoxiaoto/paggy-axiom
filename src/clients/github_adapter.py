"""GitHub 仓库 Releases Atom 与 Raw README 适配器（免未认证 REST API 限流）。"""

from datetime import UTC, datetime

import feedparser
import httpx

from src.clients.base_adapter import SourceAdapter
from src.commons.canonicalizer import UrlCanonicalizer
from src.commons.html_extractor import HtmlContentExtractor
from src.contracts.domains.document import DocumentEnvelope
from src.contracts.enums.pipeline import SourceType
from src.contracts.errors.axiom import AdapterFetchError


class GithubAdapter(SourceAdapter):
    """通过 GitHub Releases Atom Feed 与 Raw README 采集仓库更新与技术文档。"""

    def __init__(
        self,
        repo: str,
        include_readme: bool = False,
        timeout_seconds: float = 20.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._repo = repo.strip().strip("/")
        self._include_readme = include_readme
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

    def _parse_entry_time(self, entry: object) -> datetime:
        if isinstance(entry, dict):
            raw = entry.get("updated") or entry.get("published")
            if isinstance(raw, str) and raw.strip():
                try:
                    dt = datetime.fromisoformat(raw)
                    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
                except ValueError:
                    pass
        return datetime.now(tz=UTC)

    def _matches_keywords(self, title: str, body: str, keywords: list[str]) -> list[str]:
        if not keywords:
            return []
        haystack = f"{title}\n{body}".lower()
        return [kw for kw in keywords if kw.lower() in haystack]

    def source_key(self) -> str:
        """返回规范化的 GitHub 信源标识。"""
        return f"github:{self._repo}"

    def fetch_since(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        """拉取仓库 Releases Atom Feed（及可选 README）并按水位线与关键词过滤。"""
        client = self._get_http_client()
        atom_url = f"https://github.com/{self._repo}/releases.atom"
        try:
            resp = client.get(atom_url, timeout=self._timeout_seconds)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise AdapterFetchError(f"拉取 GitHub Releases Atom 失败 ({atom_url}): {exc}") from exc

        parsed = feedparser.parse(resp.text)
        now = datetime.now(tz=UTC)
        envelopes: list[DocumentEnvelope] = []

        for entry in parsed.entries:
            published_at = self._parse_entry_time(entry)
            if since is not None and published_at <= since:
                continue

            raw_url = str(entry.get("link", "")).strip()
            title = str(entry.get("title", "")).strip()
            if not raw_url or not title:
                continue

            raw_html = ""
            content_list = entry.get("content")
            if isinstance(content_list, list) and content_list and isinstance(content_list[0], dict):
                raw_html = str(content_list[0].get("value", ""))
            if not raw_html:
                raw_html = str(entry.get("summary", ""))
            _, body = HtmlContentExtractor.extract_title_and_text(raw_html, max_chars=12000)
            if not body:
                body = title

            full_title = f"[{self._repo}] {title}"
            matched = self._matches_keywords(full_title, body, keywords)
            if keywords and not matched:
                continue

            canonical_url = UrlCanonicalizer.canonicalize_url(raw_url)
            envelopes.append(
                DocumentEnvelope(
                    doc_id=UrlCanonicalizer.make_doc_id(canonical_url),
                    source_type=SourceType.GITHUB,
                    source_name=self._repo,
                    query_key=query_key,
                    title=full_title,
                    url=raw_url,
                    canonical_url=canonical_url,
                    author=str(entry.get("author", self._repo)),
                    published_at=published_at,
                    ingested_at=now,
                    content_markdown=body,
                    content_hash=UrlCanonicalizer.content_hash(body),
                    tags=matched,
                )
            )

        if self._include_readme:
            readme_url = f"https://raw.githubusercontent.com/{self._repo}/HEAD/README.md"
            try:
                r_resp = client.get(readme_url, timeout=self._timeout_seconds)
                r_resp.raise_for_status()
                readme_body = r_resp.text.strip()[:12000]
                if readme_body:
                    repo_url = f"https://github.com/{self._repo}"
                    canonical_url = UrlCanonicalizer.canonicalize_url(repo_url)
                    matched = self._matches_keywords(self._repo, readme_body, keywords)
                    if not keywords or matched:
                        envelopes.append(
                            DocumentEnvelope(
                                doc_id=UrlCanonicalizer.make_doc_id(canonical_url),
                                source_type=SourceType.GITHUB,
                                source_name=self._repo,
                                query_key=query_key,
                                title=f"[{self._repo}] README",
                                url=repo_url,
                                canonical_url=canonical_url,
                                author=self._repo,
                                published_at=now,
                                ingested_at=now,
                                content_markdown=readme_body,
                                content_hash=UrlCanonicalizer.content_hash(readme_body),
                                tags=matched,
                            )
                        )
            except httpx.HTTPError:
                pass

        envelopes.sort(key=lambda item: item.published_at)
        return envelopes
