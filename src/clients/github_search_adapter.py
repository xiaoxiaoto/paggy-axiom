"""GitHub Repositories Search API 主动检索适配器：按话题发现高星开源项目并抓取 README 架构文档。"""

from collections.abc import Mapping
from datetime import UTC, datetime
from urllib.parse import quote_plus

import httpx

from src.clients.base_adapter import SourceAdapter
from src.commons.canonicalizer import UrlCanonicalizer
from src.contracts.domains.document import DocumentEnvelope
from src.contracts.enums.pipeline import SourceType
from src.contracts.errors.axiom import AdapterFetchError


class GithubSearchAdapter(SourceAdapter):
    """按话题关键词检索 GitHub 高星开源仓库并拉取 README 作为一手工程架构文档。"""

    _SEARCH_API: str = "https://api.github.com/search/repositories"

    def __init__(
        self,
        source_name: str = "github_search",
        max_results: int = 8,
        min_stars: int = 100,
        timeout_seconds: float = 15.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._source_name = source_name.strip() or "github_search"
        self._max_results = max(1, min(max_results, 20))
        self._min_stars = max(0, min_stars)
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
                headers={
                    "User-Agent": "paggy-axiom/1.0",
                    "Accept": "application/vnd.github+json",
                },
            )
        return self._owned_http_client

    def _fetch_readme(self, full_name: str, default_branch: str) -> str:
        branch = default_branch or "HEAD"
        url = f"https://raw.githubusercontent.com/{full_name}/{branch}/README.md"
        try:
            resp = self._get_http_client().get(url, timeout=self._timeout_seconds)
            resp.raise_for_status()
            return resp.text.strip()[:10000]
        except httpx.HTTPError:
            return ""

    def _parse_datetime(self, raw_value: object, fallback: datetime) -> datetime:
        text = str(raw_value or "").strip()
        if not text:
            return fallback
        try:
            dt = datetime.fromisoformat(text)
            return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
        except ValueError:
            return fallback

    def source_key(self) -> str:
        """返回规范化的 GitHub 主动搜索信源标识。"""
        return f"github_search:{self._source_name}"

    def fetch_since(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        """按话题关键词检索高星 GitHub 仓库并抓取 README 正文。"""
        query = " ".join(kw.strip() for kw in keywords if kw.strip()).strip()
        if not query:
            return []

        full_query = f"{query} stars:>={self._min_stars}"
        url = f"{self._SEARCH_API}?q={quote_plus(full_query)}&sort=stars&order=desc&per_page={self._max_results}"
        try:
            resp = self._get_http_client().get(url, timeout=self._timeout_seconds)
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise AdapterFetchError(f"拉取 GitHub Search API 失败 ({url}): {exc}") from exc

        items = payload.get("items", []) if isinstance(payload, Mapping) else []
        now = datetime.now(tz=UTC)
        envelopes: list[DocumentEnvelope] = []

        for repo in items:
            if not isinstance(repo, Mapping):
                continue
            full_name = str(repo.get("full_name") or "").strip()
            html_url = str(repo.get("html_url") or "").strip()
            if not full_name or not html_url:
                continue

            published_at = self._parse_datetime(repo.get("pushed_at") or repo.get("updated_at"), now)
            if since is not None and published_at <= since:
                continue

            description = str(repo.get("description") or "").strip()
            stars = int(repo.get("stargazers_count") or 0)
            language = str(repo.get("language") or "").strip()
            default_branch = str(repo.get("default_branch") or "HEAD").strip()
            topics_raw = repo.get("topics") or []
            repo_topics = [str(t).strip() for t in topics_raw if isinstance(t, str) and t.strip()]

            readme = self._fetch_readme(full_name, default_branch)
            if len(readme) < 200 and len(description) < 80:
                continue

            header_lines = [
                f"**GitHub Repository**: {html_url}",
                f"**Stars**: {stars} | **Language**: {language or 'N/A'}",
                f"**Description**: {description or 'N/A'}",
            ]
            if repo_topics:
                header_lines.append(f"**Topics**: {', '.join(repo_topics[:8])}")
            body = "\n".join(header_lines) + "\n\n## README\n\n" + (readme or description)

            canonical_url = UrlCanonicalizer.canonicalize_url(html_url)
            envelopes.append(
                DocumentEnvelope(
                    doc_id=UrlCanonicalizer.make_doc_id(canonical_url),
                    source_type=SourceType.GITHUB_SEARCH,
                    source_name=self._source_name,
                    query_key=query_key,
                    title=f"{full_name}: {description}" if description else full_name,
                    url=html_url,
                    canonical_url=canonical_url,
                    author=full_name.split("/", 1)[0],
                    published_at=published_at,
                    ingested_at=now,
                    content_markdown=body[:12000],
                    content_hash=UrlCanonicalizer.content_hash(body[:12000]),
                    tags=list(dict.fromkeys([*keywords, *repo_topics[:4]])),
                )
            )

        envelopes.sort(key=lambda item: item.published_at)
        return envelopes
