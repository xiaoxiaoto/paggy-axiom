"""Reddit 垂直技术 Subreddit JSON 适配器（支持热度过滤、自发长帖与外链正文补全）。"""

from collections.abc import Mapping
from datetime import UTC, datetime

import feedparser
import httpx

from src.clients.base_adapter import SourceAdapter
from src.commons.canonicalizer import UrlCanonicalizer
from src.commons.html_extractor import HtmlContentExtractor
from src.contracts.domains.document import DocumentEnvelope
from src.contracts.enums.pipeline import SourceType
from src.contracts.errors.axiom import AdapterFetchError


class RedditAdapter(SourceAdapter):
    """通过 Reddit 公开 Subreddit JSON 接口采集高赞技术讨论与外链文章。"""

    _VALID_SORTS: frozenset[str] = frozenset({"hot", "top", "new", "rising"})

    def __init__(
        self,
        subreddit: str,
        sort: str = "hot",
        min_score: int = 50,
        limit: int = 25,
        enrich_full_text: bool = True,
        timeout_seconds: float = 15.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._subreddit = subreddit.strip().removeprefix("r/").strip("/")
        cleaned_sort = sort.strip().lower()
        self._sort = cleaned_sort if cleaned_sort in self._VALID_SORTS else "hot"
        self._min_score = max(0, min_score)
        self._limit = max(1, min(limit, 100))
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
                headers={"User-Agent": "paggy-axiom/1.0 (+https://github.com/paggy-axiom)"},
            )
        return self._owned_http_client

    def _enrich_external_url(self, url: str, fallback: str) -> str:
        if not self._enrich_full_text or not url.startswith(("http://", "https://")):
            return fallback
        if "reddit.com/" in url or "redd.it/" in url:
            return fallback
        try:
            resp = self._get_http_client().get(url, timeout=self._timeout_seconds)
            resp.raise_for_status()
        except httpx.HTTPError:
            return fallback
        _, text = HtmlContentExtractor.extract_title_and_text(resp.text, max_chars=12000)
        return text if len(text) > len(fallback) else fallback

    def _fetch_rss_fallback(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None,
    ) -> list[DocumentEnvelope]:
        rss_url = f"https://www.reddit.com/r/{self._subreddit}/{self._sort}.rss?limit={self._limit}"
        try:
            resp = self._get_http_client().get(rss_url, timeout=self._timeout_seconds)
            resp.raise_for_status()
            xml_text = resp.text
        except httpx.HTTPError as exc:
            raise AdapterFetchError(f"拉取 Reddit RSS 回退失败 ({rss_url}): {exc}") from exc

        parsed = feedparser.parse(xml_text)
        now = datetime.now(tz=UTC)
        envelopes: list[DocumentEnvelope] = []
        lowered_keywords = [(kw, kw.lower()) for kw in keywords]

        for entry in parsed.entries[: self._limit]:
            title = str(entry.get("title") or "").strip()
            link = str(entry.get("link") or "").strip()
            if not title or not link:
                continue

            raw_html = str(entry.get("summary") or "")
            _, cleaned_text = HtmlContentExtractor.extract_title_and_text(raw_html, max_chars=12000)
            body = cleaned_text or title

            haystack = f"{title}\n{body}".lower()
            matched = [orig for orig, low in lowered_keywords if low in haystack]
            if lowered_keywords and not matched:
                continue

            updated_str = str(entry.get("updated") or entry.get("published") or "").strip()
            published_at = now
            if updated_str:
                try:
                    dt = datetime.fromisoformat(updated_str)
                    published_at = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
                except ValueError:
                    published_at = now
            if since is not None and published_at <= since:
                continue

            canonical_url = UrlCanonicalizer.canonicalize_url(link)
            envelopes.append(
                DocumentEnvelope(
                    doc_id=UrlCanonicalizer.make_doc_id(canonical_url),
                    source_type=SourceType.REDDIT,
                    source_name=f"r/{self._subreddit}",
                    query_key=query_key,
                    title=title,
                    url=link,
                    canonical_url=canonical_url,
                    author=str(entry.get("author") or "reddit"),
                    published_at=published_at,
                    ingested_at=now,
                    content_markdown=body[:12000],
                    content_hash=UrlCanonicalizer.content_hash(body[:12000]),
                    tags=list(dict.fromkeys([*matched, self._subreddit])),
                )
            )
        envelopes.sort(key=lambda item: item.published_at)
        return envelopes

    def source_key(self) -> str:
        """返回规范化的 Reddit Subreddit 信源标识。"""
        return f"reddit:r_{self._subreddit.lower()}"

    def fetch_since(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        """拉取指定 Subreddit 的高赞帖子并构造 DocumentEnvelope。"""
        url = f"https://www.reddit.com/r/{self._subreddit}/{self._sort}.json?limit={self._limit}"
        try:
            resp = self._get_http_client().get(url, timeout=self._timeout_seconds)
            if resp.status_code == 403:
                return self._fetch_rss_fallback(query_key=query_key, keywords=keywords, since=since)
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise AdapterFetchError(f"拉取 Reddit JSON 失败 ({url}): {exc}") from exc

        data = payload.get("data") if isinstance(payload, Mapping) else None
        children = data.get("children", []) if isinstance(data, Mapping) else []
        now = datetime.now(tz=UTC)
        envelopes: list[DocumentEnvelope] = []
        lowered_keywords = [(kw, kw.lower()) for kw in keywords]

        for child in children:
            if not isinstance(child, Mapping):
                continue
            post = child.get("data")
            if not isinstance(post, Mapping):
                continue
            if post.get("stickied"):
                continue

            score = post.get("score", 0)
            if isinstance(score, (int, float)) and score < self._min_score:
                continue

            title = str(post.get("title") or "").strip()
            permalink = str(post.get("permalink") or "").strip()
            post_url = str(post.get("url") or "").strip()
            if not post_url and permalink:
                post_url = f"https://www.reddit.com{permalink}"
            if not title or not post_url:
                continue

            created_utc = post.get("created_utc")
            published_at = (
                datetime.fromtimestamp(float(created_utc), tz=UTC) if isinstance(created_utc, (int, float)) else now
            )
            if since is not None and published_at <= since:
                continue

            selftext = str(post.get("selftext") or "").strip()
            num_comments = post.get("num_comments", 0)
            fallback_body = selftext or f"{title} (r/{self._subreddit} score={score}, comments={num_comments})"
            body = selftext if len(selftext) >= 300 else self._enrich_external_url(post_url, fallback_body)

            haystack = f"{title}\n{body}".lower()
            matched = [orig for orig, low in lowered_keywords if low in haystack]
            if lowered_keywords and not matched:
                continue

            flair = str(post.get("link_flair_text") or "").strip()
            raw_tags: list[str] = [*matched, self._subreddit]
            if flair:
                raw_tags.append(flair)
            tags = list(dict.fromkeys(raw_tags))

            canonical_url = UrlCanonicalizer.canonicalize_url(post_url)
            envelopes.append(
                DocumentEnvelope(
                    doc_id=UrlCanonicalizer.make_doc_id(canonical_url),
                    source_type=SourceType.REDDIT,
                    source_name=f"r/{self._subreddit}",
                    query_key=query_key,
                    title=title,
                    url=post_url,
                    canonical_url=canonical_url,
                    author=str(post.get("author") or "reddit"),
                    published_at=published_at,
                    ingested_at=now,
                    content_markdown=body[:12000],
                    content_hash=UrlCanonicalizer.content_hash(body[:12000]),
                    tags=tags,
                )
            )

        envelopes.sort(key=lambda item: item.published_at)
        return envelopes
