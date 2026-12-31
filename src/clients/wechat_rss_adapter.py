"""微信公众号 RSS 适配器（兼容 WeWe-RSS / RSSHub / 标准 Atom 与 RSS）。"""

import html
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import feedparser
import httpx

from src.clients.base_adapter import SourceAdapter
from src.commons.canonicalizer import UrlCanonicalizer
from src.commons.html_extractor import HtmlContentExtractor
from src.contracts.domains.document import DocumentEnvelope
from src.contracts.enums.pipeline import SourceType
from src.contracts.errors.axiom import AdapterFetchError


class WechatRssAdapter(SourceAdapter):
    """通过标准 RSS/Atom Feed 采集微信公众号文章，并支持关键词与水位线增量过滤。"""

    _HTML_TAG_RE: re.Pattern[str] = re.compile(r"<[^>]+>")
    _MULTI_NL_RE: re.Pattern[str] = re.compile(r"\n{3,}")
    _ARXIV_ABS_RE: re.Pattern[str] = re.compile(
        r"^https?://arxiv\.org/abs/((?:[a-z-]+/\d{7})|(?:\d{4}\.\d{4,5})(?:v\d+)?)$",
        re.IGNORECASE,
    )
    _GITHUB_REPO_ROOT_RE: re.Pattern[str] = re.compile(
        r"^https?://github\.com/([\w.-]+/[\w.-]+)/?$",
        re.IGNORECASE,
    )
    _GITHUB_BLOB_RE: re.Pattern[str] = re.compile(
        r"^https?://github\.com/([\w.-]+/[\w.-]+)/blob/([^/]+/.+)$",
        re.IGNORECASE,
    )
    _GITHUB_ISSUE_OR_PR_RE: re.Pattern[str] = re.compile(
        r"^https?://github\.com/([\w.-]+/[\w.-]+)/(?:issues|pull)/(\d+)/?$",
        re.IGNORECASE,
    )
    _X_STATUS_RE: re.Pattern[str] = re.compile(
        r"^https?://(?:www\.|mobile\.)?(?:x\.com|twitter\.com)/([\w]+)/status/(\d+)",
        re.IGNORECASE,
    )

    def __init__(
        self,
        feed_url: str,
        source_name: str = "wechat_rss",
        timeout_seconds: float = 20.0,
        http_client: httpx.Client | None = None,
        enrich_full_text: bool = True,
        enrich_threshold_chars: int = 3000,
        enrich_max_chars: int = 12000,
        source_type: SourceType = SourceType.WECHAT_RSS,
    ) -> None:
        self._feed_url = feed_url
        self._source_name = source_name
        self._timeout_seconds = timeout_seconds
        self._http_client = http_client
        self._owned_http_client: httpx.Client | None = None
        self._enrich_full_text = enrich_full_text
        self._enrich_threshold_chars = enrich_threshold_chars
        self._enrich_max_chars = enrich_max_chars
        self._source_type = source_type

    def _get_http_client(self) -> httpx.Client:
        if self._http_client is not None:
            return self._http_client
        if self._owned_http_client is None:
            is_loopback = self._feed_url.startswith(("http://127.0.0.1", "http://localhost"))
            self._owned_http_client = httpx.Client(
                follow_redirects=True,
                timeout=self._timeout_seconds,
                trust_env=not is_loopback,
            )
        return self._owned_http_client

    def _download_feed(self) -> str:
        try:
            client = self._get_http_client()
            resp = client.get(self._feed_url, timeout=self._timeout_seconds)
            resp.raise_for_status()
            return resp.text
        except httpx.HTTPError as exc:
            raise AdapterFetchError(f"拉取 Feed 失败 ({self._feed_url}): {exc}") from exc

    def _extract_x_status_text(self, user: str, status_id: str) -> str:
        """通过公开 JSON 接口提取 X/Twitter 长帖或 Article 正文，失败返回空串。"""
        client = self._get_http_client()
        try:
            resp = client.get(
                f"https://api.fxtwitter.com/{user}/status/{status_id}",
                timeout=self._timeout_seconds,
            )
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError):
            return ""
        if not isinstance(payload, Mapping):
            return ""
        tweet = payload.get("tweet")
        if not isinstance(tweet, Mapping):
            return ""
        parts: list[str] = []
        text = tweet.get("text")
        if isinstance(text, str) and text.strip():
            parts.append(text.strip())
        article = tweet.get("article")
        if isinstance(article, Mapping):
            article_title = article.get("title")
            article_preview = article.get("preview_text")
            if isinstance(article_title, str) and article_title.strip():
                parts.append(article_title.strip())
            if isinstance(article_preview, str) and article_preview.strip():
                parts.append(article_preview.strip())
        quote = tweet.get("quote")
        if isinstance(quote, Mapping):
            q_text = quote.get("text")
            if isinstance(q_text, str) and q_text.strip():
                parts.append(f"引用：{q_text.strip()}")
        return "\n\n".join(parts)[: self._enrich_max_chars]

    def _fetch_enriched_body(self, raw_url: str, fallback_body: str) -> str:
        """对仅含摘要/导语的 RSS 条目按原文 URL（arXiv / GitHub / X / 博客）补全主正文；失败时静默回退。"""
        if len(fallback_body) >= self._enrich_threshold_chars:
            return fallback_body
        stripped_url = raw_url.strip()
        if not stripped_url.startswith(("http://", "https://")):
            return fallback_body

        client = self._get_http_client()

        # 1. X / Twitter 帖子与长文
        x_match = self._X_STATUS_RE.match(stripped_url)
        if x_match is not None:
            x_text = self._extract_x_status_text(x_match.group(1), x_match.group(2))
            return x_text if len(x_text) > len(fallback_body) else fallback_body

        # 2. GitHub 仓库根页 -> raw README.md
        gh_repo = self._GITHUB_REPO_ROOT_RE.match(stripped_url)
        if gh_repo is not None:
            try:
                resp = client.get(
                    f"https://raw.githubusercontent.com/{gh_repo.group(1)}/HEAD/README.md",
                    timeout=self._timeout_seconds,
                )
                resp.raise_for_status()
                readme = resp.text.strip()[: self._enrich_max_chars]
                if len(readme) > len(fallback_body):
                    return readme
            except httpx.HTTPError:
                pass

        # 3. GitHub blob 源码/文档页 -> raw 原文
        gh_blob = self._GITHUB_BLOB_RE.match(stripped_url)
        if gh_blob is not None:
            try:
                resp = client.get(
                    f"https://raw.githubusercontent.com/{gh_blob.group(1)}/{gh_blob.group(2)}",
                    timeout=self._timeout_seconds,
                )
                resp.raise_for_status()
                raw_text = resp.text.strip()[: self._enrich_max_chars]
                if len(raw_text) > len(fallback_body):
                    return raw_text
            except httpx.HTTPError:
                pass

        # 4. GitHub Issue / PR -> REST API Markdown 正文
        gh_issue = self._GITHUB_ISSUE_OR_PR_RE.match(stripped_url)
        if gh_issue is not None:
            try:
                resp = client.get(
                    f"https://api.github.com/repos/{gh_issue.group(1)}/issues/{gh_issue.group(2)}",
                    headers={"Accept": "application/vnd.github+json"},
                    timeout=self._timeout_seconds,
                )
                resp.raise_for_status()
                issue_data = resp.json()
                if isinstance(issue_data, Mapping):
                    issue_body = str(issue_data.get("body") or "").strip()[: self._enrich_max_chars]
                    if len(issue_body) > len(fallback_body):
                        return issue_body
            except (httpx.HTTPError, ValueError):
                pass

        # 5. arXiv abs -> 优先拉取 /html/ 全文；其他博客/技术站点直接抓取主正文
        target_url = stripped_url
        arxiv_match = self._ARXIV_ABS_RE.match(stripped_url)
        if arxiv_match is not None:
            target_url = f"https://arxiv.org/html/{arxiv_match.group(1)}"

        try:
            resp = client.get(target_url, timeout=self._timeout_seconds)
            resp.raise_for_status()
        except httpx.HTTPError:
            return fallback_body

        _, extracted = HtmlContentExtractor.extract_title_and_text(
            resp.text,
            max_chars=self._enrich_max_chars,
        )
        return extracted if len(extracted) > len(fallback_body) else fallback_body

    def _parse_published_at(self, entry: Mapping[str, Any]) -> datetime:
        published_raw = entry.get("published") or entry.get("updated")
        if isinstance(published_raw, str) and published_raw.strip():
            try:
                parsed = parsedate_to_datetime(published_raw)
                return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
            except (TypeError, ValueError):
                try:
                    iso = datetime.fromisoformat(published_raw)
                    return iso if iso.tzinfo is not None else iso.replace(tzinfo=UTC)
                except ValueError:
                    pass
        return datetime.now(tz=UTC)

    def _extract_markdown(self, entry: Mapping[str, Any]) -> str:
        raw_html = ""
        content_list = entry.get("content")
        if isinstance(content_list, list) and content_list:
            first = content_list[0]
            if isinstance(first, Mapping):
                raw_html = str(first.get("value", ""))
        if not raw_html:
            raw_html = str(entry.get("summary", ""))
        text = html.unescape(self._HTML_TAG_RE.sub("\n", raw_html))
        return self._MULTI_NL_RE.sub("\n\n", text).strip()

    def _matches_keywords(self, title: str, body: str, lowered_keywords: list[tuple[str, str]]) -> list[str]:
        if not lowered_keywords:
            return []
        haystack = f"{title}\n{body}".lower()
        return [orig for orig, lowered in lowered_keywords if lowered in haystack]

    def source_key(self) -> str:
        """返回规范化的信源标识。"""
        return f"{self._source_type.value}:{self._source_name}"

    def fetch_since(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        """拉取 Feed、按水位线与关键词过滤并构造统一 DocumentEnvelope。"""
        xml_text = self._download_feed()
        return self.parse_feed_xml(
            xml_text=xml_text,
            query_key=query_key,
            keywords=keywords,
            since=since,
            enrich_full_text=self._enrich_full_text,
        )

    def parse_feed_xml(
        self,
        xml_text: str,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
        enrich_full_text: bool = False,
    ) -> list[DocumentEnvelope]:
        """解析 RSS/Atom XML 文本（便于离线单元测试与回填）。"""
        parsed = feedparser.parse(xml_text)
        now = datetime.now(tz=UTC)
        envelopes: list[DocumentEnvelope] = []
        lowered_keywords = [(kw, kw.lower()) for kw in keywords]

        for entry in parsed.entries:
            published_at = self._parse_published_at(entry)
            if since is not None and published_at <= since:
                continue

            raw_url = str(entry.get("link", "")).strip()
            title = str(entry.get("title", "")).strip()
            if not raw_url or not title:
                continue

            content_md = self._extract_markdown(entry)
            if enrich_full_text:
                content_md = self._fetch_enriched_body(raw_url, content_md)
            matched = self._matches_keywords(title, content_md, lowered_keywords)
            if lowered_keywords and not matched:
                continue

            canonical_url = UrlCanonicalizer.canonicalize_url(raw_url)
            envelopes.append(
                DocumentEnvelope(
                    doc_id=UrlCanonicalizer.make_doc_id(canonical_url),
                    source_type=self._source_type,
                    source_name=self._source_name,
                    query_key=query_key,
                    title=title,
                    url=raw_url,
                    canonical_url=canonical_url,
                    author=str(entry.get("author", self._source_name)),
                    published_at=published_at,
                    ingested_at=now,
                    content_markdown=content_md,
                    content_hash=UrlCanonicalizer.content_hash(content_md),
                    tags=matched,
                )
            )

        envelopes.sort(key=lambda item: item.published_at)
        return envelopes
