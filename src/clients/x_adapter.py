"""X / Twitter 适配器：支持直接抓取公开帖子/长文 URL（fxtwitter API）与兼容 X RSS 源。"""

import re
from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx

from src.clients.base_adapter import SourceAdapter
from src.commons.canonicalizer import UrlCanonicalizer
from src.contracts.domains.document import DocumentEnvelope
from src.contracts.enums.pipeline import SourceType
from src.contracts.errors.axiom import AdapterFetchError


class XAdapter(SourceAdapter):
    """基于 fxtwitter 公开 JSON 接口采集 X/Twitter 帖子、Article 长文与引用内容。"""

    _X_STATUS_RE: re.Pattern[str] = re.compile(
        r"^https?://(?:www\.|mobile\.)?(?:x\.com|twitter\.com)/([\w]+)/status/(\d+)",
        re.IGNORECASE,
    )

    def __init__(
        self,
        status_urls: list[str],
        source_name: str = "x_status",
        timeout_seconds: float = 15.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._status_urls = [u.strip() for u in status_urls if u.strip()]
        self._source_name = source_name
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

    def _parse_created_at(self, raw: object) -> datetime:
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = parsedate_to_datetime(raw)
                return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
            except (TypeError, ValueError):
                pass
        return datetime.now(tz=UTC)

    def source_key(self) -> str:
        """返回规范化的 X 信源标识。"""
        return f"x:{self._source_name}"

    def fetch_since(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        """抓取指定 X/Twitter 帖子或长文并构造 DocumentEnvelope。"""
        client = self._get_http_client()
        now = datetime.now(tz=UTC)
        envelopes: list[DocumentEnvelope] = []

        for raw_url in self._status_urls:
            match = self._X_STATUS_RE.match(raw_url)
            if match is None:
                continue
            user, status_id = match.group(1), match.group(2)
            api_url = f"https://api.fxtwitter.com/{user}/status/{status_id}"
            try:
                resp = client.get(api_url, timeout=self._timeout_seconds)
                resp.raise_for_status()
                payload = resp.json()
            except (httpx.HTTPError, ValueError) as exc:
                raise AdapterFetchError(f"拉取 X 帖子失败 ({api_url}): {exc}") from exc

            tweet = payload.get("tweet") if isinstance(payload, Mapping) else None
            if not isinstance(tweet, Mapping):
                continue

            published_at = self._parse_created_at(tweet.get("created_at"))
            if since is not None and published_at <= since:
                continue

            parts: list[str] = []
            text = tweet.get("text")
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
            article = tweet.get("article")
            if isinstance(article, Mapping):
                a_title = article.get("title")
                a_preview = article.get("preview_text")
                if isinstance(a_title, str) and a_title.strip():
                    parts.append(a_title.strip())
                if isinstance(a_preview, str) and a_preview.strip():
                    parts.append(a_preview.strip())
            quote = tweet.get("quote")
            if isinstance(quote, Mapping):
                q_text = quote.get("text")
                if isinstance(q_text, str) and q_text.strip():
                    parts.append(f"引用：{q_text.strip()}")

            body = "\n\n".join(parts).strip()
            if not body:
                continue

            author_info = tweet.get("author")
            author_name = str(author_info.get("screen_name") or user) if isinstance(author_info, Mapping) else user
            title = f"@{author_name}: {body.splitlines()[0][:80]}"

            matched = [kw for kw in keywords if kw.lower() in f"{title}\n{body}".lower()]
            if keywords and not matched:
                continue

            canonical_url = UrlCanonicalizer.canonicalize_url(f"https://x.com/{user}/status/{status_id}")
            envelopes.append(
                DocumentEnvelope(
                    doc_id=UrlCanonicalizer.make_doc_id(canonical_url),
                    source_type=SourceType.X,
                    source_name=self._source_name,
                    query_key=query_key,
                    title=title,
                    url=raw_url,
                    canonical_url=canonical_url,
                    author=author_name,
                    published_at=published_at,
                    ingested_at=now,
                    content_markdown=body,
                    content_hash=UrlCanonicalizer.content_hash(body),
                    tags=matched,
                )
            )

        envelopes.sort(key=lambda item: item.published_at)
        return envelopes
