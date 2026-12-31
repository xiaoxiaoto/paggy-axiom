"""技术播客 Podcast RSS 适配器（支持 Podcasting 2.0 <podcast:transcript> 字幕拉取与 Show Notes 提取）。"""

import html
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree

import httpx

from src.clients.base_adapter import SourceAdapter
from src.commons.canonicalizer import UrlCanonicalizer
from src.contracts.domains.document import DocumentEnvelope
from src.contracts.enums.pipeline import SourceType
from src.contracts.errors.axiom import AdapterFetchError


class PodcastAdapter(SourceAdapter):
    """解析技术播客 RSS，优先拉取配套 Transcript（SRT/VTT/TXT）并合并 Show Notes。"""

    _HTML_TAG_RE: re.Pattern[str] = re.compile(r"<[^>]+>")
    _SRT_TIMECODE_RE: re.Pattern[str] = re.compile(
        r"(?:^\d+\s*$|^WEBVTT.*$|^\d{2}:\d{2}:\d{2}[.,]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[.,]\d{3}.*$)",
        re.MULTILINE,
    )
    _MULTI_NL_RE: re.Pattern[str] = re.compile(r"\n{3,}")
    _PODCAST_NS: str = "https://podcastindex.org/namespace/1.0"
    _CONTENT_NS: str = "http://purl.org/rss/1.0/modules/content/"
    _ITUNES_NS: str = "http://www.itunes.com/dtds/podcast-1.0.dtd"

    def __init__(
        self,
        feed_url: str,
        source_name: str = "podcast_rss",
        fetch_transcript: bool = True,
        max_episodes: int = 20,
        timeout_seconds: float = 20.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._feed_url = feed_url.strip()
        self._source_name = source_name
        self._fetch_transcript = fetch_transcript
        self._max_episodes = max(1, max_episodes)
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

    def _parse_pub_date(self, raw: str) -> datetime:
        cleaned = raw.strip()
        if cleaned:
            try:
                parsed = parsedate_to_datetime(cleaned)
                return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
            except (TypeError, ValueError):
                try:
                    iso = datetime.fromisoformat(cleaned)
                    return iso if iso.tzinfo is not None else iso.replace(tzinfo=UTC)
                except ValueError:
                    pass
        return datetime.now(tz=UTC)

    def _clean_html(self, raw: str) -> str:
        text = html.unescape(self._HTML_TAG_RE.sub("\n", raw))
        return self._MULTI_NL_RE.sub("\n\n", text).strip()

    def _clean_transcript(self, raw: str) -> str:
        without_tc = self._SRT_TIMECODE_RE.sub("", raw)
        lines = [line.strip() for line in without_tc.splitlines() if line.strip()]
        return " ".join(lines)[:12000]

    def _fetch_transcript_text(self, transcript_url: str) -> str:
        if not self._fetch_transcript or not transcript_url.startswith(("http://", "https://")):
            return ""
        try:
            resp = self._get_http_client().get(transcript_url, timeout=self._timeout_seconds)
            resp.raise_for_status()
        except httpx.HTTPError:
            return ""
        return self._clean_transcript(resp.text)

    def _find_transcript_url(self, item: ElementTree.Element) -> str:
        for child in item:
            if child.tag == f"{{{self._PODCAST_NS}}}transcript" or child.tag.endswith("}transcript"):
                url = (child.attrib.get("url") or "").strip()
                if url:
                    return url
        return ""

    def source_key(self) -> str:
        """返回规范化的播客信源标识。"""
        return f"podcast:{self._source_name}"

    def fetch_since(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        """拉取播客 RSS 并提取单集 Show Notes 与配套 Transcript。"""
        try:
            resp = self._get_http_client().get(self._feed_url, timeout=self._timeout_seconds)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise AdapterFetchError(f"拉取播客 Feed 失败 ({self._feed_url}): {exc}") from exc

        try:
            root = ElementTree.fromstring(resp.text)
        except ElementTree.ParseError as exc:
            raise AdapterFetchError(f"解析播客 RSS XML 失败 ({self._feed_url}): {exc}") from exc

        channel = root.find("channel")
        channel_author = ""
        if channel is not None:
            author_elem = channel.find(f"{{{self._ITUNES_NS}}}author")
            if author_elem is not None and author_elem.text:
                channel_author = author_elem.text.strip()

        now = datetime.now(tz=UTC)
        envelopes: list[DocumentEnvelope] = []
        lowered_keywords = [(kw, kw.lower()) for kw in keywords]

        items = root.findall(".//item")[: self._max_episodes]
        for item in items:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            if not link:
                enclosure = item.find("enclosure")
                if enclosure is not None:
                    link = (enclosure.attrib.get("url") or "").strip()
            if not title or not link:
                continue

            published_at = self._parse_pub_date(item.findtext("pubDate") or "")
            if since is not None and published_at <= since:
                continue

            encoded = item.findtext(f"{{{self._CONTENT_NS}}}encoded") or ""
            description = item.findtext("description") or item.findtext(f"{{{self._ITUNES_NS}}}summary") or ""
            show_notes = self._clean_html(encoded or description)

            transcript_url = self._find_transcript_url(item)
            transcript = self._fetch_transcript_text(transcript_url) if transcript_url else ""
            if transcript and show_notes:
                body = f"{show_notes}\n\n## Transcript\n\n{transcript}"[:12000]
            else:
                body = (transcript or show_notes or title)[:12000]

            haystack = f"{title}\n{body}".lower()
            matched = [orig for orig, low in lowered_keywords if low in haystack]
            if lowered_keywords and not matched:
                continue

            ep_author = (item.findtext(f"{{{self._ITUNES_NS}}}author") or channel_author or self._source_name).strip()
            canonical_url = UrlCanonicalizer.canonicalize_url(link)
            envelopes.append(
                DocumentEnvelope(
                    doc_id=UrlCanonicalizer.make_doc_id(canonical_url),
                    source_type=SourceType.PODCAST,
                    source_name=self._source_name,
                    query_key=query_key,
                    title=title,
                    url=link,
                    canonical_url=canonical_url,
                    author=ep_author,
                    published_at=published_at,
                    ingested_at=now,
                    content_markdown=body,
                    content_hash=UrlCanonicalizer.content_hash(body),
                    tags=list(dict.fromkeys([*matched, "podcast"])),
                )
            )

        envelopes.sort(key=lambda item: item.published_at)
        return envelopes
