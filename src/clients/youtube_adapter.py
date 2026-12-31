"""YouTube 频道 Atom RSS 与公开字幕（Transcript）提取适配器（免 YouTube Data API Key）。"""

import html
import json
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from xml.etree import ElementTree

import feedparser
import httpx

from src.clients.base_adapter import SourceAdapter
from src.commons.canonicalizer import UrlCanonicalizer
from src.contracts.domains.document import DocumentEnvelope
from src.contracts.enums.pipeline import SourceType
from src.contracts.errors.axiom import AdapterFetchError


class YouTubeAdapter(SourceAdapter):
    """通过 YouTube 官方频道 Atom Feed 增量采集视频，并自动尝试提取公开字幕 Transcript。"""

    _VIDEO_ID_RE: re.Pattern[str] = re.compile(
        r"(?:v=|youtu\.be/|youtube\.com/watch\?v=|youtube\.com/shorts/)([A-Za-z0-9_-]{11})"
    )
    _CAPTION_TRACKS_RE: re.Pattern[str] = re.compile(r'"captionTracks"\s*:\s*(\[.*?\])', re.DOTALL)
    _WS_RE: re.Pattern[str] = re.compile(r"\s+")

    def __init__(
        self,
        channel_id: str = "",
        video_ids: list[str] | None = None,
        source_name: str = "",
        preferred_langs: tuple[str, ...] = ("en", "zh-Hans", "zh-CN", "zh"),
        fetch_transcript: bool = True,
        timeout_seconds: float = 20.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._channel_id = channel_id.strip()
        self._video_ids = [v.strip() for v in (video_ids or []) if v.strip()]
        default_name = f"yt_{self._channel_id}" if self._channel_id else "yt_videos"
        self._source_name = source_name.strip() or default_name
        self._preferred_langs = preferred_langs
        self._fetch_transcript = fetch_transcript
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
                headers={"User-Agent": "Mozilla/5.0 (compatible; paggy-axiom/1.0)"},
            )
        return self._owned_http_client

    def _extract_video_id(self, entry: Mapping[str, object], url: str) -> str:
        raw_vid = entry.get("yt_videoid")
        if isinstance(raw_vid, str) and raw_vid.strip():
            return raw_vid.strip()
        match = self._VIDEO_ID_RE.search(url)
        return match.group(1) if match else ""

    def _parse_published_at(self, entry: Mapping[str, object]) -> datetime:
        raw = entry.get("published") or entry.get("updated")
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = datetime.fromisoformat(raw.strip())
                return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
            except ValueError:
                pass
        return datetime.now(tz=UTC)

    def _select_caption_url(self, tracks: list[object]) -> str:
        valid_tracks = [t for t in tracks if isinstance(t, Mapping) and isinstance(t.get("baseUrl"), str)]
        if not valid_tracks:
            return ""
        for lang in self._preferred_langs:
            for track in valid_tracks:
                if str(track.get("languageCode") or "").lower() == lang.lower():
                    return str(track["baseUrl"])
        return str(valid_tracks[0]["baseUrl"])

    def _parse_timedtext_xml(self, xml_text: str) -> str:
        try:
            root = ElementTree.fromstring(xml_text)
        except ElementTree.ParseError:
            return ""
        segments: list[str] = []
        for elem in root.iter("text"):
            if elem.text:
                cleaned = self._WS_RE.sub(" ", html.unescape(elem.text)).strip()
                if cleaned:
                    segments.append(cleaned)
        return " ".join(segments)[:12000]

    def _fetch_video_transcript(self, video_id: str) -> str:
        if not self._fetch_transcript or not video_id:
            return ""
        client = self._get_http_client()
        watch_url = f"https://www.youtube.com/watch?v={video_id}"
        try:
            resp = client.get(watch_url, timeout=self._timeout_seconds)
            resp.raise_for_status()
        except httpx.HTTPError:
            return ""

        match = self._CAPTION_TRACKS_RE.search(resp.text)
        if match is None:
            return ""
        try:
            tracks = json.loads(match.group(1))
        except ValueError:
            return ""
        if not isinstance(tracks, list):
            return ""

        caption_url = self._select_caption_url(tracks)
        if not caption_url:
            return ""

        try:
            cap_resp = client.get(caption_url, timeout=self._timeout_seconds)
            cap_resp.raise_for_status()
        except httpx.HTTPError:
            return ""
        return self._parse_timedtext_xml(cap_resp.text)

    def _build_direct_video_envelopes(
        self,
        query_key: str,
        keywords: list[str],
    ) -> list[DocumentEnvelope]:
        now = datetime.now(tz=UTC)
        envelopes: list[DocumentEnvelope] = []
        lowered_keywords = [(kw, kw.lower()) for kw in keywords]

        for vid in self._video_ids:
            video_url = f"https://www.youtube.com/watch?v={vid}"
            transcript = self._fetch_video_transcript(vid)
            body = transcript or f"YouTube video {video_url}"
            title = f"YouTube Video {vid}"

            haystack = f"{title}\n{body}".lower()
            matched = [orig for orig, low in lowered_keywords if low in haystack]
            if lowered_keywords and not matched:
                continue

            canonical_url = UrlCanonicalizer.canonicalize_url(video_url)
            envelopes.append(
                DocumentEnvelope(
                    doc_id=UrlCanonicalizer.make_doc_id(canonical_url),
                    source_type=SourceType.YOUTUBE,
                    source_name=self._source_name,
                    query_key=query_key,
                    title=title,
                    url=video_url,
                    canonical_url=canonical_url,
                    author=self._source_name,
                    published_at=now,
                    ingested_at=now,
                    content_markdown=body,
                    content_hash=UrlCanonicalizer.content_hash(body),
                    tags=list(dict.fromkeys([*matched, "youtube"])),
                )
            )
        return envelopes

    def source_key(self) -> str:
        """返回规范化的 YouTube 信源标识。"""
        return f"youtube:{self._source_name}"

    def fetch_since(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        """拉取频道 Atom Feed 或指定视频列表，提取字幕并构造 DocumentEnvelope。"""
        if not self._channel_id and self._video_ids:
            return self._build_direct_video_envelopes(query_key=query_key, keywords=keywords)
        if not self._channel_id:
            raise AdapterFetchError("YouTubeAdapter 需要提供 channel_id 或 video_ids")

        feed_url = f"https://www.youtube.com/feeds/videos.xml?channel_id={self._channel_id}"
        try:
            resp = self._get_http_client().get(feed_url, timeout=self._timeout_seconds)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise AdapterFetchError(f"拉取 YouTube 频道 Feed 失败 ({feed_url}): {exc}") from exc

        parsed = feedparser.parse(resp.text)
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

            video_id = self._extract_video_id(entry, raw_url)
            summary = str(entry.get("summary") or "").strip()
            transcript = self._fetch_video_transcript(video_id)
            if transcript and summary:
                body = f"{summary}\n\n## Transcript\n\n{transcript}"[:12000]
            else:
                body = (transcript or summary or title)[:12000]

            haystack = f"{title}\n{body}".lower()
            matched = [orig for orig, low in lowered_keywords if low in haystack]
            if lowered_keywords and not matched:
                continue

            canonical_url = UrlCanonicalizer.canonicalize_url(raw_url)
            envelopes.append(
                DocumentEnvelope(
                    doc_id=UrlCanonicalizer.make_doc_id(canonical_url),
                    source_type=SourceType.YOUTUBE,
                    source_name=self._source_name,
                    query_key=query_key,
                    title=title,
                    url=raw_url,
                    canonical_url=canonical_url,
                    author=str(entry.get("author") or self._source_name),
                    published_at=published_at,
                    ingested_at=now,
                    content_markdown=body,
                    content_hash=UrlCanonicalizer.content_hash(body),
                    tags=list(dict.fromkeys([*matched, "youtube"])),
                )
            )

        envelopes.sort(key=lambda item: item.published_at)
        return envelopes
