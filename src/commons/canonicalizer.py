"""URL 规范化与内容哈希工具。"""

import hashlib
import operator
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


class UrlCanonicalizer:
    """剥离追踪参数并生成稳定文档标识。"""

    _ARXIV_ID_RE: re.Pattern[str] = re.compile(
        r"arxiv\.org/(?:abs|pdf|html)/((?:[a-z-]+/\d{7})|(?:\d{4}\.\d{4,5}))(?:v\d+)?",
        re.IGNORECASE,
    )

    _DROP_QUERY_KEYS: frozenset[str] = frozenset(
        {
            "chksm",
            "scene",
            "srcid",
            "sharer_sharetime",
            "sharer_shareid",
            "mpshare",
            "from",
            "isappinstalled",
            "poc_token",
            "spm",
            "ref",
        }
    )
    _DROP_PREFIXES: tuple[str, ...] = ("utm_", "wx_")

    @classmethod
    def _should_drop_param(cls, key: str) -> bool:
        lowered = key.lower()
        return lowered in cls._DROP_QUERY_KEYS or lowered.startswith(cls._DROP_PREFIXES)

    @classmethod
    def canonicalize_url(cls, raw_url: str) -> str:
        """剥离微信与常见营销追踪参数并规范化 URL。"""
        stripped = raw_url.strip()
        parts = urlsplit(stripped)
        normalized_path = parts.path.rstrip("/") or "/"
        if parts.query:
            kept_params = [
                (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=False) if not cls._should_drop_param(k)
            ]
            kept_params.sort(key=operator.itemgetter(0, 1))
            query_str = urlencode(kept_params)
        else:
            query_str = ""
        return urlunsplit(
            (
                parts.scheme.lower() or "https",
                parts.netloc.lower(),
                normalized_path,
                query_str,
                "",
            )
        )

    @classmethod
    def content_hash(cls, text: str) -> str:
        """对规范化空白后的正文计算 SHA-256 哈希。"""
        normalized = " ".join(text.split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    @classmethod
    def make_doc_id(cls, canonical_url: str) -> str:
        """基于规范化 URL 生成 16 位稳定短 ID。"""
        return hashlib.sha256(canonical_url.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def canonical_source_key(cls, url: str) -> str:
        """生成跨格式去重键：将同一篇 arXiv 的 abs/html/pdf/版本号合并为同一标识。"""
        match = cls._ARXIV_ID_RE.search(url)
        if match is not None:
            return f"arxiv:{match.group(1).lower()}"
        return cls.canonicalize_url(url)
