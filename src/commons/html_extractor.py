"""低层 HTML 主正文与标题结构化提取工具（去除 script/style/nav 样板噪声）。"""

import html
import re


class HtmlContentExtractor:
    """从原始 HTML 页面中剥离脚本、样式与导航样板并提取高信噪比主正文。"""

    _TITLE_RE: re.Pattern[str] = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
    _COMMENT_RE: re.Pattern[str] = re.compile(r"<!--.*?-->", re.DOTALL)
    _NOISE_BLOCK_RE: re.Pattern[str] = re.compile(
        r"<(script|style|nav|header|footer|noscript|svg|aside)\b[^>]*>.*?</\1>",
        re.IGNORECASE | re.DOTALL,
    )
    _MAIN_SELECTORS: tuple[re.Pattern[str], ...] = (
        re.compile(
            r"<blockquote\b[^>]*class=[\"'][^\"']*abstract[^\"']*[\"'][^>]*>(.*?)</blockquote>",
            re.IGNORECASE | re.DOTALL,
        ),
        re.compile(r"<article\b[^>]*>(.*?)</article>", re.IGNORECASE | re.DOTALL),
        re.compile(r"<main\b[^>]*>(.*?)</main>", re.IGNORECASE | re.DOTALL),
    )
    _HTML_TAG_RE: re.Pattern[str] = re.compile(r"<[^>]+>")
    _WS_RE: re.Pattern[str] = re.compile(r"\s+")

    @classmethod
    def extract_title_and_text(
        cls,
        raw_html: str,
        max_chars: int = 2400,
        min_selector_chars: int = 200,
    ) -> tuple[str, str]:
        """提取页面标题与清洗后的主正文片段。"""
        title_match = cls._TITLE_RE.search(raw_html)
        title = html.unescape(cls._WS_RE.sub(" ", title_match.group(1)).strip()) if title_match else ""

        cleaned = cls._COMMENT_RE.sub(" ", raw_html)
        cleaned = cls._NOISE_BLOCK_RE.sub(" ", cleaned)

        target_html = cleaned
        for selector in cls._MAIN_SELECTORS:
            match = selector.search(cleaned)
            if match is None:
                continue
            candidate_text = html.unescape(cls._HTML_TAG_RE.sub(" ", match.group(1)))
            if len(cls._WS_RE.sub(" ", candidate_text).strip()) >= min_selector_chars:
                target_html = match.group(1)
                break

        text = html.unescape(cls._HTML_TAG_RE.sub(" ", target_html))
        excerpt = cls._WS_RE.sub(" ", text).strip()[:max_chars]
        return title, excerpt
