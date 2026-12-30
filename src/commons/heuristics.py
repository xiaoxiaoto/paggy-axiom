"""L1 低成本启发式质量过滤器（Zero-LLM）。"""

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class HeuristicVerdict:
    """启发式过滤判定结果（commons 层轻量值对象）。"""

    passed: bool
    reason: str
    char_count: int
    ad_hits: int


class HeuristicQualityFilter:
    """在调用 LLM 前以规则过滤字数过短、软文引流与低信息密度文章。"""

    _DEFAULT_AD_PATTERNS: tuple[str, ...] = (
        "扫码领取",
        "加微信领取",
        "限时免费领",
        "点击下方名片关注",
        "转发朋友圈免费",
        "私信回复领取",
        "原价",
        "早鸟价",
        "训练营报名",
        "免费送书",
    )
    _CLEAN_RE: re.Pattern[str] = re.compile(r"https?://\S+|\s+")

    def __init__(self, min_char_count: int = 300, max_ad_hits: int = 2) -> None:
        self._min_char_count = min_char_count
        self._max_ad_hits = max_ad_hits

    def _clean_text(self, markdown: str) -> str:
        return self._CLEAN_RE.sub("", markdown)

    def evaluate(self, title: str, content_markdown: str) -> HeuristicVerdict:
        """对标题与正文执行低成本启发式规则评估。"""
        cleaned = self._clean_text(content_markdown)
        char_count = len(cleaned)
        ad_hits = sum(1 for kw in self._DEFAULT_AD_PATTERNS if kw in title or kw in content_markdown)

        if char_count < self._min_char_count:
            return HeuristicVerdict(
                passed=False,
                reason=f"正文有效字数不足（{char_count} < {self._min_char_count}）",
                char_count=char_count,
                ad_hits=ad_hits,
            )

        if ad_hits > self._max_ad_hits:
            return HeuristicVerdict(
                passed=False,
                reason=f"命中过多软文/引流特征（{ad_hits} > {self._max_ad_hits}）",
                char_count=char_count,
                ad_hits=ad_hits,
            )

        return HeuristicVerdict(
            passed=True,
            reason="",
            char_count=char_count,
            ad_hits=ad_hits,
        )
