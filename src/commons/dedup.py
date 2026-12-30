"""基于中文字符 n-gram 的 MinHash LSH 近重复去重器。"""

import re
from typing import Literal, cast

from datasketch import MinHash, MinHashLSH


class ChineseMinHashDeduplicator:
    """针对中文技术文章洗稿与跨号转载的 L1 近重复检测器。"""

    _STRIP_RE: re.Pattern[str] = re.compile(r"[^\w\u4e00-\u9fff]+")

    def __init__(self, threshold: float = 0.72, num_perm: int = 128, ngram: int = 3) -> None:
        self._threshold = threshold
        self._num_perm = num_perm
        self._ngram = ngram
        self._lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self._signatures: dict[str, MinHash] = {}
        template = MinHash(num_perm=num_perm)
        self._scheme: Literal["affine32", "affine64", "legacy"] = cast(
            Literal["affine32", "affine64", "legacy"],
            template.scheme,
        )
        self._permutations = template.permutations

    def _shingles(self, text: str) -> set[str]:
        cleaned = self._STRIP_RE.sub("", text.lower())
        if len(cleaned) <= self._ngram:
            return {cleaned} if cleaned else set()
        ngram = self._ngram
        return {cleaned[idx : idx + ngram] for idx in range(len(cleaned) - ngram + 1)}

    def build_signature(self, text: str) -> MinHash:
        """为文本构建 MinHash 签名。"""
        minhash = MinHash(
            num_perm=self._num_perm,
            permutations=self._permutations,
            scheme=self._scheme,
        )
        shingles = self._shingles(text)
        if shingles:
            minhash.update_batch([token.encode("utf-8") for token in shingles])
        return minhash

    def serialize_signature(self, minhash: MinHash) -> list[int]:
        """将 MinHash 签名序列化为整型列表以便持久化。"""
        return [int(val) for val in minhash.hashvalues.tolist()]

    def deserialize_signature(self, hashvalues: list[int]) -> MinHash:
        """从持久化整型列表恢复 MinHash 签名。"""
        return MinHash(
            num_perm=self._num_perm,
            hashvalues=hashvalues,
            permutations=self._permutations,
            scheme=self._scheme,
        )

    def add(self, doc_id: str, minhash: MinHash) -> None:
        """向内存 LSH 索引注册文档签名（幂等）。"""
        if doc_id in self._signatures:
            return
        self._signatures[doc_id] = minhash
        self._lsh.insert(doc_id, minhash)

    def query_near_duplicates(self, minhash: MinHash) -> list[str]:
        """查询与给定签名 Jaccard 相似度超过阈值的已有文档 ID。"""
        return [str(hit) for hit in self._lsh.query(minhash)]

    def jaccard(self, left: MinHash, right: MinHash) -> float:
        """计算两个签名的估计 Jaccard 相似度。"""
        return float(left.jaccard(right))
