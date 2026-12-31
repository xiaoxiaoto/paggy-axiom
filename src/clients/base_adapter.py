"""可插拔信源适配器协议定义。"""

import asyncio
from abc import ABC, abstractmethod
from datetime import datetime

from src.contracts.domains.document import DocumentEnvelope


class SourceAdapter(ABC):
    """所有外部信源（微信公众号、RSS、arXiv、GitHub 等）必须实现的统一接口。"""

    @abstractmethod
    def source_key(self) -> str:
        """返回用于水位线隔离的唯一信源标识。"""

    @abstractmethod
    def fetch_since(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        """拉取晚于水位线 since 且命中关键词的标准化文档信封。"""

    async def fetch_since_async(
        self,
        query_key: str,
        keywords: list[str],
        since: datetime | None = None,
    ) -> list[DocumentEnvelope]:
        """异步拉取晚于水位线 since 的文档信封；默认在后台线程运行同步实现，原生异步适配器可覆写。"""
        return await asyncio.to_thread(
            self.fetch_since,
            query_key=query_key,
            keywords=keywords,
            since=since,
        )
