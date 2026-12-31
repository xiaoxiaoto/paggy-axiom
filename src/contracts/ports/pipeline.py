"""公理引擎流水线端口协议（供 agents 层通过依赖反转调用 services 能力）。"""

from typing import Protocol

from src.contracts.domains.agent_loop import AgentLoopTrace
from src.contracts.domains.document import BatchIngestSummary
from src.contracts.domains.synthesis import CompileSummary, SynthesisSummary


class PipelinePort(Protocol):
    """面向顶层 Orchestrator Agent 暴露的受控流水线操作端口。"""

    def get_status(self) -> dict[str, object]:
        """查询各状态文档计数与当日 Token 预算使用情况。"""
        ...

    def list_topics(self) -> list[dict[str, int | str]]:
        """列出知识库所有 Wiki 主题及其活跃/历史命题统计。"""
        ...

    def list_loop_traces(self, loop_name: str | None = None, limit: int = 20) -> list[AgentLoopTrace]:
        """查询最近的 Agent Loop 执行轨迹。"""
        ...

    async def run_ingest_all(
        self,
        keywords: list[str] | None = None,
        query_key: str | None = None,
    ) -> BatchIngestSummary:
        """从多数据源配置文件异步并发采集增量文档。"""
        ...

    def run_compile(self, limit: int = 20) -> CompileSummary:
        """执行 L2 质量评估 + L3 增量融合 + L4 Git Wiki 编译。"""
        ...

    def run_synthesize(self, topic: str) -> SynthesisSummary:
        """对指定主题执行 L5 术语重塑、一手源研究与博文合成。"""
        ...
