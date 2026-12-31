"""顶层总控编排 Agent（AxiomOrchestrator）的受控流水线工具集。"""

import asyncio
import json
from dataclasses import dataclass, field

from pydantic_ai import Agent, RunContext

from src.contracts.ports.pipeline import PipelinePort


@dataclass
class OrchestratorToolDeps:
    """顶层总控 Agent Tool-Calling 运行时依赖上下文（通过 PipelinePort 依赖反转隔离 services 层）。"""

    pipeline: PipelinePort
    actions_taken: list[str] = field(default_factory=list)


class OrchestratorToolset:
    """向 AxiomOrchestratorAgent 注册状态查询、轨迹审计、编译与深挖工具。"""

    @classmethod
    def register(cls, agent: Agent[OrchestratorToolDeps, str]) -> None:
        """将受控流水线工具绑定到顶层总控 Agent。"""

        @agent.tool
        def get_kb_status(ctx: RunContext[OrchestratorToolDeps]) -> str:
            """查看本地知识库各状态文档数量与当日 Token 预算使用情况。"""
            ctx.deps.actions_taken.append("get_kb_status")
            return json.dumps(ctx.deps.pipeline.get_status(), ensure_ascii=False)

        @agent.tool
        def list_kb_topics(ctx: RunContext[OrchestratorToolDeps]) -> str:
            """列出 Wiki 中所有主题及其活跃/历史命题统计。"""
            ctx.deps.actions_taken.append("list_kb_topics")
            topics = ctx.deps.pipeline.list_topics()
            if not topics:
                return "当前知识库中暂无已编译主题。"
            return json.dumps(topics, ensure_ascii=False)

        @agent.tool
        def list_recent_loop_traces(
            ctx: RunContext[OrchestratorToolDeps],
            loop_name: str | None = None,
            limit: int = 10,
        ) -> str:
            """查询最近的 Agent Loop 执行轨迹（用于排查未收敛循环或工具调用统计）。"""
            ctx.deps.actions_taken.append(f"list_recent_loop_traces:{loop_name or 'all'}")
            traces = ctx.deps.pipeline.list_loop_traces(loop_name=loop_name, limit=limit)
            if not traces:
                return "暂无 Agent Loop 执行轨迹记录。"
            payload = [
                {
                    "loop_name": t.loop_name,
                    "subject_key": t.subject_key,
                    "iterations": t.iterations,
                    "tool_call_count": t.tool_call_count,
                    "total_tokens": t.total_tokens,
                    "converged": t.converged,
                    "stop_reason": t.stop_reason,
                }
                for t in traces
            ]
            return json.dumps(payload, ensure_ascii=False)

        @agent.tool
        async def ingest_all_sources(
            ctx: RunContext[OrchestratorToolDeps],
            keywords: str = "",
            query_key: str = "",
        ) -> str:
            """从配置好的多数据源异步并发采集最新增量文档并执行 L1 去重与启发式过滤。"""
            kw_list = [kw.strip() for kw in keywords.split(",") if kw.strip()]
            resolved_query_key = query_key.strip() or None
            ctx.deps.actions_taken.append(f"ingest_all_sources:{resolved_query_key or 'default'}")
            summary = await ctx.deps.pipeline.run_ingest_all(
                keywords=kw_list or None,
                query_key=resolved_query_key,
            )
            return json.dumps(summary.model_dump(mode="json"), ensure_ascii=False)

        @agent.tool
        async def compile_pending_documents(ctx: RunContext[OrchestratorToolDeps], limit: int = 20) -> str:
            """执行 L2 质量评估、L3 增量融合与 L4 Git Wiki 编译，处理待编译的 ACCEPTED 文档。"""
            bounded = max(1, min(limit, 50))
            ctx.deps.actions_taken.append(f"compile_pending_documents:{bounded}")
            summary = await asyncio.to_thread(ctx.deps.pipeline.run_compile, bounded)
            return json.dumps(summary.model_dump(mode="json"), ensure_ascii=False)

        @agent.tool
        async def synthesize_topic_article(ctx: RunContext[OrchestratorToolDeps], topic: str) -> str:
            """针对指定 Wiki 主题执行 L5 术语重塑、一手源深挖研究与派生技术博文合成。"""
            cleaned = topic.strip()
            if not cleaned:
                return "错误：topic 不能为空。"
            ctx.deps.actions_taken.append(f"synthesize_topic_article:{cleaned}")
            summary = await asyncio.to_thread(ctx.deps.pipeline.run_synthesize, cleaned)
            return json.dumps(summary.model_dump(mode="json"), ensure_ascii=False)
