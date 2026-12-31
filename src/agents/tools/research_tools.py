"""L5 一手源自主深挖研究（Research Agent Loop）的工具集。"""

import asyncio
from dataclasses import dataclass, field

from pydantic_ai import Agent, RunContext

from src.clients.primary_source_client import PrimarySourceClient
from src.contracts.domains.document import AtomicProposition, PrimaryAnchor
from src.contracts.domains.synthesis import PrimarySourceEvidence
from src.contracts.enums.pipeline import EpistemicStatus
from src.contracts.schemas.agent_outputs import ResearchLoopOutput


@dataclass
class ResearchToolDeps:
    """L5 Research Agent Tool-Calling 运行时依赖上下文（严禁注入派生博文，恪守防自噬红线）。"""

    topic: str
    propositions: list[AtomicProposition]
    primary_source_client: PrimarySourceClient
    collected_evidences: dict[str, PrimarySourceEvidence] = field(default_factory=dict)
    tool_calls_made: list[str] = field(default_factory=list)


class ResearchToolset:
    """向 pydantic-ai Research Agent 注册锚点查看、一手源抓取与 arXiv 自主检索工具。"""

    @classmethod
    def register(cls, agent: Agent[ResearchToolDeps, ResearchLoopOutput]) -> None:
        """将一手源研究工具绑定到目标 Agent 实例。"""

        @agent.tool
        def list_topic_anchors(ctx: RunContext[ResearchToolDeps]) -> str:
            """列出当前主题事实命题中已提取的全部一手技术锚点（arXiv / GitHub / RFC）。"""
            ctx.deps.tool_calls_made.append("list_topic_anchors")
            seen: set[str] = set()
            lines: list[str] = []
            for prop in ctx.deps.propositions:
                for anchor in prop.primary_anchors:
                    if anchor.url in seen:
                        continue
                    seen.add(anchor.url)
                    lines.append(f"- [{anchor.anchor_type}] {anchor.identifier or anchor.url} | url={anchor.url}")
            return "\n".join(lines) if lines else "当前主题命题中尚未提取到一手锚点，请直接使用 search_arxiv_papers。"

        @agent.tool
        async def fetch_primary_anchor(
            ctx: RunContext[ResearchToolDeps],
            url: str,
            anchor_type: str = "arxiv",
            identifier: str = "",
        ) -> str:
            """抓取指定一手技术锚点（arXiv/GitHub/RFC）的标题与正文摘要，并缓存至本轮研究证据池。"""
            ctx.deps.tool_calls_made.append("fetch_primary_anchor")
            cleaned_url = url.strip()
            if not cleaned_url:
                return "错误：url 不能为空。"
            if cleaned_url in ctx.deps.collected_evidences:
                cached = ctx.deps.collected_evidences[cleaned_url]
                return f"[已缓存] {cached.title} ({cached.url})\n摘要：{cached.excerpt[:600]}"
            anchor = PrimaryAnchor(anchor_type=anchor_type, url=cleaned_url, identifier=identifier)
            evidence = await asyncio.to_thread(ctx.deps.primary_source_client.fetch_anchor, anchor)
            if evidence is None:
                return f"抓取失败或超时：{cleaned_url}，请尝试其他锚点或改用 search_arxiv_papers。"
            ctx.deps.collected_evidences[evidence.url] = evidence
            return f"[已抓取] {evidence.title} ({evidence.url})\n摘要：{evidence.excerpt[:600]}"

        @agent.tool
        async def search_arxiv_papers(
            ctx: RunContext[ResearchToolDeps],
            query: str,
            max_results: int = 2,
        ) -> str:
            """使用标准学术/工程术语检索 arXiv 一手论文摘要，并将命中结果自动加入证据池。"""
            ctx.deps.tool_calls_made.append("search_arxiv_papers")
            bounded_max = max(1, min(max_results, 4))
            items = await asyncio.to_thread(
                ctx.deps.primary_source_client.search_arxiv,
                query=query,
                max_results=bounded_max,
            )
            if not items:
                return f"检索词 '{query}' 未命中 arXiv 论文，请调整为更标准的英文学术术语重试。"
            lines: list[str] = []
            for item in items:
                ctx.deps.collected_evidences[item.url] = item
                lines.append(f"- {item.title} ({item.url}): {item.excerpt[:400]}")
            return "\n".join(lines)

        @agent.tool
        async def search_academic_graph(
            ctx: RunContext[ResearchToolDeps],
            query: str,
            max_results: int = 2,
        ) -> str:
            """检索 Semantic Scholar 与 OpenAlex 开放学术图谱（含引用数），用于高权威一手文献溯源。"""
            ctx.deps.tool_calls_made.append("search_academic_graph")
            bounded_max = max(1, min(max_results, 4))
            s2_items, oa_items = await asyncio.gather(
                asyncio.to_thread(
                    ctx.deps.primary_source_client.search_semantic_scholar,
                    query=query,
                    max_results=bounded_max,
                ),
                asyncio.to_thread(
                    ctx.deps.primary_source_client.search_openalex,
                    query=query,
                    max_results=bounded_max,
                ),
            )
            merged = [*s2_items, *oa_items]
            if not merged:
                return f"检索词 '{query}' 在 Semantic Scholar / OpenAlex 均未命中，请尝试更标准的英文术语。"
            lines: list[str] = []
            for item in merged:
                ctx.deps.collected_evidences[item.url] = item
                lines.append(f"- [{item.anchor_type}] {item.title} ({item.url}): {item.excerpt[:400]}")
            return "\n".join(lines)

        @agent.tool
        def inspect_topic_propositions(
            ctx: RunContext[ResearchToolDeps],
            include_superseded: bool = True,
        ) -> str:
            """查看当前主题的活跃与历史演进事实命题，帮助定位需要一手源验证的关键断言。"""
            ctx.deps.tool_calls_made.append("inspect_topic_propositions")
            props = ctx.deps.propositions
            if not include_superseded:
                props = [p for p in props if p.epistemic_status != EpistemicStatus.SUPERSEDED]
            if not props:
                return "当前主题下暂无事实命题。"
            return "\n".join(
                f"- [{p.prop_id}] ({p.epistemic_status.value}, {p.published_at.strftime('%Y-%m-%d')}): {p.statement}"
                for p in props
            )
