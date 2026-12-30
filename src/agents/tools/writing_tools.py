"""L5 技术博文写作（Draft-Verify-Revise Agent Loop）的引用核验工具集。"""

from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic_ai import Agent, RunContext

from src.contracts.domains.synthesis import CitationCheckResult, CitationEntry


@dataclass
class WritingToolDeps:
    """L5 Writer Agent Tool-Calling 运行时依赖上下文。"""

    citations: list[CitationEntry]
    verify_fn: Callable[[str, list[CitationEntry]], CitationCheckResult]
    tool_calls_made: list[str] = field(default_factory=list)


class WritingToolset:
    """向 pydantic-ai Writer Agent 注册合法引用清单查询与草稿引用落地率自检工具。"""

    @classmethod
    def register(cls, agent: Agent[WritingToolDeps, str]) -> None:
        """将写作核验工具绑定到目标 Agent 实例。"""

        @agent.tool
        def list_valid_citations(ctx: RunContext[WritingToolDeps]) -> str:
            """列出本次写作允许使用的全部合法内联引用编号 [^ref_id] 及其来源 URL。"""
            ctx.deps.tool_calls_made.append("list_valid_citations")
            if not ctx.deps.citations:
                return "当前无可用引用条目。"
            return "\n".join(f"- [^{c.ref_id}] ({c.source_type}) {c.title} | {c.url}" for c in ctx.deps.citations)

        @agent.tool
        def verify_draft_citations(ctx: RunContext[WritingToolDeps], draft_markdown: str) -> str:
            """对当前 Markdown 草稿执行确定性 FActScore 引用落地率核验，返回未落地句子清单。"""
            ctx.deps.tool_calls_made.append("verify_draft_citations")
            check = ctx.deps.verify_fn(draft_markdown, ctx.deps.citations)
            if not check.ungrounded_claims:
                return (
                    f"核验通过：total_claims={check.total_claims}, "
                    f"grounded_claims={check.grounded_claims}, grounding_rate={check.grounding_rate:.2%}。"
                )
            ungrounded_md = "\n".join(f"- {claim}" for claim in check.ungrounded_claims)
            return (
                f"当前 grounding_rate={check.grounding_rate:.2%} "
                f"({check.grounded_claims}/{check.total_claims})。\n"
                f"以下断言缺少合法 [^ref_id] 引用，请补充引用或删去无依据断言：\n{ungrounded_md}"
            )
