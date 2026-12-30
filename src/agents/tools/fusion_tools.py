"""L3 增量知识融合（MemOps）Agent 的只读查询与预校验工具集。"""

from dataclasses import dataclass, field

from pydantic_ai import Agent, RunContext

from src.contracts.domains.document import AtomicProposition
from src.contracts.enums.pipeline import EpistemicStatus, FusionAction
from src.contracts.schemas.agent_outputs import FusionOutput
from src.repositories.state_repository import StateRepository


@dataclass
class FusionToolDeps:
    """L3 Fusion Agent Tool-Calling 运行时依赖上下文。"""

    candidate: AtomicProposition
    existing: list[AtomicProposition]
    state_repo: StateRepository | None = None
    tool_calls_made: list[str] = field(default_factory=list)


class FusionToolset:
    """向 pydantic-ai KnowledgeFusionAgent 注册主题命题检索、溯源查看与融合预校验工具。"""

    @staticmethod
    def _resolve_propositions(deps: FusionToolDeps, topic: str) -> list[AtomicProposition]:
        if deps.state_repo is not None:
            return deps.state_repo.list_propositions_by_topic(topic)
        return [p for p in deps.existing if p.topic == topic]

    @classmethod
    def register(cls, agent: Agent[FusionToolDeps, FusionOutput]) -> None:
        """将 MemOps 辅助工具绑定到目标 Agent 实例。"""

        @agent.tool
        def list_topic_propositions(
            ctx: RunContext[FusionToolDeps],
            topic: str,
            include_superseded: bool = False,
        ) -> str:
            """列出指定主题下的已有事实命题（默认仅返回活跃命题，不包含已过时命题）。"""
            ctx.deps.tool_calls_made.append("list_topic_propositions")
            props = cls._resolve_propositions(ctx.deps, topic)
            if not include_superseded:
                props = [p for p in props if p.epistemic_status != EpistemicStatus.SUPERSEDED]
            if not props:
                return f"主题 '{topic}' 下暂无符合条件的命题。"
            lines = [
                f"- [{p.prop_id}] ({p.epistemic_status.value}, {p.published_at.strftime('%Y-%m-%d')}): {p.statement}"
                for p in props[-30:]
            ]
            return "\n".join(lines)

        @agent.tool
        def list_all_topics(ctx: RunContext[FusionToolDeps]) -> str:
            """列出知识库中所有已有主题及命题计数，用于识别相近主题或潜在重叠。"""
            ctx.deps.tool_calls_made.append("list_all_topics")
            if ctx.deps.state_repo is not None:
                stats = ctx.deps.state_repo.list_topic_stats()
                if not stats:
                    return "知识库中暂无主题。"
                return "\n".join(
                    f"- {item['topic']} (active={item['active_count']}, superseded={item['superseded_count']})"
                    for item in stats[:30]
                )
            topics = sorted({p.topic for p in ctx.deps.existing})
            return "\n".join(f"- {t}" for t in topics) if topics else "知识库中暂无主题。"

        @agent.tool
        def get_proposition_detail(ctx: RunContext[FusionToolDeps], prop_id: str) -> str:
            """查看某条已有命题的完整溯源信息、原文引语与一手技术锚点，辅助判定 UPDATE/CONFLICT/NOOP。"""
            ctx.deps.tool_calls_made.append("get_proposition_detail")
            pool = cls._resolve_propositions(ctx.deps, ctx.deps.candidate.topic)
            target = next((p for p in pool if p.prop_id == prop_id), None)
            if target is None:
                target = next((p for p in ctx.deps.existing if p.prop_id == prop_id), None)
            if target is None:
                return f"未找到命题 ID: {prop_id}。"
            anchors_text = ", ".join(a.url for a in target.primary_anchors) or "无"
            return (
                f"prop_id: {target.prop_id}\n"
                f"topic: {target.topic}\n"
                f"status: {target.epistemic_status.value}\n"
                f"published_at: {target.published_at.isoformat()}\n"
                f"source: {target.provenance.source_name} ({target.provenance.source_url})\n"
                f"statement: {target.statement}\n"
                f"quote: {target.provenance.quote or '无'}\n"
                f"primary_anchors: {anchors_text}"
            )

        @agent.tool
        def validate_fusion_candidate(
            ctx: RunContext[FusionToolDeps],
            action: str,
            target_prop_id: str | None = None,
        ) -> str:
            """在输出最终融合判定前执行确定性合法性校验，避免引用不存在或已过时的 target_prop_id。"""
            ctx.deps.tool_calls_made.append("validate_fusion_candidate")
            normalized = action.strip().upper()
            valid_actions = {a.value for a in FusionAction}
            if normalized not in valid_actions:
                return f"无效动作 '{action}'，仅允许：{', '.join(sorted(valid_actions))}。"
            if normalized in {FusionAction.UPDATE.value, FusionAction.CONFLICT.value, FusionAction.NOOP.value}:
                if not target_prop_id:
                    return f"动作 {normalized} 必须提供有效的 target_prop_id。"
                pool = cls._resolve_propositions(ctx.deps, ctx.deps.candidate.topic)
                active_ids = {p.prop_id for p in pool if p.epistemic_status != EpistemicStatus.SUPERSEDED}
                if target_prop_id not in active_ids:
                    return (
                        f"target_prop_id='{target_prop_id}' 不在当前主题活跃命题集合中。"
                        f"可选活跃 ID：{', '.join(sorted(active_ids)) or '无'}。"
                    )
            return "校验通过，可以输出最终融合决策。"
