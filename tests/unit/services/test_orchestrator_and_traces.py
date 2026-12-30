"""验证形态 A（Research Verifier + 轨迹持久化）与形态 B（顶层 AxiomOrchestrator 自主编排）。"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from src.agents.fusion_agent import KnowledgeFusionAgent
from src.agents.judge_agent import RubricJudgeAgent
from src.agents.orchestrator_agent import AxiomOrchestratorAgent
from src.agents.proposition_agent import PropositionExtractorAgent
from src.agents.reframe_agent import TopicReframeAgent
from src.agents.synthesis_agent import DeepSynthesisAgent
from src.clients.primary_source_client import PrimarySourceClient
from src.commons.canonicalizer import UrlCanonicalizer
from src.contracts.domains.document import AtomicProposition, DocumentEnvelope, PrimaryAnchor, Provenance
from src.contracts.domains.synthesis import KnowledgeGap, PrimarySourceEvidence, ReframedTerm, TopicReframe
from src.contracts.enums.pipeline import DocStatus, EpistemicStatus, SourceType
from src.repositories.kb_repository import KnowledgeBaseRepository
from src.repositories.state_repository import StateRepository
from src.services.compile_wiki_service import CompileWikiService
from src.services.deep_synthesis_service import DeepSynthesisService
from src.services.orchestrator_service import OrchestratorService


def _extract_user_text(messages: list[ModelMessage]) -> str:
    chunks: list[str] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    chunks.append(part.content)
    return "\n".join(chunks)


def _returned_tools(messages: list[ModelMessage]) -> list[str]:
    names: list[str] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, ToolReturnPart):
                    names.append(part.tool_name)
    return names


class StubPrimaryClient(PrimarySourceClient):
    """离线一手源客户端 Stub。"""

    def fetch_anchor(self, anchor: PrimaryAnchor) -> PrimarySourceEvidence | None:
        return PrimarySourceEvidence(
            anchor_type=anchor.anchor_type,
            url=anchor.url,
            title=f"Primary {anchor.identifier}",
            excerpt="Verified primary source excerpt.",
            fetched_at=datetime.now(tz=UTC),
        )

    def search_arxiv(self, query: str, max_results: int = 2) -> list[PrimarySourceEvidence]:
        return [
            PrimarySourceEvidence(
                anchor_type="arxiv",
                url="https://arxiv.org/abs/2309.06180",
                title="Efficient Memory Management for Large Language Model Serving with PagedAttention",
                excerpt=f"Primary arxiv abstract for {query}",
                fetched_at=datetime.now(tz=UTC),
            )
        ]


def test_research_loop_verifier_blocks_empty_evidence_and_recovers() -> None:
    """Research Agent 首次不调用工具直接结束 -> Verifier 拦截 -> 第 2 轮调用 search_arxiv_papers 后收敛。"""

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        user_text = _extract_user_text(messages)
        returned = _returned_tools(messages)
        out_tool = info.output_tools[0].name

        # 第 1 轮故意偷懒不调工具直接结束
        if "证据池仍为空" not in user_text:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=out_tool,
                        args={"summary": "跳过检索", "queries_executed": [], "sufficient": True},
                    )
                ],
                usage=RequestUsage(input_tokens=40, output_tokens=20),
            )

        # 第 2 轮收到 Verifier 反馈后调用 search_arxiv_papers
        if "search_arxiv_papers" not in returned:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="search_arxiv_papers",
                        args={"query": "PagedAttention KV cache", "max_results": 2},
                    )
                ],
                usage=RequestUsage(input_tokens=50, output_tokens=20),
            )

        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=out_tool,
                    args={
                        "summary": "已补充 PagedAttention 一手论文证据",
                        "queries_executed": ["PagedAttention KV cache"],
                        "sufficient": True,
                    },
                )
            ],
            usage=RequestUsage(input_tokens=60, output_tokens=30),
        )

    now = datetime.now(tz=UTC)
    prop = AtomicProposition(
        prop_id="p-1",
        topic="PagedAttention",
        statement="PagedAttention 通过分页减少 KV Cache 显存碎片。",
        provenance=Provenance(
            doc_id="d-1",
            source_url="https://example.com/1",
            source_name="wechat",
            published_at=now,
        ),
        published_at=now,
        ingested_at=now,
        epistemic_status=EpistemicStatus.SEEDLING,
    )
    reframe = TopicReframe(
        topic="PagedAttention",
        core_problem_archetype="Virtual Memory for KV Cache",
        canonical_terms=[
            ReframedTerm(
                term="Block Table",
                plain_meaning="逻辑块到物理块映射表",
                primary_search_queries=["PagedAttention KV cache"],
            )
        ],
    )
    gaps = [KnowledgeGap(topic="PagedAttention", question="块表寻址开销是多少？")]

    agent = DeepSynthesisAgent(model=FunctionModel(_handler))
    evidences, trace = agent.research_primary_sources(
        topic="PagedAttention",
        propositions=[prop],
        reframe=reframe,
        gaps=gaps,
        primary_source_client=StubPrimaryClient(),
    )

    assert len(evidences) == 1
    assert trace.iterations == 2
    assert trace.tool_call_count == 1
    assert trace.converged is True
    assert trace.steps[0].verifier_passed is False
    assert trace.steps[1].verifier_passed is True


def test_orchestrator_service_autonomously_compiles_synthesizes_and_persists_trace(tmp_path: Path) -> None:
    """顶层 AxiomOrchestrator 根据自然语言目标自主串联状态查询、编译、深挖与轨迹审计。"""
    state_repo = StateRepository(tmp_path / "state.db")
    kb_repo = KnowledgeBaseRepository(tmp_path / "kb")
    primary_client = StubPrimaryClient()

    canon = UrlCanonicalizer.canonicalize_url("https://mp.weixin.qq.com/s?mid=100")
    body = "参考论文 arXiv:2309.06180，PagedAttention 通过分页消除显存碎片。"
    doc = DocumentEnvelope(
        doc_id=UrlCanonicalizer.make_doc_id(canon),
        source_type=SourceType.WECHAT_RSS,
        source_name="infra_weekly",
        query_key="llm_infra",
        title="PagedAttention 深度解析",
        url=canon,
        canonical_url=canon,
        author="tester",
        published_at=datetime(2026, 12, 28, 8, 0, tzinfo=UTC),
        ingested_at=datetime.now(tz=UTC),
        content_markdown=body,
        content_hash=UrlCanonicalizer.content_hash(body),
        status=DocStatus.ACCEPTED,
    )
    kb_repo.save_raw(doc)
    state_repo.save_document(doc)

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        instructions = info.instructions or ""
        returned = _returned_tools(messages)
        out_tools = info.output_tools

        def _out(payload: dict[str, Any], tokens: int = 80) -> ModelResponse:
            return ModelResponse(
                parts=[ToolCallPart(tool_name=out_tools[0].name, args=payload)],
                usage=RequestUsage(input_tokens=tokens // 2, output_tokens=tokens - tokens // 2),
            )

        if "AxiomOrchestrator" in instructions:
            if "get_kb_status" not in returned:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="get_kb_status", args={})],
                    usage=RequestUsage(input_tokens=40, output_tokens=20),
                )
            if "compile_pending_documents" not in returned:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="compile_pending_documents", args={"limit": 10})],
                    usage=RequestUsage(input_tokens=40, output_tokens=20),
                )
            if "synthesize_topic_article" not in returned:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="synthesize_topic_article", args={"topic": "PagedAttention"})],
                    usage=RequestUsage(input_tokens=40, output_tokens=20),
                )
            if "list_recent_loop_traces" not in returned:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="list_recent_loop_traces", args={"limit": 5})],
                    usage=RequestUsage(input_tokens=40, output_tokens=20),
                )
            return ModelResponse(
                parts=[TextPart(content="已完成 1 篇文档编译，并为 PagedAttention 生成了一手源深挖博文。")],
                usage=RequestUsage(input_tokens=50, output_tokens=30),
            )

        if "Rubric-Based LLM-as-a-Judge" in instructions:
            return _out(
                {
                    "technical_depth": 4.5,
                    "primary_evidence": 4.5,
                    "reproducibility": 4.0,
                    "information_gain": 4.5,
                    "rationale": "高质量论文解读",
                }
            )

        if "Atomic Proposition Extractor" in instructions:
            return _out(
                {
                    "propositions": [
                        {
                            "topic": "PagedAttention",
                            "statement": "PagedAttention 通过分页物理块消除 KV Cache 显存碎片。",
                            "quote": "PagedAttention 通过分页消除显存碎片。",
                        }
                    ]
                }
            )

        if "跨学科知识重构专家" in instructions:
            return _out(
                {
                    "core_problem_archetype": "Virtual Memory Management for KV Cache",
                    "candidate_problems": [],
                    "canonical_terms": [
                        {
                            "term": "Block Table",
                            "plain_meaning": "逻辑到物理块映射表",
                            "primary_search_queries": ["PagedAttention"],
                        }
                    ],
                    "adjacent_domains": [],
                    "unstated_risks": [],
                    "reframed_thesis": "PagedAttention 是 KV Cache 的软件虚拟内存层。",
                }
            )

        if "Knowledge Gaps" in instructions:
            return _out({"gaps": [{"question": "显存碎片率实测数据是多少？", "suggested_queries": ["PagedAttention"]}]})

        if "Primary Source Research Loop" in instructions:
            if "search_arxiv_papers" not in returned:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="search_arxiv_papers",
                            args={"query": "PagedAttention", "max_results": 1},
                        )
                    ],
                    usage=RequestUsage(input_tokens=40, output_tokens=20),
                )
            return _out({"summary": "已抓取一手论文", "queries_executed": ["PagedAttention"], "sufficient": True})

        return ModelResponse(
            parts=[
                TextPart(
                    content=(
                        "# PagedAttention 深度解析\n\n"
                        "PagedAttention 通过分页物理块机制将 KV Cache 显存碎片率控制在极低水平 [^p1]。"
                    )
                )
            ],
            usage=RequestUsage(input_tokens=60, output_tokens=60),
        )

    model = FunctionModel(_handler)
    compile_service = CompileWikiService(
        state_repo=state_repo,
        kb_repo=kb_repo,
        judge_agent=RubricJudgeAgent(model),
        extractor_agent=PropositionExtractorAgent(model, primary_client),
        fusion_agent=KnowledgeFusionAgent(model),
        git_auto_commit=False,
    )
    synthesis_service = DeepSynthesisService(
        state_repo=state_repo,
        kb_repo=kb_repo,
        primary_source_client=primary_client,
        reframe_agent=TopicReframeAgent(model),
        synthesis_agent=DeepSynthesisAgent(model),
        git_auto_commit=False,
    )
    orchestrator = OrchestratorService(
        state_repo=state_repo,
        compile_service=compile_service,
        synthesis_service=synthesis_service,
        orchestrator_agent=AxiomOrchestratorAgent(model),
    )

    summary = orchestrator.run(goal="查看知识库状态，编译待处理文档，并对 PagedAttention 生成深挖博文")
    assert summary.converged is True
    assert summary.tool_calls == 4
    assert summary.actions_taken == [
        "get_kb_status",
        "compile_pending_documents:10",
        "synthesize_topic_article:PagedAttention",
        "list_recent_loop_traces:all",
    ]
    assert "PagedAttention" in summary.final_answer

    orch_traces = state_repo.list_loop_traces(loop_name="axiom_orchestrator_loop")
    assert len(orch_traces) == 1
    assert orch_traces[0].tool_call_count == 4
    assert orch_traces[0].converged is True
