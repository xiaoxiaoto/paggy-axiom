"""基于 pydantic-ai FunctionModel 的 L2–L5 Agent Loop 端到端离线测试。"""

import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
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

from main import app
from src.agents.fusion_agent import KnowledgeFusionAgent
from src.agents.judge_agent import RubricJudgeAgent
from src.agents.orchestrator_agent import AxiomOrchestratorAgent
from src.agents.proposition_agent import PropositionExtractorAgent
from src.agents.reframe_agent import TopicReframeAgent
from src.agents.synthesis_agent import DeepSynthesisAgent
from src.clients.primary_source_client import PrimarySourceClient
from src.commons.canonicalizer import UrlCanonicalizer
from src.contracts.domains.document import AtomicProposition, DocumentEnvelope, PrimaryAnchor, Provenance
from src.contracts.domains.synthesis import PrimarySourceEvidence
from src.contracts.enums.pipeline import DocStatus, EpistemicStatus, SourceType
from src.contracts.errors.axiom import BudgetExceededError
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


def _returned_tool_names(messages: list[ModelMessage]) -> list[str]:
    names: list[str] = []
    for msg in messages:
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, ToolReturnPart):
                    names.append(part.tool_name)
    return names


def _make_deterministic_model() -> FunctionModel:
    """构建离线确定性 pydantic-ai FunctionModel，完整演练 L3/L5 多步 Tool-Calling 与 Reflect 自修正闭环。"""
    state = {"fusion_doc": 0, "write_attempt": 0}

    def _handler(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        instructions = info.instructions or ""
        user_prompt = _extract_user_text(messages)
        returned_tools = _returned_tool_names(messages)
        output_tools = info.output_tools

        def _output_resp(payload: dict[str, Any], tokens: int) -> ModelResponse:
            tool_name = output_tools[0].name
            return ModelResponse(
                parts=[ToolCallPart(tool_name=tool_name, args=payload)],
                usage=RequestUsage(input_tokens=tokens // 2, output_tokens=tokens - tokens // 2),
            )

        def _call_tool(tool_name: str, args: dict[str, Any], tokens: int = 60) -> ModelResponse:
            return ModelResponse(
                parts=[ToolCallPart(tool_name=tool_name, args=args)],
                usage=RequestUsage(input_tokens=tokens // 2, output_tokens=tokens - tokens // 2),
            )

        if "Rubric-Based LLM-as-a-Judge" in instructions:
            if "水文" in user_prompt:
                return _output_resp(
                    {
                        "technical_depth": 1.5,
                        "primary_evidence": 1.0,
                        "reproducibility": 1.0,
                        "information_gain": 1.5,
                        "rationale": "缺少一手数据与可复现细节",
                    },
                    120,
                )
            return _output_resp(
                {
                    "technical_depth": 4.5,
                    "primary_evidence": 4.5,
                    "reproducibility": 4.0,
                    "information_gain": 4.5,
                    "rationale": "包含论文引用与量化基准测试",
                },
                120,
            )

        if "Atomic Proposition Extractor" in instructions:
            if "vLLM 0.6" in user_prompt:
                stmt = "vLLM 0.6 在 8xH100 上开启 Chunked Prefill 后 TTFT 降低 38%。"
            elif "vLLM 0.7" in user_prompt:
                stmt = "vLLM 0.7 将默认调度策略升级为 V1 引擎，替代旧版 0.6 调度器并进一步降低尾延迟。"
            else:
                stmt = "PagedAttention 通过分页物理块消除 KV Cache 显存碎片。"
            return _output_resp(
                {"propositions": [{"topic": "PagedAttention", "statement": stmt, "quote": stmt}]},
                180,
            )

        if "MemOps" in instructions:
            target_id = None
            for line in user_prompt.splitlines():
                if line.startswith("- [p-"):
                    target_id = line.split("]", 1)[0].replace("- [", "")
                    break

            # 第 1 步先自主调用 get_proposition_detail 核对已有命题溯源与锚点
            if "get_proposition_detail" not in returned_tools and target_id is not None:
                return _call_tool("get_proposition_detail", {"prop_id": target_id}, tokens=50)

            # 模拟 vLLM 0.6 时首次误填不存在的 target_prop_id，触发外层 Reflect 校验自修正
            if "vLLM 0.7" not in user_prompt and "vLLM 0.6" in user_prompt:
                if "校验未通过" not in user_prompt:
                    return _output_resp(
                        {
                            "action": "UPDATE",
                            "target_prop_id": "p-nonexistent",
                            "merged_statement": "should be corrected",
                            "reason": "模拟首次误填 ID",
                        },
                        80,
                    )
                state["fusion_doc"] += 1
                return _output_resp(
                    {
                        "action": "UPDATE",
                        "target_prop_id": target_id,
                        "merged_statement": (
                            "PagedAttention 通过分页物理块消除 KV Cache 显存碎片，"
                            "且在 vLLM 0.6 上开启 Chunked Prefill 后 TTFT 降低 38%。"
                        ),
                        "reason": "补充了 vLLM 0.6 量化基准",
                    },
                    120,
                )

            state["fusion_doc"] += 1
            return _output_resp(
                {
                    "action": "CONFLICT",
                    "target_prop_id": target_id,
                    "merged_statement": None,
                    "reason": "vLLM 0.7 V1 引擎替代旧版调度结论",
                },
                120,
            )

        if "跨学科知识重构专家" in instructions:
            return _output_resp(
                {
                    "core_problem_archetype": "Virtual Memory Management for Autoregressive KV Cache",
                    "candidate_problems": [
                        {
                            "name": "Virtual Memory Management for Autoregressive KV Cache",
                            "distinguishing_signal": "核心矛盾在于变长序列导致的显存碎片与前缀复用",
                        },
                        {
                            "name": "Static Tensor Parallel Sharding",
                            "distinguishing_signal": "核心矛盾在于多卡权重切分与集合通信延迟",
                        },
                    ],
                    "canonical_terms": [
                        {
                            "term": "Virtual-to-Physical Block Table",
                            "plain_meaning": "借鉴操作系统页表将逻辑 token 序列映射到非连续显存块",
                            "replaces_vague_phrase": "显存切块管理",
                            "real_world_example": "vLLM PagedAttention (arXiv:2309.06180)",
                            "primary_search_queries": ["PagedAttention virtual memory KV cache"],
                        },
                        {
                            "term": "Copy-on-Write Prefix Caching",
                            "plain_meaning": "多请求共享系统提示词物理块并在分叉写入时按需复制",
                            "replaces_vague_phrase": "缓存复用",
                            "real_world_example": "SGLang RadixAttention (arXiv:2312.07104)",
                            "primary_search_queries": ["RadixAttention prefix caching LLM serving"],
                        },
                    ],
                    "adjacent_domains": [
                        {
                            "domain_name": "Operating Systems (Virtual Memory / Paging)",
                            "transferable_ideas": "按固定页大小消除外部碎片，支持 Copy-on-Write 共享只读前缀",
                            "where_analogy_breaks": (
                                "GPU 缺少硬件 MMU 页表遍历单元，需在自定义 Attention Kernel 中显式寻址"
                            ),
                            "borrowed_terms": ["Page Table", "Copy-on-Write", "Internal Fragmentation"],
                        }
                    ],
                    "unstated_risks": ["块大小（block_size）过小会抬高非连续访存开销，过大则增加尾部内部碎片"],
                    "reframed_thesis": "PagedAttention 本质上是面向自回归 KV Cache 的软件定义虚拟内存分页管理器。",
                },
                160,
            )

        if "Knowledge Gaps" in instructions:
            return _output_resp(
                {
                    "gaps": [
                        {
                            "question": "PagedAttention 在超长上下文（128K）下的块表寻址开销是多少？",
                            "rationale": "当前命题缺少 128K 场景原始论文数据",
                            "suggested_queries": ["PagedAttention arXiv 2309.06180 block table overhead"],
                        }
                    ]
                },
                100,
            )

        # L5 一手源自主研究 Agent Loop：
        # 依次调用 list_topic_anchors -> fetch_primary_anchor x2 -> search_arxiv_papers -> 输出总结
        if "Primary Source Research Loop" in instructions:
            fetch_count = returned_tools.count("fetch_primary_anchor")
            if "list_topic_anchors" not in returned_tools:
                return _call_tool("list_topic_anchors", {})
            if fetch_count == 0:
                return _call_tool(
                    "fetch_primary_anchor",
                    {
                        "url": "https://arxiv.org/abs/2309.06180",
                        "anchor_type": "arxiv",
                        "identifier": "2309.06180",
                    },
                )
            if fetch_count == 1:
                return _call_tool(
                    "fetch_primary_anchor",
                    {
                        "url": "https://github.com/vllm-project/vllm",
                        "anchor_type": "github",
                        "identifier": "vllm-project/vllm",
                    },
                )
            if "search_arxiv_papers" not in returned_tools:
                return _call_tool(
                    "search_arxiv_papers",
                    {"query": "RadixAttention prefix caching LLM serving", "max_results": 2},
                )
            return _output_resp(
                {
                    "summary": "已抓取 arXiv:2309.06180、vLLM GitHub 仓库与 RadixAttention 一手论文。",
                    "queries_executed": ["RadixAttention prefix caching LLM serving"],
                    "sufficient": True,
                },
                90,
            )

        # L5 Draft-Verify-Revise 写作循环：第 1 轮故意漏标引用触发外层核验器，第 2 轮修订后 100% 落地
        state["write_attempt"] += 1
        if state["write_attempt"] == 1:
            draft_v1 = (
                "# PagedAttention：术语重塑、跨领域迁移与一手源深度解析\n\n"
                "PagedAttention 本质是软件定义虚拟内存分页机制，将显存碎片率降至 4% 以下。\n\n"
                "在 vLLM 0.6 生产实践中开启 Chunked Prefill 可显著降低首字延迟 [^p2]。"
            )
            return ModelResponse(
                parts=[TextPart(content=draft_v1)],
                usage=RequestUsage(input_tokens=100, output_tokens=100),
            )

        body = (
            "# PagedAttention：术语重塑、跨领域迁移与一手源深度解析\n\n"
            "PagedAttention 本质是软件定义虚拟内存分页机制，将显存碎片率降至 4% 以下 [^p1]。\n\n"
            "在 vLLM 0.6 生产实践中开启 Chunked Prefill 可显著降低首字延迟 [^p2]。\n\n"
            "相邻的 RadixAttention 进一步将前缀复用扩展到树状 KV Cache 结构 [^p3]。"
        )
        return ModelResponse(
            parts=[TextPart(content=body)],
            usage=RequestUsage(input_tokens=120, output_tokens=140),
        )

    return FunctionModel(_handler)


class StubPrimarySourceClient(PrimarySourceClient):
    """离线一手源抓取与 arXiv 检索 Stub。"""

    def fetch_anchor(self, anchor: PrimaryAnchor) -> PrimarySourceEvidence | None:
        return PrimarySourceEvidence(
            anchor_type=anchor.anchor_type,
            url=anchor.url,
            title=f"Primary Paper {anchor.identifier}",
            excerpt="PagedAttention achieves near-zero waste in KV cache memory (<4%) via non-contiguous blocks.",
            fetched_at=datetime.now(tz=UTC),
        )

    def search_arxiv(self, query: str, max_results: int = 2) -> list[PrimarySourceEvidence]:
        return [
            PrimarySourceEvidence(
                anchor_type="arxiv",
                url="https://arxiv.org/abs/2312.07104",
                title="SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention)",
                excerpt=f"Primary evidence retrieved via reframed query: {query}",
                fetched_at=datetime.now(tz=UTC),
            )
        ]


def _seed_doc(
    state_repo: StateRepository,
    kb_repo: KnowledgeBaseRepository,
    url: str,
    title: str,
    body: str,
    published_at: datetime,
) -> DocumentEnvelope:
    canon = UrlCanonicalizer.canonicalize_url(url)
    doc = DocumentEnvelope(
        doc_id=UrlCanonicalizer.make_doc_id(canon),
        source_type=SourceType.WECHAT_RSS,
        source_name="infra_weekly",
        query_key="llm_infra",
        title=title,
        url=url,
        canonical_url=canon,
        author="tester",
        published_at=published_at,
        ingested_at=datetime.now(tz=UTC),
        content_markdown=body,
        content_hash=UrlCanonicalizer.content_hash(body),
        status=DocStatus.ACCEPTED,
    )
    kb_repo.save_raw(doc)
    state_repo.save_document(doc)
    return doc


def test_compile_wiki_incremental_fusion_and_zero_diff_idempotency(tmp_path: Path) -> None:
    """验证 L3 Fusion Agent Loop（工具调用 + Reflect 修正）、L4 Git zero-diff 与 L5 Research/Write Loop。"""
    state_repo = StateRepository(tmp_path / "state.db")
    kb_repo = KnowledgeBaseRepository(tmp_path / "kb")
    model = _make_deterministic_model()
    primary_client = StubPrimarySourceClient()

    _seed_doc(
        state_repo,
        kb_repo,
        "https://mp.weixin.qq.com/s?mid=1",
        "PagedAttention 论文精读",
        "参考论文 arXiv:2309.06180，PagedAttention 通过分页物理块消除 KV Cache 显存碎片。",
        datetime(2026, 12, 20, 8, 0, tzinfo=UTC),
    )
    _seed_doc(
        state_repo,
        kb_repo,
        "https://mp.weixin.qq.com/s?mid=2",
        "vLLM 0.6 压测报告",
        "vLLM 0.6 实测代码见 https://github.com/vllm-project/vllm ，TTFT 下降 38%。",
        datetime(2026, 12, 25, 8, 0, tzinfo=UTC),
    )
    _seed_doc(
        state_repo,
        kb_repo,
        "https://mp.weixin.qq.com/s?mid=3",
        "vLLM 0.7 V1 引擎架构演进",
        "vLLM 0.7 推出 V1 引擎替代旧版调度器。",
        datetime(2026, 12, 28, 8, 0, tzinfo=UTC),
    )
    _seed_doc(
        state_repo,
        kb_repo,
        "https://mp.weixin.qq.com/s?mid=4",
        "大模型八卦水文",
        "这是一篇没有干货的水文。",
        datetime(2026, 12, 29, 8, 0, tzinfo=UTC),
    )

    compile_service = CompileWikiService(
        state_repo=state_repo,
        kb_repo=kb_repo,
        judge_agent=RubricJudgeAgent(model, pass_score=3.5),
        extractor_agent=PropositionExtractorAgent(model, primary_client),
        fusion_agent=KnowledgeFusionAgent(model, max_requests=8, max_iterations=2),
        git_auto_commit=True,
    )

    first = compile_service.run(limit=10)
    assert first.evaluated_docs == 4
    assert first.quality_rejected_docs == 1
    assert first.compiled_docs == 3
    assert first.propositions_added == 1
    assert first.propositions_updated == 1
    assert first.propositions_conflicted == 1
    assert first.fusion_tool_calls >= 2
    assert first.fusion_loop_iterations == 3
    assert first.git_committed is True
    assert state_repo.get_daily_token_usage() > 0

    topic_md = (tmp_path / "kb" / "wiki" / "topics" / "pagedattention.md").read_text(encoding="utf-8")
    assert "superseded_by:" in topic_md
    assert "arxiv:2309.06180" in topic_md

    # 二次运行：无新文档，Git commit 数不变（zero-diff 幂等）
    second = compile_service.run(limit=10)
    assert second.evaluated_docs == 0
    assert second.git_committed is False

    # L5 概念重塑 + 一手源自主研究 Loop + Draft-Verify-Revise 写作自修正 Loop
    synth_service = DeepSynthesisService(
        state_repo=state_repo,
        kb_repo=kb_repo,
        primary_source_client=primary_client,
        reframe_agent=TopicReframeAgent(model),
        synthesis_agent=DeepSynthesisAgent(model, max_requests=8, max_revisions=3, min_grounding_rate=0.9),
        git_auto_commit=True,
    )
    synth = synth_service.run(topic="PagedAttention")
    assert synth.reframed_terms_count == 2
    assert synth.adjacent_domains_count == 1
    assert synth.gaps_found == 1
    assert synth.primary_sources_fetched == 3
    assert synth.research_tool_calls == 4
    assert synth.write_iterations == 2
    assert synth.loop_converged is True
    assert synth.grounding_rate >= 0.9
    assert synth.git_committed is True

    article_md = (tmp_path / "kb" / synth.article_path).read_text(encoding="utf-8")
    assert "derived: true" in article_md
    assert "Virtual Memory Management for Autoregressive KV Cache" in article_md
    assert "Reframe Appendix" in article_md
    assert "[^p3]:" in article_md

    updated_topic_md = (tmp_path / "kb" / "wiki" / "topics" / "pagedattention.md").read_text(encoding="utf-8")
    assert "derived: true" in updated_topic_md

    # 验证所有 Agent Loop 轨迹均已持久化至 state.db
    fusion_traces = state_repo.list_loop_traces(loop_name="knowledge_fusion_loop")
    research_traces = state_repo.list_loop_traces(loop_name="primary_source_research_loop")
    write_traces = state_repo.list_loop_traces(loop_name="synthesis_write_reflect_loop")
    assert len(fusion_traces) == 2
    assert len(research_traces) == 1
    assert research_traces[0].subject_key == "PagedAttention"
    assert research_traces[0].tool_call_count == 4
    assert len(write_traces) == 1
    assert write_traces[0].iterations == 2
    assert write_traces[0].converged is True

    log_res = subprocess.run(
        ["git", "rev-list", "--count", "HEAD"],
        cwd=tmp_path / "kb",
        check=True,
        capture_output=True,
        text=True,
    )
    assert int(log_res.stdout.strip()) == 2


def test_anti_model_collapse_blocks_derived_proposition(tmp_path: Path) -> None:
    """防自噬红线：禁止将 derived 派生内容写入事实命题表。"""
    state_repo = StateRepository(tmp_path / "state.db")
    now = datetime.now(tz=UTC)
    derived_prop = AtomicProposition(
        prop_id="p-bad",
        topic="PagedAttention",
        statement="由博文生成的派生结论",
        provenance=Provenance(
            doc_id="art-1",
            source_url="articles/pagedattention.md",
            source_name="derived",
            published_at=now,
        ),
        published_at=now,
        ingested_at=now,
        epistemic_status=EpistemicStatus.DERIVED,
    )
    with pytest.raises(ValueError, match="防自噬红线"):
        state_repo.save_proposition(derived_prop)


def test_http_health_and_v1_status_routes() -> None:
    """验证 FastAPI /health 与 /v1/status、/v1/topics 路由可用。"""
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    status_resp = client.get("/v1/status")
    assert status_resp.status_code == 200
    assert "daily_token_budget" in status_resp.json()
    assert client.get("/v1/topics").status_code == 200
    assert client.get("/v1/traces").status_code == 200


def test_negative_daily_token_budget_disables_limit(tmp_path: Path) -> None:
    """daily_token_budget < 0（如 -1）时不触发预算熔断，正数超限时正常熔断。"""
    state_repo = StateRepository(tmp_path / "state.db")
    kb_repo = KnowledgeBaseRepository(tmp_path / "kb")
    state_repo.add_token_usage(1_000_000)

    dummy_model = FunctionModel(lambda _m, _i: ModelResponse(parts=[TextPart(content="ok")]))
    primary_client = PrimarySourceClient()
    compile_unlimited = CompileWikiService(
        state_repo=state_repo,
        kb_repo=kb_repo,
        judge_agent=RubricJudgeAgent(model=dummy_model),
        extractor_agent=PropositionExtractorAgent(model=dummy_model, primary_source_client=primary_client),
        fusion_agent=KnowledgeFusionAgent(model=dummy_model),
        daily_token_budget=-1,
        git_auto_commit=False,
    )
    synthesis_unlimited = DeepSynthesisService(
        state_repo=state_repo,
        kb_repo=kb_repo,
        primary_source_client=primary_client,
        reframe_agent=TopicReframeAgent(model=dummy_model),
        synthesis_agent=DeepSynthesisAgent(model=dummy_model),
        daily_token_budget=-1,
        git_auto_commit=False,
    )
    orchestrator_unlimited = OrchestratorService(
        state_repo=state_repo,
        compile_service=compile_unlimited,
        synthesis_service=synthesis_unlimited,
        orchestrator_agent=AxiomOrchestratorAgent(model=dummy_model),
        daily_token_budget=-1,
    )

    assert compile_unlimited.run(limit=1).evaluated_docs == 0
    compile_unlimited._check_budget()
    assert synthesis_unlimited.run(topic="NonExistent").article_path == ""
    orchestrator_unlimited._check_budget()

    compile_limited = CompileWikiService(
        state_repo=state_repo,
        kb_repo=kb_repo,
        judge_agent=RubricJudgeAgent(model=dummy_model),
        extractor_agent=PropositionExtractorAgent(model=dummy_model, primary_source_client=primary_client),
        fusion_agent=KnowledgeFusionAgent(model=dummy_model),
        daily_token_budget=500_000,
        git_auto_commit=False,
    )
    synthesis_limited = DeepSynthesisService(
        state_repo=state_repo,
        kb_repo=kb_repo,
        primary_source_client=primary_client,
        reframe_agent=TopicReframeAgent(model=dummy_model),
        synthesis_agent=DeepSynthesisAgent(model=dummy_model),
        daily_token_budget=500_000,
        git_auto_commit=False,
    )
    with pytest.raises(BudgetExceededError):
        compile_limited._check_budget()
    with pytest.raises(BudgetExceededError):
        synthesis_limited.run(topic="NonExistent")
