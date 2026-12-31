"""基于 pydantic-ai Agent Loop 的 L5 知识缺口分析、一手源自主研究、博文合成与引用核验 Agent。"""

import re
from collections.abc import Callable
from datetime import UTC, datetime

from pydantic_ai import Agent
from pydantic_ai.models import Model

from src.agents.loop import AgentLoopRunner
from src.agents.prompts.template import PromptTemplateManager
from src.agents.tools.research_tools import ResearchToolDeps, ResearchToolset
from src.agents.tools.writing_tools import WritingToolDeps, WritingToolset
from src.clients.primary_source_client import PrimarySourceClient
from src.commons.canonicalizer import UrlCanonicalizer
from src.contracts.domains.agent_loop import AgentLoopTrace
from src.contracts.domains.document import AtomicProposition
from src.contracts.domains.synthesis import (
    CitationCheckResult,
    CitationEntry,
    KnowledgeGap,
    PrimarySourceEvidence,
    SynthesizedArticle,
    TopicReframe,
)
from src.contracts.enums.pipeline import EpistemicStatus
from src.contracts.schemas.agent_outputs import CitationNliOutput, GapAnalysisOutput, ResearchLoopOutput


class DeepSynthesisAgent:
    """负责 L5 知识缺口识别、一手源自主研究循环（Research Loop）与 Draft-Verify-Revise 博文合成循环。"""

    _GAP_SYSTEM_PROMPT_NAME: str = "gap_analysis_system"
    _GAP_USER_PROMPT_NAME: str = "gap_analysis_user"
    _RESEARCH_SYSTEM_PROMPT_NAME: str = "research_system"
    _RESEARCH_USER_PROMPT_NAME: str = "research_user"
    _WRITE_SYSTEM_PROMPT_NAME: str = "synthesis_write_system"
    _WRITE_USER_PROMPT_NAME: str = "synthesis_write_user"
    _NLI_SYSTEM_PROMPT_NAME: str = "citation_nli_system"
    _NLI_USER_PROMPT_NAME: str = "citation_nli_user"
    _CITE_REF_RE: re.Pattern[str] = re.compile(r"\[\^([^\]]+)\]")
    _SENTENCE_SPLIT_RE: re.Pattern[str] = re.compile(r"[。！？\n]+")
    _TABLE_SEP_RE: re.Pattern[str] = re.compile(r"^\|[\s:\-|]+\|$")
    _META_PREAMBLE_MARKERS: tuple[str, ...] = (
        "核验通过",
        "以下为修订后",
        "修订后全文",
        "已为原有未落地断言",
        "引用落地率",
    )

    def __init__(
        self,
        model: Model,
        max_requests: int = 8,
        max_revisions: int = 3,
        min_grounding_rate: float = 0.9,
        enable_semantic_nli: bool = False,
        nli_sample_size: int = 8,
    ) -> None:
        self._max_requests = max_requests
        self._max_revisions = max_revisions
        self._min_grounding_rate = min_grounding_rate
        self._enable_semantic_nli = enable_semantic_nli
        self._nli_sample_size = max(1, nli_sample_size)
        self._gap_agent: Agent[None, GapAnalysisOutput] = Agent(
            model=model,
            output_type=GapAnalysisOutput,
            instructions=PromptTemplateManager.apply_prompt_template(self._GAP_SYSTEM_PROMPT_NAME),
            name="gap_analysis_agent",
        )
        self._research_agent: Agent[ResearchToolDeps, ResearchLoopOutput] = Agent(
            model=model,
            deps_type=ResearchToolDeps,
            output_type=ResearchLoopOutput,
            instructions=PromptTemplateManager.apply_prompt_template(self._RESEARCH_SYSTEM_PROMPT_NAME),
            name="primary_source_research_agent",
        )
        ResearchToolset.register(self._research_agent)

        self._write_agent: Agent[WritingToolDeps, str] = Agent(
            model=model,
            deps_type=WritingToolDeps,
            output_type=str,
            instructions=PromptTemplateManager.apply_prompt_template(self._WRITE_SYSTEM_PROMPT_NAME),
            name="deep_synthesis_writer_agent",
        )
        WritingToolset.register(self._write_agent)

        self._nli_agent: Agent[None, CitationNliOutput] = Agent(
            model=model,
            output_type=CitationNliOutput,
            instructions=PromptTemplateManager.apply_prompt_template(self._NLI_SYSTEM_PROMPT_NAME),
            name="citation_nli_verifier_agent",
        )

    def _build_citations(
        self,
        propositions: list[AtomicProposition],
        evidences: list[PrimarySourceEvidence],
    ) -> list[CitationEntry]:
        entries: list[CitationEntry] = []
        seen_keys: set[str] = set()
        idx = 1

        for ev in evidences:
            canon_key = UrlCanonicalizer.canonical_source_key(ev.url)
            if canon_key in seen_keys:
                continue
            seen_keys.add(canon_key)
            entries.append(
                CitationEntry(
                    ref_id=f"p{idx}",
                    source_type=f"primary:{ev.anchor_type}",
                    title=ev.title,
                    url=ev.url,
                )
            )
            idx += 1

        for prop in propositions:
            canon_key = UrlCanonicalizer.canonical_source_key(prop.provenance.source_url)
            if canon_key in seen_keys:
                continue
            seen_keys.add(canon_key)
            entries.append(
                CitationEntry(
                    ref_id=f"r{idx}",
                    source_type="raw_source",
                    title=prop.provenance.source_name,
                    url=prop.provenance.source_url,
                )
            )
            idx += 1

        return entries

    def _format_reframe_block(self, reframe: TopicReframe | None) -> str:
        if reframe is None:
            return "无"
        terms_md = "\n".join(
            f"- {t.term}：{t.plain_meaning}（替代模糊词：{t.replaces_vague_phrase or '无'}；"
            f"检索词：{', '.join(t.primary_search_queries) or '无'}）"
            for t in reframe.canonical_terms
        )
        domains_md = "\n".join(
            f"- {d.domain_name} | 可迁移：{d.transferable_ideas} | 失效边界：{d.where_analogy_breaks}"
            for d in reframe.adjacent_domains
        )
        risks_md = "\n".join(f"- {r}" for r in reframe.unstated_risks)
        return (
            f"问题本质：{reframe.core_problem_archetype}\n"
            f"重塑论点：{reframe.reframed_thesis}\n"
            f"标准术语：\n{terms_md or '无'}\n"
            f"相邻领域同构迁移：\n{domains_md or '无'}\n"
            f"未言明风险：\n{risks_md or '无'}"
        )

    def _format_anchor_block(self, propositions: list[AtomicProposition]) -> str:
        seen: set[str] = set()
        lines: list[str] = []
        for prop in propositions:
            for anchor in prop.primary_anchors:
                if anchor.url in seen:
                    continue
                seen.add(anchor.url)
                lines.append(f"- [{anchor.anchor_type}] {anchor.identifier or anchor.url} ({anchor.url})")
        return "\n".join(lines) if lines else "无已提取的一手锚点"

    def _verify_research(
        self,
        deps: ResearchToolDeps,
        has_searchable_hints: bool,
    ) -> tuple[bool, str]:
        if deps.collected_evidences or not has_searchable_hints:
            return True, ""
        return (
            False,
            "当前一手证据池仍为空，禁止仅凭二手命题结束研究。"
            "请先调用 list_topic_anchors / fetch_primary_anchor 或 search_arxiv_papers "
            "获取至少 1 条真实一手源证据后再输出总结。",
        )

    def _verify_draft(self, draft: str, citations: list[CitationEntry]) -> tuple[bool, str]:
        check = self.verify_citations(draft.strip(), citations)
        if check.total_claims > 0 and check.grounding_rate >= self._min_grounding_rate:
            return True, ""
        valid_ids = ", ".join(f"[^{c.ref_id}]" for c in citations) or "无"
        ungrounded_md = "\n".join(f"- {claim}" for claim in check.ungrounded_claims) or "- 正文缺少有效技术断言"
        feedback = (
            f"引用落地率核验未通过：当前 grounding_rate={check.grounding_rate:.2%} "
            f"（目标 >= {self._min_grounding_rate:.0%}，已落地 {check.grounded_claims}/{check.total_claims}）。\n"
            f"请修订全文，为以下未落地断言补充合法引用（仅允许使用：{valid_ids}）"
            "或删除无依据断言，然后输出完整修订后的 Markdown 正文：\n"
            f"{ungrounded_md}"
        )
        return False, feedback

    @classmethod
    def _extract_claim_lines(cls, markdown_body: str) -> list[str]:
        """提取需要核验引用的正文断言句，排除标题、代码块、分隔线、脚注定义与表格结构行。"""
        raw_lines = markdown_body.splitlines()
        prose_lines: list[str] = []
        in_code_block = False

        for idx, raw_line in enumerate(raw_lines):
            s = raw_line.strip()
            if s.startswith("```"):
                in_code_block = not in_code_block
                continue
            if in_code_block or not s:
                continue
            if s.startswith(("#", "---", "***", "___", "[^")):
                continue
            if cls._TABLE_SEP_RE.match(s):
                continue
            # 跳过紧邻表格分隔行上方的表头行
            if s.startswith("|") and s.endswith("|") and idx + 1 < len(raw_lines):
                if cls._TABLE_SEP_RE.match(raw_lines[idx + 1].strip()):
                    continue
            prose_lines.append(s)

        claims: list[str] = []
        for line in prose_lines:
            for seg in cls._SENTENCE_SPLIT_RE.split(line):
                cleaned = seg.strip()
                if len(cleaned) >= 18 and not cleaned.startswith("#"):
                    claims.append(cleaned)
        return claims

    def analyze_gaps(self, topic: str, propositions: list[AtomicProposition]) -> tuple[list[KnowledgeGap], int]:
        """扫描主题活跃命题，输出知识缺口清单。"""
        active = [p for p in propositions if p.epistemic_status != EpistemicStatus.SUPERSEDED]
        prop_lines = "\n".join(f"- [{p.prop_id}] {p.statement}" for p in active)
        user_prompt = PromptTemplateManager.apply_prompt_template(
            self._GAP_USER_PROMPT_NAME,
            topic=topic,
            prop_lines=prop_lines,
        )
        result = self._gap_agent.run_sync(user_prompt)
        gaps = [
            KnowledgeGap(
                topic=topic,
                question=item.question.strip(),
                rationale=item.rationale.strip(),
                suggested_queries=item.suggested_queries,
            )
            for item in result.output.gaps
            if item.question.strip()
        ]
        return gaps, result.usage.total_tokens

    def research_primary_sources(
        self,
        topic: str,
        propositions: list[AtomicProposition],
        reframe: TopicReframe,
        gaps: list[KnowledgeGap],
        primary_source_client: PrimarySourceClient,
        budget_checker: Callable[[], None] | None = None,
        on_tokens: Callable[[int], None] | None = None,
    ) -> tuple[list[PrimarySourceEvidence], AgentLoopTrace]:
        """运行 L5 一手源自主研究 Agent Loop，由 Agent 自主调用锚点抓取与 arXiv 检索工具收集证据。"""
        deps = ResearchToolDeps(
            topic=topic,
            propositions=propositions,
            primary_source_client=primary_source_client,
        )
        user_prompt = PromptTemplateManager.apply_prompt_template(
            self._RESEARCH_USER_PROMPT_NAME,
            topic=topic,
            reframe_block=self._format_reframe_block(reframe),
            gap_block="\n".join(f"- {g.question}（建议检索：{', '.join(g.suggested_queries) or '无'}）" for g in gaps)
            or "无",
            anchor_block=self._format_anchor_block(propositions),
        )
        has_searchable_hints = (
            any(prop.primary_anchors for prop in propositions)
            or any(term.primary_search_queries for term in reframe.canonical_terms)
            or any(gap.suggested_queries for gap in gaps)
        )
        _, trace = AgentLoopRunner.run_reflect_loop(
            loop_name="primary_source_research_loop",
            subject_key=topic,
            agent=self._research_agent,
            user_prompt=user_prompt,
            deps=deps,
            max_iterations=2,
            max_requests_per_iteration=self._max_requests,
            verifier=lambda _: self._verify_research(deps, has_searchable_hints),
            budget_checker=budget_checker,
            on_tokens=on_tokens,
            fallback_output=ResearchLoopOutput(
                summary="达到单轮请求上限，已保留当前轮次收集的一手源证据。",
                sufficient=False,
            ),
        )
        return list(deps.collected_evidences.values()), trace

    @classmethod
    def strip_meta_preamble(cls, markdown_body: str) -> str:
        """剥离模型在正文前泄露的自检元话术（如'核验通过...以下为修订后全文'）。"""
        stripped = markdown_body.strip()
        lines = stripped.splitlines()
        first_heading_idx = next((idx for idx, line in enumerate(lines) if line.lstrip().startswith("#")), None)
        if first_heading_idx is None or first_heading_idx == 0:
            return stripped
        preamble = "\n".join(lines[:first_heading_idx])
        if any(marker in preamble for marker in cls._META_PREAMBLE_MARKERS):
            return "\n".join(lines[first_heading_idx:]).strip()
        return stripped

    def verify_citations(
        self,
        markdown_body: str,
        citations: list[CitationEntry],
    ) -> CitationCheckResult:
        """确定性核验正文内联引用 [^ref_id] 的落地率与零虚构链接约束（感知 Markdown 结构）。"""
        valid_ids = {c.ref_id for c in citations}
        claim_lines = self._extract_claim_lines(self.strip_meta_preamble(markdown_body))
        if not claim_lines:
            return CitationCheckResult(total_claims=0, grounded_claims=0, grounding_rate=0.0)

        grounded = 0
        ungrounded: list[str] = []
        for line in claim_lines:
            refs = self._CITE_REF_RE.findall(line)
            if refs and all(ref in valid_ids for ref in refs):
                grounded += 1
            else:
                ungrounded.append(line[:80])

        rate = round(grounded / len(claim_lines), 4)
        return CitationCheckResult(
            total_claims=len(claim_lines),
            grounded_claims=grounded,
            grounding_rate=rate,
            ungrounded_claims=ungrounded[:10],
        )

    def verify_citations_semantic(
        self,
        markdown_body: str,
        ref_to_evidence: dict[str, str],
        on_tokens: Callable[[int], None] | None = None,
    ) -> list[str]:
        """对抽样带引用断言执行轻量 NLI 语义蕴含核验，返回未被原文实质支撑的断言列表。"""
        if not self._enable_semantic_nli or not ref_to_evidence:
            return []
        claims = self._extract_claim_lines(self.strip_meta_preamble(markdown_body))
        sampled: list[tuple[str, str, str]] = []
        for claim in claims:
            refs = self._CITE_REF_RE.findall(claim)
            matched_ref = next((r for r in refs if r in ref_to_evidence), None)
            if matched_ref is None:
                continue
            sampled.append((claim, matched_ref, ref_to_evidence[matched_ref]))
            if len(sampled) >= self._nli_sample_size:
                break

        if not sampled:
            return []

        pairs_md = "\n\n".join(
            f"### Pair {i}\n- **ref_id**: {ref_id}\n- **claim**: {claim}\n- **evidence**: {ev[:600]}"
            for i, (claim, ref_id, ev) in enumerate(sampled, start=1)
        )
        user_prompt = PromptTemplateManager.apply_prompt_template(
            self._NLI_USER_PROMPT_NAME,
            claim_evidence_pairs=pairs_md,
        )
        result = self._nli_agent.run_sync(user_prompt)
        if on_tokens is not None and result.usage.total_tokens > 0:
            on_tokens(result.usage.total_tokens)

        unsupported: list[str] = []
        for item in result.output.verdicts:
            if item.verdict.strip().upper() != "SUPPORTED":
                unsupported.append(f"[{item.verdict}][^{item.ref_id}] {item.claim[:70]} ({item.reason})")
        return unsupported

    def synthesize_article(
        self,
        topic: str,
        propositions: list[AtomicProposition],
        gaps: list[KnowledgeGap],
        evidences: list[PrimarySourceEvidence],
        reframe: TopicReframe | None = None,
        budget_checker: Callable[[], None] | None = None,
        on_tokens: Callable[[int], None] | None = None,
    ) -> tuple[SynthesizedArticle, AgentLoopTrace]:
        """运行 Draft-Verify-Revise Agent Loop 合成带引用核验的技术博文，直至引用落地率达标或达到上限。"""
        citations = self._build_citations(propositions, evidences)
        key_to_ref = {UrlCanonicalizer.canonical_source_key(c.url): c.ref_id for c in citations}

        ref_to_evidence: dict[str, str] = {}
        for ev in evidences:
            ref_id = key_to_ref.get(UrlCanonicalizer.canonical_source_key(ev.url))
            if ref_id is not None and ref_id not in ref_to_evidence:
                ref_to_evidence[ref_id] = ev.excerpt
        for prop in propositions:
            ref_id = key_to_ref.get(UrlCanonicalizer.canonical_source_key(prop.provenance.source_url))
            if ref_id is not None and ref_id not in ref_to_evidence:
                ref_to_evidence[ref_id] = f"{prop.statement} | {prop.provenance.quote}"

        prop_block = "\n".join(
            f"- [{key_to_ref.get(UrlCanonicalizer.canonical_source_key(p.provenance.source_url), 'r1')}] "
            f"({p.epistemic_status.value}) {p.statement}"
            for p in propositions
        )
        ev_block = "\n".join(
            f"- [{key_to_ref[UrlCanonicalizer.canonical_source_key(e.url)]}] {e.title} ({e.url}): {e.excerpt[:500]}"
            for e in evidences
            if UrlCanonicalizer.canonical_source_key(e.url) in key_to_ref
        )
        gap_block = "\n".join(f"- {g.question}" for g in gaps)
        reframe_block = self._format_reframe_block(reframe)

        user_prompt = PromptTemplateManager.apply_prompt_template(
            self._WRITE_USER_PROMPT_NAME,
            topic=topic,
            reframe_block=reframe_block,
            prop_block=prop_block,
            ev_block=ev_block or "无额外一手源",
            gap_block=gap_block or "无",
        )
        deps = WritingToolDeps(citations=citations, verify_fn=self.verify_citations)

        def _verify_draft_full(draft: str) -> tuple[bool, str]:
            ok, feedback = self._verify_draft(draft, citations)
            if not ok:
                return False, feedback
            nli_issues = self.verify_citations_semantic(draft, ref_to_evidence, on_tokens=on_tokens)
            if nli_issues:
                issues_md = "\n".join(f"- {item}" for item in nli_issues)
                return (
                    False,
                    f"语义蕴含核验（NLI）发现以下断言未被所引原文片段实质支撑，请核对原文后改写或删去：\n{issues_md}",
                )
            return True, ""

        raw_body, trace = AgentLoopRunner.run_reflect_loop(
            loop_name="synthesis_write_reflect_loop",
            subject_key=topic,
            agent=self._write_agent,
            user_prompt=user_prompt,
            deps=deps,
            max_iterations=self._max_revisions,
            max_requests_per_iteration=self._max_requests,
            verifier=_verify_draft_full,
            budget_checker=budget_checker,
            on_tokens=on_tokens,
        )
        body = self.strip_meta_preamble(raw_body)
        check = self.verify_citations(body, citations)

        slug = f"{topic}-{datetime.now(tz=UTC).strftime('%Y%m%d')}"
        article = SynthesizedArticle(
            slug=slug,
            topic=topic,
            title=f"{topic}：术语重塑、跨领域迁移与一手源深度解析",
            markdown_body=body,
            citations=citations,
            reframe=reframe,
            grounding_check=check,
            derived=True,
            generated_at=datetime.now(tz=UTC),
        )
        return article, trace
