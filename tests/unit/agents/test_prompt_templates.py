"""验证 src/agents/prompts 下所有 Agent 提示词模板均符合标准 Markdown 结构并可正常渲染。"""

from pathlib import Path

from src.agents.prompts.template import PromptTemplateManager


def test_all_agent_prompt_templates_render_with_standard_markdown() -> None:
    """校验全部系统与用户提示词模板包含标准 Markdown 标题层级且能正常渲染。"""
    system_templates = [
        "judge_system",
        "proposition_system",
        "fusion_system",
        "reframe_system",
        "gap_analysis_system",
        "research_system",
        "synthesis_write_system",
        "citation_nli_system",
        "orchestrator_system",
    ]
    for name in system_templates:
        rendered = PromptTemplateManager.apply_prompt_template(name)
        assert rendered.startswith("# "), f"Template {name} must start with H1 heading"
        assert "\n## " in rendered, f"Template {name} must contain H2 sections"

    rendered_users = [
        PromptTemplateManager.apply_prompt_template(
            "judge_user",
            title="测试标题",
            source_name="wechat",
            body_markdown="正文内容",
        ),
        PromptTemplateManager.apply_prompt_template(
            "proposition_user",
            title="测试标题",
            published_at="2026-12-30T00:00:00+00:00",
            body_markdown="正文内容",
        ),
        PromptTemplateManager.apply_prompt_template(
            "fusion_user",
            topic="PagedAttention",
            candidate_prop_id="p-1",
            candidate_date="2026-12-30",
            candidate_statement="新陈述",
            existing_lines="- [p-0] 旧陈述",
        ),
        PromptTemplateManager.apply_prompt_template(
            "reframe_user",
            topic="PagedAttention",
            active_lines="- [p-1] 事实",
            superseded_lines="无",
        ),
        PromptTemplateManager.apply_prompt_template(
            "gap_analysis_user",
            topic="PagedAttention",
            prop_lines="- [p-1] 事实",
        ),
        PromptTemplateManager.apply_prompt_template(
            "research_user",
            topic="PagedAttention",
            reframe_block="重塑内容",
            gap_block="知识缺口",
            anchor_block="一手锚点",
        ),
        PromptTemplateManager.apply_prompt_template(
            "synthesis_write_user",
            topic="PagedAttention",
            reframe_block="重塑内容",
            prop_block="命题内容",
            ev_block="一手证据",
            gap_block="知识缺口",
        ),
        PromptTemplateManager.apply_prompt_template(
            "citation_nli_user",
            claim_evidence_pairs="### Pair 1\n- claim: 测试断言\n- evidence: 测试证据",
        ),
        PromptTemplateManager.apply_prompt_template(
            "orchestrator_user",
            goal="编译待处理文档并深挖 PagedAttention",
        ),
    ]
    for rendered in rendered_users:
        assert rendered.startswith("# ")
        assert "\n## " in rendered

    prompts_dir = Path("src/agents/prompts")
    all_j2 = sorted(p.stem.removesuffix(".md") for p in prompts_dir.glob("*.md.j2") if p.name != "current_time.md.j2")
    assert len(all_j2) == 18
