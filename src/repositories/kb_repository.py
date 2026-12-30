"""本地知识库文件与 Git 版本仓储：管理 raw/、rejected/、wiki/ 与 articles/。"""

import json
import re
import subprocess
from pathlib import Path

from src.contracts.domains.document import AtomicProposition, DocumentEnvelope
from src.contracts.domains.synthesis import SynthesizedArticle
from src.contracts.enums.pipeline import EpistemicStatus


class KnowledgeBaseRepository:
    """实现 Medallion 分层文件落盘与 Git 托管 LLM Wiki 读写（保证幂等 zero-diff）。"""

    _SLUG_RE: re.Pattern[str] = re.compile(r"[^\w\u4e00-\u9fff-]+")

    def __init__(self, kb_root: Path) -> None:
        self._kb_root = kb_root
        self._ensured_raw_dirs: set[str] = set()
        self._git_initialized = False
        self._ensure_layout()

    def _ensure_layout(self) -> None:
        for sub in ("raw", "rejected", "wiki/topics", "articles"):
            (self._kb_root / sub).mkdir(parents=True, exist_ok=True)

    def _slugify(self, name: str) -> str:
        slug = self._SLUG_RE.sub("-", name.strip().lower()).strip("-")
        return slug or "untitled"

    def _raw_path(self, doc: DocumentEnvelope) -> Path:
        month_dir = doc.published_at.strftime("%Y-%m")
        target_dir = self._kb_root / "raw" / month_dir
        if month_dir not in self._ensured_raw_dirs:
            target_dir.mkdir(parents=True, exist_ok=True)
            self._ensured_raw_dirs.add(month_dir)
        return target_dir / f"{doc.doc_id}.md"

    def _render_raw_markdown(self, doc: DocumentEnvelope) -> str:
        tags_yaml = ", ".join(doc.tags)
        frontmatter = (
            "---\n"
            f"doc_id: {doc.doc_id}\n"
            f"source_type: {doc.source_type.value}\n"
            f"source_name: {json.dumps(doc.source_name, ensure_ascii=False)}\n"
            f"query_key: {json.dumps(doc.query_key, ensure_ascii=False)}\n"
            f"title: {json.dumps(doc.title, ensure_ascii=False)}\n"
            f"author: {json.dumps(doc.author, ensure_ascii=False)}\n"
            f"url: {doc.url}\n"
            f"canonical_url: {doc.canonical_url}\n"
            f"published_at: {doc.published_at.isoformat()}\n"
            f"ingested_at: {doc.ingested_at.isoformat()}\n"
            f"content_hash: {doc.content_hash}\n"
            f"tags: [{tags_yaml}]\n"
            "---\n\n"
        )
        return f"{frontmatter}# {doc.title}\n\n{doc.content_markdown.strip()}\n"

    def _run_git(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=self._kb_root,
            check=False,
            capture_output=True,
            text=True,
        )

    def _ensure_git_repo(self) -> None:
        if self._git_initialized:
            return
        if not (self._kb_root / ".git").exists():
            self._run_git(["init"])
            self._run_git(["config", "user.name", "paggy-axiom"])
            self._run_git(["config", "user.email", "axiom@local"])
        self._git_initialized = True

    def save_raw(self, doc: DocumentEnvelope) -> Path:
        """幂等落盘不可变原始文档；若文件已存在则跳过写入。"""
        path = self._raw_path(doc)
        if not path.exists():
            path.write_text(self._render_raw_markdown(doc), encoding="utf-8")
        return path

    def read_raw_body(self, doc: DocumentEnvelope) -> str:
        """从 raw/ 读取不可变原始正文（剥离 frontmatter）。"""
        path = self._raw_path(doc)
        if not path.exists():
            return doc.content_markdown
        raw_text = path.read_text(encoding="utf-8")
        if raw_text.startswith("---\n"):
            parts = raw_text.split("---\n", 2)
            if len(parts) == 3:
                return parts[2].strip()
        return raw_text.strip()

    def save_rejected(self, doc: DocumentEnvelope, stage: str, reason: str) -> Path:
        """记录被过滤漏斗拦截的样本，支持周度边界抽检。"""
        path = self._kb_root / "rejected" / f"{doc.doc_id}.json"
        if not path.exists():
            payload = {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "source_name": doc.source_name,
                "canonical_url": doc.canonical_url,
                "published_at": doc.published_at.isoformat(),
                "stage": stage,
                "reason": reason,
            }
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def write_wiki_topic(
        self,
        topic: str,
        propositions: list[AtomicProposition],
        derived_articles: list[dict[str, str]],
    ) -> Path:
        """将某主题的活跃命题、历史冲突命题与派生博文链接编译为 Markdown Wiki 页。"""
        slug = self._slugify(topic)
        path = self._kb_root / "wiki" / "topics" / f"{slug}.md"

        active = [p for p in propositions if p.epistemic_status != EpistemicStatus.SUPERSEDED]
        superseded = [p for p in propositions if p.epistemic_status == EpistemicStatus.SUPERSEDED]

        lines: list[str] = [
            "---",
            f"topic: {json.dumps(topic, ensure_ascii=False)}",
            f"active_propositions: {len(active)}",
            f"superseded_propositions: {len(superseded)}",
            "---",
            "",
            f"# {topic}",
            "",
            "## 活跃公理与事实（Active Propositions）",
            "",
        ]

        for prop in active:
            date_str = prop.published_at.strftime("%Y-%m-%d")
            anchors_md = ""
            if prop.primary_anchors:
                links = ", ".join(f"[{a.anchor_type}:{a.identifier or a.url}]({a.url})" for a in prop.primary_anchors)
                anchors_md = f" | 一手锚点：{links}"
            lines.append(
                f"- **[{prop.prop_id}]** {prop.statement} "
                f"（来源：[{prop.provenance.source_name}]({prop.provenance.source_url}) · {date_str}{anchors_md}）"
            )

        if superseded:
            lines.extend(["", "## 历史变更与已失效结论（Superseded）", ""])
            for prop in superseded:
                lines.append(f"- ~~[{prop.prop_id}] {prop.statement}~~ → `superseded_by: {prop.superseded_by}`")

        unique_anchors = list({anchor.url: anchor for prop in propositions for anchor in prop.primary_anchors}.values())
        if unique_anchors:
            lines.extend(["", "## 一手技术锚点（Primary Source Anchors）", ""])
            for anchor in unique_anchors:
                lines.append(f"- [{anchor.anchor_type}:{anchor.identifier or anchor.url}]({anchor.url})")

        if derived_articles:
            lines.extend(["", "## 派生深度技术博文（Derived Views — 仅作阅读视图）", ""])
            for art in derived_articles:
                lines.append(f"- [[{art['slug']}|{art['title']}]] (`derived: true`, `{art['rel_path']}`)")

        lines.append("")
        content = "\n".join(lines)
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            path.write_text(content, encoding="utf-8")
        return path

    def write_wiki_index(self, topic_stats: list[dict[str, int | str]]) -> Path:
        """更新 wiki/index.md 全局主题索引。"""
        path = self._kb_root / "wiki" / "index.md"
        lines: list[str] = [
            "# Paggy Axiom LLM Wiki 索引",
            "",
            "| 主题 | 活跃命题 | 已替代历史 |",
            "| :--- | :---: | :---: |",
        ]
        for stat in topic_stats:
            topic = str(stat["topic"])
            slug = self._slugify(topic)
            lines.append(f"| [[topics/{slug}\\|{topic}]] | {stat['active_count']} | {stat['superseded_count']} |")
        lines.append("")
        content = "\n".join(lines)
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            path.write_text(content, encoding="utf-8")
        return path

    def append_wiki_log(self, entry: str) -> Path:
        """向 wiki/log.md 追加增量编译记录。"""
        path = self._kb_root / "wiki" / "log.md"
        if not path.exists():
            path.write_text(f"# Wiki 增量编译日志\n\n- {entry}\n", encoding="utf-8")
        else:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(f"- {entry}\n")
        return path

    def save_derived_article(self, article: SynthesizedArticle) -> Path:
        """保存派生技术博文至 articles/，强制标注 derived: true 并附带 Reframe 术语元数据。"""
        slug = self._slugify(article.slug)
        path = self._kb_root / "articles" / f"{slug}.md"
        grounding_rate = article.grounding_check.grounding_rate if article.grounding_check else 0.0
        archetype = article.reframe.core_problem_archetype if article.reframe else article.topic
        lines: list[str] = [
            "---",
            f"title: {json.dumps(article.title, ensure_ascii=False)}",
            f"topic: {json.dumps(article.topic, ensure_ascii=False)}",
            f"problem_archetype: {json.dumps(archetype, ensure_ascii=False)}",
            "derived: true",
            f"citation_grounding_rate: {grounding_rate:.2f}",
            f"generated_at: {article.generated_at.isoformat()}",
            "---",
            "",
            article.markdown_body.strip(),
            "",
        ]
        if article.reframe and article.reframe.adjacent_domains:
            lines.extend(["## 跨领域同构迁移速查（Reframe Appendix）", ""])
            for dom in article.reframe.adjacent_domains:
                borrowed = ", ".join(dom.borrowed_terms)
                lines.append(
                    f"- **{dom.domain_name}**：可迁移 `{dom.transferable_ideas}` "
                    f"| 失效边界 `{dom.where_analogy_breaks}`" + (f" | 借用术语：`{borrowed}`" if borrowed else "")
                )
            lines.append("")

        lines.extend(["## 参考与一手引用（References）", ""])
        for cite in article.citations:
            lines.append(f"[^{cite.ref_id}]: [{cite.title}]({cite.url}) ({cite.source_type})")
        lines.append("")
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def git_commit_if_changed(self, message: str) -> bool:
        """仅当 wiki/ 或 articles/ 存在真实 diff 时创建 Git commit，确保幂等 zero-diff。"""
        self._ensure_git_repo()
        self._run_git(["add", "wiki", "articles"])
        diff_res = self._run_git(["diff", "--cached", "--quiet"])
        if diff_res.returncode == 0:
            return False
        commit_res = self._run_git(["commit", "-m", message])
        return commit_res.returncode == 0
