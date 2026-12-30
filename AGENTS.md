# AGENTS.md — paggy-axiom

公理引擎：增量编译型个人技术知识库与一手源深挖引擎（架构与计划见 `docs/architecture.md`、`docs/plan.md`）。

## 硬性约定

- **包管理**：仅使用 `uv`（`uv add` / `uv add --dev` / `uv run`），禁止 `pip`、`poetry` 或手改 `pyproject.toml` 依赖。
- **质量门禁**：改动后运行 `make check-all`（含 ruff、pyright、import-linter、AST 架构测试与 pytest）。
- **分层不可妥协**：`contracts | configs | commons -> repositories | clients -> agents -> services -> apps`。门禁报错时**禁止放宽 `.importlinter` 或 `tests/architecture/test_layers.py`**，必须通过依赖反转或下沉至低层解决。
- **防自噬红线**：`articles/` 中合成的派生博文（`derived: true`）严禁反向喂给 `propositions` 事实层。
- **提示词管理**：所有 Agent 提示词统一放 `src/agents/prompts/*.md.j2`（标准 Markdown 结构），通过 `PromptTemplateManager` 加载，禁止在 `src/agents/*.py` 硬编码。
- **入口**：HTTP 启动 `make dev`，CLI 运行 `uv run python -m src.apps.clis`。
