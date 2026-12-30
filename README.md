# paggy-axiom（公理引擎）

增量编译型个人技术知识库与一手源深挖引擎（Incremental Knowledge Compilation & LLM Wiki Pipeline）。

## 快速开始

```bash
cp .env.example .env
make dev                         # 启动 FastAPI 服务
uv run python -m src.apps.clis   # 运行 CLI
make check-all                   # 全量质量门禁（lint / format / typecheck / arch / pytest）
```

## 文档

- 架构设计：[docs/architecture.md](docs/architecture.md)
- 实施计划：[docs/plan.md](docs/plan.md)
- 工程规范：[AGENTS.md](AGENTS.md)
