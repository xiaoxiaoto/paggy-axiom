# paggy-axiom（公理引擎）架构设计

## 1. 业务流水线（Medallion 分层 + 防自噬隔离）

```text
L1 采集层 (Pluggable SourceAdapter + Watermarking)
  └─> DocumentEnvelope
L2 Bronze & 漏斗过滤 (raw/ 不可变层 + Canonical URL / MinHash LSH + Rubric LLM-as-a-Judge -> rejected/)
  └─> 高信噪比候选文档
L3 Silver 命题与融合 (Atomic Propositions + Provenance + 双时态 + Primary Anchors -> MemOps Agent Loop: Tool-Calling + Reflect 校验)
  └─> 结构化增量 Patch (state.db)
L4 Gold LLM Wiki (Git 托管 wiki/*.md + index.md + log.md + Obsidian [[wikilink]])
  └─> 知识缺口扫描 (Knowledge Gap Analysis)
L5 Deep Synthesis (Reframe 术语重塑 -> Primary Source Research Agent Loop -> Draft-Verify-Revise 写作自修正循环 -> articles/ derived)
```

**防自噬红线**：`articles/` 中的派生博文写回 Wiki 时必须标注 `derived: true`，严禁反向喂给 L3 命题事实层或下一轮深挖输入。

## 2. 代码分层映射（严格依赖方向）

`contracts | configs | commons -> repositories | clients -> agents -> services -> apps`

| 代码层 | 对应公理引擎职责 |
| :--- | :--- |
| `src/contracts/` | `DocumentEnvelope`、`QualityScore`、`AtomicProposition`、`Provenance`、`FusionAction`、`KnowledgeGap` 等 Pydantic v2 领域模型、枚举与异常 |
| `src/configs/` | 应用配置、采集源参数、LLM/Embedding 配置、成本熔断阈值与本地知识库路径 |
| `src/commons/` | 日志、中文 n-gram MinHash LSH 工具、URL 规范化、双时态时间工具、启发式过滤规则 |
| `src/repositories/` | `state.db`（SQLite/DuckDB）ORM/仓储（水位线、文档状态机、MinHash 索引、命题与溯源边）、`raw/` / `rejected/` / `wiki/` / `articles/` 文件与 Git 仓储 |
| `src/clients/` | 可插拔 `SourceAdapter` 实现（首期微信公众号 WeWe-RSS / 关键词检索；后期 RSS/arXiv/GitHub/HN）、一手源抓取客户端、LLM/Embedding API 客户端 |
| `src/agents/` | Rubric Judge Agent、Atomic Proposition 抽取 Agent、MemOps 融合判定 Agent、Knowledge Gap 分析与 STORM 深挖写作 Agent、FActScore 引用核验 Agent |
| `src/services/` | 端到端业务编排：`IngestService`、`FilterService`、`CompileWikiService`、`DeepSynthesisService`、`EvalBenchmarkService` |
| `src/apps/` | `https/`（FastAPI 状态/触发/审核 API）与 `clis/`（每日调度、回填、评测与手动触发深挖命令） |
