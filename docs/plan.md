# paggy-axiom（公理引擎）分阶段实施计划

遵循「先建黄金评测集与最小原型实验验证，再全量工程化」的原则，按以下 5 个阶段推进：

## Phase 0：Golden Eval Set 与选型实验（验证优先）
- **目标**：构建 30–50 篇真实样本的黄金评测集（涵盖深度原创、洗稿转载、软文、同主题时间递进更新与冲突观点），用实验确定关键参数。
- **实验决策项**：
  1. 微信公众号采集方式（WeWe-RSS 订阅池 vs 关键词检索源）的稳定性与正文完整度对比。
  2. 中文 MinHash LSH 的 shingle 长度（2-gram vs 3-gram）与 Jaccard 阈值。
  3. 质量评估 Rubric 4 维度权重与模型档位性价比。
  4. 原子命题抽取与 `ADD / UPDATE / CONFLICT / NOOP` 融合 Prompt 的准确率对比。
- **验收标准**：产出量化实测对比表，确定默认选型。

## Phase 1：契约、存储与可插拔采集层（L1 + Bronze）
- **范围**：
  - `src/contracts/`：`DocumentEnvelope`、`Watermark`、`DocStatus` 等核心领域契约。
  - `src/repositories/`：`state.db` 持久化 + `raw/` 不可变落盘 + 死信队列。
  - `src/clients/`：`SourceAdapter` 协议与首个微信公众号适配器。
  - `src/services/ingest_service.py` + CLI `ingest` 子命令。
- **验收标准**：连续两次对同批数据运行 `ingest`，第二次实现 0 重复写入（幂等）；单条失败不影响批次继续。

## Phase 2：两阶段去重与质量评估漏斗（L2 Funnel）
- **范围**：
  - `src/commons/`：Canonical URL、中文 MinHash LSH 近重复检测、启发式规则过滤器。
  - `src/agents/`：Rubric-Based LLM-as-a-Judge（结构化 JSON 输出与拒绝理由）。
  - `rejected/` 落盘与周度边界抽检脚本。
- **验收标准**：Golden Set 上去重 Recall ≥ 90%、原创误杀率 ≤ 5%；LLM Judge 与人工盲评留/弃 F1 ≥ 0.85。

## Phase 3：原子命题抽取、增量融合与 Git LLM Wiki 编译（L3 + L4）
- **范围**：
  - `src/agents/`：Atomic Proposition + Provenance + Primary Anchor 抽取；`ADD / UPDATE / CONFLICT / NOOP` 状态机。
  - `src/repositories/`：Git 托管 `wiki/` 读写器（`topics/*.md`、`index.md`、`log.md`），每次编译独立 commit。
  - `src/services/compile_wiki_service.py` + CLI `compile` 子命令。
- **验收标准**：同主题 5 篇时间递进文章顺序灌入，Git diff 准确体现增量合并与 `superseded_by` 冲突标注；同批数据重跑 `wiki/` zero-diff。

## Phase 4：一手源深挖与技术博文沉淀（L5 Deep Synthesis）
- **范围**：
  - `src/clients/`：arXiv / GitHub Repo & Issue / 官方文档一手源拉取器。
  - `src/agents/`：Knowledge Gap Analyzer、STORM 多视角大纲与写作 Agent、FActScore 引用落地核验 Agent。
  - `articles/` 落盘（强制 `derived: true`）并单向链接回 `wiki/`，执行防自噬校验。
- **验收标准**：样本博文随机抽检 20 条关键技术断言，Citation Grounding Rate ≥ 90%，零虚构链接。

## Phase 5：自动化调度、可观测性与 HTTP/CLI 完善
- **范围**：
  - 每日定时流水线编排（Ingest → Funnel → Compile）与阈值触发深挖（Synthesize）。
  - 成本熔断（日 Token 上限）与每日可观测性报告。
  - `src/apps/https/v1/` 状态看板与人工审核触发接口。
- **验收标准**：`make check-all` 全绿，连续 7 天无人值守试运行稳定且成本在预算内。
