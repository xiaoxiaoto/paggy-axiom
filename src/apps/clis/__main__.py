"""公理引擎（paggy-axiom）命令行入口。"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from src.clients.adapter_factory import SourceAdapterFactory
from src.clients.base_adapter import SourceAdapter
from src.configs.settings import settings
from src.contracts.domains.document import SourceSpec
from src.contracts.enums.pipeline import SourceType
from src.services.factory import PipelineFactory


def build_parser() -> argparse.ArgumentParser:
    """构建 CLI 参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="paggy-axiom",
        description="公理引擎（Paggy Axiom）命令行工具",
    )
    subparsers = parser.add_subparsers(dest="command")

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="多数据源异步并发采集与过滤（默认读取 sources.json，也支持单信源模式）",
    )
    ingest_parser.add_argument(
        "--source-type",
        default="all",
        choices=[
            "all",
            "wechat_rss",
            "rss",
            "opml",
            "arxiv",
            "arxiv_search",
            "semantic_scholar",
            "hf_papers",
            "github",
            "github_search",
            "hacker_news",
            "lobsters",
            "reddit",
            "x",
            "youtube",
            "podcast",
            "rfc",
        ],
        help="信源类型（默认 all，按 sources-config 异步并发采集全部启用数据源）",
    )
    ingest_parser.add_argument(
        "--sources-config",
        default="",
        help="多数据源 JSON 配置文件路径（仅 source-type=all 使用，默认读取 settings.sources_config_path）",
    )
    ingest_parser.add_argument(
        "--max-concurrency",
        type=int,
        default=0,
        help="多数据源异步采集最大并发度（<=0 使用 settings.ingest_max_concurrency）",
    )
    ingest_parser.add_argument("--feed-url", default="", help="RSS / Atom / Podcast / WeWe-RSS Feed URL")
    ingest_parser.add_argument(
        "--opml-path",
        default="configs/curated_feeds.opml",
        help="OPML 订阅清单文件路径或远程 URL，仅 opml 类型使用（默认 configs/curated_feeds.opml）",
    )
    ingest_parser.add_argument(
        "--arxiv-category",
        default="cs.AI",
        help="arXiv 分类（如 cs.AI、cs.CL），仅 arxiv 类型使用",
    )
    ingest_parser.add_argument("--hf-date", default="", help="Hugging Face Daily Papers 日期（YYYY-MM-DD，留空取最新）")
    ingest_parser.add_argument("--repo", default="", help="GitHub 仓库（如 vllm-project/vllm），仅 github 类型使用")
    ingest_parser.add_argument("--include-readme", action="store_true", help="GitHub 采集时同时抓取仓库 README")
    ingest_parser.add_argument(
        "--min-points",
        type=int,
        default=30,
        help="热度/点赞最低阈值（HN points / Lobste.rs score / Reddit score / HF upvotes）",
    )
    ingest_parser.add_argument("--tag", default="", help="Lobste.rs 标签（如 systems、rust、ai，留空拉 hottest）")
    ingest_parser.add_argument(
        "--subreddit",
        default="LocalLLaMA",
        help="Reddit Subreddit 名称（如 LocalLLaMA、MachineLearning、systems）",
    )
    ingest_parser.add_argument(
        "--reddit-sort",
        default="hot",
        choices=["hot", "top", "new", "rising"],
        help="Reddit 排序方式（默认 hot）",
    )
    ingest_parser.add_argument("--status-urls", default="", help="逗号分隔的 X/Twitter 帖子 URL，仅 x 类型使用")
    ingest_parser.add_argument("--channel-id", default="", help="YouTube 频道 ID（UC...），仅 youtube 类型使用")
    ingest_parser.add_argument("--video-ids", default="", help="逗号分隔的 YouTube 视频 ID，仅 youtube 类型使用")
    ingest_parser.add_argument(
        "--spec-source",
        default="ietf",
        choices=["ietf", "pep", "urls"],
        help="标准文档预设源（ietf / pep / urls），仅 rfc 类型使用",
    )
    ingest_parser.add_argument("--spec-urls", default="", help="逗号分隔的一手规范或事故复盘 URL，仅 rfc 类型使用")
    ingest_parser.add_argument("--source-name", default="", help="信源名称标识（留空按类型自动生成）")
    ingest_parser.add_argument("--query-key", default="default", help="水位线隔离用的查询键")
    ingest_parser.add_argument("--keywords", default="", help="逗号分隔关键词（留空则不过滤关键词）")
    ingest_parser.add_argument("--max-results", type=int, default=10, help="主动搜索类信源最大返回条数")
    ingest_parser.add_argument("--min-citations", type=int, default=5, help="学术图谱论文最低引用数阈值")
    ingest_parser.add_argument("--min-stars", type=int, default=100, help="GitHub 搜索最低 Star 数阈值")

    compile_parser = subparsers.add_parser("compile", help="执行 L2 质量评估、L3 增量融合与 L4 Git Wiki 编译")
    compile_parser.add_argument("--limit", type=int, default=20, help="本次最多处理的 ACCEPTED 文档数")

    synth_parser = subparsers.add_parser("synthesize", help="针对指定主题执行 L5 一手源深挖与技术博文沉淀")
    synth_parser.add_argument("--topic", required=True, help="目标 Wiki 主题名称")

    ask_parser = subparsers.add_parser("ask", help="向顶层 AxiomOrchestrator 下达自然语言目标自主编排执行")
    ask_parser.add_argument("--goal", required=True, help="自然语言目标描述")

    traces_parser = subparsers.add_parser("traces", help="查看最近的 Agent Loop 执行轨迹")
    traces_parser.add_argument("--loop-name", default="", help="按循环名称过滤（留空查全部）")
    traces_parser.add_argument("--limit", type=int, default=20, help="返回条数上限")

    subparsers.add_parser("topics", help="查看所有 Wiki 主题命题统计")
    subparsers.add_parser("status", help="查看本地知识库各状态文档与当日 Token 消耗")
    return parser


def build_adapter(parser: argparse.ArgumentParser, args: argparse.Namespace) -> SourceAdapter:
    """根据 CLI 参数实例化对应的可插拔 SourceAdapter。"""
    source_type_raw = str(args.source_type)
    if source_type_raw == "all":
        parser.error("build_adapter 仅用于单信源模式；多数据源模式请使用 --source-type=all")

    spec = SourceSpec(
        source_type=SourceType(source_type_raw),
        source_name=str(args.source_name).strip(),
        query_key=str(args.query_key),
        keywords=[kw.strip() for kw in str(args.keywords).split(",") if kw.strip()],
        feed_url=str(args.feed_url).strip(),
        opml_path=str(args.opml_path).strip(),
        arxiv_category=str(args.arxiv_category).strip(),
        hf_date=str(args.hf_date).strip(),
        repo=str(args.repo).strip(),
        include_readme=bool(args.include_readme),
        min_points=int(args.min_points),
        tag=str(args.tag),
        subreddit=str(args.subreddit).strip(),
        reddit_sort=str(args.reddit_sort),
        status_urls=[u.strip() for u in str(args.status_urls).split(",") if u.strip()],
        channel_id=str(args.channel_id).strip(),
        video_ids=[v.strip() for v in str(args.video_ids).split(",") if v.strip()],
        spec_source=str(args.spec_source).strip(),
        spec_urls=[u.strip() for u in str(args.spec_urls).split(",") if u.strip()],
        max_results=int(args.max_results),
        min_citations=int(args.min_citations),
        min_stars=int(args.min_stars),
    )
    try:
        return SourceAdapterFactory.build(spec)
    except ValueError as exc:
        parser.error(str(exc))


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 主入口。"""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "ingest":
        keywords = [kw.strip() for kw in str(args.keywords).split(",") if kw.strip()]
        ingest_service = PipelineFactory.build_ingest_service(settings)
        if str(args.source_type) == "all":
            cfg_arg = str(args.sources_config).strip()
            config_path = Path(cfg_arg) if cfg_arg else settings.sources_config_path
            cli_concurrency = int(args.max_concurrency)
            max_concurrency = cli_concurrency if cli_concurrency > 0 else settings.ingest_max_concurrency
            query_key_override = str(args.query_key) if str(args.query_key) != "default" else None
            batch_summary = ingest_service.run_from_config(
                config_path=config_path,
                query_key_override=query_key_override,
                keywords_override=keywords or None,
                max_concurrency=max_concurrency,
                per_source_timeout_seconds=settings.ingest_source_timeout_seconds,
            )
            print(json.dumps(batch_summary.model_dump(mode="json"), ensure_ascii=False, indent=2))
            return 0

        adapter = build_adapter(parser, args)
        summary = ingest_service.run(
            adapter=adapter,
            query_key=str(args.query_key),
            keywords=keywords,
        )
        print(json.dumps(summary.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return 0

    if args.command == "compile":
        summary = PipelineFactory.build_compile_service(settings).run(limit=int(args.limit))
        print(json.dumps(summary.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return 0

    if args.command == "synthesize":
        summary = PipelineFactory.build_synthesis_service(settings).run(topic=str(args.topic))
        print(json.dumps(summary.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return 0

    if args.command == "ask":
        summary = PipelineFactory.build_orchestrator_service(settings).run(goal=str(args.goal))
        print(json.dumps(summary.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return 0

    if args.command == "traces":
        state_repo = PipelineFactory.build_state_repo(settings)
        loop_name = str(args.loop_name).strip() or None
        traces = state_repo.list_loop_traces(loop_name=loop_name, limit=int(args.limit))
        print(json.dumps([t.model_dump(mode="json") for t in traces], ensure_ascii=False, indent=2))
        return 0

    if args.command == "topics":
        state_repo = PipelineFactory.build_state_repo(settings)
        print(json.dumps(state_repo.list_topic_stats(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "status":
        state_repo = PipelineFactory.build_state_repo(settings)
        payload = {
            "documents_by_status": state_repo.count_by_status(),
            "daily_tokens_used": state_repo.get_daily_token_usage(),
            "daily_token_budget": settings.daily_token_budget,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
