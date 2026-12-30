"""公理引擎（paggy-axiom）命令行入口。"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from src.clients.wechat_rss_adapter import WechatRssAdapter
from src.configs.settings import settings
from src.services.factory import PipelineFactory


def build_parser() -> argparse.ArgumentParser:
    """构建 CLI 参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="paggy-axiom",
        description="公理引擎（Paggy Axiom）命令行工具",
    )
    subparsers = parser.add_subparsers(dest="command")

    ingest_parser = subparsers.add_parser("ingest", help="从微信公众号 RSS 源执行增量采集与 L1 过滤")
    ingest_parser.add_argument("--feed-url", required=True, help="WeWe-RSS / RSSHub / Atom Feed URL")
    ingest_parser.add_argument("--source-name", default="wechat_rss", help="信源名称标识")
    ingest_parser.add_argument("--query-key", default="default", help="水位线隔离用的查询键")
    ingest_parser.add_argument("--keywords", default="", help="逗号分隔关键词（留空则不过滤关键词）")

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


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 主入口。"""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "ingest":
        keywords = [kw.strip() for kw in str(args.keywords).split(",") if kw.strip()]
        adapter = WechatRssAdapter(feed_url=str(args.feed_url), source_name=str(args.source_name))
        summary = PipelineFactory.build_ingest_service(settings).run(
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
