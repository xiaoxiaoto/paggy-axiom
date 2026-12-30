"""公理引擎 HTTP v1 路由：状态查询、轨迹审计、主题统计、流水线触发与顶层总控编排接口。"""

from fastapi import APIRouter
from pydantic import BaseModel, Field

from src.configs.settings import settings
from src.contracts.domains.agent_loop import AgentLoopTrace, OrchestratorRunSummary
from src.contracts.domains.synthesis import CompileSummary, SynthesisSummary
from src.services.factory import PipelineFactory

router = APIRouter(prefix="/v1", tags=["pipeline"])


class OrchestrateRequest(BaseModel):
    """顶层总控编排请求体。"""

    goal: str = Field(min_length=1)


@router.get("/status")
def get_pipeline_status() -> dict[str, object]:
    """返回文档各状态统计与当日 Token 消耗。"""
    state_repo = PipelineFactory.build_state_repo(settings)
    return {
        "documents_by_status": state_repo.count_by_status(),
        "daily_tokens_used": state_repo.get_daily_token_usage(),
        "daily_token_budget": settings.daily_token_budget,
    }


@router.get("/topics")
def list_topics() -> list[dict[str, int | str]]:
    """列出 Wiki 中所有主题的活跃与历史命题计数。"""
    state_repo = PipelineFactory.build_state_repo(settings)
    return state_repo.list_topic_stats()


@router.get("/traces", response_model=list[AgentLoopTrace])
def list_traces(loop_name: str | None = None, limit: int = 20) -> list[AgentLoopTrace]:
    """查询最近的 Agent Loop 执行轨迹。"""
    state_repo = PipelineFactory.build_state_repo(settings)
    return state_repo.list_loop_traces(loop_name=loop_name, limit=limit)


@router.post("/compile", response_model=CompileSummary)
def trigger_compile(limit: int = 20) -> CompileSummary:
    """触发 L2 质量评估 + L3 原子命题融合 + L4 Wiki 编译。"""
    return PipelineFactory.build_compile_service(settings).run(limit=limit)


@router.post("/synthesize/{topic}", response_model=SynthesisSummary)
def trigger_synthesize(topic: str) -> SynthesisSummary:
    """针对指定主题触发 L5 一手源深挖与技术博文沉淀。"""
    return PipelineFactory.build_synthesis_service(settings).run(topic=topic)


@router.post("/orchestrate", response_model=OrchestratorRunSummary)
def trigger_orchestrate(payload: OrchestrateRequest) -> OrchestratorRunSummary:
    """向顶层 AxiomOrchestrator 下达自然语言目标自主编排执行。"""
    return PipelineFactory.build_orchestrator_service(settings).run(goal=payload.goal)
