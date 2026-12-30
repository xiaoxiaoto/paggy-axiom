"""Agent Loop 执行轨迹、反射循环与顶层总控编排契约模型（Pydantic v2）。"""

from datetime import UTC, datetime

from pydantic import BaseModel, Field


class LoopStepRecord(BaseModel):
    """单轮 Agent Loop（Tool-Calling + Verifier）执行记录。"""

    iteration: int = Field(ge=1)
    phase: str
    tool_calls: list[str] = Field(default_factory=list)
    tokens_used: int = Field(default=0, ge=0)
    verifier_passed: bool = True
    feedback: str = ""


class AgentLoopTrace(BaseModel):
    """一次完整 Agent Loop 执行的可观测性轨迹摘要。"""

    loop_name: str
    subject_key: str = ""
    iterations: int = Field(default=0, ge=0)
    tool_call_count: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    converged: bool = True
    stop_reason: str = "completed"
    steps: list[LoopStepRecord] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))


class OrchestratorRunSummary(BaseModel):
    """顶层总控 Agent Loop（AxiomOrchestrator）执行结果摘要。"""

    goal: str
    final_answer: str
    actions_taken: list[str] = Field(default_factory=list)
    tool_calls: int = Field(default=0, ge=0)
    iterations: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    converged: bool = True
