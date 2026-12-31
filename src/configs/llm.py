"""LLM、预算熔断与 Git 自动提交配置。"""

from pydantic_settings import BaseSettings


class LlmSettings(BaseSettings):
    """OpenAI 兼容 LLM 接口、Agent Loop 边界与成本熔断参数。"""

    llm_api_base: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 60.0
    daily_token_budget: int = 500_000  # < 0（如 -1）表示不设上限
    wiki_git_auto_commit: bool = True
    synthesis_min_propositions: int = 3
    agent_loop_max_requests: int = 8
    synthesis_max_revisions: int = 3
    synthesis_min_grounding_rate: float = 0.9
