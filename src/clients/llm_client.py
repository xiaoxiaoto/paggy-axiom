"""基于 pydantic-ai 的 OpenAI 兼容模型工厂。"""

from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from src.contracts.errors.axiom import LlmClientError


class LlmModelFactory:
    """构建供 pydantic-ai Agent 使用的 OpenAI 兼容模型实例。"""

    @classmethod
    def create_openai_model(
        cls,
        api_base: str,
        api_key: str,
        model_name: str,
        timeout_seconds: float = 60.0,
        temperature: float = 0.1,
    ) -> Model:
        """创建兼容 OpenAI / DeepSeek / 通义 / vLLM / Ollama 的 pydantic-ai 模型。"""
        if not api_key:
            raise LlmClientError("LLM_API_KEY 未配置，无法初始化 pydantic-ai 模型。")
        provider = OpenAIProvider(base_url=api_base.rstrip("/"), api_key=api_key)
        model_settings: ModelSettings = {
            "temperature": temperature,
            "timeout": timeout_seconds,
        }
        return OpenAIChatModel(
            model_name=model_name,
            provider=provider,
            settings=model_settings,
        )
