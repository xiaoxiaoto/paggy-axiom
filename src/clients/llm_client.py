"""基于 pydantic-ai 的 OpenAI 兼容模型工厂。"""

import asyncio
import threading
from weakref import WeakKeyDictionary

from openai import AsyncOpenAI
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from src.contracts.errors.axiom import LlmClientError


class LoopSafeOpenAIProvider(OpenAIProvider):
    """按 asyncio 事件循环隔离 AsyncOpenAI 实例，避免多线程 run_sync 共享 httpx 连接池冲突。"""

    def __init__(self, base_url: str, api_key: str) -> None:
        super().__init__(base_url=base_url, api_key=api_key)
        self._loop_base_url = base_url
        self._loop_api_key = api_key
        self._loop_clients: WeakKeyDictionary[asyncio.AbstractEventLoop, AsyncOpenAI] = WeakKeyDictionary()
        self._lock = threading.Lock()

    @property
    def client(self) -> AsyncOpenAI:
        """在活跃事件循环内返回该循环专属客户端，避免跨事件循环复用连接池报错。"""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return self._client

        with self._lock:
            existing = self._loop_clients.get(loop)
            if existing is None:
                existing = self._create_openai_client(
                    base_url=self._loop_base_url,
                    api_key=self._loop_api_key,
                    http_client=None,
                )
                self._loop_clients[loop] = existing
            return existing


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
        provider = LoopSafeOpenAIProvider(base_url=api_base.rstrip("/"), api_key=api_key)
        model_settings: ModelSettings = {
            "temperature": temperature,
            "timeout": timeout_seconds,
        }
        return OpenAIChatModel(
            model_name=model_name,
            provider=provider,
            settings=model_settings,
        )
