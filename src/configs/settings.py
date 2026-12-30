"""应用统一配置入口。"""

from pathlib import Path
from typing import ClassVar

from pydantic_settings import SettingsConfigDict

from src.configs.app import AppSettings
from src.configs.kb import KnowledgeBaseSettings
from src.configs.llm import LlmSettings
from src.configs.server import ServerSettings


class Settings(AppSettings, ServerSettings, KnowledgeBaseSettings, LlmSettings):
    """整合各领域配置组的统一应用配置对象。"""

    _PROJECT_ROOT: ClassVar[Path] = Path(__file__).resolve().parents[2]

    model_config = SettingsConfigDict(
        env_file=_PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
