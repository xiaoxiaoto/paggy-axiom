"""公共日志处理基础组件。"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import RLock
from typing import ClassVar


class LogContext:
    """基于 ContextVar 的请求或任务级日志上下文。"""

    _TRACE_ID: ClassVar[ContextVar[str]] = ContextVar("trace_id", default="-")

    @classmethod
    def get_trace_id(cls) -> str:
        return cls._TRACE_ID.get()

    @classmethod
    def set_trace_id(cls, trace_id: str) -> Token[str]:
        return cls._TRACE_ID.set(trace_id.strip() or "-")

    @classmethod
    def reset_trace_id(cls, token: Token[str]) -> None:
        cls._TRACE_ID.reset(token)

    @classmethod
    @contextmanager
    def bind(cls, trace_id: str) -> Generator[str]:
        token = cls.set_trace_id(trace_id)
        try:
            yield cls.get_trace_id()
        finally:
            cls.reset_trace_id(token)


class SensitiveDataFilter(logging.Filter):
    """注入追踪标识并脱敏日志消息中的常见凭据。"""

    _BEARER_PATTERN: ClassVar[re.Pattern[str]] = re.compile(
        r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]+",
    )
    _KEY_VALUE_PATTERN: ClassVar[re.Pattern[str]] = re.compile(
        r"""(?ix)
        (\b(?:api[_-]?key|token|password|passwd|secret|cookie|authorization)
        ['"]?\s*[:=]\s*)
        (?:"[^"\r\n]*"|'[^'\r\n]*'|Bearer\s+[^\s,;]+|[^'"\s,;]+)
        """,
    )

    @classmethod
    def _redact_text(cls, text: str) -> str:
        redacted = cls._KEY_VALUE_PATTERN.sub(r"\1***", text)
        return cls._BEARER_PATTERN.sub(r"\1***", redacted)

    def filter(self, record: logging.LogRecord) -> bool:
        record.__dict__["trace_id"] = LogContext.get_trace_id()
        rendered = record.getMessage()
        sanitized = self._redact_text(rendered)
        if sanitized != rendered:
            record.msg = sanitized
            record.args = None
        return True


class TextLogFormatter(logging.Formatter):
    """在写出前脱敏文本消息、异常和堆栈。"""

    def format(self, record: logging.LogRecord) -> str:
        return SensitiveDataFilter._redact_text(super().format(record))


class JsonLogFormatter(logging.Formatter):
    """输出带 UTC 时间戳和追踪标识的单行 JSON 日志。"""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "trace_id": getattr(record, "trace_id", "-"),
            "message": SensitiveDataFilter._redact_text(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = SensitiveDataFilter._redact_text(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


class LogManager:
    """应用统一日志配置与获取入口。"""

    _DEFAULT_FORMAT: ClassVar[str] = "%(asctime)s | %(levelname)-8s | %(trace_id)s | %(name)s | %(message)s"
    _DEFAULT_DATEFMT: ClassVar[str] = "%Y-%m-%d %H:%M:%S"
    _HANDLER_TAG: ClassVar[str] = "_commons_log_manager_managed"
    _LOCK = RLock()

    @classmethod
    def _resolve_level(cls, level: str | int) -> int:
        if isinstance(level, int):
            return level
        resolved = logging.getLevelName(level.strip().upper())
        return resolved if isinstance(resolved, int) else logging.INFO

    @classmethod
    def _build_formatter(cls, *, json_format: bool) -> logging.Formatter:
        if json_format:
            return JsonLogFormatter()
        return TextLogFormatter(fmt=cls._DEFAULT_FORMAT, datefmt=cls._DEFAULT_DATEFMT)

    @classmethod
    def configure(
        cls,
        *,
        level: str | int = "INFO",
        json_format: bool = False,
        log_file: Path | str | None = None,
        max_bytes: int = 10 * 1024 * 1024,
        backup_count: int = 5,
        force: bool = False,
    ) -> None:
        """配置根日志器。重复调用时可用 force 更新本管理器的处理器。"""
        with cls._LOCK:
            root = logging.getLogger()
            managed = [handler for handler in root.handlers if getattr(handler, cls._HANDLER_TAG, False)]
            if managed and not force:
                return

            resolved_level = cls._resolve_level(level)
            formatter = cls._build_formatter(json_format=json_format)
            sensitive_filter = SensitiveDataFilter()
            handlers: list[logging.Handler] = [logging.StreamHandler()]
            if log_file is not None:
                file_path = Path(log_file)
                file_path.parent.mkdir(parents=True, exist_ok=True)
                handlers.append(
                    RotatingFileHandler(file_path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"),
                )

            for handler in handlers:
                handler.setLevel(resolved_level)
                handler.setFormatter(formatter)
                handler.addFilter(sensitive_filter)
                setattr(handler, cls._HANDLER_TAG, True)
            for handler in managed:
                root.removeHandler(handler)
                handler.close()
            for handler in handlers:
                root.addHandler(handler)
            root.setLevel(resolved_level)

    @classmethod
    def get_logger(cls, name: str) -> logging.Logger:
        return logging.getLogger(name)

    @classmethod
    def mask_secret(cls, value: str, *, visible_prefix: int = 2, visible_suffix: int = 2) -> str:
        """保留指定长度的前后缀，短字符串全部替换为星号。"""
        text = value.strip()
        if not text:
            return ""
        visible_prefix = max(0, visible_prefix)
        visible_suffix = max(0, visible_suffix)
        if len(text) <= visible_prefix + visible_suffix:
            return "***"
        return f"{text[:visible_prefix]}***{text[len(text) - visible_suffix :]}"
