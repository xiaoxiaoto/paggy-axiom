"""领域异常基类与具体异常定义。"""


class AxiomError(Exception):
    """公理引擎领域异常基类。"""


class AdapterFetchError(AxiomError):
    """信源适配器拉取或解析失败。"""


class DeduplicationError(AxiomError):
    """去重引擎处理异常。"""


class StorageError(AxiomError):
    """状态库或知识库文件持久化异常。"""


class LlmClientError(AxiomError):
    """LLM 调用或响应解析失败。"""


class BudgetExceededError(AxiomError):
    """当日 Token 预算熔断异常。"""
