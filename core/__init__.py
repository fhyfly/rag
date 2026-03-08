"""核心基础设施包

提供配置管理、通用工具等基础功能，被其他所有包依赖。
"""
from .config import Config, EmbeddingConfig, VectorStoreConfig, LLMConfig, DocumentProcessingConfig
from .utils import compute_hash, ensure_directory, safe_file_read

__all__ = [
    "Config",
    "EmbeddingConfig",
    "VectorStoreConfig",
    "LLMConfig",
    "DocumentProcessingConfig",
    "compute_hash",
    "ensure_directory",
    "safe_file_read",
]
