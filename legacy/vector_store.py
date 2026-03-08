"""
⚠️ 已弃用：此文件仅用于向后兼容

请使用新的导入方式:
    from vector_store import ChromaVectorStore
    from vector_store import HashCacheManager
    from vector_store import EmbeddingsFactory
"""
import warnings

warnings.warn(
    "vector_store.py 已弃用，请使用 `from vector_store import ChromaVectorStore`",
    DeprecationWarning,
    stacklevel=2
)

from vector_store import (
    ChromaVectorStore as VectorStoreManager,
    HashCacheManager,
    EmbeddingsFactory,
)

__all__ = ["VectorStoreManager", "HashCacheManager", "EmbeddingsFactory"]
