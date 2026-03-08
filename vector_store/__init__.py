"""向量存储包

提供文档向量化和存储功能，支持 Chroma 数据库。

Example:
    >>> from vector_store import ChromaVectorStore
    >>> store = ChromaVectorStore(persist_directory="chroma_db")
    >>> store.add_documents(documents)
    >>> results = store.similarity_search("查询", k=4)
"""
from .base import BaseVectorStore
from .chroma_store import ChromaVectorStore
from .cache_manager import HashCacheManager
from .embeddings import EmbeddingsFactory

# 向后兼容别名
VectorStoreManager = ChromaVectorStore

__all__ = [
    "BaseVectorStore",
    "ChromaVectorStore",
    "VectorStoreManager",
    "HashCacheManager",
    "EmbeddingsFactory",
]
