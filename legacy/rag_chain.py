"""
⚠️ 已弃用：此文件仅用于向后兼容

请使用新的导入方式:
    from rag import RAGChain
    from rag import ConversationalRAGChain
"""
import warnings

warnings.warn(
    "rag_chain.py 已弃用，请使用 `from rag import RAGChain, ConversationalRAGChain`",
    DeprecationWarning,
    stacklevel=2
)

from rag import RAGChain, ConversationalRAGChain, BaseRAGChain

__all__ = ["RAGChain", "ConversationalRAGChain", "BaseRAGChain"]
