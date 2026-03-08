"""RAG 链包

提供检索增强生成(RAG)功能，包括标准RAG链和对话式RAG链。

Example:
    >>> from rag import RAGChain
    >>> rag = RAGChain(retriever=retriever, model_name="qwen2.5:3b")
    >>> answer = rag.query("什么是机器学习？")
"""
from .base import BaseRAGChain
from .chain import RAGChain
from .conversational import ConversationalRAGChain
from .prompts import DEFAULT_RAG_TEMPLATE, CONVERSATIONAL_TEMPLATE

__all__ = [
    "BaseRAGChain",
    "RAGChain",
    "ConversationalRAGChain",
    "DEFAULT_RAG_TEMPLATE",
    "CONVERSATIONAL_TEMPLATE",
]
