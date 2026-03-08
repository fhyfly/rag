"""文档加载器包

提供文档加载、文本清理和分割功能，支持多种文件格式。

Example:
    >>> from document_loader import DocumentProcessor
    >>> processor = DocumentProcessor(chunk_size=500)
    >>> docs = processor.process("data", is_directory=True)
"""
from .base import BaseDocumentLoader
from .processor import DocumentProcessor
from .text_utils import TextCleaner, normalize_whitespace, remove_empty_lines
from .loaders import (
    TextFileLoader,
    PDFLoader,
    MarkdownLoader,
    DocxLoader,
    HTMLLoader,
    JSONLoader,
    CSVLoader,
    StringLoader,
)


def load_document(
    source,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    **kwargs
):
    """便捷函数：加载并处理文档
    
    Args:
        source: 文件路径、目录路径、文本字符串或 Document 列表
        chunk_size: 每个文本块的大小（字符数）
        chunk_overlap: 相邻文本块之间的重叠字符数
        **kwargs: 其他参数传递给 processor.process()
        
    Returns:
        分割后的文档块列表
        
    Example:
        >>> docs = load_document("data/doc.txt")
        >>> docs = load_document("data/", is_directory=True)
        >>> docs = load_document("文本内容", is_text=True)
    """
    processor = DocumentProcessor(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return processor.process(source, **kwargs)


__all__ = [
    "BaseDocumentLoader",
    "DocumentProcessor",
    "TextCleaner",
    "normalize_whitespace",
    "remove_empty_lines",
    "TextFileLoader",
    "PDFLoader",
    "MarkdownLoader",
    "DocxLoader",
    "HTMLLoader",
    "JSONLoader",
    "CSVLoader",
    "StringLoader",
    "load_document",
]
