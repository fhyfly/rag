"""
⚠️ 已弃用：此文件仅用于向后兼容

请使用新的导入方式:
    from document_loader import DocumentProcessor
    from document_loader import BaseDocumentLoader
    from document_loader import load_document
"""
import warnings

warnings.warn(
    "document_loader.py 已弃用，请使用 `from document_loader import DocumentProcessor`",
    DeprecationWarning,
    stacklevel=2
)

# 代理到新的包
from document_loader import (
    DocumentProcessor,
    BaseDocumentLoader,
    load_document,
    TextCleaner,
)
from document_loader.loaders import (
    TextFileLoader,
    PDFLoader,
    MarkdownLoader,
    DocxLoader,
    HTMLLoader,
    JSONLoader,
    CSVLoader,
    StringLoader,
)

__all__ = [
    "DocumentProcessor",
    "BaseDocumentLoader",
    "load_document",
    "TextCleaner",
    "TextFileLoader",
    "PDFLoader",
    "MarkdownLoader",
    "DocxLoader",
    "HTMLLoader",
    "JSONLoader",
    "CSVLoader",
    "StringLoader",
]
