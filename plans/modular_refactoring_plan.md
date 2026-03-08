# RAG 项目模块化重构方案

## 1. 当前问题分析

### 1.1 文件规模统计
| 文件 | 行数 | 类数量 | 主要职责 |
|------|------|--------|----------|
| `document_loader.py` | 815 行 | 1 + 便捷函数 | 8种格式文档加载、分割、预处理 |
| `vector_store.py` | 345 行 | 1 | Chroma向量存储、哈希缓存、增量更新 |
| `rag_chain.py` | 329 行 | 2 | RAG链、对话式RAG链、提示模板 |

### 1.2 现有问题
- **单一职责原则违反**：每个文件承担过多职责
- **扩展困难**：新增文档格式需要修改大文件
- **测试困难**：单元测试粒度粗，难以隔离测试
- **代码复用受限**：无法单独导入某个加载器

---

## 2. 目标架构设计

```
project_root/
├── core/                          # 核心基础设施
│   ├── __init__.py
│   ├── config.py                  # 配置管理（从各模块提取配置）
│   └── utils.py                   # 通用工具（哈希计算、文件操作等）
│
├── document_loader/               # 文档加载器包
│   ├── __init__.py                # 导出: DocumentProcessor, BaseLoader, loaders
│   ├── base.py                    # BaseDocumentLoader 抽象基类
│   ├── processor.py               # DocumentProcessor 主类（协调各加载器）
│   ├── text_utils.py              # 文本清理、规范化工具
│   └── loaders/                   # 各格式加载器
│       ├── __init__.py
│       ├── text_loader.py         # TXT 加载器
│       ├── pdf_loader.py          # PDF 加载器
│       ├── markdown_loader.py     # Markdown 加载器
│       ├── docx_loader.py         # Word 加载器
│       ├── html_loader.py         # HTML 加载器
│       ├── json_loader.py         # JSON 加载器
│       ├── csv_loader.py          # CSV 加载器
│       └── string_loader.py       # 字符串加载器
│
├── vector_store/                  # 向量存储包
│   ├── __init__.py                # 导出: VectorStoreManager, EmbeddingsFactory
│   ├── base.py                    # BaseVectorStore 抽象基类
│   ├── chroma_store.py            # ChromaVectorStore 实现
│   ├── cache_manager.py           # HashCacheManager 缓存管理
│   └── embeddings.py              # Embedding 模型工厂
│
├── rag/                           # RAG 链包
│   ├── __init__.py                # 导出: RAGChain, ConversationalRAGChain
│   ├── base.py                    # BaseRAGChain 抽象基类
│   ├── chain.py                   # RAGChain 实现
│   ├── conversational.py          # ConversationalRAGChain 实现
│   └── prompts.py                 # 提示模板常量
│
├── legacy/                        # 向后兼容（重构后第一步）
│   ├── document_loader.py         # 代理到新的 document_loader 包
│   ├── vector_store.py            # 代理到新的 vector_store 包
│   └── rag_chain.py               # 代理到新的 rag 包
│
└── main.py                        # 主入口（保持不变）
```

---

## 3. 详细拆分方案

### 3.1 core/ 包

#### core/config.py
```python
"""配置管理模块

集中管理所有模块的默认配置，支持环境变量覆盖
"""
import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class EmbeddingConfig:
    """嵌入模型配置"""
    model: str = "qwen3-embedding:4b"
    base_url: str = "http://localhost:11434"


@dataclass
class VectorStoreConfig:
    """向量存储配置"""
    persist_directory: str = "chroma_db"
    collection_name: str = "documents"
    cache_file: str = ".hash_cache.json"


@dataclass
class LLMConfig:
    """LLM 配置"""
    model: str = "qwen2.5:3b"
    temperature: float = 0.7
    base_url: str = "http://localhost:11434"


@dataclass
class DocumentProcessingConfig:
    """文档处理配置"""
    chunk_size: int = 500
    chunk_overlap: int = 50
    remove_extra_spaces: bool = True
    remove_empty_lines: bool = True


class Config:
    """全局配置管理器"""
    
    embedding = EmbeddingConfig()
    vector_store = VectorStoreConfig()
    llm = LLMConfig()
    document = DocumentProcessingConfig()
    
    @classmethod
    def load_from_env(cls) -> None:
        """从环境变量加载配置"""
        # Embedding 配置
        cls.embedding.model = os.getenv("EMBEDDING_MODEL", cls.embedding.model)
        cls.embedding.base_url = os.getenv("OLLAMA_BASE_URL", cls.embedding.base_url)
        
        # Vector Store 配置
        cls.vector_store.persist_directory = os.getenv(
            "CHROMA_PERSIST_DIR", cls.vector_store.persist_directory
        )
        
        # LLM 配置
        cls.llm.model = os.getenv("LLM_MODEL", cls.llm.model)
        cls.llm.base_url = os.getenv("OLLAMA_BASE_URL", cls.llm.base_url)
```

#### core/utils.py
```python
"""通用工具模块"""
import hashlib
import os
from pathlib import Path
from typing import Optional, Union


def compute_hash(content: str, algorithm: str = "md5") -> str:
    """计算文本哈希值"""
    if algorithm == "md5":
        return hashlib.md5(content.encode("utf-8")).hexdigest()
    elif algorithm == "sha256":
        return hashlib.sha256(content.encode("utf-8")).hexdigest()
    raise ValueError(f"不支持的哈希算法: {algorithm}")


def ensure_directory(path: Union[str, Path]) -> Path:
    """确保目录存在，不存在则创建"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_file_read(file_path: str, encoding: str = "utf-8") -> Optional[str]:
    """安全读取文件内容"""
    try:
        with open(file_path, "r", encoding=encoding) as f:
            return f.read()
    except Exception:
        return None
```

---

### 3.2 document_loader/ 包

#### document_loader/base.py
```python
"""文档加载器抽象基类"""
from abc import ABC, abstractmethod
from typing import List
from langchain_core.documents import Document


class BaseDocumentLoader(ABC):
    """文档加载器抽象基类
    
    所有具体文档加载器必须继承此类并实现 load 方法。
    提供统一的文档加载接口。
    """
    
    def __init__(self, file_path: str):
        self.file_path = file_path
    
    @abstractmethod
    def load(self) -> List[Document]:
        """加载文档
        
        Returns:
            Document 对象列表
        """
        pass
    
    @property
    @abstractmethod
    def supported_extensions(self) -> List[str]:
        """返回此加载器支持的文件扩展名列表"""
        pass
    
    def _create_document(
        self, 
        content: str, 
        metadata: dict = None
    ) -> Document:
        """创建标准化 Document 对象的辅助方法"""
        from pathlib import Path
        
        if metadata is None:
            metadata = {}
        
        metadata.setdefault("source", self.file_path)
        metadata.setdefault("file_type", Path(self.file_path).suffix.lstrip("."))
        
        return Document(page_content=content, metadata=metadata)
```

#### document_loader/loaders/text_loader.py
```python
"""文本文件加载器"""
import os
from typing import List
from langchain_community.document_loaders import TextLoader as LangChainTextLoader
from langchain_core.documents import Document
from ..base import BaseDocumentLoader


class TextFileLoader(BaseDocumentLoader):
    """纯文本文件加载器"""
    
    @property
    def supported_extensions(self) -> List[str]:
        return [".txt"]
    
    def load(self) -> List[Document]:
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"文件不存在: {self.file_path}")
        
        loader = LangChainTextLoader(self.file_path, encoding="utf-8")
        return loader.load()
```

#### document_loader/loaders/pdf_loader.py
```python
"""PDF 文件加载器"""
import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from ..base import BaseDocumentLoader


class PDFLoader(BaseDocumentLoader):
    """PDF 文档加载器"""
    
    @property
    def supported_extensions(self) -> List[str]:
        return [".pdf"]
    
    def load(self) -> List[Document]:
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"文件不存在: {self.file_path}")
        
        loader = PyPDFLoader(self.file_path)
        return loader.load()
```

#### document_loader/loaders/markdown_loader.py
```python
"""Markdown 文件加载器"""
import os
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from ..base import BaseDocumentLoader


try:
    import markdown
    MARKDOWN_AVAILABLE = True
except ImportError:
    MARKDOWN_AVAILABLE = False


class MarkdownLoader(BaseDocumentLoader):
    """Markdown 文件加载器"""
    
    @property
    def supported_extensions(self) -> List[str]:
        return [".md", ".markdown"]
    
    def load(self) -> List[Document]:
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"文件不存在: {self.file_path}")
        
        with open(self.file_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        return [
            self._create_document(
                content,
                metadata={"title": Path(self.file_path).stem}
            )
        ]
```

#### document_loader/loaders/docx_loader.py
```python
"""Word 文档加载器"""
import os
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from ..base import BaseDocumentLoader


try:
    from docx import Document as DocxDocument
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False


class DocxLoader(BaseDocumentLoader):
    """Word (.docx) 文档加载器"""
    
    @property
    def supported_extensions(self) -> List[str]:
        return [".docx"]
    
    def load(self) -> List[Document]:
        if not DOCX_AVAILABLE:
            raise ImportError("请安装 python-docx: pip install python-docx")
        
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"文件不存在: {self.file_path}")
        
        doc = DocxDocument(self.file_path)
        
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        content = "\n\n".join(paragraphs)
        
        metadata = {
            "title": doc.core_properties.title or Path(self.file_path).stem,
            "author": doc.core_properties.author or "",
            "created": str(doc.core_properties.created) if doc.core_properties.created else "",
        }
        
        return [self._create_document(content, metadata)]
```

#### document_loader/loaders/html_loader.py
```python
"""HTML 文件加载器"""
import os
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from ..base import BaseDocumentLoader


try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False


class HTMLLoader(BaseDocumentLoader):
    """HTML 文件加载器"""
    
    @property
    def supported_extensions(self) -> List[str]:
        return [".html", ".htm"]
    
    def load(self) -> List[Document]:
        if not BS4_AVAILABLE:
            raise ImportError("请安装 beautifulsoup4: pip install beautifulsoup4")
        
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"文件不存在: {self.file_path}")
        
        with open(self.file_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        
        soup = BeautifulSoup(html_content, "lxml")
        
        # 移除 script 和 style
        for tag in soup(["script", "style"]):
            tag.decompose()
        
        # 提取标题
        title = ""
        if soup.title:
            title = soup.title.get_text(strip=True)
        elif soup.h1:
            title = soup.h1.get_text(strip=True)
        
        text = soup.get_text(separator="\n", strip=True)
        
        return [
            self._create_document(
                text,
                metadata={"title": title or Path(self.file_path).stem}
            )
        ]
```

#### document_loader/loaders/json_loader.py
```python
"""JSON 文件加载器"""
import json
import os
from typing import List, Optional
from langchain_core.documents import Document
from ..base import BaseDocumentLoader


class JSONLoader(BaseDocumentLoader):
    """JSON 文件加载器
    
    支持从 JSON 中提取指定字段作为文档内容。
    """
    
    DEFAULT_TEXT_FIELDS = ["text", "content", "body", "description", "summary"]
    
    @property
    def supported_extensions(self) -> List[str]:
        return [".json"]
    
    def __init__(
        self, 
        file_path: str,
        text_fields: Optional[List[str]] = None,
        json_path: Optional[str] = None
    ):
        super().__init__(file_path)
        self.text_fields = text_fields or self.DEFAULT_TEXT_FIELDS
        self.json_path = json_path
    
    def load(self) -> List[Document]:
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"文件不存在: {self.file_path}")
        
        with open(self.file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # 提取特定路径
        if self.json_path:
            for key in self.json_path.split("."):
                data = data.get(key, {})
        
        documents = []
        
        if isinstance(data, list):
            for i, item in enumerate(data):
                doc = self._process_item(item, i)
                if doc:
                    documents.append(doc)
        else:
            doc = self._process_item(data, 0)
            if doc:
                documents.append(doc)
        
        return documents
    
    def _process_item(self, item, index: int) -> Optional[Document]:
        """处理单个 JSON 项"""
        content = ""
        metadata = {"index": index}
        
        if isinstance(item, dict):
            for field in self.text_fields:
                if field in item and isinstance(item[field], str):
                    content = item[field]
                    break
            
            if not content:
                # 尝试查找长字符串字段
                for key, value in item.items():
                    if isinstance(value, str) and len(value) > 50:
                        content = value
                        break
            
            metadata.update({k: v for k, v in item.items() if k not in self.text_fields})
            
        elif isinstance(item, str):
            content = item
        
        if content:
            return self._create_document(content, metadata)
        return None
```

#### document_loader/loaders/csv_loader.py
```python
"""CSV 文件加载器"""
import csv
import os
from typing import List, Optional
from langchain_core.documents import Document
from ..base import BaseDocumentLoader


class CSVLoader(BaseDocumentLoader):
    """CSV 文件加载器"""
    
    DEFAULT_TEXT_COLUMNS = ["text", "content", "body", "description"]
    
    @property
    def supported_extensions(self) -> List[str]:
        return [".csv"]
    
    def __init__(
        self,
        file_path: str,
        text_columns: Optional[List[str]] = None,
        concat_columns: bool = True,
        delimiter: str = ",",
        encoding: str = "utf-8"
    ):
        super().__init__(file_path)
        self.text_columns = text_columns or self.DEFAULT_TEXT_COLUMNS
        self.concat_columns = concat_columns
        self.delimiter = delimiter
        self.encoding = encoding
    
    def load(self) -> List[Document]:
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"文件不存在: {self.file_path}")
        
        documents = []
        
        with open(self.file_path, "r", encoding=self.encoding) as f:
            reader = csv.DictReader(f, delimiter=self.delimiter)
            headers = reader.fieldnames or []
            
            available_columns = [c for c in self.text_columns if c in headers]
            if not available_columns:
                available_columns = headers[:1] if headers else []
            
            for i, row in enumerate(reader):
                if self.concat_columns:
                    content = "\n".join(
                        row.get(col, "") for col in available_columns if row.get(col)
                    )
                    if content:
                        metadata = {
                            "row_index": i,
                            **{k: v for k, v in row.items() if k not in available_columns}
                        }
                        documents.append(self._create_document(content, metadata))
                else:
                    for col in available_columns:
                        if row.get(col):
                            metadata = {
                                "row_index": i,
                                "column": col,
                                **{k: v for k, v in row.items() if k != col}
                            }
                            documents.append(self._create_document(row[col], metadata))
        
        return documents
```

#### document_loader/loaders/string_loader.py
```python
"""字符串加载器"""
from typing import List, Optional, Dict, Any
from langchain_core.documents import Document
from ..base import BaseDocumentLoader


class StringLoader(BaseDocumentLoader):
    """直接从字符串加载"""
    
    @property
    def supported_extensions(self) -> List[str]:
        return []  # 不用于文件加载
    
    def __init__(self, text: str, metadata: Optional[Dict[str, Any]] = None):
        # 不使用文件路径，直接存储文本
        self.text = text
        self._metadata = metadata or {}
    
    def load(self) -> List[Document]:
        if not self.text:
            return []
        
        return [
            Document(
                page_content=self.text,
                metadata={
                    **self._metadata,
                    "source": self._metadata.get("source", "text_string"),
                    "file_type": "text"
                }
            )
        ]
```

#### document_loader/loaders/__init__.py
```python
"""加载器子包"""
from .text_loader import TextFileLoader
from .pdf_loader import PDFLoader
from .markdown_loader import MarkdownLoader
from .docx_loader import DocxLoader
from .html_loader import HTMLLoader
from .json_loader import JSONLoader
from .csv_loader import CSVLoader
from .string_loader import StringLoader

__all__ = [
    "TextFileLoader",
    "PDFLoader",
    "MarkdownLoader",
    "DocxLoader",
    "HTMLLoader",
    "JSONLoader",
    "CSVLoader",
    "StringLoader",
]
```

#### document_loader/text_utils.py
```python
"""文本清理和规范化工具"""
import re
from typing import List
from langchain_core.documents import Document


class TextCleaner:
    """文本清理器"""
    
    def __init__(
        self,
        remove_extra_spaces: bool = True,
        remove_empty_lines: bool = True
    ):
        self.remove_extra_spaces = remove_extra_spaces
        self.remove_empty_lines = remove_empty_lines
    
    def clean(self, text: str) -> str:
        """清理文本"""
        if not text:
            return ""
        
        text = self._normalize_whitespace(text)
        
        if self.remove_empty_lines:
            text = self._remove_empty_lines(text)
        
        return text.strip()
    
    def _normalize_whitespace(self, text: str) -> str:
        """规范化空白字符"""
        if not text:
            return ""
        
        if self.remove_extra_spaces:
            text = re.sub(r" +", " ", text)
            text = re.sub(r"\t+", " ", text)
        
        return text.strip()
    
    def _remove_empty_lines(self, text: str) -> str:
        """移除空行"""
        lines = text.split("\n")
        lines = [line for line in lines if line.strip()]
        return "\n".join(lines)
    
    def clean_documents(self, documents: List[Document]) -> List[Document]:
        """批量清理文档"""
        for doc in documents:
            doc.page_content = self.clean(doc.page_content)
        return documents


def normalize_whitespace(text: str) -> str:
    """便捷函数：规范化空白字符"""
    return TextCleaner()._normalize_whitespace(text)


def remove_empty_lines(text: str) -> str:
    """便捷函数：移除空行"""
    return TextCleaner(remove_empty_lines=True)._remove_empty_lines(text)
```

#### document_loader/processor.py
```python
"""文档处理器主类"""
import os
from pathlib import Path
from typing import List, Optional, Union, Sequence, Type
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .base import BaseDocumentLoader
from .text_utils import TextCleaner
from .loaders import (
    TextFileLoader, PDFLoader, MarkdownLoader, DocxLoader,
    HTMLLoader, JSONLoader, CSVLoader, StringLoader
)


class DocumentProcessor:
    """文档处理器：协调加载、清理和分割"""
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: Optional[List[str]] = None,
        remove_extra_spaces: bool = True,
        remove_empty_lines: bool = True
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.remove_extra_spaces = remove_extra_spaces
        self.remove_empty_lines = remove_empty_lines
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators or ["\n\n", "\n", "。", " ", ""],
            length_function=len,
            is_separator_regex=False
        )
        
        self.text_cleaner = TextCleaner(
            remove_extra_spaces=remove_extra_spaces,
            remove_empty_lines=remove_empty_lines
        )
        
        # 加载器注册表
        self._loaders: dict[str, Type[BaseDocumentLoader]] = {}
        self._register_default_loaders()
    
    def _register_default_loaders(self) -> None:
        """注册默认加载器"""
        loaders = [
            TextFileLoader, PDFLoader, MarkdownLoader, DocxLoader,
            HTMLLoader, JSONLoader, CSVLoader
        ]
        for loader_cls in loaders:
            for ext in loader_cls("").supported_extensions:
                self._loaders[ext] = loader_cls
    
    def register_loader(self, extension: str, loader_cls: Type[BaseDocumentLoader]) -> None:
        """注册自定义加载器"""
        self._loaders[extension.lower()] = loader_cls
    
    def load_file(self, file_path: str, **kwargs) -> List[Document]:
        """加载单个文件"""
        ext = Path(file_path).suffix.lower()
        
        if ext not in self._loaders:
            raise ValueError(f"不支持的文件格式: {ext}")
        
        loader_cls = self._loaders[ext]
        loader = loader_cls(file_path, **kwargs)
        documents = loader.load()
        
        # 应用文本清理
        documents = self.text_cleaner.clean_documents(documents)
        
        return documents
    
    def load_directory(
        self,
        directory_path: str,
        recursive: bool = False,
        **kwargs
    ) -> List[Document]:
        """加载目录中的所有文件"""
        all_documents = []
        
        if not os.path.exists(directory_path):
            raise FileNotFoundError(f"目录不存在: {directory_path}")
        
        pattern = "**/*" if recursive else "*"
        path = Path(directory_path)
        
        for file_path in path.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in self._loaders:
                try:
                    docs = self.load_file(str(file_path), **kwargs)
                    all_documents.extend(docs)
                    print(f"✓ 已加载文件: {file_path.name}")
                except Exception as e:
                    print(f"✗ 加载文件失败 {file_path.name}: {e}")
        
        return all_documents
    
    def load_text(self, text: str, metadata: Optional[dict] = None) -> List[Document]:
        """从字符串加载"""
        loader = StringLoader(text, metadata)
        documents = loader.load()
        return self.text_cleaner.clean_documents(documents)
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """分割文档"""
        split_docs = self.text_splitter.split_documents(documents)
        
        # 添加元数据
        for i, doc in enumerate(split_docs):
            doc.metadata["chunk_id"] = i
            doc.metadata["chunk_size"] = len(doc.page_content)
        
        return split_docs
    
    def process(
        self,
        source: Union[str, Sequence[str], Sequence[Document]],
        is_directory: bool = False,
        is_text: bool = False,
        metadata: Optional[dict] = None,
        **kwargs
    ) -> List[Document]:
        """完整的处理流程"""
        documents: List[Document] = []
        
        # 处理 Document 列表
        if isinstance(source, list) and len(source) > 0 and isinstance(source[0], Document):
            documents = list(source)
        
        # 处理文件列表
        elif isinstance(source, list):
            for file_path in source:
                if isinstance(file_path, str):
                    try:
                        docs = self.load_file(file_path, **kwargs)
                        documents.extend(docs)
                    except Exception as e:
                        print(f"✗ 加载文件失败 {file_path}: {e}")
        
        # 处理文本字符串
        elif isinstance(source, str) and is_text:
            documents = self.load_text(source, metadata)
        
        # 处理目录
        elif is_directory and isinstance(source, str):
            documents = self.load_directory(source, **kwargs)
        
        # 处理单个文件
        elif isinstance(source, str):
            ext = Path(source).suffix.lower()
            if ext in self._loaders:
                documents = self.load_file(source, **kwargs)
            else:
                documents = self.load_text(source, metadata)
        
        else:
            raise ValueError(f"不支持的 source 类型: {type(source)}")
        
        print(f"\n📄 共加载 {len(documents)} 个原始文档")
        
        if not documents:
            return []
        
        split_docs = self.split_documents(documents)
        print(f"✂️  分割为 {len(split_docs)} 个文档块")
        
        avg_size = sum(len(d.page_content) for d in split_docs) / len(split_docs)
        print(f"📊 平均块大小: {avg_size:.0f} 字符")
        
        return split_docs
```

#### document_loader/__init__.py
```python
"""文档加载器包"""
from .base import BaseDocumentLoader
from .processor import DocumentProcessor
from .text_utils import TextCleaner, normalize_whitespace
from .loaders import (
    TextFileLoader, PDFLoader, MarkdownLoader, DocxLoader,
    HTMLLoader, JSONLoader, CSVLoader, StringLoader
)

# 便捷函数
def load_document(
    source,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    **kwargs
):
    """便捷函数：加载并处理文档"""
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
```

---

### 3.3 vector_store/ 包

#### vector_store/base.py
```python
"""向量存储抽象基类"""
from abc import ABC, abstractmethod
from typing import List, Optional, Any
from langchain_core.documents import Document


class BaseVectorStore(ABC):
    """向量存储抽象基类"""
    
    @abstractmethod
    def add_documents(self, documents: List[Document]) -> None:
        """添加文档到向量存储"""
        pass
    
    @abstractmethod
    def similarity_search(
        self, 
        query: str, 
        k: int = 4,
        filter_dict: Optional[dict] = None
    ) -> List[Document]:
        """相似度搜索"""
        pass
    
    @abstractmethod
    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter_dict: Optional[dict] = None
    ) -> List[tuple]:
        """相似度搜索（带分数）"""
        pass
    
    @abstractmethod
    def get_retriever(self, search_kwargs: Optional[dict] = None):
        """获取检索器"""
        pass
    
    @abstractmethod
    def get_collection_stats(self) -> dict:
        """获取集合统计信息"""
        pass
```

#### vector_store/embeddings.py
```python
"""嵌入模型管理"""
from langchain_ollama import OllamaEmbeddings
from core.config import Config


class EmbeddingsFactory:
    """嵌入模型工厂"""
    
    _instances: dict[str, OllamaEmbeddings] = {}
    
    @classmethod
    def get_embeddings(
        cls,
        model: str = None,
        base_url: str = None
    ) -> OllamaEmbeddings:
        """获取或创建嵌入模型实例（单例模式）"""
        model = model or Config.embedding.model
        base_url = base_url or Config.embedding.base_url
        
        key = f"{model}@{base_url}"
        
        if key not in cls._instances:
            print(f"🔄 正在连接 Ollama 嵌入模型: {model}")
            cls._instances[key] = OllamaEmbeddings(
                model=model,
                base_url=base_url
            )
        
        return cls._instances[key]
    
    @classmethod
    def clear_cache(cls) -> None:
        """清除缓存"""
        cls._instances.clear()
```

#### vector_store/cache_manager.py
```python
"""哈希缓存管理"""
import json
import os
from typing import Set
from core.config import Config
from core.utils import compute_hash


class HashCacheManager:
    """文档哈希缓存管理器
    
    使用三级缓存策略：
    1. 内存缓存（运行时）
    2. 文件缓存（持久化）
    3. 数据库查询（后备）
    """
    
    def __init__(self, cache_file: str = None):
        self.cache_file = cache_file or Config.vector_store.cache_file
        self._memory_cache: Set[str] = set()
    
    def compute_hash(self, content: str) -> str:
        """计算内容哈希"""
        return compute_hash(content, algorithm="md5")
    
    def load_from_file(self) -> Set[str]:
        """从文件加载缓存"""
        if not os.path.exists(self.cache_file):
            return set()
        
        try:
            with open(self.cache_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                return set(data.get("hashes", []))
        except (json.JSONDecodeError, IOError) as e:
            print(f"⚠️  加载缓存文件失败: {e}")
            return set()
    
    def save_to_file(self, hashes: Set[str] = None) -> None:
        """保存缓存到文件"""
        hashes = hashes or self._memory_cache
        
        try:
            with open(self.cache_file, "w", encoding="utf-8") as f:
                json.dump(
                    {"hashes": list(hashes), "count": len(hashes)},
                    f,
                    ensure_ascii=False,
                    indent=2
                )
            print(f"💾 缓存已保存: {self.cache_file} ({len(hashes)} 个哈希值)")
        except IOError as e:
            print(f"⚠️  保存缓存失败: {e}")
    
    def get_cached_hashes(self) -> Set[str]:
        """获取缓存的哈希值（优先内存）"""
        if self._memory_cache:
            return self._memory_cache
        
        file_cache = self.load_from_file()
        self._memory_cache = file_cache
        return file_cache
    
    def add_hash(self, content_hash: str) -> None:
        """添加哈希值到缓存"""
        self._memory_cache.add(content_hash)
    
    def add_hashes(self, hashes: Set[str]) -> None:
        """批量添加哈希值"""
        self._memory_cache.update(hashes)
    
    def is_cached(self, content_hash: str) -> bool:
        """检查哈希是否已缓存"""
        return content_hash in self.get_cached_hashes()
    
    def clear(self) -> None:
        """清除缓存"""
        self._memory_cache.clear()
        if os.path.exists(self.cache_file):
            os.remove(self.cache_file)
    
    def sync_with_db(self, get_hashes_func) -> Set[str]:
        """从数据库同步缓存"""
        db_hashes = get_hashes_func()
        self._memory_cache = db_hashes
        self.save_to_file()
        return db_hashes
```

#### vector_store/chroma_store.py
```python
"""Chroma 向量存储实现"""
import os
from typing import List, Optional, Callable
from langchain_chroma import Chroma
from langchain_core.documents import Document

from .base import BaseVectorStore
from .embeddings import EmbeddingsFactory
from .cache_manager import HashCacheManager
from core.config import Config


class ChromaVectorStore(BaseVectorStore):
    """Chroma 向量存储实现"""
    
    def __init__(
        self,
        persist_directory: str = None,
        collection_name: str = None,
        embedding_model: str = None,
        base_url: str = None,
        cache_file: str = None
    ):
        self.persist_directory = persist_directory or Config.vector_store.persist_directory
        self.collection_name = collection_name or Config.vector_store.collection_name
        
        self.embeddings = EmbeddingsFactory.get_embeddings(
            model=embedding_model,
            base_url=base_url
        )
        
        self.cache_manager = HashCacheManager(cache_file)
        self._vector_store: Optional[Chroma] = None
    
    def _load_or_create(self) -> Chroma:
        """加载或创建向量存储"""
        if self._vector_store is not None:
            return self._vector_store
        
        if os.path.exists(self.persist_directory):
            print(f"📂 加载向量存储: {self.persist_directory}")
            self._vector_store = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
                collection_name=self.collection_name
            )
        
        return self._vector_store
    
    def add_documents(self, documents: List[Document]) -> dict:
        """增量添加文档"""
        print("\n" + "="*50)
        print("📚 开始更新向量存储")
        print("="*50)
        
        if not documents:
            return self._create_stats(0, 0, 0)
        
        print(f"📄 接收到 {len(documents)} 个文档块")
        
        # 加载已有存储
        self._load_or_create()
        
        # 去重过滤
        new_docs, skipped = self._filter_new_documents(documents)
        
        if new_docs:
            self._add_to_store(new_docs)
            self._update_cache(new_docs)
        else:
            print("📋 所有文档已存在，无需添加")
        
        result = self._create_stats(len(documents), len(new_docs), skipped)
        self._print_stats(result)
        
        return result
    
    def _filter_new_documents(self, documents: List[Document]) -> tuple:
        """过滤已存在的文档"""
        cached_hashes = self.cache_manager.get_cached_hashes()
        new_docs = []
        skipped = 0
        
        for doc in documents:
            content_hash = doc.metadata.get("content_hash")
            if content_hash is None:
                content_hash = self.cache_manager.compute_hash(doc.page_content)
                doc.metadata["content_hash"] = content_hash
            
            if self.cache_manager.is_cached(content_hash):
                skipped += 1
            else:
                new_docs.append(doc)
        
        return new_docs, skipped
    
    def _add_to_store(self, documents: List[Document]) -> None:
        """添加文档到存储"""
        if self._vector_store is None:
            print(f"🆕 创建向量存储，添加 {len(documents)} 个文档...")
            self._vector_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=self.persist_directory,
                collection_name=self.collection_name
            )
        else:
            print(f"➕ 添加 {len(documents)} 个新文档...")
            self._vector_store.add_documents(documents)
    
    def _update_cache(self, documents: List[Document]) -> None:
        """更新缓存"""
        for doc in documents:
            self.cache_manager.add_hash(doc.metadata.get("content_hash"))
        self.cache_manager.save_to_file()
    
    def _create_stats(self, processed: int, added: int, skipped: int) -> dict:
        """创建统计信息"""
        return {
            "processed": processed,
            "added": added,
            "skipped": skipped,
            "total_in_store": len(self.cache_manager.get_cached_hashes())
        }
    
    def _print_stats(self, stats: dict) -> None:
        """打印统计信息"""
        print("\n" + "="*50)
        print("✅ 向量存储更新完成")
        print(f"   处理文档块: {stats['processed']}")
        print(f"   新增文档: {stats['added']}")
        print(f"   跳过重复: {stats['skipped']}")
        print(f"   存储总量: {stats['total_in_store']}")
        print("="*50)
    
    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter_dict: Optional[dict] = None
    ) -> List[Document]:
        """相似度搜索"""
        if self._vector_store is None:
            raise ValueError("向量存储未初始化")
        
        return self._vector_store.similarity_search(
            query=query, k=k, filter=filter_dict
        )
    
    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter_dict: Optional[dict] = None
    ) -> List[tuple]:
        """相似度搜索（带分数）"""
        if self._vector_store is None:
            raise ValueError("向量存储未初始化")
        
        return self._vector_store.similarity_search_with_score(
            query=query, k=k, filter=filter_dict
        )
    
    def get_retriever(self, search_kwargs: Optional[dict] = None):
        """获取检索器"""
        if self._vector_store is None:
            raise ValueError("向量存储未初始化")
        
        search_kwargs = search_kwargs or {"k": 4}
        return self._vector_store.as_retriever(search_kwargs=search_kwargs)
    
    def get_collection_stats(self) -> dict:
        """获取集合统计"""
        if self._vector_store is None:
            raise ValueError("向量存储未初始化")
        
        collection = self._vector_store._collection
        return {
            "collection_name": self.collection_name,
            "document_count": collection.count(),
            "persist_directory": self.persist_directory
        }
```

#### vector_store/__init__.py
```python
"""向量存储包"""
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
```

---

### 3.4 rag/ 包

#### rag/prompts.py
```python
"""RAG 提示模板"""

# 基础 RAG 提示模板
DEFAULT_RAG_TEMPLATE = """基于以下检索到的上下文信息，回答用户的问题。
如果上下文中没有相关信息，请明确说明"根据提供的文档，我无法找到相关信息"。
不要编造信息。

上下文信息：
{context}

用户问题：{question}

请用中文回答，保持回答简洁且准确。"""

# 对话式 RAG 提示模板
CONVERSATIONAL_TEMPLATE = """基于以下检索到的上下文信息和对话历史，回答用户的问题。
如果上下文中没有相关信息，请明确说明"根据提供的文档，我无法找到相关信息"。
不要编造信息。

对话历史：
{chat_history}

上下文信息：
{context}

用户问题：{question}

请用中文回答，保持回答简洁且准确。"""

# 其他模板...
SUMMARIZE_TEMPLATE = """请对以下内容进行总结：

{context}

总结（简洁准确）："""
```

#### rag/base.py
```python
"""RAG 链抽象基类"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Union, Tuple, Optional
from langchain_core.documents import Document


class BaseRAGChain(ABC):
    """RAG 链抽象基类"""
    
    def __init__(self, retriever):
        self.retriever = retriever
        self.chat_history: List[Dict[str, str]] = []
    
    @abstractmethod
    def query(
        self,
        question: str,
        return_sources: bool = False
    ) -> Union[str, Tuple[str, List[Document]]]:
        """执行查询"""
        pass
    
    @abstractmethod
    def query_with_context(self, question: str) -> Dict[str, Any]:
        """执行查询并返回完整上下文"""
        pass
    
    def clear_history(self) -> None:
        """清除对话历史"""
        self.chat_history = []
        print("✅ 对话历史已清除")
    
    def get_chat_history(self) -> List[Dict[str, str]]:
        """获取对话历史"""
        return self.chat_history
    
    def _format_documents(self, docs: List[Document]) -> str:
        """格式化文档列表"""
        formatted = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "未知来源")
            content = doc.page_content.strip()
            formatted.append(f"[{i}] 来源: {source}\n{content}")
        return "\n\n---\n\n".join(formatted)
```

#### rag/chain.py
```python
"""RAG 链实现"""
from typing import Optional, List, Dict, Any, Union, Tuple
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama

from .base import BaseRAGChain
from .prompts import DEFAULT_RAG_TEMPLATE
from core.config import Config


class RAGChain(BaseRAGChain):
    """标准 RAG 问答链"""
    
    def __init__(
        self,
        retriever,
        model_name: str = None,
        temperature: float = None,
        base_url: str = None,
        custom_prompt: Optional[str] = None
    ):
        super().__init__(retriever)
        
        model_name = model_name or Config.llm.model
        temperature = temperature if temperature is not None else Config.llm.temperature
        base_url = base_url or Config.llm.base_url
        
        print(f"🔄 正在连接 Ollama LLM: {model_name}")
        print(f"   服务地址: {base_url}")
        
        self.llm = ChatOllama(
            model=model_name,
            temperature=temperature,
            base_url=base_url
        )
        
        self.prompt = ChatPromptTemplate.from_template(
            custom_prompt or DEFAULT_RAG_TEMPLATE
        )
        
        self.chain = self._build_chain()
    
    def _build_chain(self):
        """构建处理链"""
        def retrieve_and_format(question: str) -> Dict[str, Any]:
            docs = self.retriever.invoke(question)
            context = self._format_documents(docs)
            return {
                "context": context,
                "question": question,
                "source_documents": docs
            }
        
        return (
            RunnableLambda(retrieve_and_format)
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
    
    def query(
        self,
        question: str,
        return_sources: bool = False
    ) -> Union[str, Tuple[str, List[Document]]]:
        """执行查询"""
        print(f"\n🔍 检索相关信息...")
        
        docs = self.retriever.invoke(question)
        context = self._format_documents(docs)
        
        print(f"✓ 找到 {len(docs)} 个相关文档块")
        print("🤖 生成回答...")
        
        response = self.chain.invoke(question)
        
        self.chat_history.append({"human": question, "ai": response})
        
        if return_sources:
            return response, docs
        return response
    
    def query_with_context(self, question: str) -> Dict[str, Any]:
        """执行查询并返回完整上下文"""
        docs = self.retriever.invoke(question)
        context = self._format_documents(docs)
        answer = self.chain.invoke(question)
        
        self.chat_history.append({"human": question, "ai": answer})
        
        return {
            "question": question,
            "answer": answer,
            "source_documents": docs,
            "context": context
        }
```

#### rag/conversational.py
```python
"""对话式 RAG 链"""
from typing import Optional, Dict, Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama

from .base import BaseRAGChain
from .prompts import CONVERSATIONAL_TEMPLATE
from core.config import Config


class ConversationalRAGChain(BaseRAGChain):
    """支持对话历史的 RAG 链"""
    
    def __init__(
        self,
        retriever,
        model_name: str = None,
        temperature: float = None,
        base_url: str = None,
        max_history: int = 5
    ):
        self.max_history = max_history
        super().__init__(retriever)
        
        model_name = model_name or Config.llm.model
        temperature = temperature if temperature is not None else Config.llm.temperature
        base_url = base_url or Config.llm.base_url
        
        self.llm = ChatOllama(
            model=model_name,
            temperature=temperature,
            base_url=base_url
        )
        
        self.prompt = ChatPromptTemplate.from_template(CONVERSATIONAL_TEMPLATE)
        self.chain = self._build_chain()
    
    def _format_chat_history(self) -> str:
        """格式化对话历史"""
        if not self.chat_history:
            return "暂无对话历史"
        
        formatted = []
        for turn in self.chat_history[-self.max_history:]:
            formatted.append(f"用户: {turn['human']}")
            formatted.append(f"助手: {turn['ai']}")
        
        return "\n".join(formatted)
    
    def _build_chain(self):
        """构建处理链"""
        def retrieve_and_format(question: str) -> Dict[str, Any]:
            docs = self.retriever.invoke(question)
            context = self._format_documents(docs)
            chat_history = self._format_chat_history()
            
            return {
                "context": context,
                "question": question,
                "chat_history": chat_history,
                "source_documents": docs
            }
        
        return (
            RunnableLambda(retrieve_and_format)
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
    
    def query(self, question: str, return_sources: bool = False):
        """执行查询"""
        from langchain_core.documents import Document
        from typing import List, Tuple, Union
        
        docs = self.retriever.invoke(question)
        answer = self.chain.invoke(question)
        
        self.chat_history.append({"human": question, "ai": answer})
        
        if return_sources:
            return answer, docs
        return answer
    
    def query_with_context(self, question: str) -> Dict[str, Any]:
        """执行查询并返回完整上下文"""
        docs = self.retriever.invoke(question)
        answer = self.chain.invoke(question)
        
        self.chat_history.append({"human": question, "ai": answer})
        
        return {
            "question": question,
            "answer": answer,
            "source_documents": docs,
            "context": self._format_documents(docs)
        }
```

#### rag/__init__.py
```python
"""RAG 链包"""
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
```

---

### 3.5 legacy/ 向后兼容模块

#### legacy/document_loader.py
```python
"""
⚠️ 已弃用：此文件仅用于向后兼容
请使用新的导入方式: from document_loader import DocumentProcessor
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

__all__ = ["DocumentProcessor", "BaseDocumentLoader", "load_document", "TextCleaner"]
```

#### legacy/vector_store.py
```python
"""
⚠️ 已弃用：此文件仅用于向后兼容
请使用新的导入方式: from vector_store import ChromaVectorStore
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
```

#### legacy/rag_chain.py
```python
"""
⚠️ 已弃用：此文件仅用于向后兼容
请使用新的导入方式: from rag import RAGChain, ConversationalRAGChain
"""
import warnings

warnings.warn(
    "rag_chain.py 已弃用，请使用 `from rag import RAGChain, ConversationalRAGChain`",
    DeprecationWarning,
    stacklevel=2
)

from rag import RAGChain, ConversationalRAGChain, BaseRAGChain

__all__ = ["RAGChain", "ConversationalRAGChain", "BaseRAGChain"]
```

---

## 4. 类依赖关系图

```mermaid
graph TB
    subgraph core[core 包]
        Config[Config<br/>配置管理]
        Utils[utils<br/>工具函数]
    end
    
    subgraph doc_loader[document_loader 包]
        BaseLoader[BaseDocumentLoader<br/>抽象基类]
        Processor[DocumentProcessor<br/>主处理器]
        TextUtils[TextCleaner<br/>文本清理]
        
        subgraph loaders[loaders/]
            TextLoader[TextFileLoader]
            PDFLoader[PDFLoader]
            MarkdownLoader[MarkdownLoader]
            DocxLoader[DocxLoader]
            HTMLLoader[HTMLLoader]
            JSONLoader[JSONLoader]
            CSVLoader[CSVLoader]
            StringLoader[StringLoader]
        end
    end
    
    subgraph vector_store[vector_store 包]
        BaseVS[BaseVectorStore<br/>抽象基类]
        ChromaVS[ChromaVectorStore<br/>实现]
        CacheMgr[HashCacheManager<br/>缓存管理]
        Embeddings[EmbeddingsFactory<br/>嵌入模型]
    end
    
    subgraph rag[rag 包]
        BaseRAG[BaseRAGChain<br/>抽象基类]
        RAG[RAGChain<br/>标准实现]
        ConvRAG[ConversationalRAGChain<br/>对话式]
        Prompts[Prompts<br/>提示模板]
    end
    
    Config --> doc_loader
    Config --> vector_store
    Config --> rag
    
    BaseLoader --> TextLoader
    BaseLoader --> PDFLoader
    BaseLoader --> MarkdownLoader
    BaseLoader --> DocxLoader
    BaseLoader --> HTMLLoader
    BaseLoader --> JSONLoader
    BaseLoader --> CSVLoader
    BaseLoader --> StringLoader
    
    Processor --> BaseLoader
    Processor --> TextUtils
    Processor -.-> TextLoader
    Processor -.-> PDFLoader
    
    BaseVS --> ChromaVS
    ChromaVS --> CacheMgr
    ChromaVS --> Embeddings
    ChromaVS --> Utils
    
    BaseRAG --> RAG
    BaseRAG --> ConvRAG
    RAG --> Prompts
    ConvRAG --> Prompts
    
    main[main.py] --> Processor
    main --> ChromaVS
    main --> RAG
```

---

## 5. 向后兼容方案

### 5.1 兼容性策略

1. **渐进式迁移**（推荐）：
   - 第一步：创建新包结构，保留原文件作为代理
   - 第二步：更新内部代码引用新包
   - 第三步：标记原文件为弃用（添加 DeprecationWarning）
   - 第四步：在主要版本更新时移除原文件

2. **代理模式实现**：
   - 原文件导入新包并导出相同 API
   - 添加弃用警告提示用户迁移

### 5.2 迁移时间表建议

| 阶段 | 时间 | 动作 |
|------|------|------|
| 第1阶段 | 立即 | 创建新包，原文件添加代理和弃用警告 |
| 第2阶段 | 1-2周后 | 更新文档，推荐使用新 API |
| 第3阶段 | 1个月后 | 移除原文件中的代理，只保留导入语句 |
| 第4阶段 | 主要版本更新时 | 完全移除原文件 |

### 5.3 迁移代码示例

```python
# 旧代码（弃用）
from document_loader import DocumentProcessor
from vector_store import VectorStoreManager
from rag_chain import RAGChain

# 新代码（推荐）
from document_loader import DocumentProcessor
from vector_store import ChromaVectorStore  # 或使用别名 VectorStoreManager
from rag import RAGChain
```

---

## 6. 实施计划

### Phase 1: 基础设施
1. [ ] 创建目录结构
2. [ ] 实现 `core/config.py` 和 `core/utils.py`
3. [ ] 设置 `__init__.py` 导出

### Phase 2: document_loader 包
1. [ ] 实现 `base.py` 抽象基类
2. [ ] 迁移所有加载器到 `loaders/`
3. [ ] 实现 `text_utils.py`
4. [ ] 重构 `processor.py`

### Phase 3: vector_store 包
1. [ ] 实现 `base.py` 抽象基类
2. [ ] 实现 `embeddings.py`
3. [ ] 实现 `cache_manager.py`
4. [ ] 重构 `chroma_store.py`

### Phase 4: rag 包
1. [ ] 提取 `prompts.py`
2. [ ] 实现 `base.py` 抽象基类
3. [ ] 重构 `chain.py`
4. [ ] 重构 `conversational.py`

### Phase 5: 向后兼容
1. [ ] 创建 `legacy/` 目录
2. [ ] 添加代理模块和弃用警告
3. [ ] 测试兼容性

### Phase 6: 验证和清理
1. [ ] 运行完整测试
2. [ ] 更新文档
3. [ ] 验证 `main.py` 正常工作

---

## 7. 预期收益

| 指标 | 重构前 | 重构后 | 收益 |
|------|--------|--------|------|
| 最大文件行数 | 815 | ~200 | 降低 75% |
| 每个类的职责数 | 3-5 | 1 | 单一职责 |
| 新增格式的难度 | 修改大文件 | 新增小文件 | 扩展性↑ |
| 测试隔离性 | 差 | 好 | 可测试性↑ |
| 代码复用 | 受限 | 灵活 | 复用性↑ |
