"""
文档加载和分割模块
用于加载各种格式的文档并将其分割成适合处理的块
LangChain 1.x 版本

支持格式：
- TXT - 文本文件
- PDF - PDF 文档
- Markdown (.md) - Markdown 文件
- Word (.docx) - Word 文档
- HTML (.html, .htm) - HTML 文件
- JSON (.json) - JSON 文件（支持指定字段）
- CSV (.csv) - CSV 文件（支持指定列）
- 直接文本字符串
"""

import json
import csv
import re
from typing import List, Optional, Dict, Any, Union, Sequence
from pathlib import Path
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import os

# 导入新格式支持的库（可选依赖）
try:
    import markdown  # type: ignore
    MARKDOWN_AVAILABLE = True
except ImportError:
    MARKDOWN_AVAILABLE = False

try:
    from docx import Document as DocxDocument  # type: ignore
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

try:
    from bs4 import BeautifulSoup  # type: ignore
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False


class DocumentProcessor:
    """文档处理器：加载和分割文档，支持多种格式"""
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: Optional[List[str]] = None,
        remove_extra_spaces: bool = True,
        remove_empty_lines: bool = True
    ):
        """
        初始化文档处理器
        
        Args:
            chunk_size: 每个文本块的大小（字符数）
            chunk_overlap: 相邻文本块之间的重叠字符数
            separators: 用于分割文本的分隔符列表
            remove_extra_spaces: 是否移除多余的空格
            remove_empty_lines: 是否移除空行
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.remove_extra_spaces = remove_extra_spaces
        self.remove_empty_lines = remove_empty_lines
        
        # 默认分隔符：按段落、句子、单词、字符的顺序尝试分割
        if separators is None:
            separators = ["\n\n", "\n", "。", " ", ""]
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            length_function=len,
            is_separator_regex=False
        )
        
        # 支持的文件扩展名映射
        self.loader_map = {
            '.txt': self.load_text_file,
            '.pdf': self.load_pdf_file,
            '.md': self.load_markdown,
            '.markdown': self.load_markdown,
            '.docx': self.load_docx,
            '.html': self.load_html,
            '.htm': self.load_html,
            '.json': self.load_json,
            '.csv': self.load_csv,
        }
    
    # ==================== 文本预处理功能 ====================
    
    def clean_text(self, text: str) -> str:
        """
        清理文本，移除多余空白和空行
        
        Args:
            text: 原始文本
            
        Returns:
            清理后的文本
        """
        if not text:
            return ""
        
        # 规范化空白字符
        text = self.normalize_whitespace(text)
        
        # 移除空行
        if self.remove_empty_lines:
            lines = text.split('\n')
            lines = [line for line in lines if line.strip()]
            text = '\n'.join(lines)
        
        return text.strip()
    
    def normalize_whitespace(self, text: str) -> str:
        """
        规范化空白字符
        
        Args:
            text: 原始文本
            
        Returns:
            规范化后的文本
        """
        if not text:
            return ""
        
        # 将多个连续空格替换为单个空格
        if self.remove_extra_spaces:
            text = re.sub(r' +', ' ', text)
            text = re.sub(r'\t+', ' ', text)
        
        return text.strip()
    
    def _apply_text_cleanup(self, documents: List[Document]) -> List[Document]:
        """对文档列表应用文本清理"""
        for doc in documents:
            doc.page_content = self.clean_text(doc.page_content)
        return documents
    
    # ==================== 基础加载器 ====================
    
    def load_text_file(self, file_path: str) -> List[Document]:
        """
        加载文本文件
        
        Args:
            file_path: 文本文件路径
            
        Returns:
            文档列表
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        loader = TextLoader(file_path, encoding='utf-8')
        documents = loader.load()
        documents = self._apply_text_cleanup(documents)
        return documents
    
    def load_pdf_file(self, file_path: str) -> List[Document]:
        """
        加载 PDF 文件
        
        Args:
            file_path: PDF 文件路径
            
        Returns:
            文档列表
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        documents = self._apply_text_cleanup(documents)
        return documents
    
    # ==================== 新增格式加载器 ====================
    
    def load_markdown(self, file_path: str) -> List[Document]:
        """
        加载 Markdown 文件
        
        Args:
            file_path: Markdown 文件路径
            
        Returns:
            文档列表
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 将 Markdown 转换为纯文本（可选，默认保留 Markdown 语法）
            if MARKDOWN_AVAILABLE:
                # 如果需要提取纯文本，可以使用以下方式
                # html = markdown.markdown(content)
                # soup = BeautifulSoup(html, 'html.parser')
                # text = soup.get_text()
                pass
            
            # 清理文本
            content = self.clean_text(content)
            
            # 创建 Document 对象
            doc = Document(
                page_content=content,
                metadata={
                    'source': file_path,
                    'file_type': 'markdown',
                    'title': Path(file_path).stem
                }
            )
            
            return [doc]
            
        except Exception as e:
            raise Exception(f"加载 Markdown 文件失败 {file_path}: {e}")
    
    def load_docx(self, file_path: str) -> List[Document]:
        """
        加载 Word (.docx) 文件
        
        Args:
            file_path: Word 文件路径
            
        Returns:
            文档列表
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        if not DOCX_AVAILABLE:
            raise ImportError("请安装 python-docx: pip install python-docx")
        
        try:
            doc = DocxDocument(file_path)
            
            # 提取所有段落的文本
            paragraphs = []
            for para in doc.paragraphs:
                if para.text.strip():
                    paragraphs.append(para.text)
            
            # 合并段落
            content = '\n\n'.join(paragraphs)
            
            # 清理文本
            content = self.clean_text(content)
            
            # 提取文档属性（元数据）
            metadata = {
                'source': file_path,
                'file_type': 'docx',
                'title': doc.core_properties.title or Path(file_path).stem,
                'author': doc.core_properties.author or '',
                'created': str(doc.core_properties.created) if doc.core_properties.created else '',
                'modified': str(doc.core_properties.modified) if doc.core_properties.modified else '',
            }
            
            document = Document(
                page_content=content,
                metadata=metadata
            )
            
            return [document]
            
        except Exception as e:
            raise Exception(f"加载 Word 文件失败 {file_path}: {e}")
    
    def load_html(self, file_path: str) -> List[Document]:
        """
        加载 HTML 文件
        
        Args:
            file_path: HTML 文件路径
            
        Returns:
            文档列表
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        if not BS4_AVAILABLE:
            raise ImportError("请安装 beautifulsoup4: pip install beautifulsoup4")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                html_content = f.read()
            
            soup = BeautifulSoup(html_content, 'lxml')
            
            # 移除 script 和 style 标签
            for script in soup(["script", "style"]):
                script.decompose()
            
            # 获取标题
            title = ""
            title_tag = soup.find('title')
            if title_tag:
                title = title_tag.get_text(strip=True)
            
            h1_tag = soup.find('h1')
            if not title and h1_tag:
                title = h1_tag.get_text(strip=True)
            
            # 提取文本内容
            text = soup.get_text(separator='\n', strip=True)
            
            # 清理文本
            text = self.clean_text(text)
            
            # 创建 Document
            document = Document(
                page_content=text,
                metadata={
                    'source': file_path,
                    'file_type': 'html',
                    'title': title or Path(file_path).stem
                }
            )
            
            return [document]
            
        except Exception as e:
            raise Exception(f"加载 HTML 文件失败 {file_path}: {e}")
    
    def load_json(
        self,
        file_path: str,
        text_fields: Optional[List[str]] = None,
        json_path: Optional[str] = None
    ) -> List[Document]:
        """
        加载 JSON 文件
        
        Args:
            file_path: JSON 文件路径
            text_fields: 要提取的文本字段列表，默认 ['text', 'content']
            json_path: JSON 中的路径，用于提取特定部分（如 'data.articles'）
            
        Returns:
            文档列表
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        if text_fields is None:
            text_fields = ['text', 'content', 'body', 'description', 'summary']
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 如果指定了 json_path，提取特定部分
            if json_path:
                for key in json_path.split('.'):
                    data = data.get(key, {})
            
            documents = []
            
            # 处理数组
            if isinstance(data, list):
                for i, item in enumerate(data):
                    content, metadata = self._extract_from_json_item(
                        item, text_fields, i
                    )
                    if content:
                        content = self.clean_text(content)
                        doc = Document(
                            page_content=content,
                            metadata={
                                **metadata,
                                'source': file_path,
                                'file_type': 'json',
                                'index': i
                            }
                        )
                        documents.append(doc)
            else:
                # 处理单个对象
                content, metadata = self._extract_from_json_item(data, text_fields, 0)
                if content:
                    content = self.clean_text(content)
                    doc = Document(
                        page_content=content,
                        metadata={
                            **metadata,
                            'source': file_path,
                            'file_type': 'json'
                        }
                    )
                    documents.append(doc)
            
            return documents
            
        except Exception as e:
            raise Exception(f"加载 JSON 文件失败 {file_path}: {e}")
    
    def _extract_from_json_item(
        self,
        item: Any,
        text_fields: List[str],
        index: int
    ) -> tuple:
        """从 JSON 项中提取内容和元数据"""
        content = ""
        metadata = {}
        
        if isinstance(item, dict):
            # 尝试找到文本字段
            for field in text_fields:
                if field in item and isinstance(item[field], str):
                    content = item[field]
                    break
            
            # 如果没有找到指定字段，尝试所有字符串字段
            if not content:
                for key, value in item.items():
                    if isinstance(value, str) and len(value) > 50:
                        content = value
                        break
            
            # 其余字段作为元数据
            metadata = {k: v for k, v in item.items() if k not in text_fields or v != content}
            
        elif isinstance(item, str):
            content = item
        
        return content, metadata
    
    def load_csv(
        self,
        file_path: str,
        text_columns: Optional[List[str]] = None,
        concat_columns: bool = True,
        delimiter: str = ',',
        encoding: str = 'utf-8'
    ) -> List[Document]:
        """
        加载 CSV 文件
        
        Args:
            file_path: CSV 文件路径
            text_columns: 要提取的列名列表，默认 ['text', 'content']
            concat_columns: 是否将多列合并为单个文档
            delimiter: 分隔符，默认为逗号
            encoding: 文件编码
            
        Returns:
            文档列表
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        if text_columns is None:
            text_columns = ['text', 'content', 'body', 'description']
        
        try:
            documents = []
            
            with open(file_path, 'r', encoding=encoding) as f:
                reader = csv.DictReader(f, delimiter=delimiter)
                headers = reader.fieldnames or []
                
                # 如果没有指定列，使用所有字符串列
                available_columns = [col for col in text_columns if col in headers]
                if not available_columns:
                    # 尝试推断文本列
                    available_columns = headers[:1] if headers else []
                
                for i, row in enumerate(reader):
                    if concat_columns:
                        # 合并指定列
                        content_parts = []
                        for col in available_columns:
                            if row.get(col):
                                content_parts.append(f"{row[col]}")
                        
                        content = '\n'.join(content_parts)
                        content = self.clean_text(content)
                        
                        if content:
                            doc = Document(
                                page_content=content,
                                metadata={
                                    'source': file_path,
                                    'file_type': 'csv',
                                    'row_index': i,
                                    **{k: v for k, v in row.items() if k not in available_columns}
                                }
                            )
                            documents.append(doc)
                    else:
                        # 每列作为独立文档
                        for col in available_columns:
                            if row.get(col):
                                content = self.clean_text(row[col])
                                doc = Document(
                                    page_content=content,
                                    metadata={
                                        'source': file_path,
                                        'file_type': 'csv',
                                        'row_index': i,
                                        'column': col,
                                        **{k: v for k, v in row.items() if k != col}
                                    }
                                )
                                documents.append(doc)
            
            return documents
            
        except Exception as e:
            raise Exception(f"加载 CSV 文件失败 {file_path}: {e}")
    
    # ==================== 直接文本处理 ====================
    
    def load_text_string(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        直接从文本字符串加载
        
        Args:
            text: 文本字符串
            metadata: 可选的元数据字典
            
        Returns:
            文档列表
        """
        if not text:
            return []
        
        # 清理文本
        text = self.clean_text(text)
        
        # 创建元数据
        if metadata is None:
            metadata = {}
        
        metadata['source'] = metadata.get('source', 'text_string')
        metadata['file_type'] = 'text'
        
        document = Document(
            page_content=text,
            metadata=metadata
        )
        
        return [document]
    
    # ==================== 通用加载方法 ====================
    
    def _load_file(self, file_path: str, **kwargs) -> List[Document]:
        """
        根据文件扩展名自动选择加载器
        
        Args:
            file_path: 文件路径
            **kwargs: 传递给特定加载器的额外参数
            
        Returns:
            文档列表
        """
        file_path = str(file_path)
        ext = Path(file_path).suffix.lower()
        
        if ext not in self.loader_map:
            raise ValueError(f"不支持的文件格式: {ext}")
        
        loader = self.loader_map[ext]
        
        # 为特定格式传递额外参数
        if ext == '.json' and 'text_fields' in kwargs:
            return loader(file_path, text_fields=kwargs.get('text_fields'))
        elif ext == '.csv':
            return loader(
                file_path,
                text_columns=kwargs.get('text_columns'),
                concat_columns=kwargs.get('concat_columns', True)
            )
        
        return loader(file_path)
    
    def load_directory(
        self,
        directory_path: str,
        recursive: bool = False,
        **kwargs
    ) -> List[Document]:
        """
        加载目录中的所有支持格式的文件
        
        Args:
            directory_path: 目录路径
            recursive: 是否递归加载子目录
            **kwargs: 传递给加载器的额外参数
            
        Returns:
            文档列表
        """
        all_documents = []
        
        if not os.path.exists(directory_path):
            raise FileNotFoundError(f"目录不存在: {directory_path}")
        
        if recursive:
            pattern = "**/*"
        else:
            pattern = "*"
        
        path = Path(directory_path)
        supported_exts = self.loader_map.keys()
        
        for file_path in path.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in supported_exts:
                try:
                    docs = self._load_file(str(file_path), **kwargs)
                    all_documents.extend(docs)
                    print(f"✓ 已加载文件: {file_path.name}")
                except Exception as e:
                    print(f"✗ 加载文件失败 {file_path.name}: {e}")
        
        return all_documents
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        将文档分割成小块
        
        Args:
            documents: 原始文档列表
            
        Returns:
            分割后的文档块列表
        """
        split_docs = self.text_splitter.split_documents(documents)
        
        # 添加元数据
        for i, doc in enumerate(split_docs):
            doc.metadata['chunk_id'] = i
            doc.metadata['chunk_size'] = len(doc.page_content)
        
        return split_docs
    
    def process(
        self,
        source: Union[str, Sequence[str], Sequence[Document]],
        is_directory: bool = False,
        is_text: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
        remove_extra_spaces: Optional[bool] = None,
        remove_empty_lines: Optional[bool] = None,
        **kwargs
    ) -> List[Document]:
        """
        完整的文档处理流程：加载并分割
        
        Args:
            source: 文件路径、目录路径、文件路径列表、文本字符串或 Document 列表
            is_directory: 是否为目录路径
            is_text: 是否为文本字符串（当 source 是字符串时）
            metadata: 文本字符串的元数据（当 is_text=True 时）
            remove_extra_spaces: 临时覆盖清理选项
            remove_empty_lines: 临时覆盖清理选项
            **kwargs: 传递给加载器的额外参数
            
        Returns:
            处理后的文档块列表
        """
        # 临时保存原始设置
        orig_remove_extra = self.remove_extra_spaces
        orig_remove_empty = self.remove_empty_lines
        
        # 应用临时设置
        if remove_extra_spaces is not None:
            self.remove_extra_spaces = remove_extra_spaces
        if remove_empty_lines is not None:
            self.remove_empty_lines = remove_empty_lines
        
        try:
            documents: List[Document] = []
            
            # 处理 Document 列表（直接传入已加载的文档）
            if isinstance(source, list) and len(source) > 0 and isinstance(source[0], Document):
                documents = list(source)
            
            # 处理文件路径列表
            elif isinstance(source, list):
                for file_path in source:
                    if not isinstance(file_path, str):
                        continue
                    try:
                        docs = self._load_file(file_path, **kwargs)
                        documents.extend(docs)
                    except Exception as e:
                        print(f"✗ 加载文件失败 {file_path}: {e}")
            
            # 处理文本字符串
            elif isinstance(source, str) and is_text:
                documents = self.load_text_string(source, metadata)
            
            # 处理目录
            elif is_directory and isinstance(source, str):
                documents = self.load_directory(source, **kwargs)
            
            # 处理单个文件
            elif isinstance(source, str):
                ext = Path(source).suffix.lower()
                if ext in self.loader_map:
                    documents = self._load_file(source, **kwargs)
                else:
                    # 默认为文本字符串
                    documents = self.load_text_string(source, metadata)
            
            else:
                raise ValueError(f"不支持的 source 类型: {type(source)}")
            
            print(f"\n📄 共加载 {len(documents)} 个原始文档")
            
            if not documents:
                return []
            
            # 分割文档
            split_docs = self.split_documents(documents)
            print(f"✂️  分割为 {len(split_docs)} 个文档块")
            
            avg_size = sum(len(d.page_content) for d in split_docs) / len(split_docs)
            print(f"📊 平均块大小: {avg_size:.0f} 字符")
            
            return split_docs
            
        finally:
            # 恢复原始设置
            self.remove_extra_spaces = orig_remove_extra
            self.remove_empty_lines = orig_remove_empty


# 便捷函数
def load_document(
    source: Union[str, Sequence[str]],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    **kwargs
) -> List[Document]:
    """
    便捷函数：加载并处理文档
    
    Args:
        source: 文件路径或文本字符串
        chunk_size: 块大小
        chunk_overlap: 块重叠
        **kwargs: 其他参数
        
    Returns:
        文档块列表
    """
    processor = DocumentProcessor(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return processor.process(source, **kwargs)


if __name__ == "__main__":
    # 测试文档处理器
    processor = DocumentProcessor(chunk_size=500, chunk_overlap=50)
    
    print("=" * 60)
    print("测试 1: 处理 data 目录")
    print("=" * 60)
    docs = processor.process("data", is_directory=True)
    
    # 显示前3个文档块
    print("\n=== 文档块示例 ===")
    for i, doc in enumerate(docs[:3]):
        print(f"\n块 {i+1}:")
        print(f"来源: {doc.metadata.get('source', 'Unknown')}")
        print(f"类型: {doc.metadata.get('file_type', 'Unknown')}")
        print(f"内容: {doc.page_content[:100]}...")
    
    # 测试文本字符串
    print("\n" + "=" * 60)
    print("测试 2: 处理文本字符串")
    print("=" * 60)
    test_text = """
    这是第一行测试文本。
    
    
    这里有多个空行。
    
    这是最后一行。
    """
    text_docs = processor.process(
        test_text,
        is_text=True,
        metadata={'title': '测试文本'}
    )
    print(f"\n原始文本长度: {len(test_text)}")
    print(f"处理后文档数: {len(text_docs)}")
    print(f"清理后内容:\n{text_docs[0].page_content}")
