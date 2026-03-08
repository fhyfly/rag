"""文档处理器主类"""
import os
from pathlib import Path
from typing import List, Optional, Union, Sequence, Type, Dict, Any
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    # 作为包的一部分导入
    from .base import BaseDocumentLoader
    from .text_utils import TextCleaner
except ImportError:
    # 直接运行模块时
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from document_loader.base import BaseDocumentLoader
    from document_loader.text_utils import TextCleaner


class DocumentProcessor:
    """文档处理器：协调加载、清理和分割
    
    主入口类，提供完整的文档处理流程：
    1. 根据文件类型选择对应的加载器
    2. 应用文本清理
    3. 分割文档为适当大小的块
    
    支持多种输入方式：
    - 单个文件路径
    - 目录路径（递归或非递归）
    - 文本字符串
    - 文件路径列表
    - Document 对象列表
    
    Example:
        >>> processor = DocumentProcessor(chunk_size=500, chunk_overlap=50)
        >>> 
        >>> # 处理目录
        >>> docs = processor.process("data/", is_directory=True)
        >>> 
        >>> # 处理单个文件
        >>> docs = processor.process("doc.txt")
        >>> 
        >>> # 处理文本字符串
        >>> docs = processor.process("文本内容", is_text=True)
    """
    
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
        self._loaders: Dict[str, Type[BaseDocumentLoader]] = {}
        self._register_default_loaders()
    
    def _register_default_loaders(self) -> None:
        """注册默认加载器
        
        自动导入并注册所有标准加载器。
        """
        from .loaders import (
            TextFileLoader, PDFLoader, MarkdownLoader, DocxLoader,
            HTMLLoader, JSONLoader, CSVLoader
        )
        
        loaders = [
            TextFileLoader, PDFLoader, MarkdownLoader, DocxLoader,
            HTMLLoader, JSONLoader, CSVLoader
        ]
        for loader_cls in loaders:
            # 创建临时实例获取支持的扩展名
            temp_instance = loader_cls("")
            for ext in temp_instance.supported_extensions:
                self._loaders[ext.lower()] = loader_cls
    
    def register_loader(self, extension: str, loader_cls: Type[BaseDocumentLoader]) -> None:
        """注册自定义加载器
        
        Args:
            extension: 文件扩展名（如 ".custom"）
            loader_cls: 加载器类，必须继承 BaseDocumentLoader
            
        Example:
            >>> from document_loader import BaseDocumentLoader
            >>> class MyLoader(BaseDocumentLoader):
            ...     @property
            ...     def supported_extensions(self): return [".xyz"]
            ...     def load(self): return []
            >>> 
            >>> processor.register_loader(".xyz", MyLoader)
        """
        self._loaders[extension.lower()] = loader_cls
    
    def load_file(self, file_path: str, **kwargs) -> List[Document]:
        """加载单个文件
        
        Args:
            file_path: 文件路径
            **kwargs: 传递给加载器的额外参数
            
        Returns:
            Document 对象列表
            
        Raises:
            ValueError: 不支持的文件格式
            FileNotFoundError: 文件不存在
        """
        from .loaders.string_loader import StringLoader
        
        ext = Path(file_path).suffix.lower()
        
        if ext not in self._loaders:
            raise ValueError(f"不支持的文件格式: {ext}，支持的格式: {list(self._loaders.keys())}")
        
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
        """加载目录中的所有文件
        
        Args:
            directory_path: 目录路径
            recursive: 是否递归加载子目录
            **kwargs: 传递给加载器的额外参数
            
        Returns:
            Document 对象列表
            
        Raises:
            FileNotFoundError: 目录不存在
        """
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
    
    def load_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Document]:
        """从字符串加载
        
        Args:
            text: 文本字符串
            metadata: 可选的元数据字典
            
        Returns:
            Document 对象列表
        """
        from .loaders.string_loader import StringLoader
        
        loader = StringLoader(text, metadata)
        documents = loader.load()
        return self.text_cleaner.clean_documents(documents)
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """分割文档
        
        Args:
            documents: 原始文档列表
            
        Returns:
            分割后的文档块列表（添加 chunk_id 和 chunk_size 元数据）
        """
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
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> List[Document]:
        """完整的处理流程：加载、清理并分割
        
        根据 source 类型自动选择处理方式：
        - Document 列表：直接分割
        - 字符串列表：作为文件路径列表处理
        - 字符串 + is_text=True：作为文本内容处理
        - 字符串 + is_directory=True：作为目录处理
        - 字符串（其他）：作为单个文件处理
        
        Args:
            source: 输入源
            is_directory: 是否为目录路径
            is_text: 是否为文本字符串
            metadata: 文本字符串的元数据（当 is_text=True 时）
            **kwargs: 传递给加载器的额外参数
            
        Returns:
            处理后的文档块列表
            
        Raises:
            ValueError: 不支持的 source 类型
        """
        documents: List[Document] = []
        
        # 处理 Document 列表
        if isinstance(source, list) and len(source) > 0 and isinstance(source[0], Document):
            documents = [doc for doc in source if isinstance(doc, Document)]
        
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
                # 默认识为文本字符串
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


if __name__ == "__main__":
    """测试 DocumentProcessor 功能"""
    print("=" * 60)
    print("测试 DocumentProcessor 文档处理器")
    print("=" * 60)
    
    try:
        # 测试 1: 初始化
        print("\n1. 测试初始化 DocumentProcessor...")
        processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)
        print(f"   ✓ 初始化成功")
        print(f"   - 支持的格式: {list(processor._loaders.keys())}")
        print(f"   - Chunk 大小: {processor.chunk_size}")
        print(f"   - Chunk 重叠: {processor.chunk_overlap}")
        
        # 测试 2: 从文本字符串加载
        print("\n2. 测试从文本字符串加载...")
        test_text = "这是第一段内容。\n\n这是第二段内容，用于测试文本分割功能。" * 3
        docs = processor.load_text(test_text, {"title": "测试文本"})
        print(f"   ✓ 加载了 {len(docs)} 个文档")
        print(f"   ✓ 文档内容长度: {len(docs[0].page_content)} 字符")
        print(f"   ✓ 文档元数据: {docs[0].metadata}")
        
        # 测试 3: 分割文档
        print("\n3. 测试文档分割...")
        long_doc = Document(
            page_content="这是测试内容。" * 50,
            metadata={"source": "test"}
        )
        split_docs = processor.split_documents([long_doc])
        print(f"   ✓ 分割为 {len(split_docs)} 个文档块")
        for i, doc in enumerate(split_docs[:3]):
            print(f"      Chunk {i}: {doc.metadata.get('chunk_size')} 字符")
        
        # 测试 4: process 方法处理文本
        print("\n4. 测试 process 方法处理文本...")
        text_input = "机器学习和深度学习是人工智能的重要分支。" * 10
        processed = processor.process(text_input, is_text=True, metadata={"topic": "AI"})
        print(f"   ✓ 处理完成，生成 {len(processed)} 个文档块")
        if processed:
            print(f"   ✓ 第一个块内容: {processed[0].page_content[:50]}...")
        
        # 测试 5: 注册自定义加载器
        print("\n5. 测试注册自定义加载器...")
        
        class DummyLoader(BaseDocumentLoader):
            @property
            def supported_extensions(self):
                return [".dummy"]
            def load(self):
                return [self._create_document("虚拟内容")]
        
        processor.register_loader(".dummy", DummyLoader)
        print(f"   ✓ 注册成功，.dummy 格式已添加到加载器")
        print(f"   - 当前支持的格式数: {len(processor._loaders)}")
        
        print("\n" + "=" * 60)
        print("所有测试通过！")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
