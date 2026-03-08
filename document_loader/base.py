"""文档加载器抽象基类"""
from abc import ABC, abstractmethod
from typing import List, Optional
from langchain_core.documents import Document


class BaseDocumentLoader(ABC):
    """文档加载器抽象基类
    
    所有具体文档加载器必须继承此类并实现 load 方法。
    提供统一的文档加载接口。
    
    Example:
        >>> class MyLoader(BaseDocumentLoader):
        ...     @property
        ...     def supported_extensions(self) -> List[str]:
        ...         return [".my"]
        ...     def load(self) -> List[Document]:
        ...         # 实现加载逻辑
        ...         return [Document(page_content="内容")]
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
        """返回此加载器支持的文件扩展名列表
        
        Returns:
            扩展名列表，如 [".txt", ".md"]
        """
        pass
    
    def _create_document(
        self,
        content: str,
        metadata: Optional[dict] = None
    ) -> Document:
        """创建标准化 Document 对象的辅助方法
        
        Args:
            content: 文档内容
            metadata: 元数据字典，会自动添加 source 和 file_type
            
        Returns:
            Document 对象
        """
        from pathlib import Path
        
        if metadata is None:
            metadata = {}
        
        metadata.setdefault("source", self.file_path)
        metadata.setdefault("file_type", Path(self.file_path).suffix.lstrip("."))
        
        return Document(page_content=content, metadata=metadata)


if __name__ == "__main__":
    """测试 BaseDocumentLoader 基类功能"""
    print("=" * 50)
    print("测试 BaseDocumentLoader 基类")
    print("=" * 50)
    
    # 创建一个简单的具体实现用于测试
    class TestLoader(BaseDocumentLoader):
        @property
        def supported_extensions(self):
            return [".test"]
        
        def load(self):
            return [self._create_document("测试内容", {"custom": "value"})]
    
    try:
        # 测试实例化
        print("\n1. 测试创建 TestLoader 实例...")
        loader = TestLoader("test_file.test")
        print(f"   ✓ 成功创建实例，文件路径: {loader.file_path}")
        
        # 测试支持的扩展名
        print("\n2. 测试支持的扩展名...")
        exts = loader.supported_extensions
        print(f"   ✓ 支持的扩展名: {exts}")
        
        # 测试加载方法
        print("\n3. 测试 load 方法...")
        docs = loader.load()
        print(f"   ✓ 加载了 {len(docs)} 个文档")
        print(f"   ✓ 文档内容: {docs[0].page_content}")
        print(f"   ✓ 文档元数据: {docs[0].metadata}")
        
        # 测试 _create_document 的元数据自动填充
        print("\n4. 测试元数据自动填充...")
        doc = loader._create_document("内容", {"extra": "data"})
        print(f"   ✓ source: {doc.metadata.get('source')}")
        print(f"   ✓ file_type: {doc.metadata.get('file_type')}")
        print(f"   ✓ extra: {doc.metadata.get('extra')}")
        
        print("\n" + "=" * 50)
        print("所有测试通过！")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
