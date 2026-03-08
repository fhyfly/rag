"""字符串加载器"""
from pathlib import Path
from typing import List, Optional, Dict, Any
from langchain_core.documents import Document

try:
    # 作为包的一部分导入
    from ..base import BaseDocumentLoader
except ImportError:
    # 直接运行模块时
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from document_loader.base import BaseDocumentLoader


class StringLoader(BaseDocumentLoader):
    """直接从字符串加载
    
    不用于文件加载，用于直接将文本字符串转换为 Document。
    
    Example:
        >>> loader = StringLoader("这是要加载的文本", metadata={"title": "示例"})
        >>> docs = loader.load()
        >>> print(docs[0].page_content)
    """
    
    @property
    def supported_extensions(self) -> List[str]:
        """不用于文件加载"""
        return []
    
    def __init__(self, text: str, metadata: Optional[Dict[str, Any]] = None):
        """初始化
        
        Args:
            text: 要加载的文本字符串
            metadata: 可选的元数据字典
        """
        # 不使用文件路径，直接存储文本
        super().__init__("")
        self.text = text
        self._metadata = metadata or {}
    
    def load(self) -> List[Document]:
        """将字符串转换为 Document
        
        Returns:
            Document 对象列表（为空文本时返回空列表）
        """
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


if __name__ == "__main__":
    """测试 StringLoader 功能"""
    print("=" * 50)
    print("测试 StringLoader 字符串加载器")
    print("=" * 50)
    
    try:
        # 测试 1: 基础字符串加载
        print("\n1. 测试基础字符串加载...")
        text = "这是一个测试文本。\n包含多行内容。"
        loader = StringLoader(text, metadata={"title": "测试文档"})
        docs = loader.load()
        print(f"   ✓ 加载了 {len(docs)} 个文档")
        print(f"   ✓ 文档内容: {docs[0].page_content[:30]}...")
        print(f"   ✓ 文档元数据: {docs[0].metadata}")
        
        # 测试 2: 空字符串
        print("\n2. 测试空字符串...")
        empty_loader = StringLoader("")
        empty_docs = empty_loader.load()
        assert len(empty_docs) == 0, "空字符串应返回空列表"
        print("   ✓ 空字符串返回空列表")
        
        # 测试 3: 无元数据
        print("\n3. 测试无元数据...")
        no_meta_loader = StringLoader("纯文本内容")
        no_meta_docs = no_meta_loader.load()
        print(f"   ✓ 文档元数据: {no_meta_docs[0].metadata}")
        assert no_meta_docs[0].metadata.get("source") == "text_string"
        assert no_meta_docs[0].metadata.get("file_type") == "text"
        print("   ✓ 默认元数据正确")
        
        # 测试 4: 复杂元数据
        print("\n4. 测试复杂元数据...")
        complex_meta = {
            "title": "标题",
            "author": "作者",
            "category": ["A", "B", "C"],
            "count": 42
        }
        complex_loader = StringLoader("内容", metadata=complex_meta)
        complex_docs = complex_loader.load()
        meta = complex_docs[0].metadata
        assert meta.get("title") == "标题"
        assert meta.get("author") == "作者"
        print(f"   ✓ 复杂元数据正确: {meta}")
        
        print("\n" + "=" * 50)
        print("所有测试通过！")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
