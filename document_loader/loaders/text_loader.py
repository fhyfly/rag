"""文本文件加载器"""
import os
from pathlib import Path
from typing import List
from langchain_community.document_loaders import TextLoader as LangChainTextLoader
from langchain_core.documents import Document

try:
    # 作为包的一部分导入
    from ..base import BaseDocumentLoader
except ImportError:
    # 直接运行模块时
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from document_loader.base import BaseDocumentLoader


class TextFileLoader(BaseDocumentLoader):
    """纯文本文件加载器
    
    加载 .txt 格式的纯文本文件。
    
    Example:
        >>> loader = TextFileLoader("document.txt")
        >>> docs = loader.load()
        >>> print(docs[0].page_content)
    """
    
    @property
    def supported_extensions(self) -> List[str]:
        """支持的文件扩展名"""
        return [".txt"]
    
    def load(self) -> List[Document]:
        """加载文本文件
        
        Returns:
            Document 对象列表
            
        Raises:
            FileNotFoundError: 文件不存在
        """
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"文件不存在: {self.file_path}")
        
        loader = LangChainTextLoader(self.file_path, encoding="utf-8")
        return loader.load()


if __name__ == "__main__":
    """测试 TextFileLoader 功能"""
    print("=" * 50)
    print("测试 TextFileLoader 文本文件加载器")
    print("=" * 50)
    
    import tempfile
    
    try:
        # 创建临时测试文件
        with tempfile.NamedTemporaryFile(
            mode='w', 
            suffix='.txt', 
            delete=False, 
            encoding='utf-8'
        ) as f:
            f.write("这是测试文本文件的内容。\n")
            f.write("第二行内容。\n")
            f.write("第三行内容。\n")
            temp_path = f.name
        
        # 测试 1: 加载文本文件
        print("\n1. 测试加载文本文件...")
        loader = TextFileLoader(temp_path)
        print(f"   ✓ 创建加载器成功")
        
        docs = loader.load()
        print(f"   ✓ 加载了 {len(docs)} 个文档")
        print(f"   ✓ 文档内容: {docs[0].page_content[:50]}...")
        print(f"   ✓ 文档元数据: {docs[0].metadata}")
        
        # 测试 2: 支持的扩展名
        print("\n2. 测试支持的扩展名...")
        exts = loader.supported_extensions
        print(f"   ✓ 支持的扩展名: {exts}")
        assert ".txt" in exts
        
        # 测试 3: 文件不存在
        print("\n3. 测试文件不存在的情况...")
        try:
            bad_loader = TextFileLoader("/path/to/nonexistent.txt")
            bad_loader.load()
            print("   ✗ 应该抛出 FileNotFoundError")
        except FileNotFoundError as e:
            print(f"   ✓ 正确抛出异常: {e}")
        
        # 清理
        os.unlink(temp_path)
        
        print("\n" + "=" * 50)
        print("所有测试通过！")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        # 清理临时文件
        if 'temp_path' in locals():
            try:
                os.unlink(temp_path)
            except:
                pass
