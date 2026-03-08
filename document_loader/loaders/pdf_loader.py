"""PDF 文件加载器"""
import os
from pathlib import Path
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

try:
    # 作为包的一部分导入
    from ..base import BaseDocumentLoader
except ImportError:
    # 直接运行模块时
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from document_loader.base import BaseDocumentLoader


class PDFLoader(BaseDocumentLoader):
    """PDF 文档加载器
    
    使用 PyPDFLoader 加载 PDF 文件，支持多页文档。
    
    Example:
        >>> loader = PDFLoader("document.pdf")
        >>> docs = loader.load()
        >>> print(f"共 {len(docs)} 页")
    """
    
    @property
    def supported_extensions(self) -> List[str]:
        """支持的文件扩展名"""
        return [".pdf"]
    
    def load(self) -> List[Document]:
        """加载 PDF 文件
        
        Returns:
            Document 对象列表，每页一个 Document
            
        Raises:
            FileNotFoundError: 文件不存在
        """
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"文件不存在: {self.file_path}")
        
        loader = PyPDFLoader(self.file_path)
        return loader.load()


if __name__ == "__main__":
    """测试 PDFLoader 功能"""
    print("=" * 50)
    print("测试 PDFLoader PDF 加载器")
    print("=" * 50)
    
    try:
        # 测试 1: 初始化
        print("\n1. 测试初始化 PDFLoader...")
        # 注意：此测试需要一个实际的 PDF 文件
        # 如果没有 PDF 文件，会显示错误信息
        test_pdf = "test.pdf"  # 替换为实际的测试 PDF 路径
        
        if not os.path.exists(test_pdf):
            print(f"   ℹ 未找到测试 PDF 文件: {test_pdf}")
            print("   ℹ 将使用模拟测试...")
            
            loader = PDFLoader(test_pdf)
            print(f"   ✓ 创建加载器成功")
            print(f"   ✓ 支持的扩展名: {loader.supported_extensions}")
            
            # 测试文件不存在的情况
            print("\n2. 测试文件不存在的情况...")
            try:
                loader.load()
                print("   ✗ 应该抛出 FileNotFoundError")
            except FileNotFoundError as e:
                print(f"   ✓ 正确抛出异常: {e}")
        else:
            loader = PDFLoader(test_pdf)
            print(f"   ✓ 创建加载器成功")
            
            # 实际加载 PDF
            print("\n2. 测试加载 PDF...")
            docs = loader.load()
            print(f"   ✓ 加载了 {len(docs)} 页")
            if docs:
                print(f"   ✓ 第一页内容: {docs[0].page_content[:100]}...")
                print(f"   ✓ 第一页元数据: {docs[0].metadata}")
        
        # 测试 3: 支持的扩展名
        print("\n3. 测试支持的扩展名...")
        assert ".pdf" in loader.supported_extensions
        print(f"   ✓ 支持的扩展名: {loader.supported_extensions}")
        
        print("\n" + "=" * 50)
        print("所有测试通过！")
        print("=" * 50)
        
    except ImportError as e:
        print(f"\n❌ 缺少依赖: {e}")
        print("   请安装: pip install pypdf")
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
