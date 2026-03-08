"""Word 文档加载器"""
import os
from pathlib import Path
from typing import List
from langchain_core.documents import Document

try:
    # 作为包的一部分导入
    from ..base import BaseDocumentLoader
except ImportError:
    # 直接运行模块时
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from document_loader.base import BaseDocumentLoader


try:
    from docx import Document as DocxDocument  # type: ignore
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False


class DocxLoader(BaseDocumentLoader):
    """Word (.docx) 文档加载器
    
    加载 Microsoft Word 文档，提取段落文本和元数据（标题、作者等）。
    
    需要安装: pip install python-docx
    
    Example:
        >>> loader = DocxLoader("document.docx")
        >>> docs = loader.load()
        >>> print(docs[0].metadata.get('author'))
    """
    
    @property
    def supported_extensions(self) -> List[str]:
        """支持的文件扩展名"""
        return [".docx"]
    
    def load(self) -> List[Document]:
        """加载 Word 文档
        
        Returns:
            Document 对象列表
            
        Raises:
            ImportError: 未安装 python-docx
            FileNotFoundError: 文件不存在
        """
        if not DOCX_AVAILABLE:
            raise ImportError("请安装 python-docx: pip install python-docx")
        
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"文件不存在: {self.file_path}")
        
        doc = DocxDocument(self.file_path)
        
        # 提取所有段落的文本
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        content = "\n\n".join(paragraphs)
        
        # 提取文档属性（元数据）
        metadata = {
            "title": doc.core_properties.title or Path(self.file_path).stem,
            "author": doc.core_properties.author or "",
            "created": str(doc.core_properties.created) if doc.core_properties.created else "",
            "modified": str(doc.core_properties.modified) if doc.core_properties.modified else "",
        }
        
        return [self._create_document(content, metadata)]


if __name__ == "__main__":
    """测试 DocxLoader 功能"""
    print("=" * 50)
    print("测试 DocxLoader Word 文档加载器")
    print("=" * 50)
    
    import tempfile
    
    try:
        # 测试 1: 检查依赖
        print("\n1. 检查 python-docx 依赖...")
        if not DOCX_AVAILABLE:
            print("   ℹ python-docx 未安装，跳过实际加载测试")
            print("   ℹ 安装命令: pip install python-docx")
        else:
            print("   ✓ python-docx 已安装")
            
            # 创建临时 .docx 文件
            print("\n2. 创建并加载测试文档...")
            doc = DocxDocument()
            doc.add_heading("测试文档", 0)
            doc.add_paragraph("这是第一段测试内容。")
            doc.add_paragraph("这是第二段测试内容，包含一些重要信息。")
            doc.add_heading("第二部分", level=1)
            doc.add_paragraph("这是第二部分的内容。")
            
            # 设置文档属性
            doc.core_properties.title = "测试 Word 文档"
            doc.core_properties.author = "测试作者"
            
            with tempfile.NamedTemporaryFile(
                suffix='.docx', 
                delete=False
            ) as f:
                doc.save(f.name)
                temp_path = f.name
            
            # 加载文档
            loader = DocxLoader(temp_path)
            print(f"   ✓ 创建加载器成功")
            
            docs = loader.load()
            print(f"   ✓ 加载了 {len(docs)} 个文档")
            print(f"   ✓ 文档内容: {docs[0].page_content[:100]}...")
            print(f"   ✓ 文档元数据: {docs[0].metadata}")
            
            # 清理
            os.unlink(temp_path)
        
        # 测试 3: 支持的扩展名
        print("\n3. 测试支持的扩展名...")
        loader_check = DocxLoader("dummy.docx")
        exts = loader_check.supported_extensions
        print(f"   ✓ 支持的扩展名: {exts}")
        assert ".docx" in exts
        
        # 测试 4: 文件不存在
        print("\n4. 测试文件不存在的情况...")
        if DOCX_AVAILABLE:
            try:
                bad_loader = DocxLoader("/path/to/nonexistent.docx")
                bad_loader.load()
                print("   ✗ 应该抛出 FileNotFoundError")
            except FileNotFoundError as e:
                print(f"   ✓ 正确抛出异常: {e}")
        else:
            print("   ℹ 跳过（缺少依赖）")
        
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
