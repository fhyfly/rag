"""HTML 文件加载器"""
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
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False


class HTMLLoader(BaseDocumentLoader):
    """HTML 文件加载器
    
    加载 HTML 文件，提取纯文本内容，移除 script 和 style 标签。
    提取标题（优先从 title 标签，其次 h1 标签）。
    
    需要安装: pip install beautifulsoup4 lxml
    
    Example:
        >>> loader = HTMLLoader("page.html")
        >>> docs = loader.load()
        >>> print(docs[0].metadata.get('title'))
    """
    
    @property
    def supported_extensions(self) -> List[str]:
        """支持的文件扩展名"""
        return [".html", ".htm"]
    
    def load(self) -> List[Document]:
        """加载 HTML 文件
        
        Returns:
            Document 对象列表
            
        Raises:
            ImportError: 未安装 beautifulsoup4
            FileNotFoundError: 文件不存在
        """
        if not BS4_AVAILABLE:
            raise ImportError("请安装 beautifulsoup4: pip install beautifulsoup4")
        
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"文件不存在: {self.file_path}")
        
        with open(self.file_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        
        soup = BeautifulSoup(html_content, "lxml")
        
        # 移除 script 和 style 标签
        for tag in soup(["script", "style"]):
            tag.decompose()
        
        # 获取标题
        title = ""
        if soup.title:
            title = soup.title.get_text(strip=True)
        elif soup.h1:
            title = soup.h1.get_text(strip=True)
        
        # 提取文本内容
        text = soup.get_text(separator="\n", strip=True)
        
        return [
            self._create_document(
                text,
                metadata={"title": title or Path(self.file_path).stem}
            )
        ]


if __name__ == "__main__":
    """测试 HTMLLoader 功能"""
    print("=" * 50)
    print("测试 HTMLLoader HTML 加载器")
    print("=" * 50)
    
    import tempfile
    
    try:
        # 测试 1: 检查依赖
        print("\n1. 检查 beautifulsoup4 依赖...")
        if not BS4_AVAILABLE:
            print("   ℹ beautifulsoup4 未安装，跳过实际加载测试")
            print("   ℹ 安装命令: pip install beautifulsoup4 lxml")
        else:
            print("   ✓ beautifulsoup4 已安装")
        
        # 测试 2: 支持的扩展名
        print("\n2. 测试支持的扩展名...")
        loader = HTMLLoader("test.html")
        exts = loader.supported_extensions
        print(f"   ✓ 支持的扩展名: {exts}")
        assert ".html" in exts
        assert ".htm" in exts
        
        # 测试 3: 加载 HTML 文件（如果依赖可用）
        if BS4_AVAILABLE:
            print("\n3. 测试加载 HTML 文件...")
            
            html_content = """<!DOCTYPE html>
<html>
<head>
    <title>测试页面标题</title>
    <style>
        body { font-size: 16px; }
    </style>
</head>
<body>
    <h1>主标题</h1>
    <p>这是第一段内容。</p>
    <script>
        console.log("这段脚本不应该被提取");
    </script>
    <p>这是第二段内容。</p>
</body>
</html>"""
            
            with tempfile.NamedTemporaryFile(
                mode='w', 
                suffix='.html', 
                delete=False, 
                encoding='utf-8'
            ) as f:
                f.write(html_content)
                temp_path = f.name
            
            loader = HTMLLoader(temp_path)
            docs = loader.load()
            print(f"   ✓ 加载了 {len(docs)} 个文档")
            print(f"   ✓ 文档标题: {docs[0].metadata.get('title')}")
            print(f"   ✓ 文档内容: {docs[0].page_content[:80]}...")
            
            # 验证 script 和 style 被移除
            assert "script" not in docs[0].page_content.lower()
            assert "font-size" not in docs[0].page_content
            print("   ✓ script 和 style 标签内容已正确移除")
            
            # 清理
            os.unlink(temp_path)
        
        # 测试 4: 文件不存在
        print("\n4. 测试文件不存在的情况...")
        if BS4_AVAILABLE:
            try:
                bad_loader = HTMLLoader("/path/to/nonexistent.html")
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
