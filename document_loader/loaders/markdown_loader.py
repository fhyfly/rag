"""Markdown 文件加载器"""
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
    import markdown  # type: ignore
    MARKDOWN_AVAILABLE = True
except ImportError:
    MARKDOWN_AVAILABLE = False


class MarkdownLoader(BaseDocumentLoader):
    """Markdown 文件加载器
    
    加载 .md 和 .markdown 格式的文件。
    可选择性将 Markdown 转换为纯文本（需要 markdown 库）。
    
    Example:
        >>> loader = MarkdownLoader("readme.md")
        >>> docs = loader.load()
        >>> print(docs[0].page_content)
    """
    
    @property
    def supported_extensions(self) -> List[str]:
        """支持的文件扩展名"""
        return [".md", ".markdown"]
    
    def load(self) -> List[Document]:
        """加载 Markdown 文件
        
        Returns:
            Document 对象列表
            
        Raises:
            FileNotFoundError: 文件不存在
        """
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"文件不存在: {self.file_path}")
        
        with open(self.file_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        # 如果需要转换为纯文本，可以使用以下方式
        # if MARKDOWN_AVAILABLE:
        #     from bs4 import BeautifulSoup
        #     html = markdown.markdown(content)
        #     soup = BeautifulSoup(html, 'html.parser')
        #     content = soup.get_text()
        
        return [
            self._create_document(
                content,
                metadata={"title": Path(self.file_path).stem}
            )
        ]


if __name__ == "__main__":
    """测试 MarkdownLoader 功能"""
    print("=" * 50)
    print("测试 MarkdownLoader Markdown 加载器")
    print("=" * 50)
    
    import tempfile
    
    try:
        # 创建临时 Markdown 测试文件
        markdown_content = """# 测试文档

这是测试 Markdown 文件的内容。

## 二级标题

- 列表项 1
- 列表项 2
- 列表项 3

**粗体文本** 和 *斜体文本*

```python
print("Hello World")
```

## 链接

[Google](https://google.com)
"""
        
        with tempfile.NamedTemporaryFile(
            mode='w', 
            suffix='.md', 
            delete=False, 
            encoding='utf-8'
        ) as f:
            f.write(markdown_content)
            temp_path = f.name
        
        # 测试 1: 加载 Markdown 文件
        print("\n1. 测试加载 Markdown 文件...")
        loader = MarkdownLoader(temp_path)
        print(f"   ✓ 创建加载器成功")
        
        docs = loader.load()
        print(f"   ✓ 加载了 {len(docs)} 个文档")
        print(f"   ✓ 文档内容长度: {len(docs[0].page_content)} 字符")
        print(f"   ✓ 文档内容预览: {docs[0].page_content[:80]}...")
        print(f"   ✓ 文档元数据: {docs[0].metadata}")
        
        # 测试 2: 支持的扩展名
        print("\n2. 测试支持的扩展名...")
        exts = loader.supported_extensions
        print(f"   ✓ 支持的扩展名: {exts}")
        assert ".md" in exts
        assert ".markdown" in exts
        
        # 测试 3: 文件不存在
        print("\n3. 测试文件不存在的情况...")
        try:
            bad_loader = MarkdownLoader("/path/to/nonexistent.md")
            bad_loader.load()
            print("   ✗ 应该抛出 FileNotFoundError")
        except FileNotFoundError as e:
            print(f"   ✓ 正确抛出异常: {e}")
        
        # 测试 4: 使用 .markdown 扩展名
        print("\n4. 测试 .markdown 扩展名文件...")
        with tempfile.NamedTemporaryFile(
            mode='w', 
            suffix='.markdown', 
            delete=False, 
            encoding='utf-8'
        ) as f:
            f.write("# Markdown 内容")
            temp_path2 = f.name
        
        loader2 = MarkdownLoader(temp_path2)
        docs2 = loader2.load()
        print(f"   ✓ .markdown 文件加载成功")
        
        # 清理
        os.unlink(temp_path)
        os.unlink(temp_path2)
        
        print("\n" + "=" * 50)
        print("所有测试通过！")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        # 清理临时文件
        for temp in ['temp_path', 'temp_path2']:
            if temp in locals():
                try:
                    os.unlink(locals()[temp])
                except:
                    pass
