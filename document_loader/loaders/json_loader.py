"""JSON 文件加载器"""
import json
import os
from pathlib import Path
from typing import List, Optional, Any
from langchain_core.documents import Document

try:
    # 作为包的一部分导入
    from ..base import BaseDocumentLoader
except ImportError:
    # 直接运行模块时
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from document_loader.base import BaseDocumentLoader


class JSONLoader(BaseDocumentLoader):
    """JSON 文件加载器
    
    支持从 JSON 中提取指定字段作为文档内容。
    支持数组和单个对象，支持通过 json_path 提取嵌套数据。
    
    Example:
        >>> # 简单加载
        >>> loader = JSONLoader("data.json")
        >>> docs = loader.load()
        >>> 
        >>> # 指定字段
        >>> loader = JSONLoader("data.json", text_fields=["content", "body"])
        >>> 
        >>> # 提取嵌套数据
        >>> loader = JSONLoader("data.json", json_path="data.articles")
    """
    
    DEFAULT_TEXT_FIELDS = ["text", "content", "body", "description", "summary"]
    
    @property
    def supported_extensions(self) -> List[str]:
        """支持的文件扩展名"""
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
        """加载 JSON 文件
        
        Returns:
            Document 对象列表
            
        Raises:
            FileNotFoundError: 文件不存在
            json.JSONDecodeError: JSON 格式错误
        """
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"文件不存在: {self.file_path}")
        
        with open(self.file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # 如果指定了 json_path，提取特定部分
        if self.json_path:
            for key in self.json_path.split("."):
                data = data.get(key, {})
        
        documents = []
        
        # 处理数组
        if isinstance(data, list):
            for i, item in enumerate(data):
                doc = self._process_item(item, i)
                if doc:
                    documents.append(doc)
        else:
            # 处理单个对象
            doc = self._process_item(data, 0)
            if doc:
                documents.append(doc)
        
        return documents
    
    def _process_item(self, item: Any, index: int) -> Optional[Document]:
        """处理单个 JSON 项
        
        Args:
            item: JSON 项（字典或字符串）
            index: 索引号
            
        Returns:
            Document 对象或 None
        """
        content = ""
        metadata = {"index": index}
        
        if isinstance(item, dict):
            # 尝试找到文本字段
            for field in self.text_fields:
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
            metadata.update({k: v for k, v in item.items() if k not in self.text_fields or v != content})
            
        elif isinstance(item, str):
            content = item
        
        if content:
            return self._create_document(content, metadata)
        return None


if __name__ == "__main__":
    """测试 JSONLoader 功能"""
    print("=" * 50)
    print("测试 JSONLoader JSON 加载器")
    print("=" * 50)
    
    import tempfile
    
    try:
        # 测试 1: 支持的扩展名
        print("\n1. 测试支持的扩展名...")
        loader = JSONLoader("test.json")
        exts = loader.supported_extensions
        print(f"   ✓ 支持的扩展名: {exts}")
        assert ".json" in exts
        
        # 测试 2: 加载简单 JSON 数组
        print("\n2. 测试加载 JSON 数组...")
        data = [
            {"id": 1, "title": "文章1", "content": "这是第一篇文章的内容。", "author": "作者A"},
            {"id": 2, "title": "文章2", "content": "这是第二篇文章的内容。", "author": "作者B"},
        ]
        
        with tempfile.NamedTemporaryFile(
            mode='w', 
            suffix='.json', 
            delete=False, 
            encoding='utf-8'
        ) as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            temp_path = f.name
        
        loader = JSONLoader(temp_path)
        docs = loader.load()
        print(f"   ✓ 加载了 {len(docs)} 个文档")
        for i, doc in enumerate(docs):
            print(f"   ✓ 文档{i+1}内容: {doc.page_content[:30]}...")
            print(f"      元数据: id={doc.metadata.get('id')}, author={doc.metadata.get('author')}")
        
        os.unlink(temp_path)
        
        # 测试 3: 嵌套 JSON 路径
        print("\n3. 测试嵌套 JSON 路径...")
        nested_data = {
            "status": "ok",
            "data": {
                "articles": [
                    {"title": "新闻1", "body": "新闻内容1"},
                    {"title": "新闻2", "body": "新闻内容2"}
                ]
            }
        }
        
        with tempfile.NamedTemporaryFile(
            mode='w', 
            suffix='.json', 
            delete=False, 
            encoding='utf-8'
        ) as f:
            json.dump(nested_data, f, ensure_ascii=False, indent=2)
            temp_path2 = f.name
        
        loader = JSONLoader(temp_path2, json_path="data.articles")
        docs = loader.load()
        print(f"   ✓ 从嵌套路径加载了 {len(docs)} 个文档")
        
        os.unlink(temp_path2)
        
        # 测试 4: 自定义文本字段
        print("\n4. 测试自定义文本字段...")
        custom_data = [
            {"name": "名称", "description": "这是描述文本"}
        ]
        
        with tempfile.NamedTemporaryFile(
            mode='w', 
            suffix='.json', 
            delete=False, 
            encoding='utf-8'
        ) as f:
            json.dump(custom_data, f, ensure_ascii=False, indent=2)
            temp_path3 = f.name
        
        loader = JSONLoader(temp_path3, text_fields=["description"])
        docs = loader.load()
        print(f"   ✓ 加载内容: {docs[0].page_content}")
        
        os.unlink(temp_path3)
        
        # 测试 5: 文件不存在
        print("\n5. 测试文件不存在的情况...")
        try:
            bad_loader = JSONLoader("/path/to/nonexistent.json")
            bad_loader.load()
            print("   ✗ 应该抛出 FileNotFoundError")
        except FileNotFoundError as e:
            print(f"   ✓ 正确抛出异常: {e}")
        
        print("\n" + "=" * 50)
        print("所有测试通过！")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        # 清理临时文件
        for temp in ['temp_path', 'temp_path2', 'temp_path3']:
            if temp in locals():
                try:
                    os.unlink(locals()[temp])
                except:
                    pass
