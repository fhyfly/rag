"""CSV 文件加载器"""
import csv
import os
from pathlib import Path
from typing import List, Optional
from langchain_core.documents import Document

try:
    # 作为包的一部分导入
    from ..base import BaseDocumentLoader
except ImportError:
    # 直接运行模块时
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from document_loader.base import BaseDocumentLoader


class CSVLoader(BaseDocumentLoader):
    """CSV 文件加载器
    
    支持指定列作为内容，支持合并多列或每列作为独立文档。
    
    Example:
        >>> # 默认加载
        >>> loader = CSVLoader("data.csv")
        >>> docs = loader.load()
        >>> 
        >>> # 指定列
        >>> loader = CSVLoader("data.csv", text_columns=["description", "content"])
        >>> 
        >>> # 每列作为独立文档
        >>> loader = CSVLoader("data.csv", concat_columns=False)
    """
    
    DEFAULT_TEXT_COLUMNS = ["text", "content", "body", "description"]
    
    @property
    def supported_extensions(self) -> List[str]:
        """支持的文件扩展名"""
        return [".csv"]
    
    def __init__(
        self,
        file_path: str,
        text_columns: Optional[List[str]] = None,
        concat_columns: bool = True,
        delimiter: str = ",",
        encoding: str = "utf-8"
    ):
        super().__init__(file_path)
        self.text_columns = text_columns or self.DEFAULT_TEXT_COLUMNS
        self.concat_columns = concat_columns
        self.delimiter = delimiter
        self.encoding = encoding
    
    def load(self) -> List[Document]:
        """加载 CSV 文件
        
        Returns:
            Document 对象列表
            
        Raises:
            FileNotFoundError: 文件不存在
        """
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"文件不存在: {self.file_path}")
        
        documents = []
        
        with open(self.file_path, "r", encoding=self.encoding) as f:
            reader = csv.DictReader(f, delimiter=self.delimiter)
            headers = reader.fieldnames or []
            
            # 如果没有指定列，使用所有字符串列
            available_columns = [c for c in self.text_columns if c in headers]
            if not available_columns:
                # 尝试推断文本列
                available_columns = headers[:1] if headers else []
            
            for i, row in enumerate(reader):
                if self.concat_columns:
                    # 合并指定列
                    content_parts = []
                    for col in available_columns:
                        if row.get(col):
                            content_parts.append(row[col])
                    
                    content = "\n".join(content_parts)
                    
                    if content:
                        metadata = {
                            "row_index": i,
                            **{k: v for k, v in row.items() if k not in available_columns}
                        }
                        documents.append(self._create_document(content, metadata))
                else:
                    # 每列作为独立文档
                    for col in available_columns:
                        if row.get(col):
                            metadata = {
                                "row_index": i,
                                "column": col,
                                **{k: v for k, v in row.items() if k != col}
                            }
                            documents.append(self._create_document(row[col], metadata))
        
        return documents


if __name__ == "__main__":
    """测试 CSVLoader 功能"""
    print("=" * 50)
    print("测试 CSVLoader CSV 加载器")
    print("=" * 50)
    
    import tempfile
    
    try:
        # 测试 1: 支持的扩展名
        print("\n1. 测试支持的扩展名...")
        loader = CSVLoader("test.csv")
        exts = loader.supported_extensions
        print(f"   ✓ 支持的扩展名: {exts}")
        assert ".csv" in exts
        
        # 测试 2: 加载 CSV 文件
        print("\n2. 测试加载 CSV 文件...")
        csv_content = """id,title,description,category
1,产品A,这是产品A的描述,电子产品
2,产品B,这是产品B的描述,图书
3,产品C,这是产品C的描述,食品
"""
        
        with tempfile.NamedTemporaryFile(
            mode='w', 
            suffix='.csv', 
            delete=False, 
            encoding='utf-8',
            newline=''
        ) as f:
            f.write(csv_content)
            temp_path = f.name
        
        loader = CSVLoader(temp_path)
        docs = loader.load()
        print(f"   ✓ 加载了 {len(docs)} 个文档")
        for i, doc in enumerate(docs):
            print(f"   ✓ 文档{i+1}: {doc.page_content[:25]}...")
            print(f"      分类: {doc.metadata.get('category')}")
        
        os.unlink(temp_path)
        
        # 测试 3: 指定列
        print("\n3. 测试指定列...")
        with tempfile.NamedTemporaryFile(
            mode='w', 
            suffix='.csv', 
            delete=False, 
            encoding='utf-8',
            newline=''
        ) as f:
            f.write(csv_content)
            temp_path2 = f.name
        
        loader = CSVLoader(temp_path2, text_columns=["title"])
        docs = loader.load()
        print(f"   ✓ 只加载 title 列，得到 {len(docs)} 个文档")
        for doc in docs:
            print(f"   ✓ 内容: {doc.page_content}")
        
        os.unlink(temp_path2)
        
        # 测试 4: 不合并列
        print("\n4. 测试不合并列（每列独立）...")
        with tempfile.NamedTemporaryFile(
            mode='w', 
            suffix='.csv', 
            delete=False, 
            encoding='utf-8',
            newline=''
        ) as f:
            f.write(csv_content)
            temp_path3 = f.name
        
        loader = CSVLoader(temp_path3, text_columns=["title", "description"], concat_columns=False)
        docs = loader.load()
        print(f"   ✓ 不合并列，得到 {len(docs)} 个文档")
        
        os.unlink(temp_path3)
        
        # 测试 5: 文件不存在
        print("\n5. 测试文件不存在的情况...")
        try:
            bad_loader = CSVLoader("/path/to/nonexistent.csv")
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
