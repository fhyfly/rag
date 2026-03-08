"""向量存储抽象基类"""
from abc import ABC, abstractmethod
from typing import List, Optional, Any
from langchain_core.documents import Document


class BaseVectorStore(ABC):
    """向量存储抽象基类
    
    定义向量存储的标准接口，所有具体实现必须继承此类。
    
    Example:
        >>> class MyVectorStore(BaseVectorStore):
        ...     def add_documents(self, documents: List[Document]) -> None:
        ...         # 实现添加文档
        ...     def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        ...         # 实现搜索
        ...         return []
    """
    
    @abstractmethod
    def add_documents(self, documents: List[Document]) -> dict:
        """添加文档到向量存储
        
        Args:
            documents: Document 对象列表
            
        Returns:
            包含处理统计信息的字典
        """
        pass
    
    @abstractmethod
    def similarity_search(
        self, 
        query: str, 
        k: int = 4,
        filter_dict: Optional[dict] = None
    ) -> List[Document]:
        """相似度搜索
        
        Args:
            query: 查询字符串
            k: 返回结果数量
            filter_dict: 过滤条件
            
        Returns:
            最相似的 Document 列表
        """
        pass
    
    @abstractmethod
    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter_dict: Optional[dict] = None
    ) -> List[tuple]:
        """相似度搜索（带分数）
        
        Args:
            query: 查询字符串
            k: 返回结果数量
            filter_dict: 过滤条件
            
        Returns:
            (Document, score) 元组列表
        """
        pass
    
    @abstractmethod
    def get_retriever(self, search_kwargs: Optional[dict] = None):
        """获取检索器
        
        Args:
            search_kwargs: 搜索参数
            
        Returns:
            可用于 RAG 链的检索器对象
        """
        pass
    
    @abstractmethod
    def get_collection_stats(self) -> dict:
        """获取集合统计信息
        
        Returns:
            包含统计信息的字典
        """
        pass


if __name__ == "__main__":
    """测试 BaseVectorStore 抽象基类"""
    print("=" * 50)
    print("测试 BaseVectorStore 向量存储基类")
    print("=" * 50)
    
    try:
        # 测试 1: 尝试实例化抽象基类（应该失败）
        print("\n1. 测试抽象基类不能直接实例化...")
        try:
            store = BaseVectorStore()
            print("   ✗ 应该抛出 TypeError")
        except TypeError as e:
            print(f"   ✓ 正确抛出 TypeError: 无法实例化抽象基类")
        
        # 测试 2: 创建具体实现
        print("\n2. 测试创建具体实现类...")
        
        class MockVectorStore(BaseVectorStore):
            """模拟向量存储实现"""
            def __init__(self):
                self.documents = []
            
            def add_documents(self, documents):
                self.documents.extend(documents)
                return {"added": len(documents)}
            
            def similarity_search(self, query, k=4, filter_dict=None):
                return self.documents[:k]
            
            def similarity_search_with_score(self, query, k=4, filter_dict=None):
                return [(doc, 0.5) for doc in self.documents[:k]]
            
            def get_retriever(self, search_kwargs=None):
                return lambda x: self.documents[:search_kwargs.get("k", 4)]
            
            def get_collection_stats(self):
                return {"count": len(self.documents)}
        
        store = MockVectorStore()
        print("   ✓ 成功创建具体实现类")
        
        # 测试 3: 测试接口方法
        print("\n3. 测试接口方法...")
        
        from langchain_core.documents import Document
        test_docs = [
            Document(page_content="测试文档1"),
            Document(page_content="测试文档2")
        ]
        
        # 添加文档
        result = store.add_documents(test_docs)
        print(f"   ✓ add_documents: {result}")
        
        # 搜索
        results = store.similarity_search("查询", k=2)
        print(f"   ✓ similarity_search: 返回 {len(results)} 个结果")
        
        # 带分数搜索
        results_with_score = store.similarity_search_with_score("查询", k=2)
        print(f"   ✓ similarity_search_with_score: 返回 {len(results_with_score)} 个结果")
        
        # 获取检索器
        retriever = store.get_retriever(search_kwargs={"k": 2})
        print(f"   ✓ get_retriever: 成功获取检索器")
        
        # 获取统计
        stats = store.get_collection_stats()
        print(f"   ✓ get_collection_stats: {stats}")
        
        # 测试 4: 验证是 BaseVectorStore 的实例
        print("\n4. 验证类型...")
        assert isinstance(store, BaseVectorStore)
        print("   ✓ MockVectorStore 是 BaseVectorStore 的实例")
        
        print("\n" + "=" * 50)
        print("所有测试通过！")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
