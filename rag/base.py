"""RAG 链抽象基类"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Union, Tuple
from langchain_core.documents import Document


class BaseRAGChain(ABC):
    """RAG 链抽象基类
    
    定义 RAG 链的标准接口。
    
    Example:
        >>> class MyRAGChain(BaseRAGChain):
        ...     def query(self, question, return_sources=False):
        ...         # 实现查询
        ...         return "回答"
    """
    
    def __init__(self, retriever):
        """初始化
        
        Args:
            retriever: 文档检索器
        """
        self.retriever = retriever
        self.chat_history: List[Dict[str, str]] = []
    
    @abstractmethod
    def query(
        self,
        question: str,
        return_sources: bool = False
    ) -> Union[str, Tuple[str, List[Document]]]:
        """执行查询
        
        Args:
            question: 用户问题
            return_sources: 是否返回源文档
            
        Returns:
            回答字符串，或 (回答, 源文档) 元组
        """
        pass
    
    @abstractmethod
    def query_with_context(self, question: str) -> Dict[str, Any]:
        """执行查询并返回完整上下文
        
        Args:
            question: 用户问题
            
        Returns:
            包含 question, answer, source_documents, context 的字典
        """
        pass
    
    def clear_history(self) -> None:
        """清除对话历史"""
        self.chat_history = []
        print("✅ 对话历史已清除")
    
    def get_chat_history(self) -> List[Dict[str, str]]:
        """获取对话历史"""
        return self.chat_history
    
    def _format_documents(self, docs: List[Document]) -> str:
        """格式化文档列表为上下文字符串
        
        Args:
            docs: Document 列表
            
        Returns:
            格式化的上下文字符串
        """
        formatted = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "未知来源")
            content = doc.page_content.strip()
            formatted.append(f"[{i}] 来源: {source}\n{content}")
        
        return "\n\n---\n\n".join(formatted)


if __name__ == "__main__":
    """测试 BaseRAGChain 抽象基类"""
    print("=" * 50)
    print("测试 BaseRAGChain RAG 链基类")
    print("=" * 50)
    
    try:
        # 测试 1: 尝试实例化抽象基类（应该失败）
        print("\n1. 测试抽象基类不能直接实例化...")
        
        class MockRetriever:
            def invoke(self, query):
                return []
        
        try:
            chain = BaseRAGChain(MockRetriever())
            print("   ✗ 应该抛出 TypeError")
        except TypeError:
            print("   ✓ 正确抛出 TypeError: 无法实例化抽象基类")
        
        # 测试 2: 创建具体实现
        print("\n2. 测试创建具体实现类...")
        
        class MockRAGChain(BaseRAGChain):
            """模拟 RAG 链实现"""
            def query(self, question, return_sources=False):
                answer = f"回答: {question}"
                self.chat_history.append({"human": question, "ai": answer})
                if return_sources:
                    return answer, []
                return answer
            
            def query_with_context(self, question):
                answer = f"回答: {question}"
                self.chat_history.append({"human": question, "ai": answer})
                return {
                    "question": question,
                    "answer": answer,
                    "source_documents": [],
                    "context": ""
                }
        
        chain = MockRAGChain(MockRetriever())
        print("   ✓ 成功创建具体实现类")
        
        # 测试 3: 测试对话历史
        print("\n3. 测试对话历史...")
        chain.query("问题1")
        chain.query("问题2")
        history = chain.get_chat_history()
        print(f"   ✓ 对话历史: {len(history)} 条")
        assert len(history) == 2, "应该有两条历史记录"
        print(f"   ✓ 历史内容: {history}")
        
        # 测试 4: 清除历史
        print("\n4. 测试清除对话历史...")
        chain.clear_history()
        assert len(chain.get_chat_history()) == 0, "清除后应该为空"
        print("   ✓ 对话历史已清除")
        
        # 测试 5: 文档格式化
        print("\n5. 测试文档格式化...")
        docs = [
            Document(page_content="内容1", metadata={"source": "doc1.txt"}),
            Document(page_content="内容2", metadata={"source": "doc2.txt"})
        ]
        formatted = chain._format_documents(docs)
        print(f"   ✓ 格式化后的文档:")
        print(f"      {formatted[:100]}...")
        
        # 测试 6: 测试返回值类型
        print("\n6. 测试返回值类型...")
        result = chain.query("测试问题", return_sources=False)
        assert isinstance(result, str), "不带 sources 时返回字符串"
        print(f"   ✓ return_sources=False 时返回字符串")
        
        result_with_sources = chain.query("测试问题", return_sources=True)
        assert isinstance(result_with_sources, tuple), "带 sources 时返回元组"
        print(f"   ✓ return_sources=True 时返回元组")
        
        print("\n" + "=" * 50)
        print("所有测试通过！")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
