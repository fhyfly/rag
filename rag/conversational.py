"""对话式 RAG 链"""
from pathlib import Path
from typing import Optional, Dict, Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama

try:
    # 作为包的一部分导入
    from .base import BaseRAGChain
    from .prompts import CONVERSATIONAL_TEMPLATE
    from core.config import Config
except ImportError:
    # 直接运行模块时
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from rag.base import BaseRAGChain
    from rag.prompts import CONVERSATIONAL_TEMPLATE
    from core.config import Config


class ConversationalRAGChain(BaseRAGChain):
    """支持对话历史的 RAG 链
    
    继承 RAGChain，添加对话历史支持。
    
    Example:
        >>> rag = ConversationalRAGChain(retriever=retriever, max_history=5)
        >>> rag.query("什么是机器学习？")
        >>> rag.query("它有哪些应用？")  # 能利用上下文
    """
    
    def __init__(
        self,
        retriever,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        base_url: Optional[str] = None,
        max_history: int = 5
    ):
        """初始化
        
        Args:
            retriever: 文档检索器
            model_name: LLM 模型名称
            temperature: 生成温度
            base_url: Ollama 服务地址
            max_history: 保留的最大对话轮数
        """
        super().__init__(retriever)
        self.max_history = max_history
        
        model_name = model_name or Config.llm.model
        temperature = temperature if temperature is not None else Config.llm.temperature
        base_url = base_url or Config.llm.base_url
        
        self.llm = ChatOllama(
            model=model_name,
            temperature=temperature,
            base_url=base_url
        )
        
        self.prompt = ChatPromptTemplate.from_template(CONVERSATIONAL_TEMPLATE)
        self.chain = self._build_chain()
    
    def _format_chat_history(self) -> str:
        """格式化对话历史"""
        if not self.chat_history:
            return "暂无对话历史"
        
        formatted = []
        for turn in self.chat_history[-self.max_history:]:
            formatted.append(f"用户: {turn['human']}")
            formatted.append(f"助手: {turn['ai']}")
        
        return "\n".join(formatted)
    
    def _build_chain(self):
        """构建处理链"""
        def retrieve_and_format(question: str) -> Dict[str, Any]:
            docs = self.retriever.invoke(question)
            context = self._format_documents(docs)
            chat_history = self._format_chat_history()
            
            return {
                "context": context,
                "question": question,
                "chat_history": chat_history,
                "source_documents": docs
            }
        
        return (
            RunnableLambda(retrieve_and_format)
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
    
    def query(self, question: str, return_sources: bool = False):
        """执行查询"""
        from langchain_core.documents import Document
        from typing import List, Tuple, Union
        
        docs = self.retriever.invoke(question)
        answer = self.chain.invoke(question)
        
        self.chat_history.append({"human": question, "ai": answer})
        
        if return_sources:
            return answer, docs
        return answer
    
    def query_with_context(self, question: str) -> Dict[str, Any]:
        """执行查询并返回完整上下文"""
        docs = self.retriever.invoke(question)
        answer = self.chain.invoke(question)
        
        self.chat_history.append({"human": question, "ai": answer})
        
        return {
            "question": question,
            "answer": answer,
            "source_documents": docs,
            "context": self._format_documents(docs)
        }


if __name__ == "__main__":
    """测试 ConversationalRAGChain 功能"""
    print("=" * 60)
    print("测试 ConversationalRAGChain 对话式 RAG 链")
    print("=" * 60)
    
    try:
        # 模拟检索器
        class MockRetriever:
            def invoke(self, query):
                from langchain_core.documents import Document
                return [
                    Document(
                        page_content="机器学习是人工智能的一个分支。",
                        metadata={"source": "ml.txt"}
                    )
                ]
        
        print("\n1. 测试初始化...")
        print("   ℹ 注意: 此测试需要 Ollama 服务运行")
        
        try:
            rag = ConversationalRAGChain(
                retriever=MockRetriever(),
                model_name="qwen2.5:3b",
                max_history=3
            )
            print("   ✓ ConversationalRAGChain 初始化成功")
            print(f"   ✓ 最大历史记录数: {rag.max_history}")
            
        except Exception as e:
            print(f"   ℹ 初始化失败（预期行为如果 Ollama 未运行）: {e}")
        
        # 测试 2: 对话历史格式化
        print("\n2. 测试对话历史格式化...")
        
        class TestConversationalRAG(ConversationalRAGChain):
            def __init__(self):
                self.chat_history = []
                self.max_history = 3
                pass
        
        test_rag = TestConversationalRAG()
        
        # 添加对话历史
        test_rag.chat_history = [
            {"human": "什么是 AI？", "ai": "AI 是人工智能。"},
            {"human": "有哪些应用？", "ai": "应用包括图像识别、自然语言处理等。"}
        ]
        
        formatted_history = test_rag._format_chat_history()
        print("   ✓ 格式化后的对话历史:")
        for line in formatted_history.split("\n"):
            print(f"      {line}")
        
        # 测试 3: 历史限制
        print("\n3. 测试历史记录限制...")
        test_rag.chat_history = [
            {"human": f"问题{i}", "ai": f"回答{i}"} for i in range(10)
        ]
        formatted_limited = test_rag._format_chat_history()
        # 应该只包含最后 3 轮（6 行）
        lines = formatted_limited.split("\n")
        print(f"   ✓ 总历史: 10 轮，限制后显示: {len([l for l in lines if l.strip()])//2} 轮")
        
        # 测试 4: 空历史
        print("\n4. 测试空对话历史...")
        test_rag.chat_history = []
        empty_history = test_rag._format_chat_history()
        print(f"   ✓ 空历史显示: '{empty_history}'")
        
        # 测试 5: 文档格式化继承
        print("\n5. 测试文档格式化（继承功能）...")
        from langchain_core.documents import Document
        
        docs = [
            Document(page_content="测试内容", metadata={"source": "test.txt"})
        ]
        formatted = test_rag._format_documents(docs)
        print(f"   ✓ 格式化文档:")
        print(f"      {formatted[:50]}...")
        
        print("\n" + "=" * 60)
        print("测试完成！（部分测试需要 Ollama 服务）")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
