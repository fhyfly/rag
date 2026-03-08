"""RAG 链实现"""
from pathlib import Path
from typing import Optional, List, Dict, Any, Union, Tuple
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama

try:
    # 作为包的一部分导入
    from .base import BaseRAGChain
    from .prompts import DEFAULT_RAG_TEMPLATE
    from core.config import Config
except ImportError:
    # 直接运行模块时
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from rag.base import BaseRAGChain
    from rag.prompts import DEFAULT_RAG_TEMPLATE
    from core.config import Config


class RAGChain(BaseRAGChain):
    """标准 RAG 问答链
    
    结合检索器和 LLM 生成回答。
    
    Example:
        >>> rag = RAGChain(retriever=retriever)
        >>> answer = rag.query("什么是机器学习？")
        >>> 
        >>> # 获取源文档
        >>> answer, sources = rag.query("问题", return_sources=True)
    """
    
    def __init__(
        self,
        retriever,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        base_url: Optional[str] = None,
        custom_prompt: Optional[str] = None
    ):
        """初始化
        
        Args:
            retriever: 文档检索器
            model_name: LLM 模型名称
            temperature: 生成温度
            base_url: Ollama 服务地址
            custom_prompt: 自定义提示模板
        """
        super().__init__(retriever)
        
        model_name = model_name or Config.llm.model
        temperature = temperature if temperature is not None else Config.llm.temperature
        base_url = base_url or Config.llm.base_url
        
        print(f"🔄 正在连接 Ollama LLM: {model_name}")
        print(f"   服务地址: {base_url}")
        
        self.llm = ChatOllama(
            model=model_name,
            temperature=temperature,
            base_url=base_url
        )
        
        self.prompt = ChatPromptTemplate.from_template(
            custom_prompt or DEFAULT_RAG_TEMPLATE
        )
        
        self.chain = self._build_chain()
    
    def _build_chain(self):
        """构建处理链"""
        def retrieve_and_format(question: str) -> Dict[str, Any]:
            docs = self.retriever.invoke(question)
            context = self._format_documents(docs)
            return {
                "context": context,
                "question": question,
                "source_documents": docs
            }
        
        return (
            RunnableLambda(retrieve_and_format)
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
    
    def query(
        self,
        question: str,
        return_sources: bool = False
    ) -> Union[str, Tuple[str, List[Document]]]:
        """执行查询"""
        print(f"\n🔍 检索相关信息...")
        
        docs = self.retriever.invoke(question)
        context = self._format_documents(docs)
        
        print(f"✓ 找到 {len(docs)} 个相关文档块")
        print("🤖 生成回答...")
        
        response = self.chain.invoke(question)
        
        self.chat_history.append({"human": question, "ai": response})
        
        if return_sources:
            return response, docs
        return response
    
    def query_with_context(self, question: str) -> Dict[str, Any]:
        """执行查询并返回完整上下文"""
        docs = self.retriever.invoke(question)
        context = self._format_documents(docs)
        answer = self.chain.invoke(question)
        
        self.chat_history.append({"human": question, "ai": answer})
        
        return {
            "question": question,
            "answer": answer,
            "source_documents": docs,
            "context": context
        }


if __name__ == "__main__":
    """测试 RAGChain 功能"""
    print("=" * 60)
    print("测试 RAGChain RAG 问答链")
    print("=" * 60)
    
    try:
        # 模拟检索器
        class MockRetriever:
            def invoke(self, query):
                from langchain_core.documents import Document
                return [
                    Document(
                        page_content="机器学习是人工智能的一个分支，它使计算机能够从数据中学习。",
                        metadata={"source": "ml_intro.txt"}
                    ),
                    Document(
                        page_content="深度学习是机器学习的一种，使用多层神经网络。",
                        metadata={"source": "dl_basics.txt"}
                    )
                ]
        
        print("\n1. 测试初始化...")
        print("   ℹ 注意: 此测试需要 Ollama 服务运行")
        
        try:
            rag = RAGChain(
                retriever=MockRetriever(),
                model_name="qwen2.5:3b"
            )
            print("   ✓ RAGChain 初始化成功")
            print(f"   ✓ 使用模型: qwen2.5:3b")
            
            # 测试 2: 执行查询
            print("\n2. 测试执行查询...")
            print("   问题: 什么是机器学习？")
            # 注意: 实际执行需要 Ollama 服务
            # answer = rag.query("什么是机器学习？")
            # print(f"   回答: {answer[:100]}...")
            print("   ℹ 跳过实际查询（需要 Ollama 服务）")
            
        except Exception as e:
            print(f"   ℹ 初始化失败（预期行为如果 Ollama 未运行）: {e}")
        
        # 测试 3: 文档格式化
        print("\n3. 测试文档格式化...")
        from langchain_core.documents import Document
        
        # 使用基类的 _format_documents 方法测试
        class TestRAG(RAGChain):
            def __init__(self):
                self.chat_history = []
                pass
        
        test_rag = TestRAG()
        docs = [
            Document(page_content="内容1", metadata={"source": "doc1.txt"}),
            Document(page_content="内容2", metadata={"source": "doc2.txt"})
        ]
        formatted = test_rag._format_documents(docs)
        print(f"   ✓ 格式化后的文档:")
        print(f"      {formatted}")
        
        # 测试 4: 对话历史
        print("\n4. 测试对话历史...")
        test_rag.chat_history.append({"human": "问题1", "ai": "回答1"})
        test_rag.chat_history.append({"human": "问题2", "ai": "回答2"})
        history = test_rag.get_chat_history()
        print(f"   ✓ 对话历史: {len(history)} 条")
        print(f"   {history}")
        
        test_rag.clear_history()
        assert len(test_rag.get_chat_history()) == 0
        print("   ✓ 清除历史成功")
        
        print("\n" + "=" * 60)
        print("测试完成！（部分测试需要 Ollama 服务）")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
