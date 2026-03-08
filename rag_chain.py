"""
RAG（检索增强生成）模块
整合检索器和 LLM，实现问答功能
使用 Ollama 本地模型
LangChain 1.x 版本
"""

from typing import Optional, List, Dict, Any, Tuple, Union
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage
import os
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()


class RAGChain:
    """RAG 问答链：结合检索和生成回答用户问题"""
    
    # 默认的 RAG 提示模板
    DEFAULT_RAG_TEMPLATE = """基于以下检索到的上下文信息，回答用户的问题。
如果上下文中没有相关信息，请明确说明"根据提供的文档，我无法找到相关信息"。
不要编造信息。

上下文信息：
{context}

用户问题：{question}

请用中文回答，保持回答简洁且准确。"""

    def __init__(
        self,
        retriever,
        model_name: str = "qwen2.5:3b",
        temperature: float = 0.7,
        base_url: str = "http://localhost:11434",
        custom_prompt: Optional[str] = None
    ):
        """
        初始化 RAG 链
        
        Args:
            retriever: 文档检索器
            model_name: 使用的 Ollama 模型名称
            temperature: 生成温度（0-1）
            base_url: Ollama 服务地址
            custom_prompt: 自定义提示模板
        """
        self.retriever = retriever
        self.base_url = base_url
        
        # 初始化 Ollama LLM
        print(f"🔄 正在连接 Ollama LLM: {model_name}")
        print(f"   服务地址: {base_url}")
        
        self.llm = ChatOllama(
            model=model_name,
            temperature=temperature,
            base_url=base_url
        )
        
        # 设置提示模板
        if custom_prompt:
            self.prompt = ChatPromptTemplate.from_template(custom_prompt)
        else:
            self.prompt = ChatPromptTemplate.from_template(self.DEFAULT_RAG_TEMPLATE)
        
        # 构建 RAG 链
        self.chain = self._build_chain()
        
        # 对话历史
        self.chat_history: List[Dict[str, str]] = []
    
    def _format_documents(self, docs: List[Document]) -> str:
        """
        将文档列表格式化为上下文字符串
        
        Args:
            docs: 文档列表
            
        Returns:
            格式化的上下文字符串
        """
        formatted = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get('source', '未知来源')
            content = doc.page_content.strip()
            formatted.append(f"[{i}] 来源: {source}\n{content}")
        
        return "\n\n---\n\n".join(formatted)
    
    def _build_chain(self):
        """
        构建 RAG 处理链
        
        Returns:
            可运行的链对象
        """
        # 检索和格式化步骤
        def retrieve_and_format(question: str) -> Dict[str, Any]:
            docs = self.retriever.invoke(question)
            context = self._format_documents(docs)
            return {
                "context": context,
                "question": question,
                "source_documents": docs
            }
        
        # 构建链：检索 -> 格式化 -> 提示 -> LLM -> 输出解析
        chain = (
            RunnableLambda(retrieve_and_format)
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
        
        return chain
    
    def query(self, question: str, return_sources: bool = False) -> Union[str, Tuple[str, List[Document]]]:
        """
        执行查询
        
        Args:
            question: 用户问题
            return_sources: 是否返回源文档
            
        Returns:
            如果 return_sources=False，返回回答字符串
            如果 return_sources=True，返回 (回答, 源文档) 元组
        """
        print(f"\n🔍 检索相关信息...")
        
        # 手动执行检索以获取源文档
        docs = self.retriever.invoke(question)
        context = self._format_documents(docs)
        
        print(f"✓ 找到 {len(docs)} 个相关文档块")
        
        # 准备输入
        prompt_input = {
            "context": context,
            "question": question
        }
        
        print("🤖 生成回答...")
        
        # 生成回答
        response = self.chain.invoke(question)
        
        # 更新对话历史
        self.chat_history.append({"human": question, "ai": response})
        
        if return_sources:
            return response, docs
        return response
    
    def query_with_context(self, question: str) -> Dict[str, Any]:
        """
        执行查询并返回完整上下文信息
        
        Args:
            question: 用户问题
            
        Returns:
            包含回答、源文档和上下文的字典
        """
        # 检索相关文档
        docs = self.retriever.invoke(question)
        context = self._format_documents(docs)
        
        # 生成回答
        answer = self.chain.invoke(question)
        
        # 更新对话历史
        self.chat_history.append({"human": question, "ai": answer})
        
        return {
            "question": question,
            "answer": answer,
            "source_documents": docs,
            "context": context
        }
    
    def clear_history(self):
        """清除对话历史"""
        self.chat_history = []
        print("✅ 对话历史已清除")
    
    def get_chat_history(self) -> List[Dict[str, str]]:
        """获取对话历史"""
        return self.chat_history


class ConversationalRAGChain(RAGChain):
    """支持对话历史的 RAG 链"""
    
    CONVERSATIONAL_TEMPLATE = """基于以下检索到的上下文信息和对话历史，回答用户的问题。
如果上下文中没有相关信息，请明确说明"根据提供的文档，我无法找到相关信息"。
不要编造信息。

对话历史：
{chat_history}

上下文信息：
{context}

用户问题：{question}

请用中文回答，保持回答简洁且准确。"""

    def __init__(
        self,
        retriever,
        model_name: str = "qwen2.5:3b",
        temperature: float = 0.7,
        base_url: str = "http://localhost:11434",
        max_history: int = 5
    ):
        """
        初始化对话式 RAG 链
        
        Args:
            retriever: 文档检索器
            model_name: 使用的 Ollama 模型名称
            temperature: 生成温度
            base_url: Ollama 服务地址
            max_history: 保留的最大对话轮数
        """
        self.max_history = max_history
        super().__init__(
            retriever=retriever,
            model_name=model_name,
            temperature=temperature,
            base_url=base_url,
            custom_prompt=self.CONVERSATIONAL_TEMPLATE
        )
    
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
        """构建带对话历史的 RAG 链"""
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
        
        chain = (
            RunnableLambda(retrieve_and_format)
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
        
        return chain


if __name__ == "__main__":
    # 测试 RAG 链
    import os
    from document_loader import DocumentProcessor
    from vector_store import VectorStoreManager
    
    # 1. 加载文档
    processor = DocumentProcessor(
        chunk_size=500,
        chunk_overlap=50
    )
    documents = processor.process("data", is_directory=True)
    
    # 2. 存储到向量库
    manager = VectorStoreManager(
        embedding_model="qwen3-embedding:4b",
        base_url="http://localhost:11434"
    )
    manager.create_or_update_vector_store(documents)
    
    # 3. 获取检索器
    retriever = manager.get_retriever(search_kwargs={"k": 3})
    
    # 创建 RAG 链（使用 Ollama LLM）
    rag = RAGChain(
        retriever=retriever,
        model_name="qwen2.5:3b",
        temperature=0.7,
        base_url="http://localhost:11434"
    )
    
    # 测试问答
    questions = [
        "什么是机器学习？",
        "深度学习和机器学习有什么区别？",
        "列举几种常用的机器学习算法"
    ]
    
    for q in questions:
        print(f"\n{'='*50}")
        print(f"问题: {q}")
        print('='*50)
        
        answer, sources = rag.query(q, return_sources=True)
        print(f"\n回答:\n{answer}")
        
        print("\n参考来源:")
        for i, doc in enumerate(sources, 1):
            print(f"  [{i}] {doc.metadata.get('source', 'Unknown')}")
