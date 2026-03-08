"""
LangChain RAG 完整示例 - 主运行脚本
使用 Ollama 本地模型（嵌入 + LLM）

本脚本演示了完整的 RAG 流程：
1. 文档加载和分割
2. 向量存储创建（Ollama 嵌入模型）
3. 检索和问答（Ollama LLM）
"""

import os
import sys
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 使用新的模块化导入路径
from document_loader import DocumentProcessor
from vector_store import ChromaVectorStore as VectorStoreManager
from rag import RAGChain, ConversationalRAGChain


# Ollama 配置
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:4b")
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:3b")


def setup_vector_store(data_dir: str = "data", force_rebuild: bool = False):
    """
    设置向量存储
    
    Args:
        data_dir: 数据目录
        force_rebuild: 是否强制重建向量存储
        
    Returns:
        VectorStoreManager 实例
    """
    # 1. 使用 DocumentProcessor 加载文档
    print("\n" + "="*50)
    print("步骤 1: 加载文档")
    print("="*50)
    
    processor = DocumentProcessor(
        chunk_size=500,
        chunk_overlap=50
    )
    documents = processor.process(data_dir, is_directory=True)
    
    if not documents:
        print("⚠️  未找到任何文档")
        return None
    
    # 2. 存储到向量库（自动去重）
    print("\n" + "="*50)
    print("步骤 2: 更新向量存储")
    print("="*50)
    
    manager = VectorStoreManager(
        embedding_model=OLLAMA_EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL
    )
    
    manager.create_or_update_vector_store(documents)
    
    return manager


def interactive_qa(rag_chain: RAGChain):
    """
    交互式问答模式
    
    Args:
        rag_chain: RAG 链实例
    """
    print("\n" + "="*50)
    print("🤖 RAG 问答系统已启动")
    print("="*50)
    print("命令:")
    print("  - 输入问题获取回答")
    print("  - 输入 'history' 查看对话历史")
    print("  - 输入 'clear' 清除对话历史")
    print("  - 输入 'quit' 或 'exit' 退出")
    print("="*50)
    
    while True:
        print()
        user_input = input("👤 你: ").strip()
        
        if not user_input:
            continue
        
        # 处理命令
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("👋 再见！")
            break
        
        elif user_input.lower() == 'history':
            history = rag_chain.get_chat_history()
            if not history:
                print("📭 暂无对话历史")
            else:
                print("\n📜 对话历史:")
                for i, turn in enumerate(history, 1):
                    print(f"\n--- 对话 {i} ---")
                    print(f"问: {turn['human']}")
                    print(f"答: {turn['ai'][:100]}...")
            continue
        
        elif user_input.lower() == 'clear':
            rag_chain.clear_history()
            continue
        
        # 执行问答
        try:
            answer, sources = rag_chain.query(user_input, return_sources=True)
            
            print(f"\n🤖 助手: {answer}")
            print(f"\n📚 参考来源:")
            for i, doc in enumerate(sources, 1):
                source = doc.metadata.get('source', 'Unknown')
                chunk_id = doc.metadata.get('chunk_id', 'N/A')
                print(f"  [{i}] {source} (块 {chunk_id})")
                
        except Exception as e:
            print(f"❌ 错误: {e}")


def run_demo_questions(rag_chain: RAGChain):
    """
    运行演示问题
    
    Args:
        rag_chain: RAG 链实例
    """
    demo_questions = [
        "什么是机器学习？请简要解释。",
        "深度学习和机器学习有什么区别？",
        "列举几种常用的机器学习算法",
        "什么是神经网络？它有什么应用？",
        "Transformer 架构有什么特点？",
        "如何解决过拟合问题？"
    ]
    
    print("\n" + "="*50)
    print("📝 演示问答")
    print("="*50)
    
    for i, question in enumerate(demo_questions, 1):
        print(f"\n{'─'*50}")
        print(f"问题 {i}/{len(demo_questions)}: {question}")
        print('─'*50)
        
        try:
            result = rag_chain.query_with_context(question)
            
            print(f"\n🤖 回答:\n{result['answer']}")
            print(f"\n📚 参考来源:")
            for j, doc in enumerate(result['source_documents'], 1):
                source = doc.metadata.get('source', 'Unknown')
                print(f"  [{j}] {source}")
                
        except Exception as e:
            print(f"❌ 错误: {e}")


def main():
    """主函数"""
    print("="*50)
    print("🚀 LangChain RAG 完整示例（Ollama 本地模型）")
    print("="*50)
    
    # 显示配置
    print(f"\n📋 当前配置:")
    print(f"   Ollama 服务: {OLLAMA_BASE_URL}")
    print(f"   嵌入模型: {OLLAMA_EMBEDDING_MODEL}")
    print(f"   LLM 模型: {OLLAMA_LLM_MODEL}")
    
    # 检查数据目录
    if not os.path.exists("data"):
        print("\n⚠️ 错误: data 目录不存在")
        return
    
    # 设置向量存储
    try:
        manager = setup_vector_store(data_dir="data", force_rebuild=False)
        if manager is None:
            print("\n⚠️  无法设置向量存储，请检查文档目录")
            return
    except Exception as e:
        print(f"❌ 设置向量存储失败: {e}")
        print("\n请确保:")
        print("  1. Ollama 服务已启动")
        print(f"  2. 嵌入模型已下载: ollama pull {OLLAMA_EMBEDDING_MODEL}")
        return
    
    # 获取检索器
    retriever = manager.get_retriever(search_kwargs={"k": 4})
    
    # 创建 RAG 链
    print("\n" + "="*50)
    print("步骤 3: 初始化 RAG 链")
    print("="*50)
    
    try:
        rag_chain = RAGChain(
            retriever=retriever,
            model_name=OLLAMA_LLM_MODEL,
            temperature=0.7,
            base_url=OLLAMA_BASE_URL
        )
        print("✅ RAG 链初始化完成")
    except Exception as e:
        print(f"❌ RAG 链初始化失败: {e}")
        print(f"\n请确保 LLM 模型已下载: ollama pull {OLLAMA_LLM_MODEL}")
        return
    
    # 选择运行模式
    print("\n" + "="*50)
    print("选择运行模式:")
    print("  1. 演示模式 - 运行预设问题")
    print("  2. 交互模式 - 自由提问")
    print("="*50)
    
    choice = input("\n请输入选项 (1/2): ").strip()
    
    if choice == "1":
        run_demo_questions(rag_chain)
    elif choice == "2":
        interactive_qa(rag_chain)
    else:
        print("无效的选项，将运行演示模式")
        run_demo_questions(rag_chain)
    
    print("\n" + "="*50)
    print("✨ 完成！")
    print("="*50)


if __name__ == "__main__":
    main()
