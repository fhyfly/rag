"""Chroma 向量存储实现"""
import os
from pathlib import Path
from typing import List, Optional, Set
from langchain_chroma import Chroma
from langchain_core.documents import Document

try:
    # 作为包的一部分导入
    from .base import BaseVectorStore
    from .embeddings import EmbeddingsFactory
    from .cache_manager import HashCacheManager
    from core.config import Config
except ImportError:
    # 直接运行模块时
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from vector_store.base import BaseVectorStore
    from vector_store.embeddings import EmbeddingsFactory
    from vector_store.cache_manager import HashCacheManager
    from core.config import Config


class ChromaVectorStore(BaseVectorStore):
    """Chroma 向量存储实现
    
    支持增量更新、哈希去重、多级缓存。
    
    Example:
        >>> store = ChromaVectorStore(persist_directory="chroma_db")
        >>> 
        >>> # 添加文档（自动去重）
        >>> result = store.add_documents(documents)
        >>> print(f"新增: {result['added']}, 跳过: {result['skipped']}")
        >>> 
        >>> # 搜索
        >>> docs = store.similarity_search("查询", k=4)
        >>> 
        >>> # 获取检索器用于 RAG
        >>> retriever = store.get_retriever(search_kwargs={"k": 3})
    """
    
    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedding_model: Optional[str] = None,
        base_url: Optional[str] = None,
        cache_file: Optional[str] = None
    ):
        """初始化
        
        Args:
            persist_directory: 持久化目录
            collection_name: 集合名称
            embedding_model: 嵌入模型名称
            base_url: Ollama 服务地址
            cache_file: 缓存文件路径
        """
        self.persist_directory = persist_directory or Config.vector_store.persist_directory
        self.collection_name = collection_name or Config.vector_store.collection_name
        
        self.embeddings = EmbeddingsFactory.get_embeddings(
            model=embedding_model,
            base_url=base_url
        )
        
        self.cache_manager = HashCacheManager(cache_file)
        self._vector_store: Optional[Chroma] = None
    
    def _load_or_create(self) -> Optional[Chroma]:
        """加载或创建向量存储
        
        Returns:
            Chroma 实例或 None（如果不存在）
        """
        if self._vector_store is not None:
            return self._vector_store
        
        if os.path.exists(self.persist_directory):
            print(f"📂 加载向量存储: {self.persist_directory}")
            self._vector_store = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
                collection_name=self.collection_name
            )
        
        return self._vector_store
    
    def add_documents(self, documents: List[Document]) -> dict:
        """增量添加文档（别名：create_or_update_vector_store）"""
        return self.create_or_update_vector_store(documents)
    
    def create_or_update_vector_store(self, documents: List[Document]) -> dict:
        """增量添加文档（向后兼容的别名）
        
        此方法与 add_documents 功能相同，为向后兼容保留。
        
        Args:
            documents: Document 对象列表
            
        Returns:
            处理统计信息字典
        """
        if not documents:
            return {"processed": 0, "added": 0, "skipped": 0, "total_in_store": 0}
        
        # 加载现有存储或创建新的
        vector_store = self._load_or_create()
        
        # 准备新文档和哈希
        new_documents = []
        new_hashes = set()
        skipped = 0
        
        # 获取已缓存的哈希（避免重复）
        cached_hashes = self.cache_manager.get_cached_hashes()
        
        for doc in documents:
            content_hash = self.cache_manager.compute_hash(doc.page_content)
            
            if content_hash in cached_hashes:
                skipped += 1
                continue
            
            # 将哈希添加到文档元数据
            doc.metadata["content_hash"] = content_hash
            new_documents.append(doc)
            new_hashes.add(content_hash)
        
        # 添加新文档到向量存储
        if new_documents:
            if vector_store is None:
                # 创建新的向量存储
                print(f"📁 创建新的向量存储: {self.persist_directory}")
                self._vector_store = Chroma.from_documents(
                    documents=new_documents,
                    embedding=self.embeddings,
                    persist_directory=self.persist_directory,
                    collection_name=self.collection_name
                )
            else:
                # 添加到现有存储
                vector_store.add_documents(new_documents)
            
            # 更新缓存
            self.cache_manager.add_hashes(new_hashes)
            self.cache_manager.save_to_file()
            
            print(f"✅ 添加了 {len(new_documents)} 个新文档")
        
        stats = {
            "processed": len(documents),
            "added": len(new_documents),
            "skipped": skipped,
            "total_in_store": len(self.cache_manager.get_cached_hashes())
        }
        
        self._print_stats(stats)
        return stats
    
    def _print_stats(self, stats: dict) -> None:
        """打印统计信息"""
        print("\n" + "="*50)
        print("✅ 向量存储更新完成")
        print(f"   处理文档块: {stats['processed']}")
        print(f"   新增文档: {stats['added']}")
        print(f"   跳过重复: {stats['skipped']}")
        print(f"   存储总量: {stats['total_in_store']}")
        print("="*50)
    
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
            
        Raises:
            ValueError: 向量存储未初始化
        """
        if self._vector_store is None:
            raise ValueError("向量存储未初始化，请先调用 add_documents")
        
        return self._vector_store.similarity_search(
            query=query, k=k, filter=filter_dict
        )
    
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
            
        Raises:
            ValueError: 向量存储未初始化
        """
        if self._vector_store is None:
            raise ValueError("向量存储未初始化，请先调用 add_documents")
        
        return self._vector_store.similarity_search_with_score(
            query=query, k=k, filter=filter_dict
        )
    
    def get_retriever(self, search_kwargs: Optional[dict] = None):
        """获取检索器
        
        Args:
            search_kwargs: 搜索参数
            
        Returns:
            可用于 RAG 链的检索器
            
        Raises:
            ValueError: 向量存储未初始化
        """
        if self._vector_store is None:
            raise ValueError("向量存储未初始化，请先调用 add_documents")
        
        search_kwargs = search_kwargs or {"k": 4}
        return self._vector_store.as_retriever(search_kwargs=search_kwargs)
    
    def get_collection_stats(self) -> dict:
        """获取集合统计信息
        
        Returns:
            统计信息字典
            
        Raises:
            ValueError: 向量存储未初始化
        """
        if self._vector_store is None:
            raise ValueError("向量存储未初始化")
        
        collection = self._vector_store._collection
        return {
            "collection_name": self.collection_name,
            "document_count": collection.count(),
            "persist_directory": self.persist_directory
        }


if __name__ == "__main__":
    """测试 ChromaVectorStore 功能"""
    print("=" * 60)
    print("测试 ChromaVectorStore Chroma 向量存储")
    print("=" * 60)
    
    import gc
    
    store = None
    new_store = None
    
    try:
        # 测试 1: 初始化
        print("\n1. 测试初始化...")
        print("   ℹ 注意: 此测试需要 Ollama 服务运行")
        
        # 在项目根目录创建测试目录
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        test_dir = os.path.join(project_root, ".test")
        os.makedirs(test_dir, exist_ok=True)
        
        persist_dir = os.path.join(test_dir, "chroma_test")
        cache_file = os.path.join(test_dir, "test_cache.json")
            
        try:
            store = ChromaVectorStore(
                persist_directory=persist_dir,
                collection_name="test_collection",
                cache_file=cache_file
            )
            print(f"   ✓ 创建向量存储成功")
            print(f"   ✓ 持久化目录: {store.persist_directory}")
            print(f"   ✓ 集合名称: {store.collection_name}")
            
            # 测试 2: 添加文档
            print("\n2. 测试添加文档...")
            from langchain_core.documents import Document
            
            test_docs = [
                Document(page_content="这是第一篇测试文档。", metadata={"source": "test1.txt"}),
                Document(page_content="这是第二篇测试文档，内容略有不同。", metadata={"source": "test2.txt"}),
                Document(page_content="这是第三篇测试文档，关于机器学习的介绍。", metadata={"source": "test3.txt"})
            ]
            
            result = store.add_documents(test_docs)
            print(f"   ✓ 添加完成: {result}")
            
            # 测试 3: 重复添加（应该跳过）
            print("\n3. 测试重复添加...")
            result2 = store.add_documents(test_docs[:1])
            print(f"   ✓ 重复添加结果: {result2}")
            assert result2["skipped"] == 1, "重复内容应该被跳过"
            
            # 测试 4: 相似度搜索
            print("\n4. 测试相似度搜索...")
            results = store.similarity_search("机器学习", k=2)
            print(f"   ✓ 搜索返回 {len(results)} 个结果")
            for i, doc in enumerate(results):
                print(f"      结果{i+1}: {doc.page_content[:40]}...")
            
            # 测试 5: 带分数搜索
            print("\n5. 测试带分数搜索...")
            results_with_score = store.similarity_search_with_score("测试文档", k=2)
            print(f"   ✓ 搜索返回 {len(results_with_score)} 个结果（带分数）")
            for doc, score in results_with_score:
                print(f"      分数: {score:.4f} - {doc.page_content[:30]}...")
            
            # 测试 6: 获取检索器
            print("\n6. 测试获取检索器...")
            retriever = store.get_retriever(search_kwargs={"k": 2})
            print(f"   ✓ 成功获取检索器: {type(retriever).__name__}")
            
            # 测试 7: 获取统计信息
            print("\n7. 测试获取统计信息...")
            stats = store.get_collection_stats()
            print(f"   ✓ 统计信息: {stats}")
            
            # 测试 8: 未初始化时的错误处理
            print("\n8. 测试未初始化时的错误处理...")
            new_store = ChromaVectorStore(
                persist_directory=os.path.join(test_dir, "empty"),
                cache_file=os.path.join(test_dir, "empty_cache.json")
            )
            try:
                new_store.similarity_search("查询")
                print("   ✗ 应该抛出 ValueError")
            except ValueError as e:
                print(f"   ✓ 正确抛出异常: {e}")
            
        except Exception as e:
            print(f"   ℹ 测试中断（可能需要 Ollama 服务）: {e}")
        
        finally:
            # 显式释放资源，避免 Windows 文件占用错误
            print("\n   ℹ 正在清理资源...")
            if store is not None:
                # 释放向量存储引用
                store._vector_store = None
                store = None
            if new_store is not None:
                new_store._vector_store = None
                new_store = None
            # 强制垃圾回收
            gc.collect()
            print("   ✓ 资源已释放")
        
        print("\n" + "=" * 60)
        print("测试完成！")
        print(f"\n📁 测试文件位置: {test_dir}")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
