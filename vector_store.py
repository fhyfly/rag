"""
向量存储模块
用于将文档转换为向量并存储到向量数据库中
使用 Ollama 本地嵌入模型，支持增量更新和哈希去重

优化方案记录（供将来参考）：
1. Bloom Filter：对于超大规模数据集（百万级以上），可以使用布隆过滤器进行预过滤，
   减少内存占用，但会有极小的误判率
2. 分批处理：当处理大量文档时，可以采用分批处理策略，每批处理N个文档后保存缓存，
   避免内存溢出和长时间运行导致的数据丢失
3. 缓存压缩：对于非常大的哈希集合，可以使用压缩算法（如gzip）存储缓存文件，
   减少磁盘占用
4. 增量缓存更新：当前每次全量保存缓存，可以改为只追加新哈希值，提高性能
5. 缓存过期策略：可以添加时间戳，实现缓存定期刷新，防止缓存与数据库不一致
6. 多级缓存：可以添加Redis等外部缓存层，支持分布式部署
"""

import hashlib
import json
import os
from typing import List, Optional, Set
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()


class VectorStoreManager:
    """向量存储管理器：管理文档的向量化和存储，支持增量更新和哈希去重
    
    使用混合缓存方案（内存 + 文件缓存）：
    - 内存缓存：运行时保存在 self._existing_hashes 中，访问速度快
    - 文件缓存：持久化保存在 JSON 文件中，程序重启后快速恢复
    """

    def __init__(
        self,
        persist_directory: str = "chroma_db",
        collection_name: str = "documents",
        embedding_model: str = "qwen3-embedding:4b",
        base_url: str = "http://localhost:11434",
        cache_file: str = ".hash_cache.json"
    ):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.cache_file = cache_file

        print(f"🔄 正在连接 Ollama 嵌入模型: {embedding_model}")
        self.embeddings = OllamaEmbeddings(
            model=embedding_model,
            base_url=base_url
        )

        self.vector_store: Optional[Chroma] = None
        # 内存缓存：存储已存在的文档哈希值
        self._existing_hashes: Set[str] = set()

    def _compute_hash(self, content: str) -> str:
        """计算文本内容的 MD5 哈希值"""
        return hashlib.md5(content.encode('utf-8')).hexdigest()

    def _load_cache_from_file(self) -> Set[str]:
        """从 JSON 文件加载哈希集合到内存缓存
        
        Returns:
            Set[str]: 从文件加载的哈希集合，如果文件不存在则返回空集合
        """
        if not os.path.exists(self.cache_file):
            return set()

        try:
            with open(self.cache_file, 'r', encoding='utf-8') as f:
                cache_data = json.load(f)
                hashes = set(cache_data.get('hashes', []))
                print(f"📂 从文件加载缓存: {len(hashes)} 个哈希值")
                return hashes
        except (json.JSONDecodeError, IOError) as e:
            print(f"⚠️  加载缓存文件失败: {e}")
            return set()

    def _save_cache_to_file(self) -> None:
        """将内存中的哈希集合保存到 JSON 文件
        
        将当前内存中的 self._existing_hashes 持久化到磁盘，
        以便下次程序启动时快速恢复，避免重复查询数据库。
        """
        try:
            cache_data = {
                'hashes': list(self._existing_hashes),
                'count': len(self._existing_hashes)
            }
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(cache_data, f, ensure_ascii=False, indent=2)
            print(f"💾 缓存已保存到文件: {self.cache_file} ({len(self._existing_hashes)} 个哈希值)")
        except IOError as e:
            print(f"⚠️  保存缓存文件失败: {e}")

    def _get_existing_hashes(self) -> Set[str]:
        """获取向量存储中已存在的所有文档哈希值
        
        使用三级缓存策略：
        1. 优先从内存缓存获取（最快）
        2. 内存没有则尝试从文件加载（较快）
        3. 文件没有则从数据库加载并保存到文件（最慢，但会更新缓存）
        
        Returns:
            Set[str]: 已存在的文档哈希值集合
        """
        # 第一级：检查内存缓存
        if self._existing_hashes:
            return self._existing_hashes

        # 第二级：尝试从文件加载缓存
        file_cache = self._load_cache_from_file()
        if file_cache:
            self._existing_hashes = file_cache
            return self._existing_hashes

        # 第三级：从数据库加载（并保存到文件缓存）
        if self.vector_store is None:
            return set()

        try:
            collection = self.vector_store._collection
            results = collection.get(include=['metadatas'])

            hashes = set()
            if results and 'metadatas' in results and results['metadatas']:
                for metadata in results['metadatas']:
                    if metadata and 'content_hash' in metadata:
                        hashes.add(metadata['content_hash'])

            # 更新内存缓存
            self._existing_hashes = hashes
            # 保存到文件缓存，加速下次启动
            self._save_cache_to_file()
            print(f"🗄️  从数据库加载: {len(hashes)} 个哈希值")

            return hashes
        except Exception as e:
            print(f"⚠️  获取已有哈希值失败: {e}")
            return set()

    def _load_if_exists(self) -> Optional[Chroma]:
        """加载已有向量存储（如果不存在则返回 None）"""
        if self.vector_store is not None:
            return self.vector_store

        if os.path.exists(self.persist_directory):
            print(f"📂 加载向量存储: {self.persist_directory}")
            self.vector_store = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
                collection_name=self.collection_name
            )

        return self.vector_store

    def create_or_update_vector_store(
        self,
        documents: List[Document]
    ) -> dict:
        """主入口方法：接收已处理的文档并增量更新向量存储
        
        流程：
        1. 为文档计算哈希（如果没有）
        2. 尝试加载已有向量存储
        3. 获取已有哈希值（使用缓存机制）并过滤新文档
        4. 添加新文档到向量存储
        5. 更新内存缓存并保存到文件
        
        Args:
            documents: 已处理的文档列表（已分割并带有 chunk_id 和 chunk_size 元数据）
            
        Returns:
            dict: 处理统计信息
        """
        print("\n" + "="*50)
        print("📚 开始更新向量存储")
        print("="*50)

        if not documents:
            print("⚠️  未提供任何文档")
            return {
                'processed': 0,
                'added': 0,
                'skipped': 0,
                'total_in_store': len(self._get_existing_hashes())
            }

        print(f"📄 接收到 {len(documents)} 个文档块")

        # 步骤1：尝试加载已有向量存储（如果不存在则保持为 None）
        self._load_if_exists()

        # 步骤2：为文档计算哈希（如果没有）并获取已有哈希值
        existing_hashes = self._get_existing_hashes()
        new_documents = []
        skipped_count = 0

        for doc in documents:
            content_hash = doc.metadata.get('content_hash')
            if content_hash is None:
                content_hash = self._compute_hash(doc.page_content)
                doc.metadata['content_hash'] = content_hash

            if content_hash in existing_hashes:
                skipped_count += 1
            else:
                new_documents.append(doc)

        # 步骤3：添加新文档
        if new_documents:
            if self.vector_store is None:
                print(f"🆕 创建向量存储，添加 {len(new_documents)} 个文档...")
                self.vector_store = Chroma.from_documents(
                    documents=new_documents,
                    embedding=self.embeddings,
                    persist_directory=self.persist_directory,
                    collection_name=self.collection_name
                )
            else:
                print(f"➕ 添加 {len(new_documents)} 个新文档...")
                self.vector_store.add_documents(new_documents)
            
            # 更新内存缓存：将新文档的哈希值加入缓存
            for doc in new_documents:
                self._existing_hashes.add(doc.metadata.get('content_hash'))
            
            # 保存缓存到文件，确保持久化
            self._save_cache_to_file()
        else:
            print("📋 所有文档已存在，无需添加")

        # 步骤4：返回统计信息
        result = {
            'processed': len(documents),
            'added': len(new_documents),
            'skipped': skipped_count,
            'total_in_store': len(self._existing_hashes)
        }

        print("\n" + "="*50)
        print("✅ 向量存储更新完成")
        print(f"   处理文档块: {result['processed']}")
        print(f"   新增文档: {result['added']}")
        print(f"   跳过重复: {result['skipped']}")
        print(f"   存储总量: {result['total_in_store']}")
        print("="*50)

        return result

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter_dict: Optional[dict] = None
    ) -> List[Document]:
        """相似度搜索"""
        if self.vector_store is None:
            raise ValueError("向量存储未初始化，请先调用 create_or_update_vector_store")

        return self.vector_store.similarity_search(
            query=query,
            k=k,
            filter=filter_dict
        )

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter_dict: Optional[dict] = None
    ) -> List[tuple]:
        """相似度搜索（带分数）"""
        if self.vector_store is None:
            raise ValueError("向量存储未初始化，请先调用 create_or_update_vector_store")

        return self.vector_store.similarity_search_with_score(
            query=query,
            k=k,
            filter=filter_dict
        )

    def get_retriever(self, search_kwargs: Optional[dict] = None):
        """获取检索器（用于 RAG 链）"""
        if self.vector_store is None:
            raise ValueError("向量存储未初始化，请先调用 create_or_update_vector_store")

        if search_kwargs is None:
            search_kwargs = {"k": 4}

        return self.vector_store.as_retriever(search_kwargs=search_kwargs)

    def get_collection_stats(self) -> dict:
        """获取集合统计信息"""
        if self.vector_store is None:
            raise ValueError("向量存储未初始化")

        collection = self.vector_store._collection
        count = collection.count()

        return {
            "collection_name": self.collection_name,
            "document_count": count,
            "persist_directory": self.persist_directory
        }


if __name__ == "__main__":
    # 测试向量存储管理器
    from document_loader import DocumentProcessor
    
    # 1. 加载文档
    processor = DocumentProcessor()
    documents = processor.process("data", is_directory=True)
    
    # 2. 存储到向量库
    manager = VectorStoreManager(
        embedding_model="qwen3-embedding:4b",
        base_url="http://localhost:11434"
    )
    
    # 测试增量更新功能
    print("\n🧪 测试增量更新功能")
    result = manager.create_or_update_vector_store(documents)

    # 再次运行，测试去重功能
    print("\n🧪 再次运行，测试去重功能")
    result2 = manager.create_or_update_vector_store(documents)

    # 测试搜索
    query = "什么是机器学习？"
    print(f"\n🔍 测试查询: {query}")

    results = manager.similarity_search_with_score(query, k=3)

    print("\n=== 搜索结果 ===")
    for doc, score in results:
        print(f"\n相似度分数: {score:.4f}")
        print(f"哈希值: {doc.metadata.get('content_hash', 'N/A')[:8]}...")
        print(f"内容: {doc.page_content[:150]}...")
