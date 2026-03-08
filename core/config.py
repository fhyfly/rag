"""配置管理模块

集中管理所有模块的默认配置，支持环境变量覆盖
"""
import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class EmbeddingConfig:
    """嵌入模型配置"""
    model: str = "qwen3-embedding:4b"
    base_url: str = "http://localhost:11434"


@dataclass
class VectorStoreConfig:
    """向量存储配置"""
    persist_directory: str = "chroma_db"
    collection_name: str = "documents"
    cache_file: str = ".hash_cache.json"


@dataclass
class LLMConfig:
    """LLM 配置"""
    model: str = "qwen2.5:3b"
    temperature: float = 0.7
    base_url: str = "http://localhost:11434"


@dataclass
class DocumentProcessingConfig:
    """文档处理配置"""
    chunk_size: int = 500
    chunk_overlap: int = 50
    separators: List[str] = field(default_factory=lambda: ["\n\n", "\n", "。", " ", ""])
    remove_extra_spaces: bool = True
    remove_empty_lines: bool = True


class Config:
    """全局配置管理器
    
    集中管理所有配置，支持从环境变量加载。
    使用方式:
        >>> from core.config import Config
        >>> Config.load_from_env()
        >>> print(Config.llm.model)
    """
    
    embedding: EmbeddingConfig = EmbeddingConfig()
    vector_store: VectorStoreConfig = VectorStoreConfig()
    llm: LLMConfig = LLMConfig()
    document: DocumentProcessingConfig = DocumentProcessingConfig()
    
    @classmethod
    def load_from_env(cls) -> None:
        """从环境变量加载配置
        
        支持的环境变量:
        - EMBEDDING_MODEL: 嵌入模型名称
        - OLLAMA_BASE_URL: Ollama 服务地址
        - CHROMA_PERSIST_DIR: Chroma 持久化目录
        - LLM_MODEL: LLM 模型名称
        - LLM_TEMPERATURE: LLM 温度参数
        """
        # Embedding 配置
        if embedding_model := os.getenv("EMBEDDING_MODEL"):
            cls.embedding.model = embedding_model
        if ollama_url := os.getenv("OLLAMA_BASE_URL"):
            cls.embedding.base_url = ollama_url
        
        # Vector Store 配置
        if persist_dir := os.getenv("CHROMA_PERSIST_DIR"):
            cls.vector_store.persist_directory = persist_dir
        if collection := os.getenv("CHROMA_COLLECTION"):
            cls.vector_store.collection_name = collection
        if cache_file := os.getenv("HASH_CACHE_FILE"):
            cls.vector_store.cache_file = cache_file
        
        # LLM 配置
        if llm_model := os.getenv("LLM_MODEL"):
            cls.llm.model = llm_model
        if llm_temp := os.getenv("LLM_TEMPERATURE"):
            cls.llm.temperature = float(llm_temp)
        if llm_url := os.getenv("OLLAMA_BASE_URL"):
            cls.llm.base_url = llm_url
        
        # Document 处理配置
        if chunk_size := os.getenv("CHUNK_SIZE"):
            cls.document.chunk_size = int(chunk_size)
        if chunk_overlap := os.getenv("CHUNK_OVERLAP"):
            cls.document.chunk_overlap = int(chunk_overlap)


# 自动加载环境变量配置
Config.load_from_env()


if __name__ == "__main__":
    """测试配置管理功能"""
    print("=" * 60)
    print("测试 Config 配置管理")
    print("=" * 60)
    
    import tempfile
    import sys
    
    try:
        # 测试 1: 默认配置值
        print("\n1. 测试默认配置值...")
        print(f"   Embedding Model: {Config.embedding.model}")
        print(f"   Embedding URL: {Config.embedding.base_url}")
        print(f"   LLM Model: {Config.llm.model}")
        print(f"   LLM Temperature: {Config.llm.temperature}")
        print(f"   Vector Store Dir: {Config.vector_store.persist_directory}")
        print(f"   Chunk Size: {Config.document.chunk_size}")
        print("   ✓ 默认配置已加载")
        
        # 测试 2: 从环境变量加载
        print("\n2. 测试从环境变量加载配置...")
        
        # 保存原始值
        original_embedding = Config.embedding.model
        original_llm = Config.llm.model
        original_temp = Config.llm.temperature
        
        # 设置测试环境变量
        os.environ["EMBEDDING_MODEL"] = "test-embedding-model"
        os.environ["LLM_MODEL"] = "test-llm-model"
        os.environ["LLM_TEMPERATURE"] = "0.5"
        os.environ["CHUNK_SIZE"] = "1000"
        
        # 重新加载
        Config.load_from_env()
        
        assert Config.embedding.model == "test-embedding-model"
        assert Config.llm.model == "test-llm-model"
        assert Config.llm.temperature == 0.5
        assert Config.document.chunk_size == 1000
        print("   ✓ 环境变量配置已正确加载")
        
        # 恢复原始值
        del os.environ["EMBEDDING_MODEL"]
        del os.environ["LLM_MODEL"]
        del os.environ["LLM_TEMPERATURE"]
        del os.environ["CHUNK_SIZE"]
        
        Config.embedding.model = original_embedding
        Config.llm.model = original_llm
        Config.llm.temperature = original_temp
        Config.document.chunk_size = 500
        
        # 测试 3: 验证配置类型
        print("\n3. 验证配置类型...")
        assert isinstance(Config.embedding, EmbeddingConfig)
        assert isinstance(Config.vector_store, VectorStoreConfig)
        assert isinstance(Config.llm, LLMConfig)
        assert isinstance(Config.document, DocumentProcessingConfig)
        print("   ✓ 所有配置都是正确的数据类类型")
        
        # 测试 4: 验证分隔符配置
        print("\n4. 验证分隔符配置...")
        separators = Config.document.separators
        print(f"   分隔符: {separators}")
        assert "\n\n" in separators
        assert "\n" in separators
        assert " " in separators
        print("   ✓ 分隔符配置正确")
        
        # 测试 5: Vector Store 配置
        print("\n5. 验证 Vector Store 配置...")
        print(f"   持久化目录: {Config.vector_store.persist_directory}")
        print(f"   集合名称: {Config.vector_store.collection_name}")
        print(f"   缓存文件: {Config.vector_store.cache_file}")
        print("   ✓ Vector Store 配置正确")
        
        print("\n" + "=" * 60)
        print("所有测试通过！")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
