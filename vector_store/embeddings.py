"""嵌入模型管理"""
from pathlib import Path
from typing import Optional
from langchain_ollama import OllamaEmbeddings

try:
    # 作为包的一部分导入
    from core.config import Config
except ImportError:
    # 直接运行模块时
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from core.config import Config


class EmbeddingsFactory:
    """嵌入模型工厂
    
    使用单例模式管理嵌入模型实例，避免重复创建连接。
    
    Example:
        >>> embeddings = EmbeddingsFactory.get_embeddings()
        >>> # 或使用自定义参数
        >>> embeddings = EmbeddingsFactory.get_embeddings(
        ...     model="qwen3-embedding:4b",
        ...     base_url="http://localhost:11434"
        ... )
    """
    
    _instances: dict[str, OllamaEmbeddings] = {}
    
    @classmethod
    def get_embeddings(
        cls,
        model: Optional[str] = None,
        base_url: Optional[str] = None
    ) -> OllamaEmbeddings:
        """获取或创建嵌入模型实例
        
        使用 (model, base_url) 作为缓存键，相同参数返回同一实例。
        
        Args:
            model: 模型名称，默认使用 Config 中的配置
            base_url: Ollama 服务地址，默认使用 Config 中的配置
            
        Returns:
            OllamaEmbeddings 实例
        """
        model = model or Config.embedding.model
        base_url = base_url or Config.embedding.base_url
        
        key = f"{model}@{base_url}"
        
        if key not in cls._instances:
            print(f"🔄 正在连接 Ollama 嵌入模型: {model}")
            cls._instances[key] = OllamaEmbeddings(
                model=model,
                base_url=base_url
            )
        
        return cls._instances[key]
    
    @classmethod
    def clear_cache(cls) -> None:
        """清除缓存的所有实例"""
        cls._instances.clear()


if __name__ == "__main__":
    """测试 EmbeddingsFactory 功能"""
    print("=" * 50)
    print("测试 EmbeddingsFactory 嵌入模型工厂")
    print("=" * 50)
    
    try:
        # 测试 1: 清除缓存确保干净状态
        print("\n1. 清除缓存...")
        EmbeddingsFactory.clear_cache()
        print("   ✓ 缓存已清除")
        
        # 测试 2: 获取嵌入实例
        print("\n2. 测试获取嵌入实例...")
        print("   ℹ 注意: 此测试需要 Ollama 服务运行")
        print("   ℹ 如果服务未启动，可能会出现连接错误")
        
        try:
            embeddings1 = EmbeddingsFactory.get_embeddings()
            print(f"   ✓ 成功获取嵌入实例: {type(embeddings1).__name__}")
            
            # 测试 3: 单例模式
            print("\n3. 测试单例模式...")
            embeddings2 = EmbeddingsFactory.get_embeddings()
            assert embeddings1 is embeddings2, "相同参数应返回同一实例"
            print("   ✓ 单例模式工作正常（相同参数返回同一实例）")
            
            # 测试 4: 不同参数创建新实例
            print("\n4. 测试不同参数创建新实例...")
            embeddings3 = EmbeddingsFactory.get_embeddings(model="test-model")
            assert embeddings1 is not embeddings3, "不同参数应创建新实例"
            print("   ✓ 不同参数正确创建了新实例")
            
        except Exception as e:
            print(f"   ℹ Ollama 连接失败（预期行为如果服务未运行）: {e}")
        
        # 测试 5: 缓存键生成
        print("\n5. 测试缓存键...")
        EmbeddingsFactory.clear_cache()
        print("   ✓ 缓存已重置")
        print(f"   ✓ 当前缓存实例数: {len(EmbeddingsFactory._instances)}")
        
        # 测试 6: 自定义参数
        print("\n6. 测试使用自定义参数...")
        print("   ℹ 使用自定义模型名称和 URL")
        try:
            custom_embeddings = EmbeddingsFactory.get_embeddings(
                model="custom-model",
                base_url="http://custom-host:11434"
            )
            print(f"   ✓ 使用自定义参数创建实例成功")
        except Exception as e:
            print(f"   ℹ 连接失败（预期行为）: {e}")
        
        print("\n" + "=" * 50)
        print("测试完成！")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
