"""哈希缓存管理"""
import json
import os
from pathlib import Path
from typing import Set, Optional, Callable

try:
    # 作为包的一部分导入
    from core.config import Config
    from core.utils import compute_hash
except ImportError:
    # 直接运行模块时
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from core.config import Config
    from core.utils import compute_hash


# 确保 Optional 导入用于类型注解


class HashCacheManager:
    """文档哈希缓存管理器
    
    使用三级缓存策略：
    1. 内存缓存（运行时，访问速度最快）
    2. 文件缓存（持久化，程序重启后快速恢复）
    3. 数据库查询（后备，最慢但最准确）
    
    Example:
        >>> cache = HashCacheManager(".hash_cache.json")
        >>> content_hash = cache.compute_hash("文档内容")
        >>> cache.add_hash(content_hash)
        >>> cache.save_to_file()
    """
    
    def __init__(self, cache_file: Optional[str] = None):
        """初始化
        
        Args:
            cache_file: 缓存文件路径，默认使用 Config 中的配置
        """
        self.cache_file = cache_file or Config.vector_store.cache_file
        self._memory_cache: Set[str] = set()
    
    def compute_hash(self, content: str) -> str:
        """计算内容哈希
        
        Args:
            content: 文本内容
            
        Returns:
            MD5 哈希字符串
        """
        return compute_hash(content, algorithm="md5")
    
    def load_from_file(self) -> Set[str]:
        """从文件加载缓存
        
        Returns:
            哈希值集合，文件不存在时返回空集合
        """
        if not os.path.exists(self.cache_file):
            return set()
        
        try:
            with open(self.cache_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                return set(data.get("hashes", []))
        except (json.JSONDecodeError, IOError) as e:
            print(f"⚠️  加载缓存文件失败: {e}")
            return set()
    
    def save_to_file(self, hashes: Optional[Set[str]] = None) -> None:
        """保存缓存到文件
        
        Args:
            hashes: 要保存的哈希集合，默认使用内存缓存
        """
        hashes = hashes or self._memory_cache
        
        try:
            with open(self.cache_file, "w", encoding="utf-8") as f:
                json.dump(
                    {"hashes": list(hashes), "count": len(hashes)},
                    f,
                    ensure_ascii=False,
                    indent=2
                )
            print(f"💾 缓存已保存: {self.cache_file} ({len(hashes)} 个哈希值)")
        except IOError as e:
            print(f"⚠️  保存缓存失败: {e}")
    
    def get_cached_hashes(self) -> Set[str]:
        """获取缓存的哈希值（优先内存）
        
        Returns:
            哈希值集合
        """
        if self._memory_cache:
            return self._memory_cache
        
        file_cache = self.load_from_file()
        self._memory_cache = file_cache
        return file_cache
    
    def add_hash(self, content_hash: str) -> None:
        """添加单个哈希值到缓存
        
        Args:
            content_hash: 内容哈希值
        """
        self._memory_cache.add(content_hash)
    
    def add_hashes(self, hashes: Set[str]) -> None:
        """批量添加哈希值
        
        Args:
            hashes: 哈希值集合
        """
        self._memory_cache.update(hashes)
    
    def is_cached(self, content_hash: str) -> bool:
        """检查哈希是否已缓存
        
        Args:
            content_hash: 内容哈希值
            
        Returns:
            是否已缓存
        """
        return content_hash in self.get_cached_hashes()
    
    def clear(self) -> None:
        """清除所有缓存（内存和文件）"""
        self._memory_cache.clear()
        if os.path.exists(self.cache_file):
            os.remove(self.cache_file)
    
    def sync_with_db(self, get_hashes_func: Callable[[], Set[str]]) -> Set[str]:
        """从数据库同步缓存
        
        Args:
            get_hashes_func: 从数据库获取哈希的函数
            
        Returns:
            同步后的哈希集合
        """
        db_hashes = get_hashes_func()
        self._memory_cache = db_hashes
        self.save_to_file()
        return db_hashes


if __name__ == "__main__":
    """测试 HashCacheManager 功能"""
    print("=" * 50)
    print("测试 HashCacheManager 哈希缓存管理器")
    print("=" * 50)
    
    import tempfile
    
    try:
        # 测试 1: 初始化
        print("\n1. 测试初始化...")
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = os.path.join(tmpdir, "test_cache.json")
            cache = HashCacheManager(cache_file)
            print(f"   ✓ 创建缓存管理器成功")
            print(f"   ✓ 缓存文件: {cache.cache_file}")
            
            # 测试 2: 计算哈希
            print("\n2. 测试计算哈希...")
            test_content = "测试内容"
            hash1 = cache.compute_hash(test_content)
            hash2 = cache.compute_hash(test_content)
            hash3 = cache.compute_hash("不同内容")
            
            print(f"   ✓ 内容 '{test_content}' 的哈希: {hash1[:16]}...")
            print(f"   ✓ 相同内容哈希一致: {hash1 == hash2}")
            print(f"   ✓ 不同内容哈希不同: {hash1 != hash3}")
            
            # 测试 3: 添加和检查哈希
            print("\n3. 测试添加和检查哈希...")
            cache.add_hash(hash1)
            assert cache.is_cached(hash1), "已添加的哈希应该被缓存"
            assert not cache.is_cached(hash3), "未添加的哈希不应被缓存"
            print(f"   ✓ 哈希缓存检查正常")
            
            # 测试 4: 批量添加
            print("\n4. 测试批量添加哈希...")
            new_hashes = {hash3, "hash4", "hash5"}
            cache.add_hashes(new_hashes)
            assert cache.is_cached(hash3), "批量添加后应该能查到"
            print(f"   ✓ 批量添加成功")
            print(f"   ✓ 当前缓存数量: {len(cache.get_cached_hashes())}")
            
            # 测试 5: 保存和加载
            print("\n5. 测试保存和加载缓存...")
            cache.save_to_file()
            assert os.path.exists(cache_file), "缓存文件应该被创建"
            print(f"   ✓ 缓存文件已创建")
            
            # 创建新管理器并加载
            cache2 = HashCacheManager(cache_file)
            loaded_hashes = cache2.get_cached_hashes()
            print(f"   ✓ 从新管理器加载了 {len(loaded_hashes)} 个哈希")
            assert cache2.is_cached(hash1), "加载后应该保留之前的数据"
            
            # 测试 6: 清除缓存
            print("\n6. 测试清除缓存...")
            cache.clear()
            assert len(cache.get_cached_hashes()) == 0, "清除后应该为空"
            assert not os.path.exists(cache_file), "缓存文件应该被删除"
            print(f"   ✓ 缓存清除成功")
            
        # 测试 7: 文件不存在时的加载
        print("\n7. 测试文件不存在时的加载...")
        non_existent_cache = HashCacheManager("/non/existent/path.json")
        hashes = non_existent_cache.load_from_file()
        assert len(hashes) == 0, "文件不存在时应返回空集合"
        print(f"   ✓ 文件不存在时返回空集合")
        
        print("\n" + "=" * 50)
        print("所有测试通过！")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
