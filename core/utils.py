"""通用工具模块

提供项目中各处使用的通用工具函数。
"""
import hashlib
from pathlib import Path
from typing import Optional, Union


def compute_hash(content: str, algorithm: str = "md5") -> str:
    """计算文本内容的哈希值
    
    Args:
        content: 要计算哈希的文本内容
        algorithm: 哈希算法，支持 "md5" 和 "sha256"
        
    Returns:
        十六进制哈希字符串
        
    Raises:
        ValueError: 当指定了不支持的哈希算法时
        
    Example:
        >>> compute_hash("hello world")
        '5eb63bbbe01eeed093cb22bb8f5acdc3'
    """
    if algorithm == "md5":
        return hashlib.md5(content.encode("utf-8")).hexdigest()
    elif algorithm == "sha256":
        return hashlib.sha256(content.encode("utf-8")).hexdigest()
    raise ValueError(f"不支持的哈希算法: {algorithm}")


def ensure_directory(path: Union[str, Path]) -> Path:
    """确保目录存在，不存在则创建
    
    Args:
        path: 目录路径
        
    Returns:
        Path 对象
        
    Example:
        >>> ensure_directory("data/cache")
        PosixPath('data/cache')
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_file_read(
    file_path: str,
    encoding: str = "utf-8",
    default: Optional[str] = None
) -> Optional[str]:
    """安全读取文件内容
    
    Args:
        file_path: 文件路径
        encoding: 文件编码，默认为 utf-8
        default: 读取失败时返回的默认值
        
    Returns:
        文件内容字符串，失败则返回默认值
        
    Example:
        >>> safe_file_read("config.json", default="{}")
        '{}'
    """
    try:
        with open(file_path, "r", encoding=encoding) as f:
            return f.read()
    except (IOError, OSError, UnicodeDecodeError):
        return default


if __name__ == "__main__":
    """测试通用工具函数"""
    print("=" * 60)
    print("测试 core.utils 通用工具函数")
    print("=" * 60)
    
    import tempfile
    import os
    
    try:
        # 测试 1: 计算哈希
        print("\n1. 测试 compute_hash 哈希计算...")
        
        # MD5 测试
        hash1 = compute_hash("hello world", algorithm="md5")
        hash2 = compute_hash("hello world", algorithm="md5")
        print(f"   'hello world' MD5: {hash1}")
        assert hash1 == hash2, "相同内容哈希应相同"
        assert len(hash1) == 32, "MD5 哈希应为 32 字符"
        print("   ✓ MD5 哈希计算正确")
        
        # SHA256 测试
        hash3 = compute_hash("hello world", algorithm="sha256")
        print(f"   'hello world' SHA256: {hash3[:32]}...")
        assert len(hash3) == 64, "SHA256 哈希应为 64 字符"
        print("   ✓ SHA256 哈希计算正确")
        
        # 不同内容哈希不同
        hash4 = compute_hash("different content")
        assert hash1 != hash4, "不同内容哈希应不同"
        print("   ✓ 不同内容哈希不同")
        
        # 测试不支持的算法
        try:
            compute_hash("test", algorithm="sha512")
            print("   ✗ 应该抛出 ValueError")
        except ValueError as e:
            print(f"   ✓ 不支持的算法正确抛出异常: {e}")
        
        # 测试 2: 确保目录存在
        print("\n2. 测试 ensure_directory 目录创建...")
        with tempfile.TemporaryDirectory() as tmpdir:
            test_dir = os.path.join(tmpdir, "nested", "directory")
            result = ensure_directory(test_dir)
            
            assert os.path.exists(test_dir), "目录应该被创建"
            assert isinstance(result, Path), "返回应该是 Path 对象"
            print(f"   ✓ 目录创建成功: {result}")
            
            # 再次调用不会出错
            result2 = ensure_directory(test_dir)
            print("   ✓ 目录已存在时不会出错")
        
        # 测试 3: 安全读取文件
        print("\n3. 测试 safe_file_read 安全读取文件...")
        with tempfile.TemporaryDirectory() as tmpdir:
            # 测试读取存在的文件
            test_file = os.path.join(tmpdir, "test.txt")
            test_content = "测试文件内容\n第二行"
            with open(test_file, "w", encoding="utf-8") as f:
                f.write(test_content)
            
            content = safe_file_read(test_file)
            assert content == test_content, "应该正确读取文件内容"
            print(f"   ✓ 读取现有文件成功")
            
            # 测试读取不存在的文件
            non_existent = os.path.join(tmpdir, "nonexistent.txt")
            content = safe_file_read(non_existent)
            assert content is None, "文件不存在应返回 None"
            print(f"   ✓ 文件不存在返回 None")
            
            # 测试带默认值的读取
            content = safe_file_read(non_existent, default="default_value")
            assert content == "default_value", "应该返回默认值"
            print(f"   ✓ 使用默认值读取成功")
            
            # 测试编码错误处理
            binary_file = os.path.join(tmpdir, "binary.bin")
            with open(binary_file, "wb") as f:
                f.write(b"\xff\xfe\x00\x01")  # 无效 UTF-8
            
            content = safe_file_read(binary_file, default="decode_error")
            assert content == "decode_error", "编码错误应返回默认值"
            print(f"   ✓ 编码错误处理正确")
        
        # 测试 4: 空内容哈希
        print("\n4. 测试空内容哈希...")
        empty_hash = compute_hash("")
        print(f"   空字符串 MD5: {empty_hash}")
        assert len(empty_hash) == 32, "空内容也应返回有效哈希"
        print("   ✓ 空内容哈希计算正确")
        
        # 测试 5: 中文内容哈希
        print("\n5. 测试中文内容哈希...")
        chinese_hash = compute_hash("中文测试内容")
        print(f"   中文内容 MD5: {chinese_hash}")
        assert len(chinese_hash) == 32, "中文内容也应返回有效哈希"
        print("   ✓ 中文内容哈希计算正确")
        
        print("\n" + "=" * 60)
        print("所有测试通过！")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
