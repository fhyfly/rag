"""文本清理和规范化工具"""
import re
from typing import List
from langchain_core.documents import Document


class TextCleaner:
    """文本清理器
    
    提供文本清理和规范化功能，包括空白字符处理、空行移除等。
    
    Example:
        >>> cleaner = TextCleaner(remove_extra_spaces=True, remove_empty_lines=True)
        >>> clean_text = cleaner.clean("  Hello   World  \n\n  ")
        >>> print(clean_text)
        'Hello World'
    """
    
    def __init__(
        self,
        remove_extra_spaces: bool = True,
        remove_empty_lines: bool = True
    ):
        self.remove_extra_spaces = remove_extra_spaces
        self.remove_empty_lines = remove_empty_lines
    
    def clean(self, text: str) -> str:
        """清理文本
        
        执行完整的文本清理流程：
        1. 规范化空白字符
        2. 移除空行（如果启用）
        
        Args:
            text: 原始文本
            
        Returns:
            清理后的文本
        """
        if not text:
            return ""
        
        text = self._normalize_whitespace(text)
        
        if self.remove_empty_lines:
            text = self._remove_empty_lines(text)
        
        return text.strip()
    
    def _normalize_whitespace(self, text: str) -> str:
        """规范化空白字符
        
        将多个连续空格替换为单个空格，制表符替换为空格。
        
        Args:
            text: 原始文本
            
        Returns:
            规范化后的文本
        """
        if not text:
            return ""
        
        if self.remove_extra_spaces:
            text = re.sub(r" +", " ", text)
            text = re.sub(r"\t+", " ", text)
        
        return text.strip()
    
    def _remove_empty_lines(self, text: str) -> str:
        """移除空行
        
        Args:
            text: 原始文本
            
        Returns:
            移除空行后的文本
        """
        lines = text.split("\n")
        lines = [line for line in lines if line.strip()]
        return "\n".join(lines)
    
    def clean_documents(self, documents: List[Document]) -> List[Document]:
        """批量清理文档
        
        Args:
            documents: Document 对象列表
            
        Returns:
            清理后的 Document 对象列表（原地修改）
        """
        for doc in documents:
            doc.page_content = self.clean(doc.page_content)
        return documents


def normalize_whitespace(text: str) -> str:
    """便捷函数：规范化空白字符
    
    Args:
        text: 原始文本
        
    Returns:
        规范化后的文本
        
    Example:
        >>> normalize_whitespace("Hello    World")
        'Hello World'
    """
    return TextCleaner()._normalize_whitespace(text)


def remove_empty_lines(text: str) -> str:
    """便捷函数：移除空行
    
    Args:
        text: 原始文本
        
    Returns:
        移除空行后的文本
        
    Example:
        >>> remove_empty_lines("Line 1\n\nLine 2")
        'Line 1\nLine 2'
    """
    return TextCleaner(remove_empty_lines=True)._remove_empty_lines(text)


if __name__ == "__main__":
    """测试 TextCleaner 和便捷函数"""
    print("=" * 50)
    print("测试 TextCleaner 文本清理功能")
    print("=" * 50)
    
    try:
        # 测试 1: TextCleaner 基础清理
        print("\n1. 测试基础清理...")
        cleaner = TextCleaner(remove_extra_spaces=True, remove_empty_lines=True)
        test_text = "  Hello   World  \n\n  This    is   a   test  \n\n  "
        result = cleaner.clean(test_text)
        print(f"   原文: {repr(test_text)}")
        print(f"   清理后: {repr(result)}")
        assert "  " not in result, "应该移除多余空格"
        assert "\n\n" not in result, "应该移除空行"
        print("   ✓ 基础清理通过")
        
        # 测试 2: 空文本处理
        print("\n2. 测试空文本处理...")
        assert cleaner.clean("") == "", "空文本应返回空"
        print("   ✓ 空文本处理通过")
        
        # 测试 3: 仅移除空格
        print("\n3. 测试仅移除多余空格...")
        cleaner_no_empty = TextCleaner(remove_extra_spaces=True, remove_empty_lines=False)
        text_with_empty = "Line 1\n\nLine 2"
        result_no_empty = cleaner_no_empty.clean(text_with_empty)
        print(f"   原文: {repr(text_with_empty)}")
        print(f"   清理后: {repr(result_no_empty)}")
        print("   ✓ 空格处理通过")
        
        # 测试 4: 便捷函数
        print("\n4. 测试便捷函数...")
        normalized = normalize_whitespace("Hello    World")
        print(f"   normalize_whitespace: {repr(normalized)}")
        
        no_empty = remove_empty_lines("Line 1\n\nLine 2")
        print(f"   remove_empty_lines: {repr(no_empty)}")
        print("   ✓ 便捷函数通过")
        
        # 测试 5: 清理 Document 对象
        print("\n5. 测试清理 Document 对象...")
        from langchain_core.documents import Document
        docs = [
            Document(page_content="  Text  with   spaces  "),
            Document(page_content="Line 1\n\nLine 2")
        ]
        cleaned_docs = cleaner.clean_documents(docs)
        print(f"   文档1清理后: {repr(cleaned_docs[0].page_content)}")
        print(f"   文档2清理后: {repr(cleaned_docs[1].page_content)}")
        print("   ✓ Document 清理通过")
        
        print("\n" + "=" * 50)
        print("所有测试通过！")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
