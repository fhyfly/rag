"""RAG 提示模板"""

# 基础 RAG 提示模板
DEFAULT_RAG_TEMPLATE = """基于以下检索到的上下文信息，回答用户的问题。
如果上下文中没有相关信息，请明确说明"根据提供的文档，我无法找到相关信息"。
不要编造信息。

上下文信息：
{context}

用户问题：{question}

请用中文回答，保持回答简洁且准确。"""

# 对话式 RAG 提示模板
CONVERSATIONAL_TEMPLATE = """基于以下检索到的上下文信息和对话历史，回答用户的问题。
如果上下文中没有相关信息，请明确说明"根据提供的文档，我无法找到相关信息"。
不要编造信息。

对话历史：
{chat_history}

上下文信息：
{context}

用户问题：{question}

请用中文回答，保持回答简洁且准确。"""

# 文档总结模板
SUMMARIZE_TEMPLATE = """请对以下内容进行总结：

{context}

总结（简洁准确）："""


if __name__ == "__main__":
    """测试提示模板"""
    print("=" * 60)
    print("测试 RAG 提示模板")
    print("=" * 60)
    
    try:
        # 测试 1: 检查模板存在
        print("\n1. 检查模板是否存在...")
        assert DEFAULT_RAG_TEMPLATE, "DEFAULT_RAG_TEMPLATE 应该存在"
        assert CONVERSATIONAL_TEMPLATE, "CONVERSATIONAL_TEMPLATE 应该存在"
        assert SUMMARIZE_TEMPLATE, "SUMMARIZE_TEMPLATE 应该存在"
        print("   ✓ 所有模板都存在")
        
        # 测试 2: 检查模板包含占位符
        print("\n2. 检查模板占位符...")
        assert "{context}" in DEFAULT_RAG_TEMPLATE, "DEFAULT_RAG_TEMPLATE 应该包含 {context}"
        assert "{question}" in DEFAULT_RAG_TEMPLATE, "DEFAULT_RAG_TEMPLATE 应该包含 {question}"
        print("   ✓ DEFAULT_RAG_TEMPLATE 占位符正确")
        
        assert "{context}" in CONVERSATIONAL_TEMPLATE, "CONVERSATIONAL_TEMPLATE 应该包含 {context}"
        assert "{question}" in CONVERSATIONAL_TEMPLATE, "CONVERSATIONAL_TEMPLATE 应该包含 {question}"
        assert "{chat_history}" in CONVERSATIONAL_TEMPLATE, "CONVERSATIONAL_TEMPLATE 应该包含 {chat_history}"
        print("   ✓ CONVERSATIONAL_TEMPLATE 占位符正确")
        
        assert "{context}" in SUMMARIZE_TEMPLATE, "SUMMARIZE_TEMPLATE 应该包含 {context}"
        print("   ✓ SUMMARIZE_TEMPLATE 占位符正确")
        
        # 测试 3: 打印模板预览
        print("\n3. 打印模板预览...")
        print("\n   DEFAULT_RAG_TEMPLATE:")
        print("   " + "-" * 40)
        for line in DEFAULT_RAG_TEMPLATE.split("\n")[:5]:
            print(f"   {line}")
        print("   ...")
        
        print("\n   CONVERSATIONAL_TEMPLATE:")
        print("   " + "-" * 40)
        for line in CONVERSATIONAL_TEMPLATE.split("\n")[:5]:
            print(f"   {line}")
        print("   ...")
        
        # 测试 4: 模拟格式化
        print("\n4. 测试模板格式化...")
        test_context = "这是测试上下文内容。"
        test_question = "这是测试问题？"
        
        formatted = DEFAULT_RAG_TEMPLATE.format(
            context=test_context,
            question=test_question
        )
        assert test_context in formatted, "上下文应该出现在格式化后的文本中"
        assert test_question in formatted, "问题应该出现在格式化后的文本中"
        print("   ✓ 模板格式化成功")
        print(f"   格式化结果预览: {formatted[:80]}...")
        
        # 测试 5: 模板长度
        print("\n5. 检查模板内容...")
        print(f"   DEFAULT_RAG_TEMPLATE 长度: {len(DEFAULT_RAG_TEMPLATE)} 字符")
        print(f"   CONVERSATIONAL_TEMPLATE 长度: {len(CONVERSATIONAL_TEMPLATE)} 字符")
        print(f"   SUMMARIZE_TEMPLATE 长度: {len(SUMMARIZE_TEMPLATE)} 字符")
        
        # 验证模板包含中文
        assert "中文" in DEFAULT_RAG_TEMPLATE or "回答" in DEFAULT_RAG_TEMPLATE
        print("   ✓ 模板包含中文指示")
        
        print("\n" + "=" * 60)
        print("所有测试通过！")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
