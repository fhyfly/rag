"""向后兼容模块

此包提供对旧版 API 的兼容性支持，已标记为弃用。
请尽快迁移到新的包结构。
"""
import warnings

warnings.warn(
    "legacy 包已弃用，请迁移到新的包结构: "
    "document_loader, vector_store, rag",
    DeprecationWarning,
    stacklevel=2
)
