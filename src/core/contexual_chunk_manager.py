import sys
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from langchain_core.documents import Document
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from langchain.retrievers import ContextualCompressionRetriever
from langchain_ibm import WatsonxRerank
from functools import lru_cache
from typing import Dict, List, Tuple

from src.core.context_manager import ContextManager
from src.utils.logging import log_agent_step
from src.retrievers.factory import CodeRetrieverFactory
from src.core.types import AgentState
from src.config.settings import settings


class ContextualChunkManager:
    """Simplified chunk manager that handles parallel chunk processing and duplicate detection"""

    def __init__(self, max_workers: int = None):
        self.seen_chunks = set()

    def is_duplicate(self, chunk: Document) -> bool:
        """Check for duplicates using class name and line numbers"""
        chunk_id = f"{chunk.metadata.get('class_name')}_{chunk.metadata.get('start_line')}_{chunk.metadata.get('end_line')}"
        if chunk_id in self.seen_chunks:
            return True
        self.seen_chunks.add(chunk_id)
        return False

    def extract_code_content(self, chunk: Document) -> Document:
        """Extract only the code content from any chunk and return as Document"""
        content = chunk.page_content
        if "// Test Setup" in content and "// Test Implementation" in content:
            # For LWC Jest tests, include both setup and test implementation
            setup = (
                content.split("// Test Setup")[1]
                .split("// Test Implementation")[0]
                .strip()
            )
            test = (
                content.split("// Test Implementation")[1]
                .split("// Test Cleanup")[0]
                .strip()
            )
            processed_content = f"// Setup\n{setup}\n\n// Test\n{test}"
        elif "// Chunk Content:" in content:
            processed_content = content.split("// Chunk Content:")[1].strip()
        elif "// Chunk Content" in content:
            processed_content = content.split("// Chunk Content")[1].strip()
        elif "// Test Method" in content:
            processed_content = content.split("// Test Method")[1].strip()
        else:
            processed_content = content

        return Document(page_content=processed_content, metadata=chunk.metadata)
