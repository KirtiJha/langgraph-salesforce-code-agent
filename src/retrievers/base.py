import asyncio
from typing import List, Dict
import sys
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_milvus import Milvus
from langchain.retrievers import ContextualCompressionRetriever
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from flashrank import Ranker  # Added import
from src.utils.code_utils import process_document_metadata
from src.config.settings import settings


class ApexDependencyRetriever:
    def __init__(self, store: Milvus, top_n: int = 3):
        self.store = store
        self._method_cache = {}
        self.top_n = top_n

    def create_compression_retriever(
        self, base_retriever, top_n: int = 3
    ) -> ContextualCompressionRetriever:
        """Creates a compression retriever with FlashRank reranking

        Args:
            base_retriever: The base retriever to compress
            top_n: Number of top documents to return after reranking (default: 3)
        """
        compressor = FlashrankRerank(
            top_n=top_n,
            score_threshold=0.6,
            model="ms-marco-TinyBERT-L-2-v2",
        )
        FlashrankRerank.model_rebuild()

        return ContextualCompressionRetriever(
            base_compressor=compressor, base_retriever=base_retriever
        )

    async def ainvoke(
        self, js_chunks: List[Document], top_n: int = None
    ) -> List[Document]:
        """Primary async method for dependency retrieval

        Args:
            js_chunks: List of JavaScript/LWC document chunks to analyze
            top_n: Number of top documents to return after reranking (overrides instance default)
        """
        if not js_chunks:
            return []

        use_top_n = top_n if top_n is not None else self.top_n

        # Extract unique method imports
        import re

        # Extract unique method imports
        dependencies = set()
        import_pattern = (
            r'import\s+(\w+)\s+from\s*["\']@salesforce/apex/(\w+)\.(\w+)["\']'
        )

        for chunk in js_chunks:
            content = chunk.page_content

            imports = re.finditer(import_pattern, content)
            found_imports = list(imports)

            for match in found_imports:
                method = match.group(1)  # The imported function name
                class_name = match.group(2)  # The controller class name
                actual_method = match.group(
                    3
                )  # The actual method name from the controller
                dependencies.add((class_name, actual_method))

        print(f"Total unique Apex dependencies found: {len(dependencies)}")

        if not dependencies:
            print("No Apex dependencies found, returning empty list")
            return []
        # Limit to most relevant dependencies
        dependencies = list(dependencies)[
            :5
        ]  # Limit to top 5 most relevant method imports

        # Process dependencies in parallel
        async def process_dependency(class_name: str, method: str) -> List[Document]:
            cache_key = f"{class_name}_{method}"
            if cache_key in self._method_cache:
                return self._method_cache[cache_key]

            chunks = await self.retrieve_method(class_name, method, top_n=use_top_n)
            if chunks:
                processed_chunks = process_document_metadata(chunks)
                self._method_cache[cache_key] = processed_chunks
                return processed_chunks
            return []

        # Create tasks for all dependencies
        tasks = [
            process_dependency(class_name, method)
            for class_name, method in dependencies
        ]

        # Execute all tasks in parallel
        chunk_results = await asyncio.gather(*tasks)

        # Flatten results
        all_chunks = []
        for chunks in chunk_results:
            all_chunks.extend(chunks)

        return all_chunks

    async def retrieve_method(
        self, class_name: str, method_name: str, top_n: int = 3
    ) -> List[Document]:
        """Async method for optimized method retrieval

        Args:
            class_name: Name of the Apex class
            method_name: Name of the method to retrieve
            top_n: Number of top documents to return after reranking (default: 3)
        """
        filter_dict = {"class_name": class_name}

        # Create base retriever
        base_retriever = self.store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 60,
                "fetch_k": min(settings.FETCH_K, 5),
                "param": {"ef": settings.EF},
                "filter": filter_dict,
            },
        )

        # Create compression retriever for reranking
        compression_retriever = self.create_compression_retriever(
            base_retriever, top_n=top_n
        )
        chunks = await compression_retriever.ainvoke(method_name)

        # Filter chunks containing the method name and process metadata
        filtered_chunks = [
            chunk for chunk in chunks if f"{method_name}(" in chunk.page_content
        ]
        return process_document_metadata(
            filtered_chunks
        )  # Process metadata before returning

    def invoke(self, js_chunks: List[Document], top_n: int = None) -> List[Document]:
        """Sync method for backward compatibility

        Args:
            js_chunks: List of JavaScript/LWC document chunks to analyze
            top_n: Number of top documents to return after reranking (overrides instance default)
        """
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(self.ainvoke(js_chunks, top_n=top_n))

    def get_dependencies(
        self, js_chunks: List[Document], top_n: int = None
    ) -> List[Document]:
        """Deprecated method

        Args:
            js_chunks: List of JavaScript/LWC document chunks to analyze
            top_n: Number of top documents to return after reranking (overrides instance default)
        """
        import warnings

        warnings.warn(
            "The method `get_dependencies` is deprecated. Use `ainvoke` instead.",
            DeprecationWarning,
        )
        return self.invoke(js_chunks, top_n=top_n)
