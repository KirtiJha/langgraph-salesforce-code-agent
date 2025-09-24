import sys
import asyncio
from typing import Union, List, Optional, Dict, Any
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain.retrievers import ContextualCompressionRetriever
from src.core.llm import LLMProvider
from src.config.settings import settings
from src.core.types import AgentState
from src.retrievers.base import ApexDependencyRetriever
import os
from langchain_milvus import Milvus
from .milvus_manager import MilvusConnectionManager
import hashlib
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from flashrank import Ranker  # Added import
from src.utils.code_utils import process_document_metadata
from src.utils.logging import log_agent_step, log_state_update

llm_provider = LLMProvider()
embeddings = llm_provider.embeddings


class CodeRetrieverFactory:

    def __init__(self, persist_directory: str = settings.PERSIST_DIRECTORY):
        self.persist_directory = persist_directory
        self.milvus_manager = (
            MilvusConnectionManager() if settings.MILVUS_ENABLED == "true" else None
        )

        # Initialize vectorstores
        self.stores = {
            "apex_code": self.getVectorDbWithCollection("apex_code"),
            "apex_test_code": self.getVectorDbWithCollection("apex_test_code"),
            "lwc_js_code": self.getVectorDbWithCollection("lwc_js_code"),
            "lwc_html_code": self.getVectorDbWithCollection("lwc_html_code"),
            "lwc_test_code": self.getVectorDbWithCollection("lwc_test_code"),
        }

        self.apex_dependency_retriever = ApexDependencyRetriever(
            self.stores["apex_code"], top_n=3
        )

        # Add embedding batch size limit
        self.max_batch_size = 10  # Can be adjusted based on API limits

    async def batch_retrieve(
        self,
        collection_name: str,
        queries: List[Dict],
        state: Optional[Dict] = None,
        filter_config: Optional[Dict] = None,
        top_n: int = 3,
    ) -> Dict[str, List[Document]]:
        """Batch retrieve documents with filter support and proper metadata processing

        Args:
            collection_name: Name of the collection to retrieve from
            queries: List of query dictionaries
            state: Optional state dictionary for caching
            filter_config: Optional filter configuration
            top_n: Number of top documents to return after reranking (default: 3)
        """
        try:
            # Initialize results
            results = {}
            queries_to_process = []

            # Check cache first for all queries
            if state:
                for query_info in queries:
                    cache_key = self._get_cache_key(
                        collection_name, query_info["query"]
                    )
                    cached_result = self._get_from_state_cache(state, cache_key)
                    if cached_result is not None:
                        # Process metadata for cached results too, in case they weren't processed before
                        processed_result = process_document_metadata(cached_result)
                        results[query_info["query"]] = processed_result
                    else:
                        queries_to_process.append(query_info)
            else:
                queries_to_process = queries

            if not queries_to_process:
                return results

            # Get store and create base retriever
            store = self.stores[collection_name]
            base_retriever = self._get_base_retriever(store, filter_config)

            # For filtered queries, skip compression retriever
            if filter_config:
                # Process queries in batches
                for i in range(0, len(queries_to_process), self.max_batch_size):
                    batch = queries_to_process[i : i + self.max_batch_size]

                    # Process batch of queries concurrently
                    batch_tasks = [
                        base_retriever.ainvoke(query_info["query"])
                        for query_info in batch
                    ]

                    batch_results = await asyncio.gather(*batch_tasks)

                    # Process metadata for each batch result before storing
                    for query_info, chunks in zip(batch, batch_results):
                        # Apply metadata processing to fix numpy.float32 values
                        processed_chunks = process_document_metadata(chunks)
                        results[query_info["query"]] = processed_chunks
                        if state:
                            cache_key = self._get_cache_key(
                                collection_name, query_info["query"]
                            )
                            self._store_in_state_cache(
                                state, cache_key, processed_chunks
                            )

                # If no results with filter, try without filter
                if not any(results.values()):
                    base_retriever = self._get_base_retriever(store, None)
                    compression_retriever = self.create_compression_retriever(
                        base_retriever, top_n=top_n
                    )

                    # Reprocess with compression retriever
                    for i in range(0, len(queries_to_process), self.max_batch_size):
                        batch = queries_to_process[i : i + self.max_batch_size]
                        batch_tasks = [
                            compression_retriever.ainvoke(query_info["query"])
                            for query_info in batch
                        ]
                        batch_results = await asyncio.gather(*batch_tasks)

                        for query_info, chunks in zip(batch, batch_results):
                            # Apply metadata processing to fix numpy.float32 values
                            processed_chunks = process_document_metadata(chunks)
                            results[query_info["query"]] = processed_chunks
                            if state:
                                cache_key = self._get_cache_key(
                                    collection_name, query_info["query"]
                                )
                                self._store_in_state_cache(
                                    state, cache_key, processed_chunks
                                )
            else:
                # For unfiltered queries, use compression retriever
                compression_retriever = self.create_compression_retriever(
                    base_retriever, top_n=top_n
                )

                for i in range(0, len(queries_to_process), self.max_batch_size):
                    batch = queries_to_process[i : i + self.max_batch_size]

                    batch_tasks = [
                        compression_retriever.ainvoke(query_info["query"])
                        for query_info in batch
                    ]

                    batch_results = await asyncio.gather(*batch_tasks)

                    for query_info, chunks in zip(batch, batch_results):
                        # Apply metadata processing to fix numpy.float32 values
                        processed_chunks = process_document_metadata(chunks)
                        results[query_info["query"]] = processed_chunks
                        if state:
                            cache_key = self._get_cache_key(
                                collection_name, query_info["query"]
                            )
                            self._store_in_state_cache(
                                state, cache_key, processed_chunks
                            )

            return results

        except Exception as e:
            print(f"Error in batch retrieval: {str(e)}")
            import traceback

            print(f"Traceback: {traceback.format_exc()}")
            return {}

    class BatchRetriever:
        """Enhanced retriever with batch processing capabilities and filter support"""

        def __init__(
            self,
            store,
            factory=None,
            collection_name=None,
            state: AgentState = None,
            filter_config: Optional[Dict] = None,
            top_n: int = 3,
        ):
            self.store = store
            self.factory = factory
            self.collection_name = collection_name
            self.state = state
            self.filter_config = filter_config
            self.top_n = top_n

        async def batch_invoke(
            self, queries: List[Dict], top_n: Optional[int] = None
        ) -> Dict[str, List[Document]]:
            """Batch retrieve documents with filter support

            Args:
                queries: List of query dictionaries
                top_n: Optional override for number of top documents to return
            """
            use_top_n = top_n if top_n is not None else self.top_n
            if self.factory:
                return await self.factory.batch_retrieve(
                    self.collection_name,
                    queries,
                    self.state,
                    self.filter_config,
                    top_n=use_top_n,
                )
            return {}

        def invoke(self, query: str, top_n: Optional[int] = None) -> List[Document]:
            """Single query retrieval with filter support

            Args:
                query: The query string
                top_n: Optional override for number of top documents to return
            """
            use_top_n = top_n if top_n is not None else self.top_n

            if self.factory and self.state:
                cache_key = self.factory._get_cache_key(self.collection_name, query)
                cached_chunks = self.factory._get_from_state_cache(
                    self.state, cache_key
                )
                if cached_chunks is not None:
                    return cached_chunks

            # Apply filters if available
            search_kwargs = {
                "k": 100,
                "fetch_k": settings.FETCH_K,
                "param": {"ef": settings.EF},
            }
            if self.filter_config:
                search_kwargs["filter"] = self.filter_config

            base_retriever = self.store.as_retriever(
                search_type="mmr",
                search_kwargs=search_kwargs,
            )

            compression_retriever = self.factory.create_compression_retriever(
                base_retriever, top_n=use_top_n
            )
            chunks = compression_retriever.invoke(query)

            if self.factory and self.state:
                self.factory._store_in_state_cache(self.state, cache_key, chunks)

            return chunks

    def get_batch_retriever(
        self,
        collection_name: str,
        state: Dict = None,
        filter_config: Optional[Dict] = None,
        top_n: int = 3,
    ) -> BatchRetriever:
        """Get a batch-capable retriever instance with filter support

        Args:
            collection_name: Name of the collection to retrieve from
            state: Optional state dictionary for caching
            filter_config: Optional filter configuration
            top_n: Number of top documents to return after reranking (default: 3)
        """
        store = self.stores[collection_name]
        return self.BatchRetriever(
            store=store,
            factory=self,
            collection_name=collection_name,
            state=state,
            filter_config=filter_config,
            top_n=top_n,
        )

    def create_compression_retriever(
        self, base_retriever, top_n: int = 3
    ) -> ContextualCompressionRetriever:
        """Creates a compression retriever with FlashRank reranking

        Args:
            base_retriever: The base retriever to compress
            top_n: Number of top documents to return after reranking (default: 3)
        """
        compressor = FlashrankRerank(top_n=top_n, model="ms-marco-TinyBERT-L-2-v2")
        FlashrankRerank.model_rebuild()

        return ContextualCompressionRetriever(
            base_compressor=compressor, base_retriever=base_retriever
        )

    def _get_cache_key(self, collection_name: str, query: str) -> str:
        """Generate a cache key based on collection and normalized query"""
        # Normalize query by removing whitespace and converting to lowercase
        normalized_query = " ".join(query.lower().split())
        # Create hash of normalized query for shorter keys
        query_hash = hashlib.md5(normalized_query.encode()).hexdigest()
        return f"{collection_name}:{query_hash}"

    def _ensure_state_cache(self, state: Dict) -> None:
        """Ensure chunk cache exists in state"""
        if "chunk_cache" not in state:
            state["chunk_cache"] = {}
        if "cache_stats" not in state:
            state["cache_stats"] = {"hits": 0, "misses": 0}

    def _get_from_state_cache(
        self, state: Dict, cache_key: str
    ) -> Optional[List[Document]]:
        """Get chunks from state cache if they exist"""
        self._ensure_state_cache(state)

        if cache_key in state["chunk_cache"]:
            state["cache_stats"]["hits"] += 1
            print(f"Cache hit for query: {cache_key}")
            return state["chunk_cache"][cache_key]

        state["cache_stats"]["misses"] += 1
        return None

    def _store_in_state_cache(self, state: Dict, cache_key: str, chunks: Any) -> None:
        """Store chunks in state cache"""
        self._ensure_state_cache(state)
        state["chunk_cache"][cache_key] = chunks
        print(f"Cached chunks for query: {cache_key}")
        print(
            f"Current cache stats - Hits: {state['cache_stats']['hits']}, Misses: {state['cache_stats']['misses']}"
        )

    def getVectorDbWithCollection(self, collection_name):
        if settings.MILVUS_ENABLED == "true":
            return self.milvus_manager.get_connection(collection_name)
        return Chroma(
            persist_directory=self.persist_directory,
            embedding_function=embeddings,
            collection_name=collection_name,
        )

    def get_retriever(
        self,
        collection_name: Union[str, List[str]],
        state: Dict = None,
        filter_config: Optional[Dict] = None,
        top_n: int = 3,
    ):
        """Get appropriate retriever based on collection type with optional filters

        Args:
            collection_name: Name(s) of the collection(s) to retrieve from
            state: Optional state dictionary for caching
            filter_config: Optional filter configuration
            top_n: Number of top documents to return after reranking (default: 3)
        """
        # If collection_name is a list with multiple items, use LWCRetriever
        if isinstance(collection_name, list) and len(collection_name) > 1:
            return self.LWCRetriever(
                js_store=self.stores["lwc_js_code"],
                html_store=self.stores["lwc_html_code"],
                apex_dependency_retriever=self.apex_dependency_retriever,
                factory=self,
                state=state,
                filter_config=filter_config,
                top_n=top_n,
            )

        # Convert single-item list to string if needed
        if isinstance(collection_name, list):
            collection_name = collection_name[0]

        # For single collection retrievers
        store = self.stores[collection_name]
        return self.FallbackRetriever(
            store=store,
            factory=self,
            collection_name=collection_name,
            state=state,
            filter_config=filter_config,
            top_n=top_n,
        )

    def _get_base_retriever(self, store, filter_config: Optional[Dict] = None):
        """Helper method to create properly configured base retriever with strict filtering"""
        if filter_config:
            # For filtered queries, use exact match with expression filter
            search_kwargs = {
                "k": 100,  # Keep k high enough to get all relevant chunks from the specific class
                # "filter": filter_config,
                "search_type": "similarity",  # Use similarity search instead of MMR for filtered queries
                "param": {"ef": settings.EF},
                "expr": None,  # Will be set based on filter
            }

            # Convert filter to Milvus expression
            if "class_name" in filter_config:
                search_kwargs["expr"] = f'class_name == "{filter_config["class_name"]}"'
            elif "component_name" in filter_config:
                search_kwargs["expr"] = (
                    f'component_name == "{filter_config["component_name"]}"'
                )
            elif "test_class_name" in filter_config:
                search_kwargs["expr"] = (
                    f'test_class_name == "{filter_config["test_class_name"]}"'
                )
            elif "lwc_name" in filter_config:
                search_kwargs["expr"] = f'lwc_name == "{filter_config["lwc_name"]}"'

            return store.as_retriever(search_kwargs=search_kwargs)
        else:
            # For non-filtered queries, use original MMR setup
            return store.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": 100,
                    "fetch_k": settings.FETCH_K,
                    "param": {"ef": settings.EF},
                },
            )

    class FallbackRetriever:
        """Retriever that implements fallback logic using state cache with batch support"""

        def __init__(
            self,
            store,
            factory=None,
            collection_name=None,
            state: AgentState = None,
            filter_config: Optional[Dict] = None,
            top_n: int = 3,
        ):
            self.store = store
            self.factory = factory
            self.collection_name = collection_name
            self.state = state
            self.filter_config = filter_config
            self.top_n = top_n

        async def batch_invoke(
            self, queries: List[Dict], top_n: Optional[int] = None
        ) -> Dict[str, List[Document]]:
            """Batch retrieve documents

            Args:
                queries: List of query dictionaries
                top_n: Optional override for number of top documents to return
            """
            use_top_n = top_n if top_n is not None else self.top_n
            return await self.factory.batch_retrieve(
                self.collection_name,
                queries,
                self.state,
                self.filter_config,
                top_n=use_top_n,
            )

        def invoke(self, query: str, top_n: Optional[int] = None) -> List[Document]:
            """Retriever with strict filtering and fallback

            Args:
                query: The query string
                top_n: Optional override for number of top documents to return
            """
            use_top_n = top_n if top_n is not None else self.top_n

            if self.factory and self.state:
                cache_key = self.factory._get_cache_key(self.collection_name, query)
                cached_chunks = self.factory._get_from_state_cache(
                    self.state, cache_key
                )
                if cached_chunks is not None:
                    return cached_chunks

            # Get base retriever with potentially strict filtering
            base_retriever = self.factory._get_base_retriever(
                self.store, self.filter_config
            )

            # For filtered queries, we don't need compression/reranking
            if self.filter_config:
                chunks = base_retriever.invoke(query)
            else:
                compression_retriever = self.factory.create_compression_retriever(
                    base_retriever, top_n=use_top_n
                )
                chunks = compression_retriever.invoke(query)

            # Only fall back if we got no results AND we're using a filter
            if self.filter_config and not chunks:
                base_retriever = self.factory._get_base_retriever(self.store, None)
                compression_retriever = self.factory.create_compression_retriever(
                    base_retriever, top_n=use_top_n
                )
                chunks = compression_retriever.invoke(query)

            if self.factory and self.state:
                self.factory._store_in_state_cache(self.state, cache_key, chunks)

            return chunks

    class LWCRetriever:
        """Enhanced LWC retriever with batch support"""

        def __init__(
            self,
            js_store: Milvus,
            html_store: Milvus,
            apex_dependency_retriever: ApexDependencyRetriever,
            factory=None,
            state=None,
            filter_config: Optional[Dict] = None,
            top_n: int = 3,
        ):
            self.js_store = js_store
            self.html_store = html_store
            self.apex_dependency_retriever = apex_dependency_retriever
            self.factory = factory
            self.state = state
            self.filter_config = filter_config
            self.top_n = top_n

        async def batch_invoke(
            self, queries: List[Dict], top_n: Optional[int] = None
        ) -> Dict[str, Dict[str, List[Document]]]:
            """Batch retrieve LWC documents with improved metadata processing

            Args:
                queries: List of query dictionaries
                top_n: Optional override for number of top documents to return
            """
            use_top_n = top_n if top_n is not None else self.top_n

            try:
                log_agent_step(
                    "LWC Retriever",
                    f"Starting batch retrieval for {len(queries)} queries",
                )

                # Process JS and HTML queries in parallel
                js_task = self.factory.batch_retrieve(
                    "lwc_js_code",
                    queries,
                    self.state,
                    self.filter_config,
                    top_n=use_top_n,
                )
                html_task = self.factory.batch_retrieve(
                    "lwc_html_code",
                    queries,
                    self.state,
                    self.filter_config,
                    top_n=use_top_n,
                )

                js_results, html_results = await asyncio.gather(js_task, html_task)

                log_agent_step(
                    "LWC Retriever",
                    f"Retrieved raw results - JS queries: {len(js_results)}, HTML queries: {len(html_results)}",
                )

                # Process the results
                results = {}

                # Track which chunks we're processing for apex dependencies
                processed_js_chunks = {}

                for query_idx, query_info in enumerate(queries):
                    query = query_info["query"]
                    query_str = str(query)  # Make sure query key is hashable

                    # Initialize container for this query's results
                    results[query_str] = {"js": [], "html": [], "apex_dependencies": []}

                    # Process JS results for this query
                    if query in js_results:
                        # Get raw JS chunks and apply process_document_metadata
                        js_chunks_raw = js_results[query]
                        js_chunks_processed = process_document_metadata(js_chunks_raw)

                        # Store for this query
                        results[query_str]["js"] = js_chunks_processed

                        # Also track for apex dependency retrieval
                        processed_js_chunks[query_str] = js_chunks_processed

                    # Process HTML results for this query
                    if query in html_results:
                        # Get raw HTML chunks and apply process_document_metadata
                        html_chunks_raw = html_results[query]
                        html_chunks_processed = process_document_metadata(
                            html_chunks_raw
                        )

                        # Store for this query
                        results[query_str]["html"] = html_chunks_processed

                # Retrieve Apex dependencies for JS chunks in parallel
                apex_tasks = []
                apex_query_keys = []

                for query_str, js_chunks in processed_js_chunks.items():
                    if js_chunks:
                        # Create a task for Apex dependencies
                        async def get_apex_dependencies(chunks):
                            try:
                                deps = await self.apex_dependency_retriever.ainvoke(
                                    chunks, top_n=use_top_n
                                )
                                return process_document_metadata(deps) if deps else []
                            except Exception as e:
                                log_agent_step(
                                    "Warning",
                                    f"Error in apex dependency retrieval: {str(e)}",
                                )
                                return []

                        apex_tasks.append(get_apex_dependencies(js_chunks))
                        apex_query_keys.append(query_str)

                # Execute apex dependency retrieval if needed
                if apex_tasks:
                    apex_results = await asyncio.gather(*apex_tasks)

                    # Add dependency results to the final output
                    for idx, query_key in enumerate(apex_query_keys):
                        if idx < len(apex_results):
                            results[query_key]["apex_dependencies"] = apex_results[idx]

                log_agent_step(
                    "LWC Retriever",
                    f"Batch retrieval completed for {len(results)} queries",
                )
                return results

            except Exception as e:
                log_agent_step("LWC Retriever", f"Error in batch retrieval: {str(e)}")
                import traceback

                log_agent_step("LWC Retriever", f"Traceback: {traceback.format_exc()}")
                return {}

        def invoke(
            self, query_text: str, top_n: Optional[int] = None
        ) -> Dict[str, List[Document]]:
            """LWC retriever with strict filtering

            Args:
                query_text: The query string
                top_n: Optional override for number of top documents to return
            """
            use_top_n = top_n if top_n is not None else self.top_n

            if self.factory and self.state:
                cache_key = self.factory._get_cache_key("lwc", query_text)
                cached_results = self.factory._get_from_state_cache(
                    self.state, cache_key
                )
                if cached_results is not None:
                    return cached_results

            # Get JS chunks with strict filter if specified
            js_base_retriever = self.factory._get_base_retriever(
                self.js_store, self.filter_config
            )
            if self.filter_config:
                js_chunks = js_base_retriever.get_relevant_documents(query_text)
            else:
                compression_retriever = self.factory.create_compression_retriever(
                    js_base_retriever, top_n=use_top_n
                )
                js_chunks = compression_retriever.invoke(query_text)

            # Same for HTML chunks
            html_base_retriever = self.factory._get_base_retriever(
                self.html_store, self.filter_config
            )
            if self.filter_config:
                html_chunks = html_base_retriever.get_relevant_documents(query_text)
            else:
                compression_retriever = self.factory.create_compression_retriever(
                    html_base_retriever, top_n=use_top_n
                )
                html_chunks = compression_retriever.invoke(query_text)

            # Only fall back if we got no results at all
            if self.filter_config and not (js_chunks or html_chunks):
                # Fallback for JS
                js_base_retriever = self.factory._get_base_retriever(
                    self.js_store, None
                )
                compression_retriever = self.factory.create_compression_retriever(
                    js_base_retriever, top_n=use_top_n
                )
                js_chunks = compression_retriever.invoke(query_text)

                # Fallback for HTML
                html_base_retriever = self.factory._get_base_retriever(
                    self.html_store, None
                )
                compression_retriever = self.factory.create_compression_retriever(
                    html_base_retriever, top_n=use_top_n
                )
                html_chunks = compression_retriever.invoke(query_text)

            # Get Apex dependencies
            try:
                apex_chunks = self.apex_dependency_retriever.get_dependencies(
                    js_chunks, top_n=use_top_n
                )
            except Exception as e:
                print(f"Warning: Error retrieving Apex dependencies: {str(e)}")
                apex_chunks = []

            results = {
                "js": js_chunks,
                "html": html_chunks,
                "apex_dependencies": apex_chunks,
            }

            if self.factory and self.state:
                cache_key = self.factory._get_cache_key("lwc", query_text)
                self.factory._store_in_state_cache(self.state, cache_key, results)

            return results

    def get_apex_test_retriever(
        self,
        state: Dict = None,
        filter_config: Optional[Dict] = None,
        top_n: int = 3,
    ):
        """Get specialized apex test pattern retriever with filter support

        Args:
            state: Optional state dictionary for caching
            filter_config: Optional filter configuration
            top_n: Number of top documents to return after reranking (default: 3)
        """
        return self.ApexTestRetriever(
            test_store=self.stores["apex_test_code"],
            apex_store=self.stores["apex_code"],
            factory=self,
            state=state,
            filter_config=filter_config,
            top_n=top_n,
        )

    def get_jest_test_retriever(
        self,
        state: Dict = None,
        filter_config: Optional[Dict] = None,
        top_n: int = 3,
    ):
        """Get Jest test retriever instance with filter support

        Args:
            state: Optional state dictionary for caching
            filter_config: Optional filter configuration
            top_n: Number of top documents to return after reranking (default: 3)
        """
        return self.JestTestRetriever(
            test_store=self.stores["lwc_test_code"],
            js_store=self.stores["lwc_js_code"],
            html_store=self.stores["lwc_html_code"],
            apex_dependency_retriever=self.apex_dependency_retriever,
            factory=self,
            state=state,
            filter_config=filter_config,
            top_n=top_n,
        )

    class ApexTestRetriever:
        """Enhanced Apex test retriever with batch processing support"""

        def __init__(
            self,
            test_store: Milvus,
            apex_store: Milvus,
            factory=None,
            state=None,
            filter_config: Optional[Dict] = None,
            top_n: int = 3,
        ):
            self.test_store = test_store
            self.apex_store = apex_store
            self.factory = factory
            self.state = state
            self.filter_config = filter_config
            self.top_n = top_n

        async def batch_invoke(
            self, queries: List[Dict], top_n: Optional[int] = None
        ) -> Dict[str, Dict[str, List[Document]]]:
            """Batch retrieve test and implementation patterns

            Args:
                queries: List of query dictionaries
                top_n: Optional override for number of top documents to return
            """
            use_top_n = top_n if top_n is not None else self.top_n
            try:
                if self.factory and self.state:
                    # Check cache for all queries first
                    results = {}
                    queries_to_process = []

                    for query_info in queries:
                        cache_key = self.factory._get_cache_key(
                            "apex_test", query_info["query"]
                        )
                        cached_results = self.factory._get_from_state_cache(
                            self.state, cache_key
                        )
                        if cached_results is not None:
                            results[query_info["query"]] = cached_results
                        else:
                            queries_to_process.append(query_info)

                    if not queries_to_process:
                        return results

                # Process test patterns and implementations in parallel
                async def get_store_results(
                    store, queries: List[Dict]
                ) -> Dict[str, List[Document]]:
                    results = {}
                    for query_batch in [
                        queries[i : i + self.factory.max_batch_size]
                        for i in range(0, len(queries), self.factory.max_batch_size)
                    ]:
                        try:
                            # Create retriever for batch
                            base_retriever = store.as_retriever(
                                search_type="mmr",
                                search_kwargs={
                                    "k": 100,
                                    "fetch_k": settings.FETCH_K,
                                    "param": {"ef": settings.EF},
                                },
                            )
                            compression_retriever = (
                                self.factory.create_compression_retriever(
                                    base_retriever, top_n=use_top_n
                                )
                            )

                            # Process batch in parallel
                            batch_tasks = [
                                compression_retriever.ainvoke(q["query"])
                                for q in query_batch
                            ]
                            batch_results = await asyncio.gather(*batch_tasks)

                            # Store results
                            for query_info, chunks in zip(query_batch, batch_results):
                                results[query_info["query"]] = chunks
                        except Exception as e:
                            print(f"Error processing batch: {str(e)}")
                            continue
                    return results

                # Execute retrievals in parallel
                test_task = get_store_results(self.test_store, queries_to_process)
                impl_task = get_store_results(self.apex_store, queries_to_process)

                test_results, impl_results = await asyncio.gather(test_task, impl_task)

                # Combine results
                for query_info in queries_to_process:
                    query = query_info["query"]
                    combined_result = {
                        "test_patterns": test_results.get(query, []),
                        "implementations": impl_results.get(query, []),
                    }
                    results[query] = combined_result

                    # Cache the combined result
                    if self.factory and self.state:
                        cache_key = self.factory._get_cache_key("apex_test", query)
                        self.factory._store_in_state_cache(
                            self.state, cache_key, combined_result
                        )

                return results

            except Exception as e:
                print(f"Error in batch test retrieval: {str(e)}")
                return {}

        def invoke(
            self, query_text: str, top_n: Optional[int] = None
        ) -> Dict[str, List[Document]]:
            """Single query retrieval with proper filter handling

            Args:
                query_text: The query string
                top_n: Optional override for number of top documents to return
            """
            use_top_n = top_n if top_n is not None else self.top_n
            if self.factory and self.state:
                cache_key = self.factory._get_cache_key("apex_test", query_text)
                cached_results = self.factory._get_from_state_cache(
                    self.state, cache_key
                )
                if cached_results is not None:
                    return cached_results

            # Get test pattern chunks with filter
            test_chunks = self._get_chunks_with_retriever(
                self.test_store, query_text, is_test_store=True, top_n=use_top_n
            )

            # Get implementation chunks without filter
            impl_chunks = self._get_chunks_with_retriever(
                self.apex_store, query_text, is_test_store=False, top_n=use_top_n
            )

            results = {
                "test_patterns": test_chunks,
                "implementations": impl_chunks,
            }

            if self.factory and self.state:
                cache_key = self.factory._get_cache_key("apex_test", query_text)
                self.factory._store_in_state_cache(self.state, cache_key, results)

            return results

        def _get_chunks_with_retriever(
            self,
            store,
            query_text: str,
            is_test_store: bool = False,
            top_n: Optional[int] = None,
        ) -> List[Document]:
            """Helper method to get chunks with proper filter handling"""
            use_top_n = top_n if top_n is not None else self.top_n

            # Only apply filter to test store if specified
            filter_to_use = self.filter_config if is_test_store else None
            base_retriever = self.factory._get_base_retriever(store, filter_to_use)

            # For filtered test store queries, skip compression
            if is_test_store and self.filter_config:
                chunks = base_retriever.get_relevant_documents(query_text)
                # Fallback if no results
                if not chunks:
                    unfiltered_retriever = self.factory._get_base_retriever(store, None)
                    compression_retriever = self.factory.create_compression_retriever(
                        unfiltered_retriever, top_n=use_top_n
                    )
                    chunks = compression_retriever.invoke(query_text)
            else:
                compression_retriever = self.factory.create_compression_retriever(
                    base_retriever, top_n=use_top_n
                )
                chunks = compression_retriever.invoke(query_text)

            return chunks

    class JestTestRetriever:
        """Enhanced Jest test retriever with batch processing support"""

        def __init__(
            self,
            test_store: Milvus,
            js_store: Milvus,
            html_store: Milvus,
            apex_dependency_retriever: ApexDependencyRetriever,
            factory=None,
            state=None,
            filter_config: Optional[Dict] = None,
            top_n: int = 3,
        ):
            self.test_store = test_store
            self.js_store = js_store
            self.html_store = html_store
            self.apex_dependency_retriever = apex_dependency_retriever
            self.factory = factory
            self.state = state
            self.filter_config = filter_config
            self.top_n = top_n

        async def batch_invoke(
            self, queries: List[Dict], top_n: Optional[int] = None
        ) -> Dict[str, Dict[str, List[Document]]]:
            """Batch retrieve test implementations and related component code

            Args:
                queries: List of query dictionaries
                top_n: Optional override for number of top documents to return
            """
            use_top_n = top_n if top_n is not None else self.top_n
            try:
                if self.factory and self.state:
                    # Check cache first
                    results = {}
                    queries_to_process = []

                    for query_info in queries:
                        cache_key = self.factory._get_cache_key(
                            "jest_test", query_info["query"]
                        )
                        cached_results = self.factory._get_from_state_cache(
                            self.state, cache_key
                        )
                        if cached_results is not None:
                            results[query_info["query"]] = cached_results
                        else:
                            queries_to_process.append(query_info)

                    if not queries_to_process:
                        return results

                # Process different types in parallel
                async def get_store_results(
                    store, queries: List[Dict]
                ) -> Dict[str, List[Document]]:
                    results = {}
                    for query_batch in [
                        queries[i : i + self.factory.max_batch_size]
                        for i in range(0, len(queries), self.factory.max_batch_size)
                    ]:
                        try:
                            base_retriever = store.as_retriever(
                                search_type="mmr",
                                search_kwargs={
                                    "k": 100,
                                    "fetch_k": settings.FETCH_K,
                                    "param": {"ef": settings.EF},
                                },
                            )
                            compression_retriever = (
                                self.factory.create_compression_retriever(
                                    base_retriever, top_n=use_top_n
                                )
                            )

                            batch_tasks = [
                                compression_retriever.ainvoke(q["query"])
                                for q in query_batch
                            ]
                            batch_results = await asyncio.gather(*batch_tasks)

                            for query_info, chunks in zip(query_batch, batch_results):
                                results[query_info["query"]] = chunks
                        except Exception as e:
                            print(f"Error processing batch: {str(e)}")
                            continue
                    return results

                # Execute all retrievals in parallel
                test_task = get_store_results(self.test_store, queries_to_process)
                js_task = get_store_results(self.js_store, queries_to_process)
                html_task = get_store_results(self.html_store, queries_to_process)

                test_results, js_results, html_results = await asyncio.gather(
                    test_task, js_task, html_task
                )

                # Get Apex dependencies for JS chunks in parallel
                apex_tasks = []
                for query_info in queries_to_process:
                    js_chunks = js_results.get(query_info["query"], [])
                    try:
                        apex_task = self.apex_dependency_retriever.get_dependencies(
                            js_chunks, top_n=use_top_n
                        )
                        apex_tasks.append(apex_task)
                    except Exception as e:
                        print(f"Warning: Error retrieving Apex dependencies: {str(e)}")
                        apex_tasks.append([])

                apex_results = await asyncio.gather(*apex_tasks)

                # Combine results
                for idx, query_info in enumerate(queries_to_process):
                    query = query_info["query"]
                    combined_result = {
                        "test_patterns": test_results.get(query, []),
                        "js": js_results.get(query, []),
                        "html": html_results.get(query, []),
                        "apex_dependencies": (
                            apex_results[idx] if idx < len(apex_results) else []
                        ),
                    }

                    results[query] = combined_result

                    # Cache the combined result
                    if self.factory and self.state:
                        cache_key = self.factory._get_cache_key("jest_test", query)
                        self.factory._store_in_state_cache(
                            self.state, cache_key, combined_result
                        )

                return results

            except Exception as e:
                print(f"Error in batch test retrieval: {str(e)}")
                return {}

        def invoke(
            self, query_text: str, top_n: Optional[int] = None
        ) -> Dict[str, List[Document]]:
            """Retrieve test implementations with proper filter handling

            Args:
                query_text: The query string
                top_n: Optional override for number of top documents to return
            """
            use_top_n = top_n if top_n is not None else self.top_n
            if self.factory and self.state:
                cache_key = self.factory._get_cache_key("jest_test", query_text)
                cached_results = self.factory._get_from_state_cache(
                    self.state, cache_key
                )
                if cached_results is not None:
                    return cached_results

            # Get test pattern chunks with filter
            test_chunks = self._get_chunks_with_retriever(
                self.test_store, query_text, is_test_store=True, top_n=use_top_n
            )

            # Get JS and HTML implementation chunks without filter
            js_chunks = self._get_chunks_with_retriever(
                self.js_store, query_text, is_test_store=False, top_n=use_top_n
            )
            html_chunks = self._get_chunks_with_retriever(
                self.html_store, query_text, is_test_store=False, top_n=use_top_n
            )

            # Get Apex dependencies
            try:
                apex_chunks = self.apex_dependency_retriever.get_dependencies(
                    js_chunks, top_n=use_top_n
                )
            except Exception as e:
                print(f"Warning: Error retrieving Apex dependencies: {str(e)}")
                apex_chunks = []

            results = {
                "test": test_chunks,
                "js": js_chunks,
                "html": html_chunks,
                "apex_dependencies": apex_chunks,
            }

            if self.factory and self.state:
                cache_key = self.factory._get_cache_key("jest_test", query_text)
                self.factory._store_in_state_cache(self.state, cache_key, results)

            return results

        def _get_chunks_with_retriever(
            self,
            store,
            query_text: str,
            is_test_store: bool = False,
            top_n: Optional[int] = None,
        ) -> List[Document]:
            """Helper method to get chunks with proper filter handling"""
            use_top_n = top_n if top_n is not None else self.top_n

            # Only apply filter to test store if specified
            filter_to_use = self.filter_config if is_test_store else None
            base_retriever = self.factory._get_base_retriever(store, filter_to_use)

            # For filtered test store queries, skip compression
            if is_test_store and self.filter_config:
                chunks = base_retriever.get_relevant_documents(query_text)
                # Fallback if no results
                if not chunks:
                    unfiltered_retriever = self.factory._get_base_retriever(store, None)
                    compression_retriever = self.factory.create_compression_retriever(
                        unfiltered_retriever, top_n=use_top_n
                    )
                    chunks = compression_retriever.invoke(query_text)
            else:
                compression_retriever = self.factory.create_compression_retriever(
                    base_retriever, top_n=use_top_n
                )
                chunks = compression_retriever.invoke(query_text)

            return chunks
