from typing import List, Dict, Optional, Tuple
from langchain_core.documents import Document
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from flashrank import Ranker  # Added import
from langchain.retrievers import ContextualCompressionRetriever
from src.core.context_manager import ContextManager
from src.config.settings import settings
from langchain_ibm import WatsonxRerank
import asyncio
from src.retrievers.factory import CodeRetrieverFactory


class MultiCollectionRetriever:
    """Simplified retriever that searches specified collections"""

    def __init__(self, factory: CodeRetrieverFactory):
        self.factory = factory
        # Keep the collections mapping for reference
        self.all_collections = {
            "apex_code",
            "apex_test_code",
            "lwc_js_code",
            "lwc_html_code",
            "lwc_test_code",
        }

    async def retrieve(
        self,
        query: str,
        collections: Optional[List[str]] = None,
        context_manager: Optional[ContextManager] = None,
    ) -> Dict[str, List[Document]]:
        """
        Retrieve relevant documents from specified collections

        Args:
            query: The search query
            collections: List of specific collections to search (optional)
            context_manager: Optional context manager for parallel processing

        Returns:
            Dictionary mapping collection names to retrieved documents
        """
        # Use specified collections or fall back to all collections
        collections_to_search = [
            c
            for c in (collections or list(self.all_collections))
            if c in self.all_collections
        ]

        # Create retriever for each collection
        retrievers = {}
        for collection in collections_to_search:
            store = self.factory.stores[collection]
            base_retriever = store.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "fetch_k": settings.FETCH_K,
                    "param": {"ef": settings.EF},
                },  # Limit initial retrieval to top 9 documents
            )

            # Add reranking for better relevance
            compressor = FlashrankRerank(top_n=5, model="ms-marco-TinyBERT-L-2-v2")
            FlashrankRerank.model_rebuild()  # Added call

            retrievers[collection] = ContextualCompressionRetriever(
                base_compressor=compressor, base_retriever=base_retriever
            )

        # Use context manager for parallel processing if provided
        if context_manager:

            async def process_collection(collection: str) -> Tuple[str, List[Document]]:
                try:
                    chunks = retrievers[collection].invoke(query)

                    if chunks:
                        # Process chunks in parallel if they exist
                        combined_content = "\n".join(
                            chunk.page_content for chunk in chunks
                        )
                        processed_content = await context_manager.process_large_context(
                            combined_content, max_tokens=2000, chunk_size=1000
                        )

                        # Create new documents with processed content
                        processed_chunks = []
                        content_parts = (
                            processed_content
                            if isinstance(processed_content, list)
                            else [processed_content]
                        )

                        for i, chunk in enumerate(chunks):
                            if i < len(content_parts):
                                processed_chunks.append(
                                    Document(
                                        page_content=content_parts[i],
                                        metadata=chunk.metadata,
                                    )
                                )

                        return collection, processed_chunks
                    return collection, []

                except Exception as e:
                    print(f"Error processing collection {collection}: {str(e)}")
                    return collection, []

            # Process all collections in parallel
            tasks = [
                process_collection(collection) for collection in collections_to_search
            ]
            results = await asyncio.gather(*tasks)

            # Combine results
            retrieved_chunks = {collection: chunks for collection, chunks in results}

        else:
            # Sequential processing without context manager
            retrieved_chunks = {}
            for collection in collections_to_search:
                try:
                    chunks = retrievers[collection].get_relevant_documents(query)
                    retrieved_chunks[collection] = chunks
                except Exception as e:
                    print(f"Error retrieving from {collection}: {str(e)}")
                    retrieved_chunks[collection] = []

        return retrieved_chunks
