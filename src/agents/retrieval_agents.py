from typing import Dict, List, Optional, Tuple
from pathlib import Path
import os
from typing_extensions import TypedDict, Literal
from langgraph.types import Command
import time
import re
import asyncio
import sys
from langchain_core.documents import Document
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from flashrank import Ranker
from langchain.retrievers import ContextualCompressionRetriever

from src.core.context_manager import ContextManager
from src.utils.logging import log_agent_step, log_state_update
from src.retrievers.factory import CodeRetrieverFactory
from src.core.types import AgentState
from src.core.llm import LLMProvider
from src.utils.code_utils import process_document_metadata, format_chunks_for_display
from langchain_ibm import WatsonxRerank
from src.config.settings import settings
from src.core.contexual_chunk_manager import ContextualChunkManager
from langchain_core.runnables import RunnableConfig
from langchain_core.callbacks.manager import adispatch_custom_event
from langchain_core.output_parsers import BaseOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
import numpy as np
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
import json

llm_provider = LLMProvider()
llm = llm_provider.llm
query_llm = llm_provider.query_llm
embeddings = llm_provider.embeddings

context_manager = ContextManager(
    avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
)


class ApexClassName(BaseModel):
    """Model for Apex class name extraction"""

    class_name: Optional[str] = Field(description="Extracted Apex class name")


class TestClassName(BaseModel):
    """Model for test class name extraction"""

    class_name: Optional[str] = Field(description="Extracted test class name")


class LWCComponentName(BaseModel):
    """Model for LWC component name extraction"""

    component_name: Optional[str] = Field(description="Extracted LWC component name")


class JestTestComponentName(BaseModel):
    """Model for Jest test component name extraction"""

    component_name: Optional[str] = Field(
        description="Extracted LWC component name being tested"
    )


from typing import Dict, Optional
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage
from src.core.llm import LLMProvider
from src.utils.logging import log_agent_step
from src.core.types import AgentState

query_llm = llm_provider.query_llm


class ApexClassName(BaseModel):
    """Model for Apex class name extraction"""

    class_name: Optional[str] = Field(description="Extracted Apex class name")


class TestClassName(BaseModel):
    """Model for test class name extraction"""

    class_name: Optional[str] = Field(description="Extracted test class name")


class LWCComponentName(BaseModel):
    """Model for LWC component name extraction"""

    component_name: Optional[str] = Field(description="Extracted LWC component name")


APEX_CLASS_PROMPT = """You are a Salesforce code assistant. Extract ONLY the specific Apex class name being asked about.
Return ONLY a JSON response with the class name.

Examples:
Query: "Show me the AccountTrigger implementation"
{"class_name": "AccountTrigger"}

Query: "Explain how LeadService handles conversion"
{"class_name": "LeadService"}

Query: "Could you please provide test class for IBMTCredOwnershipFullExtractService class. Use Apex stubbing wherever it is required. Refer UserDisassociationUtilTest for stubbing"
{"class_name": IBMTCredOwnershipFullExtractService}

Query: "I want to understand the code"
{"class_name": null}"""

TEST_CLASS_PROMPT = """You are a Salesforce code assistant. Extract ONLY the Apex test class name being asked about.
Return ONLY a JSON response with the test class name.

Examples:
Query: "Show me the AccountTriggerTest implementation"
{"class_name": "AccountTriggerTest"}

Query: "Update TestLeadService class"
{"class_name": "TestLeadService"}

Query: "I need to see the test code"
{"class_name": null}"""

LWC_COMPONENT_PROMPT = """You are a Salesforce code assistant. Extract ONLY the LWC component name being asked about.
Return ONLY a JSON response with the component name.

Examples:
Query: "Show me the accountList component"
{"component_name": "accountList"}

Query: "How does opportunityCard handle data loading"
{"component_name": "opportunityCard"}

Query: "Explain the LWC code"
{"component_name": null}"""

# Define Jest-specific prompt
JEST_TEST_PROMPT = """You are a Salesforce LWC test assistant. Extract ONLY the LWC component name being tested from the query.
Return ONLY a JSON response with the component name.

Examples:
Query: "Explain the test for accountList component"
{"component_name": "accountList"}

Query: "How does the opportunityCard test handle mocking data loading"
{"component_name": "opportunityCard"}

Query: "What's happening in this Jest test file?"
{"component_name": null}

Query: "Can you show me the test for c-contact-card component?"
{"component_name": "contactCard"}

Query: "Explain the integration test for the salesDashboard component"
{"component_name": "salesDashboard"}"""


async def retrieve_apex_chunks(state: AgentState, config=RunnableConfig) -> Dict:
    """Enhanced Apex retriever agent with test class handling and intelligent query decomposition"""

    analysis = state["analysis"]
    log_agent_step(
        "Apex Retriever",
        f"Retrieving chunks for apex code explaination",
    )

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Analyzing Apex Code...",
            "details": {
                "description": "I'm searching through your codebase for relevant Apex implementations",
                "response": "Scanning Apex classes and methods to provide the most accurate code explanation for your query",
            },
        },
        config=config,
    )

    try:
        # Initialize managers and factory
        #  first check whether query contains code
        #  If yes, get the code and set graph state and route to explainer
        context_manager = ContextManager(
            avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
        )
        factory = CodeRetrieverFactory()
        chunk_manager = ContextualChunkManager()

        # Initialize results dictionary for all collections
        all_chunks = {
            "primary_chunks": [],
            "main_class_chunks": [],  # For test class related main class
            "related_chunks": {},
        }

        query = state["query"]

        query_code = extract_apex_code(query)

        if query_code:
            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Found Apex code in your request",
                    "details": {
                        "description": "I found Apex code directly in your query",
                        "response": "Perfect! I can see the Apex code you've provided. I'll analyze this code directly to give you the most accurate explanation based on your specific implementation.",
                    },
                },
                config=config,
            )
            all_chunks["primary_chunks"] = [Document(page_content=query, metadata={})]
            return {
                "current_agent": "explainer",
                "retrieved_chunks": all_chunks,
            }

        # Extract class name based on whether it's a test class or regular class
        try:
            messages = [
                SystemMessage(
                    content=(
                        TEST_CLASS_PROMPT
                        if analysis["is_test_class"]
                        else APEX_CLASS_PROMPT
                    )
                ),
                HumanMessage(content=state["query"]),
            ]
            structured_llm = llm_provider.query_llm.with_structured_output(
                TestClassName if analysis["is_test_class"] else ApexClassName
            )
            class_data = await structured_llm.ainvoke(messages)

            extracted_class_name = (
                class_data.class_name if hasattr(class_data, "class_name") else None
            )
            log_agent_step(
                "Apex Retriever",
                f"Extracted {'test' if analysis['is_test_class'] else ''} class name: {extracted_class_name if extracted_class_name else 'None'}",
            )

        except Exception as e:
            log_agent_step("Apex Retriever", f"Error extracting class name: {str(e)}")
            extracted_class_name = None

        # Get primary chunks from the main collection
        primary_retriever = factory.get_retriever(
            collection_name=analysis["collection_name"],
            state=state,
        )

        # Try filtered retrieval first if we have a class name
        if extracted_class_name:
            log_agent_step(
                "Apex Retriever",
                f"Attempting filtered retrieval for class: {extracted_class_name}",
            )
            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Finding relevant Apex code...",
                    "details": {
                        "description": f"I'm searching for the {extracted_class_name} class implementation",
                        "response": f"Looking through your codebase to find the complete {extracted_class_name} class. This will help me provide you with accurate code explanations and relevant context for your query.",
                    },
                },
                config=config,
            )
            filter_config = {
                (
                    "test_class_name" if analysis["is_test_class"] else "class_name"
                ): extracted_class_name
            }
            filtered_retriever = factory.get_retriever(
                collection_name=analysis["collection_name"],
                state=state,
                filter_config=filter_config,
            )
            primary_chunks = filtered_retriever.invoke(state["query"])

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Analysing query...",  # Main visible progress message
                    "details": {
                        "description": f"Retrieved code of {str(extracted_class_name)} class...",  # Extended description for expanded view
                        "response": format_chunks_for_display(
                            primary_chunks
                        ),  # Formatted output
                    },
                },
                config=config,
            )

            # Fall back to regular retrieval if no results
            if not primary_chunks:
                await adispatch_custom_event(
                    "agent_progress",
                    {
                        "chunk": "Analysing query...",  # Main visible progress message
                        "details": {
                            "description": f"No result with class filter. Trying regular filter...",  # Extended description for expanded view
                            "response": "Trying regular retrieval withour filter",  # Actual detailed output
                        },
                    },
                    config=config,
                )
                log_agent_step(
                    "Apex Retriever",
                    "No results with class filter, falling back to regular retrieval",
                )
                primary_chunks = primary_retriever.invoke(state["query"])
                await adispatch_custom_event(
                    "agent_progress",
                    {
                        "chunk": "Analysing query...",  # Main visible progress message
                        "details": {
                            "description": f"Retrieved chunks with regular retrieval",  # Extended description for expanded view
                            "response": format_chunks_for_display(
                                primary_chunks
                            ),  # Formatted output
                        },
                    },
                    config=config,
                )
        else:
            # Regular retrieval without filter
            primary_chunks = primary_retriever.invoke(state["query"])

        # Process primary chunks
        primary_chunks = [
            chunk for chunk in primary_chunks if not chunk_manager.is_duplicate(chunk)
        ]
        primary_chunks = process_document_metadata(primary_chunks)
        all_chunks["primary_chunks"] = primary_chunks

        # Handle test class scenario - get main class chunks if needed
        if (
            analysis["is_test_class"]
            and len(primary_chunks) > 0
            and "main_class_name" in primary_chunks[0].metadata
        ):
            main_class_name = primary_chunks[0].metadata["main_class_name"]
            log_agent_step(
                "Apex Retriever",
                f"Retrieving additional chunks for main class: {main_class_name}",
            )

            # Create specialized query for main class
            main_class_query = f"class {main_class_name} implementation"

            # Try to get from cache first
            cache_key = factory._get_cache_key("apex_code", main_class_query)
            main_class_chunks = factory._get_from_state_cache(state, cache_key)

            # Process main class chunks with deduplication
            if main_class_chunks:
                main_class_chunks = [
                    chunk
                    for chunk in main_class_chunks
                    if not chunk_manager.is_duplicate(chunk)
                ]

            if not main_class_chunks:
                # Create base retriever with filter for main class
                main_class_store = factory.stores["apex_code"]
                base_retriever = main_class_store.as_retriever(
                    search_type="mmr",
                    search_kwargs={
                        "k": 60,
                        "fetch_k": settings.FETCH_K,
                        "param": {"ef": settings.EF},
                        "filter": {"class_name": main_class_name},
                    },
                )

                # Create compression retriever
                compression_retriever = factory.create_compression_retriever(
                    base_retriever
                )
                main_class_chunks = compression_retriever.invoke(state["query"])
                main_class_chunks = process_document_metadata(main_class_chunks)

                # Cache the results
                factory._store_in_state_cache(state, cache_key, main_class_chunks)

            all_chunks["main_class_chunks"] = main_class_chunks

        # Decompose query for additional context
        decomposed_queries = await _decompose_explanation_query(state)

        # Process additional queries if available
        if decomposed_queries:
            # Group queries by collection
            collection_queries = {}
            for query_info in decomposed_queries:
                collection = query_info["collection"]
                if collection != analysis["collection_name"]:  # Skip primary collection
                    if collection not in collection_queries:
                        collection_queries[collection] = []
                    collection_queries[collection].append(query_info)

            # Process each collection's queries in parallel
            async def process_collection_queries(
                collection: str, queries: List[Dict]
            ) -> Tuple[str, List[Document]]:
                try:
                    # Get batch retriever for collection
                    retriever = factory.get_batch_retriever(collection, state)
                    batch_results = await retriever.batch_invoke(queries)

                    # Process results
                    processed_results = []
                    for query_info in queries:
                        query = query_info["query"]
                        if query in batch_results:
                            chunks = batch_results[query]
                            # Add metadata
                            for chunk in chunks:
                                chunk.metadata["query_aspect"] = query_info.get(
                                    "aspect", "general"
                                )
                                chunk.metadata["priority"] = query_info.get(
                                    "priority", "medium"
                                )
                            processed_results.extend(chunks)

                    return collection, processed_results
                except Exception as e:
                    log_agent_step(
                        "Warning", f"Error processing collection {collection}: {str(e)}"
                    )
                    return collection, []

            # Execute all collection retrievals in parallel
            collection_tasks = [
                process_collection_queries(collection, queries)
                for collection, queries in collection_queries.items()
            ]
            collection_results = await asyncio.gather(*collection_tasks)

            # Process and store results by collection
            for collection, chunks in collection_results:
                if chunks:
                    chunks = [
                        chunk
                        for chunk in chunks
                        if not chunk_manager.is_duplicate(chunk)
                    ]
                    all_chunks["related_chunks"][collection] = (
                        process_document_metadata(chunks)
                    )

        # Get performance metrics
        metrics = context_manager.get_metrics()
        serializable_metrics = {
            k: float(v) if isinstance(v, (np.float32, np.float64)) else v
            for k, v in metrics.items()
        }

        return {
            "retrieved_chunks": all_chunks,
            "current_agent": "explainer",
            "processing_metrics": serializable_metrics,
        }

    except Exception as e:
        log_agent_step("Apex Retriever", f"Error in retrieval process: {str(e)}")
        return {
            "retrieved_chunks": [],
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error retrieving Apex chunks: {str(e)}",
                "location": "retrieve_apex_chunks",
            },
        }


async def _decompose_explanation_query(state: AgentState) -> List[Dict]:
    """
    Decomposes code explanation queries into focused sub-queries with intelligent collection mapping.
    Handles Apex, LWC, and test-related queries with context-aware decomposition.
    """
    QUERY_DECOMPOSITION_PROMPT = """You are an expert Salesforce Technical Architect analyzing a code-related query.
    You are analyzing a code-related query to determine if it needs to be broken down into logical retrieval steps.
    Think step by step:

    Is this a simple query that can be answered with a single retrieval?
    If not, what distinct implementation aspects need to be understood?
    Which collection would be most relevant for each aspect?

    Available collections:

    apex_code: Apex implementation code
    apex_test_code: Apex test code
    lwc_html_code: LWC HTML templates
    lwc_js_code: LWC JavaScript controllers
    lwc_test_code: LWC Jest tests

    Return a JSON response with necessary queries:
    {
    "queries": [
    {
    "aspect": "what this sub-query focuses on",
    "query": "the actual search query",
    "collection": "collection_name",
    "priority": "high|medium|low"
    }
    ]
    }
    Keep queries focused and only decompose when logically necessary. For example:

    Simple query "explain AccountTrigger":
    {
    "queries": [
    {
    "aspect": "trigger implementation",
    "query": "AccountTrigger implementation",
    "collection": "apex_code",
    "priority": "high"
    }
    ]
    }
    Complex query "explain how AccountTrigger handles record sharing and updates related contacts":
    {
    "queries": [
    {
    "aspect": "sharing logic",
    "query": "AccountTrigger sharing implementation",
    "collection": "apex_code",
    "priority": "high"
    },
    {
    "aspect": "contact updates",
    "query": "AccountTrigger contact update logic",
    "collection": "apex_code",
    "priority": "high"
    }
    ]
    }"""

    try:
        # Get analysis context
        analysis = state["analysis"]
        is_lwc = analysis.get("is_lwc", False)
        is_test = analysis.get("is_test_class", False)
        primary_collection = analysis.get("collection_name", "apex_code")

        # Build query context
        class_info = ""
        if "class_name" in analysis:
            class_info = f"\nClass being analyzed: {analysis['class_name']}"

        operation_info = ""
        if "operation_type" in analysis:
            operation_info = f"\nOperation type: {analysis['operation_type']}"

        # Add component relationships if available
        component_context = ""
        if state.get("component_relationships"):
            component_context = "\nRelated components: " + ", ".join(
                state["component_relationships"]
            )

        query_context = f"""Analyze this code explanation request:
Query: {state['query']}
Primary collection: {primary_collection}{class_info}{operation_info}{component_context}

Consider these aspects for decomposition:
1. Component type: {'LWC' if is_lwc else 'Apex'} implementation
2. Query context: {'Test implementation' if is_test else 'Main implementation'}
3. Related patterns that would help explain this code"""

        # Generate decomposed queries
        messages = [
            SystemMessage(content=QUERY_DECOMPOSITION_PROMPT),
            HumanMessage(content=query_context),
        ]

        response = llm_provider.query_llm.invoke(messages)

        # Parse response
        content = response.content.strip()
        json_str = content[content.find("{") : content.rfind("}") + 1]
        decomposed = json.loads(json_str)

        # Validate and filter queries
        if not isinstance(decomposed, dict) or "queries" not in decomposed:
            return []

        validated_queries = []
        seen_aspects = set()
        aspect_priorities = {}

        for query_info in decomposed["queries"]:
            # Skip if missing required fields
            if not all(k in query_info for k in ["aspect", "query", "collection"]):
                continue

            # Skip if querying primary collection (already handled by main retrieval)
            if query_info["collection"] == primary_collection:
                continue

            # Handle duplicate aspects - keep highest priority
            aspect = query_info["aspect"]
            priority_value = {"high": 3, "medium": 2, "low": 1}
            current_priority = priority_value.get(
                query_info.get("priority", "medium"), 2
            )

            if aspect in seen_aspects:
                if current_priority <= aspect_priorities[aspect]:
                    continue

            seen_aspects.add(aspect)
            aspect_priorities[aspect] = current_priority

            # Add component type prefix to query if needed
            query = query_info["query"]
            if query_info["collection"].startswith("apex"):
                query = f"apex {query}"
            elif query_info["collection"].startswith("lwc"):
                query = f"lwc {query}"
            query_info["query"] = query

            validated_queries.append(query_info)

        # Sort by priority
        priority_map = {"high": 3, "medium": 2, "low": 1}
        validated_queries.sort(
            key=lambda x: priority_map.get(x.get("priority", "medium"), 0), reverse=True
        )

        # Log decomposition results
        log_agent_step(
            "Query Decomposition",
            f"Generated {len(validated_queries)} additional queries across {len(set(q['collection'] for q in validated_queries))} collections",
        )

        return validated_queries

    except Exception as e:
        log_agent_step("Query Decomposition", f"Error in decomposition: {str(e)}")
        return []


async def retrieve_lwc_chunks(state: AgentState, config=RunnableConfig) -> Dict:
    """Enhanced LWC retriever with optimized chunk processing and deduplication"""
    analysis = state["analysis"]
    log_agent_step(
        "LWC Retriever",
        f"Retrieving chunks for LWC code from LWC collections",
    )

    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Gathering LWC context...",
            "details": {
                "description": "Searching for relevant LWC code",
                "response": "Finding relevant component patterns and implementations",
            },
        },
        config=config,
    )

    try:
        # Initialize managers
        context_manager = ContextManager(
            avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
        )
        chunk_manager = ContextualChunkManager()
        factory = CodeRetrieverFactory()

        # Initialize result structure
        all_chunks = {
            "primary_chunks": {"js": [], "html": [], "apex_dependencies": []},
            "carbon_patterns": [],
            "related_chunks": {},
        }

        # Create a query dict with string key
        query_str = str(state["query"])
        primary_query = {
            "query": query_str,
            "aspect": "primary",
            "priority": "high",
        }

        query_code = extract_lwc_code(state["query"])
        if query_code:
            log_agent_step(
                "LWC Retriever",
                f"Code components detected in query: {', '.join(query_code.keys())}",
            )

            # Create document for JS code if found
            if "js" in query_code and query_code["js"]:
                js_doc = Document(
                    page_content=query_code["js"],
                    metadata={
                        "source": "query_js",
                        "type": "js",
                        "lwc_component": True,
                    },
                )
                all_chunks["primary_chunks"]["js"] = [js_doc]

            # Create document for HTML code if found
            if "html" in query_code and query_code["html"]:
                html_doc = Document(
                    page_content=query_code["html"],
                    metadata={
                        "source": "query_html",
                        "type": "html",
                        "lwc_component": True,
                    },
                )
                all_chunks["primary_chunks"]["html"] = [html_doc]

            # Add Apex controller as a dependency if found
            if "apex" in query_code and query_code["apex"]:
                apex_doc = Document(
                    page_content=query_code["apex"],
                    metadata={
                        "source": "query_apex",
                        "type": "apex_controller",
                        "lwc_dependency": True,
                    },
                )
                all_chunks["primary_chunks"]["apex_dependencies"] = [apex_doc]

            for key in all_chunks["primary_chunks"]:
                if all_chunks["primary_chunks"][key]:
                    all_chunks["primary_chunks"][key] = process_document_metadata(
                        all_chunks["primary_chunks"][key]
                    )

            return {
                "retrieved_chunks": all_chunks,
                "current_agent": "explainer",
            }

        # Extract LWC component name
        try:
            messages = [
                SystemMessage(content=LWC_COMPONENT_PROMPT),
                HumanMessage(content=state["query"]),
            ]
            structured_llm = llm_provider.query_llm.with_structured_output(LWCComponentName)
            component_data = await structured_llm.ainvoke(messages)
            log_agent_step(
                "LWC Retriever",
                f"Extracted component name: {component_data.component_name if component_data.component_name else 'None'}",
            )
        except Exception as e:
            log_agent_step(
                "LWC Retriever", f"Error extracting component name: {str(e)}"
            )
            component_data = LWCComponentName(component_name=None)

        # Initialize variables for results
        primary_results = {}
        decomposed_queries = []

        # Try filtered retrieval if component name available
        if component_data.component_name:
            log_agent_step(
                "LWC Retriever",
                f"Attempting filtered retrieval for component: {component_data.component_name}",
            )
            filter_config = {"lwc_name": component_data.component_name}

            filtered_retriever = factory.get_retriever(
                collection_name=["lwc_js_code", "lwc_html_code"],
                state=state,
                filter_config=filter_config,
            )

            # Properly await both tasks
            try:
                filtered_results = await filtered_retriever.batch_invoke(
                    [primary_query]
                )
                decomposed_queries = await _decompose_lwc_explanation_query(state)

                if (
                    filtered_results
                    and query_str in filtered_results
                    and any(filtered_results[query_str].values())
                ):
                    primary_results = filtered_results
                    log_agent_step(
                        "LWC Retriever",
                        f"Successfully retrieved filtered results for component: {component_data.component_name}",
                    )
                else:
                    # Fall back to regular retrieval
                    log_agent_step(
                        "LWC Retriever",
                        "No results with component filter, falling back to regular retrieval",
                    )
                    regular_retriever = factory.get_retriever(
                        collection_name=["lwc_js_code", "lwc_html_code"],
                        state=state,
                    )
                    primary_results = await regular_retriever.batch_invoke(
                        [primary_query]
                    )
            except Exception as e:
                log_agent_step("LWC Retriever", f"Error in retrieval: {str(e)}")
                # Fall back to regular retrieval
                regular_retriever = factory.get_retriever(
                    collection_name=["lwc_js_code", "lwc_html_code"],
                    state=state,
                )
                primary_results = await regular_retriever.batch_invoke([primary_query])
        else:
            # Regular retrieval without filter
            regular_retriever = factory.get_retriever(
                collection_name=["lwc_js_code", "lwc_html_code"],
                state=state,
            )
            # Properly await both tasks
            primary_results = await regular_retriever.batch_invoke([primary_query])
            decomposed_queries = await _decompose_lwc_explanation_query(state)

        # Process primary results
        if primary_results and query_str in primary_results:
            result = primary_results[query_str]

            # Process JS chunks
            if "js" in result:
                js_chunks = [
                    chunk
                    for chunk in result["js"]
                    if not chunk_manager.is_duplicate(chunk)
                ]
                all_chunks["primary_chunks"]["js"] = js_chunks

            if js_chunks:
                try:
                    apex_dependencies = await factory.apex_dependency_retriever.ainvoke(
                        js_chunks
                    )
                    if apex_dependencies:
                        # Deduplicate and process metadata
                        unique_deps = [
                            chunk
                            for chunk in apex_dependencies
                            if not chunk_manager.is_duplicate(chunk)
                        ]
                        all_chunks["primary_chunks"]["apex_dependencies"].extend(
                            process_document_metadata(unique_deps)
                        )
                except Exception as e:
                    log_agent_step(
                        "Warning", f"Error retrieving Apex dependencies: {str(e)}"
                    )

            # Process HTML chunks
            if "html" in result:
                all_chunks["primary_chunks"]["html"] = [
                    chunk
                    for chunk in result["html"]
                    if not chunk_manager.is_duplicate(chunk)
                ]

        # Process decomposed queries if any
        if decomposed_queries:
            # Group queries by collection
            collection_queries = {}
            for query_info in decomposed_queries:
                collection = query_info["collection"]
                if collection not in collection_queries:
                    collection_queries[collection] = []
                collection_queries[collection].append(query_info)

            # Process collections in parallel
            async def process_collection(
                collection: str, queries: List[Dict]
            ) -> Tuple[str, List[Document]]:
                try:
                    retriever = factory.get_batch_retriever(collection, state)
                    results = await retriever.batch_invoke(queries)

                    processed_chunks = []
                    for query_info in queries:
                        query_key = str(query_info["query"])
                        if query_key in results:
                            chunks = results[query_key]
                            for chunk in chunks:
                                if not chunk_manager.is_duplicate(chunk):
                                    chunk.metadata.update(
                                        {
                                            "query_aspect": query_info.get(
                                                "aspect", "general"
                                            ),
                                            "priority": query_info.get(
                                                "priority", "medium"
                                            ),
                                        }
                                    )
                                    processed_chunks.append(chunk)

                    return collection, processed_chunks
                except Exception as e:
                    log_agent_step(
                        "Warning", f"Error processing collection {collection}: {str(e)}"
                    )
                    return collection, []

            # Create and await collection tasks
            collection_tasks = []
            for collection, queries in collection_queries.items():
                if queries:  # Only create tasks for non-empty query lists
                    collection_tasks.append(process_collection(collection, queries))

            if collection_tasks:
                collection_results = await asyncio.gather(*collection_tasks)

                # Process results
                for collection, chunks in collection_results:
                    if chunks:
                        all_chunks["related_chunks"][collection] = (
                            process_document_metadata(chunks)
                        )

        # Get metrics
        metrics = context_manager.get_metrics()
        serializable_metrics = {
            k: float(v) if isinstance(v, (np.float32, np.float64)) else v
            for k, v in metrics.items()
        }

        # Check if we have any valid chunks
        has_chunks = (
            any(all_chunks["primary_chunks"].values())
            or bool(all_chunks["carbon_patterns"])
            or bool(all_chunks["related_chunks"])
        )

        if not has_chunks:
            return {
                "retrieved_chunks": all_chunks,
                "current_agent": "error_handler",
                "error_state": {
                    "message": "No chunks found for LWC component",
                    "location": "retrieve_lwc_chunks",
                },
            }

        return {
            "retrieved_chunks": all_chunks,
            "current_agent": "explainer",
            "processing_metrics": serializable_metrics,
        }

    except Exception as e:
        log_agent_step("LWC Retriever", f"Error in retrieval process: {str(e)}")
        return {
            "retrieved_chunks": {
                "primary_chunks": {"js": [], "html": [], "apex_dependencies": []},
                "carbon_patterns": [],
                "related_chunks": {},
            },
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error retrieving LWC chunks: {str(e)}",
                "location": "retrieve_lwc_chunks",
            },
        }


async def _decompose_lwc_explanation_query(state: AgentState) -> List[Dict]:
    """
    Decomposes LWC-related queries into focused sub-queries with intelligent collection mapping.
    Focuses on logical necessity rather than exhaustive decomposition.
    """

    QUERY_DECOMPOSITION_PROMPT = """You are analyzing a code-related query to determine if it needs to be broken down into multiple retrieval steps.

Think step by step:
1. Is this a simple query that can be answered with a single retrieval?
2. If not, what are the logical steps needed to fully understand and answer this query?
3. Which collection would be most relevant for each step?

Available collections:
- apex_code: Apex implementation code
- apex_test_code: Apex test code
- lwc_html_code: LWC HTML templates
- lwc_js_code: LWC JavaScript controllers
- lwc_test_code: LWC Jest tests

Return a JSON response with the necessary queries:
{
    "queries": [
        {
            "aspect": "what this sub-query focuses on",
            "query": "the actual search query",
            "collection": "collection_name",
            "priority": "high|medium|low"
        }
    ]
}

Examples:

1. Simple query:
Input: "explain incentiveList lwc"
Output: {
    "queries": [
        {
            "aspect": "component implementation",
            "query": "lwc incentiveList component implementation",
            "collection": "lwc_js_code",
            "priority": "high"
        }
    ]
}

2. Complex query:
Input: "explain how the opportunity trigger handles approval process and updates related accounts"
Output: {
    "queries": [
        {
            "aspect": "approval process logic",
            "query": "opportunity trigger approval process handler",
            "collection": "apex_code",
            "priority": "high"
        },
        {
            "aspect": "account updates",
            "query": "opportunity trigger account update logic",
            "collection": "apex_code",
            "priority": "high"
        }
    ]
}

Keep queries focused and only decompose when logically necessary."""

    try:
        # Get analysis context
        analysis = state["analysis"]
        query = state["query"]

        # Build query context including component info
        component_info = ""
        if "component_name" in analysis:
            component_info = f"\nComponent being analyzed: {analysis['component_name']}"

        operation_info = ""
        if "operation_type" in analysis:
            operation_info = f"\nOperation type: {analysis['operation_type']}"

        # Add component relationships if available
        related_info = ""
        if state.get("component_relationships"):
            related_info = "\nRelated components: " + ", ".join(
                state["component_relationships"]
            )

        query_context = f"""Analyze this LWC component request:
Query: {query}
Primary collection: {analysis.get('collection_name', 'lwc_js_code')}{component_info}{operation_info}{related_info}

Consider if this query needs to be broken down into multiple steps."""

        # Generate decomposed queries
        messages = [
            SystemMessage(content=QUERY_DECOMPOSITION_PROMPT),
            HumanMessage(content=query_context),
        ]

        response = llm_provider.query_llm.invoke(messages)

        # Parse response
        content = response.content.strip()
        json_str = content[content.find("{") : content.rfind("}") + 1]
        decomposed = json.loads(json_str)

        # Validate and filter queries
        if not isinstance(decomposed, dict) or "queries" not in decomposed:
            return []

        validated_queries = []
        seen_aspects = set()
        aspect_priorities = {}

        for query_info in decomposed["queries"]:
            # Skip if missing required fields
            if not all(k in query_info for k in ["aspect", "query", "collection"]):
                continue

            # Handle duplicate aspects - keep highest priority
            aspect = query_info["aspect"]
            priority_value = {"high": 3, "medium": 2, "low": 1}
            current_priority = priority_value.get(
                query_info.get("priority", "medium"), 2
            )

            if aspect in seen_aspects:
                if current_priority <= aspect_priorities[aspect]:
                    continue

            seen_aspects.add(aspect)
            aspect_priorities[aspect] = current_priority

            # Add component prefixes
            query = query_info["query"]
            if query_info["collection"].startswith("apex"):
                query = f"apex {query}"
            elif query_info["collection"].startswith("lwc"):
                query = f"lwc {query}"
            query_info["query"] = query

            validated_queries.append(query_info)

        log_agent_step(
            "Query Decomposition",
            f"Original query: {query}\nDecomposed into {len(validated_queries)} queries:",
        )

        for idx, q in enumerate(validated_queries, 1):
            log_agent_step(
                "Decomposed Query",
                f"Query {idx}:\n"
                f"  Aspect: {q.get('aspect')}\n"
                f"  Query: {q.get('query')}\n"
                f"  Collection: {q.get('collection')}\n"
                f"  Priority: {q.get('priority', 'medium')}",
            )

        # Sort by priority
        priority_map = {"high": 3, "medium": 2, "low": 1}
        validated_queries.sort(
            key=lambda x: priority_map.get(x.get("priority", "medium"), 0), reverse=True
        )

        return validated_queries

    except Exception as e:
        log_agent_step("LWC Query Decomposition", f"Error in decomposition: {str(e)}")
        return []


def _identify_carbon_components(query: str) -> List[str]:
    """Identify potential Carbon Design System components from query"""
    carbon_components = {
        "table": "c-carbon-data-table",
        "datatable": "c-carbon-data-table",
        "grid": "c-carbon-data-table",
        "button": "c-carbon-button",
        "toast": "c-carbon-toast-notification",
        "notification": "c-carbon-toast-notification",
        "alert": "c-carbon-toast-notification",
        "modal": "c-carbon-modal",
        "dialog": "c-carbon-modal",
        "popup": "c-carbon-modal",
        "form": "c-carbon-form",
        "input": "c-carbon-text-input",
        "textbox": "c-carbon-text-input",
        "dropdown": "c-carbon-dropdown",
        "select": "c-carbon-dropdown",
        "combobox": "c-carbon-combo-box",
        "checkbox": "c-carbon-checkbox",
        "radio": "c-carbon-radio-button",
        "toggle": "c-carbon-toggle",
        "switch": "c-carbon-toggle",
        "tabs": "c-carbon-tabs",
        "tag": "c-carbon-tag",
        "label": "c-carbon-tag",
        "loading": "c-carbon-loading",
        "spinner": "c-carbon-loading",
        "progress": "c-carbon-progress-indicator",
    }

    matched_components = []
    query_lower = query.lower()

    for keyword, component in carbon_components.items():
        if keyword in query_lower and component not in matched_components:
            matched_components.append(component)

    return matched_components


async def retrieve_relevant_context(state: AgentState) -> Dict:
    """Enhanced context retriever with batch processing and proper chunk organization"""
    log_agent_step("Context Retriever", "Retrieving implementation patterns")

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Retrieving Relevant Code Patterns",
            "details": {
                "description": "Searching for relevant code patterns and implementation examples",
                "response": "Finding code patterns and examples to guide implementation",
            },
        },
    )

    try:
        factory = CodeRetrieverFactory()
        context_queries = state.get("context_queries", [])
        # Add chunk manager for deduplication
        chunk_manager = ContextualChunkManager()

        if not context_queries:
            return {"context_chunks": [], "current_agent": "end"}

        # Group queries by collection and step
        collection_step_queries = {}
        for query_info in context_queries:
            collection = query_info["collection"]
            if collection not in collection_step_queries:
                collection_step_queries[collection] = []
            collection_step_queries[collection].append(query_info)

        # Process each collection's queries in parallel
        async def process_collection_queries(
            collection: str, queries: List[Dict]
        ) -> List[Tuple[str, List[Document]]]:
            try:
                # Handle LWC retrievers differently
                if collection in ["lwc_js_code", "lwc_html_code"]:
                    # Important change: We need to create a custom query list for the LWC retriever
                    # that includes information about which collection this is for
                    modified_queries = []
                    for query_info in queries:
                        # Create a copy of the query_info with an added collection field
                        modified_query = query_info.copy()
                        modified_query["specific_collection"] = collection
                        modified_queries.append(modified_query)

                    # Create a separate retriever specific to this collection
                    # Note: We are NOT using the multi-collection retriever here
                    retriever = factory.get_batch_retriever(collection, state, top_n=5)
                    batch_results = await retriever.batch_invoke(modified_queries)

                    # Process the results as regular documents, not as the special LWC format
                    processed_results = []
                    for query_info in queries:
                        query = query_info["query"]

                        if query in batch_results:
                            # Get chunks and apply document metadata processing
                            chunks_raw = batch_results[query]
                            chunks = process_document_metadata(chunks_raw)

                            processed_results.append((query_info["step"], chunks))

                            log_agent_step(
                                "Context Retriever Debug",
                                f"LWC retrieval - Step: {query_info['step']}, Collection: {collection}, Chunks: {len(chunks)}",
                            )

                    return processed_results
                else:
                    # Use regular batch retriever for other collections
                    retriever = factory.get_batch_retriever(collection, state, top_n=30)
                    batch_results = await retriever.batch_invoke(queries)

                    # Process results with deduplication
                    processed_results = []
                    for query_info in queries:
                        query = query_info["query"]
                        if query in batch_results:
                            # Process metadata before deduplication check
                            chunks_raw = process_document_metadata(batch_results[query])

                            # Add deduplication check
                            chunks = [chunk for chunk in chunks_raw]
                            # Add metadata to chunks
                            for chunk in chunks:
                                chunk.metadata["query_step"] = query_info["step"]
                                chunk.metadata["priority"] = query_info.get(
                                    "priority", "medium"
                                )
                                chunk.metadata["source_collection"] = collection

                            if chunks:
                                processed_results.append((query_info["step"], chunks))
                                log_agent_step(
                                    "Context Retriever Debug",
                                    f"Regular retrieval - Step: {query_info['step']}, Collection: {collection}, Chunks: {len(chunks)}",
                                )

                    return processed_results

            except Exception as e:
                log_agent_step(
                    "Warning", f"Error processing collection {collection}: {str(e)}"
                )
                import traceback

                log_agent_step("Warning", f"Traceback: {traceback.format_exc()}")
                return []

        # Execute all collection retrievals in parallel
        start_time = time.time()
        collection_tasks = [
            process_collection_queries(collection, queries)
            for collection, queries in collection_step_queries.items()
        ]
        collection_results = await asyncio.gather(*collection_tasks)
        end_time = time.time()

        log_agent_step(
            "Performance",
            f"Parallel retrieval completed in {end_time - start_time:.2f} seconds",
        )

        # Organize results by step
        step_chunks = {}
        all_chunks = []

        # Process results from all collections
        for collection_result in collection_results:
            for step, chunks in collection_result:
                if step not in step_chunks:
                    step_chunks[step] = []
                step_chunks[step].extend(chunks)
                all_chunks.extend(chunks)

        # Process metadata for all chunks before returning
        processed_chunks = process_document_metadata(all_chunks)

        # Log retrieval summary
        for step, chunks in step_chunks.items():
            log_agent_step(
                "Context Retriever", f"Step '{step}': Retrieved {len(chunks)} chunks"
            )

        # Return organized results
        return {
            "context_chunks": processed_chunks,
            "step_chunks": step_chunks,
            "current_agent": "apex_generator",
            "retrieval_stats": {
                "total_time": end_time - start_time,
                "total_chunks": len(processed_chunks),
                "steps_retrieved": len(step_chunks),
            },
        }

    except Exception as e:
        log_agent_step("Context Retriever", f"Error in retrieval: {str(e)}")
        import traceback

        log_agent_step("Context Retriever", f"Traceback: {traceback.format_exc()}")
        return {
            "context_chunks": [],
            "current_agent": "error_handler",
            "error_state": {"message": str(e), "location": "retrieve_relevant_context"},
        }


async def retrieve_lwc_context(state: AgentState) -> Dict:
    """Enhanced LWC context retriever with parallel processing and intelligent chunk organization"""
    log_agent_step(
        "LWC Context Retriever", "Starting context retrieval for LWC implementation"
    )

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Gathering LWC Code Patterns",
            "details": {
                "description": "Retrieving relevant LWC component patterns and examples",
                "response": "Finding similar components and Carbon Design patterns",
            },
        },
    )

    try:
        # Initialize required components
        factory = CodeRetrieverFactory()
        context_manager = ContextManager(
            avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
        )
        chunk_manager = ContextualChunkManager()

        # Initialize results structure
        all_chunks = {
            "primary_chunks": {"js": [], "html": [], "apex_dependencies": []},
            "carbon_patterns": [],
            "related_chunks": {},
        }

        # Get queries from state
        context_queries = state.get("context_queries", [])

        if not context_queries:
            log_agent_step("LWC Context Retriever", "No context queries found in state")
            return {
                "retrieved_chunks": all_chunks,
                "current_agent": "lwc_html_generator",
            }

        # Group queries by collection
        collection_queries = {}
        carbon_queries = []

        for query_info in context_queries:
            collection = query_info["collection"]
            if "carbon" in query_info.get("step", "").lower():
                carbon_queries.append(query_info)
            else:
                if collection not in collection_queries:
                    collection_queries[collection] = []
                collection_queries[collection].append(query_info)

        # Process each collection's queries in parallel
        async def process_collection_queries(
            collection: str, queries: List[Dict]
        ) -> Tuple[str, List[Document]]:
            try:
                # Get batch retriever for collection
                retriever = factory.get_batch_retriever(collection, state, top_n=20)
                batch_results = await retriever.batch_invoke(queries)

                # Process results
                processed_results = []
                for query_info in queries:
                    query = query_info["query"]
                    if query in batch_results:
                        chunks = batch_results[query]
                        # Add metadata and deduplicate
                        for chunk in chunks:
                            # if not chunk_manager.is_duplicate(chunk):
                            chunk.metadata.update(
                                {
                                    "query_step": query_info["step"],
                                    "priority": query_info.get("priority", "medium"),
                                }
                            )
                            processed_results.append(chunk)

                return collection, process_document_metadata(processed_results)

            except Exception as e:
                log_agent_step(
                    "Warning", f"Error processing collection {collection}: {str(e)}"
                )
                return collection, []

        # Create tasks for all collections
        collection_tasks = []

        # Add main collection tasks
        for collection, queries in collection_queries.items():
            collection_tasks.append(process_collection_queries(collection, queries))

        # Add Carbon pattern task if needed
        if carbon_queries:
            collection_tasks.append(
                process_collection_queries("lwc_html_code", carbon_queries)
            )

        # Execute all retrievals in parallel
        collection_results = await asyncio.gather(*collection_tasks)

        # Process Apex dependencies if we have JS chunks
        js_chunks = []
        all_html_chunks = []  # Track all HTML chunks to avoid loss

        for collection, chunks in collection_results:
            if collection == "lwc_js_code":
                js_chunks.extend(chunks)
                all_chunks["primary_chunks"]["js"] = chunks
            elif collection == "lwc_html_code":
                # Store all HTML chunks
                all_html_chunks.extend(chunks)
                all_chunks["primary_chunks"]["html"].extend(chunks)

                # Identify Carbon-related chunks for special categorization
                carbon_chunks = [
                    chunk
                    for chunk in chunks
                    if any(
                        pattern in chunk.page_content.lower()
                        for pattern in [
                            "c-carbon-",
                            "carbon design",
                            "carbon component",
                        ]
                    )
                ]

                if carbon_chunks:
                    for chunk in carbon_chunks:
                        chunk.metadata["carbon_component"] = True
                    # Add to carbon_patterns but don't remove from primary HTML chunks
                    all_chunks["carbon_patterns"].extend(carbon_chunks)
            elif collection == "apex_code":
                all_chunks["primary_chunks"]["apex_dependencies"].extend(chunks)
            else:
                # Ensure all other collections are preserved
                if collection not in all_chunks["related_chunks"]:
                    all_chunks["related_chunks"][collection] = []
                all_chunks["related_chunks"][collection].extend(chunks)

        # Get Apex dependencies for JS chunks
        if js_chunks:
            try:
                apex_dependencies = await factory.apex_dependency_retriever.ainvoke(
                    js_chunks, top_n=20
                )
                if apex_dependencies:
                    # Deduplicate and process metadata
                    # unique_deps = [
                    #     chunk
                    #     for chunk in apex_dependencies
                    #     if not chunk_manager.is_duplicate(chunk)
                    # ]
                    all_chunks["primary_chunks"]["apex_dependencies"].extend(
                        process_document_metadata(apex_dependencies)
                    )
            except Exception as e:
                log_agent_step(
                    "Warning", f"Error retrieving Apex dependencies: {str(e)}"
                )

        # Get performance metrics
        metrics = context_manager.get_metrics()
        serializable_metrics = {
            k: float(v) if isinstance(v, (np.float32, np.float64)) else v
            for k, v in metrics.items()
        }

        # Check if we have any valid chunks
        has_chunks = (
            any(all_chunks["primary_chunks"].values())
            or bool(all_chunks["carbon_patterns"])
            or bool(all_chunks["related_chunks"])
        )

        if not has_chunks:
            log_agent_step("LWC Context Retriever", "No chunks found for LWC component")
            return {
                "retrieved_chunks": all_chunks,
                "current_agent": "error_handler",
                "error_state": {
                    "message": "No relevant implementation patterns found for the LWC component",
                    "location": "retrieve_lwc_context",
                },
            }

        # Process chunks with context manager - ensuring all chunks are preserved
        async def process_chunk_section(
            section_name: str, chunks: List[Document]
        ) -> List[Document]:
            if not chunks:
                return []

            # Process each chunk individually to preserve all chunks
            processed_chunks = []

            for chunk in chunks:
                try:
                    # Process individual chunk content
                    processed_content = await context_manager.process_large_context(
                        chunk.page_content, max_tokens=2000, chunk_size=1000
                    )

                    # Handle both string and list responses
                    if isinstance(processed_content, list):
                        # If multiple parts returned, create multiple chunks
                        for i, content_part in enumerate(processed_content):
                            processed_chunk = Document(
                                page_content=content_part,
                                metadata={
                                    **chunk.metadata,
                                    "chunk_part": (
                                        i if len(processed_content) > 1 else None
                                    ),
                                },
                            )
                            processed_chunks.append(processed_chunk)
                    else:
                        # Single content part
                        processed_chunk = Document(
                            page_content=processed_content, metadata=chunk.metadata
                        )
                        processed_chunks.append(processed_chunk)

                except Exception as e:
                    log_agent_step(
                        "Warning", f"Error processing chunk in {section_name}: {str(e)}"
                    )
                    # Keep original chunk if processing fails
                    processed_chunks.append(chunk)

            return processed_chunks

        # Log chunk counts before processing
        total_chunks_before = (
            len(all_chunks["primary_chunks"]["js"])
            + len(all_chunks["primary_chunks"]["html"])
            + len(all_chunks["primary_chunks"]["apex_dependencies"])
            + len(all_chunks["carbon_patterns"])
            + sum(len(chunks) for chunks in all_chunks["related_chunks"].values())
        )

        log_agent_step(
            "Chunk Processing", f"Total chunks before processing: {total_chunks_before}"
        )
        log_agent_step(
            "Chunk Details",
            f"JS: {len(all_chunks['primary_chunks']['js'])}, "
            f"HTML: {len(all_chunks['primary_chunks']['html'])}, "
            f"Apex: {len(all_chunks['primary_chunks']['apex_dependencies'])}, "
            f"Carbon: {len(all_chunks['carbon_patterns'])}, "
            f"Related: {sum(len(chunks) for chunks in all_chunks['related_chunks'].values())}",
        )

        # Process all chunk sections in parallel
        processing_tasks = []

        # Process primary chunks
        for section, chunks in all_chunks["primary_chunks"].items():
            if chunks:
                processing_tasks.append(
                    (f"primary_{section}", process_chunk_section(section, chunks))
                )

        # Process Carbon patterns
        if all_chunks["carbon_patterns"]:
            processing_tasks.append(
                (
                    "carbon_patterns",
                    process_chunk_section("carbon", all_chunks["carbon_patterns"]),
                )
            )

        # Process related chunks
        for collection, chunks in all_chunks["related_chunks"].items():
            if chunks:
                processing_tasks.append(
                    (f"related_{collection}", process_chunk_section(collection, chunks))
                )

        # Execute all processing tasks in parallel
        processing_results = []
        if processing_tasks:
            try:
                names, tasks = zip(*processing_tasks)
                chunk_results = await asyncio.gather(*tasks, return_exceptions=True)

                # Handle any processing exceptions
                for i, (name, result) in enumerate(zip(names, chunk_results)):
                    if isinstance(result, Exception):
                        log_agent_step(
                            "Warning", f"Error processing {name}: {str(result)}"
                        )
                        # Find original chunks for this section and use them as fallback
                        section_name = (
                            name.replace("primary_", "")
                            .replace("related_", "")
                            .replace("carbon_patterns", "carbon")
                        )
                        if name.startswith("primary_"):
                            original_chunks = all_chunks["primary_chunks"].get(
                                section_name, []
                            )
                        elif name == "carbon_patterns":
                            original_chunks = all_chunks["carbon_patterns"]
                        elif name.startswith("related_"):
                            original_chunks = all_chunks["related_chunks"].get(
                                section_name, []
                            )
                        else:
                            original_chunks = []
                        processing_results.append((name, original_chunks))
                    else:
                        processing_results.append((name, result))

            except Exception as e:
                log_agent_step("Warning", f"Error in parallel processing: {str(e)}")
                # Fallback to original chunks if parallel processing fails completely
                processing_results = []
                for section, chunks in all_chunks["primary_chunks"].items():
                    if chunks:
                        processing_results.append((f"primary_{section}", chunks))
                if all_chunks["carbon_patterns"]:
                    processing_results.append(
                        ("carbon_patterns", all_chunks["carbon_patterns"])
                    )
                for collection, chunks in all_chunks["related_chunks"].items():
                    if chunks:
                        processing_results.append((f"related_{collection}", chunks))
        else:
            # No processing tasks, use original chunks
            log_agent_step("Info", "No chunks to process, using original chunks")
            for section, chunks in all_chunks["primary_chunks"].items():
                if chunks:
                    processing_results.append((f"primary_{section}", chunks))
            if all_chunks["carbon_patterns"]:
                processing_results.append(
                    ("carbon_patterns", all_chunks["carbon_patterns"])
                )
            for collection, chunks in all_chunks["related_chunks"].items():
                if chunks:
                    processing_results.append((f"related_{collection}", chunks))

        # Rebuild chunks structure with processed results
        processed_chunks = {
            "primary_chunks": {"js": [], "html": [], "apex_dependencies": []},
            "carbon_patterns": [],
            "related_chunks": {},
        }

        for name, chunks in processing_results:
            if name.startswith("primary_"):
                section = name.replace("primary_", "")
                processed_chunks["primary_chunks"][section] = chunks
            elif name == "carbon_patterns":
                processed_chunks["carbon_patterns"] = chunks
            elif name.startswith("related_"):
                collection = name.replace("related_", "")
                processed_chunks["related_chunks"][collection] = chunks

        # Log chunk counts after processing to verify preservation
        total_chunks_after = (
            len(processed_chunks["primary_chunks"]["js"])
            + len(processed_chunks["primary_chunks"]["html"])
            + len(processed_chunks["primary_chunks"]["apex_dependencies"])
            + len(processed_chunks["carbon_patterns"])
            + sum(len(chunks) for chunks in processed_chunks["related_chunks"].values())
        )

        log_agent_step(
            "Chunk Processing", f"Total chunks after processing: {total_chunks_after}"
        )
        log_agent_step(
            "Chunk Details After",
            f"JS: {len(processed_chunks['primary_chunks']['js'])}, "
            f"HTML: {len(processed_chunks['primary_chunks']['html'])}, "
            f"Apex: {len(processed_chunks['primary_chunks']['apex_dependencies'])}, "
            f"Carbon: {len(processed_chunks['carbon_patterns'])}, "
            f"Related: {sum(len(chunks) for chunks in processed_chunks['related_chunks'].values())}",
        )

        # Warn if chunks were lost during processing
        if total_chunks_after < total_chunks_before:
            log_agent_step(
                "Warning",
                f"Chunk count decreased during processing: {total_chunks_before} -> {total_chunks_after}",
            )
        elif total_chunks_after > total_chunks_before:
            log_agent_step(
                "Info",
                f"Chunk count increased during processing (chunks may have been split): {total_chunks_before} -> {total_chunks_after}",
            )

        # Log retrieval summary
        log_state_update(
            "Retrieved Chunks",
            {
                "js_chunks": f"Found {len(processed_chunks['primary_chunks']['js'])} JS chunks",
                "html_chunks": f"Found {len(processed_chunks['primary_chunks']['html'])} HTML chunks",
                "apex_dependencies": f"Found {len(processed_chunks['primary_chunks']['apex_dependencies'])} Apex dependency chunks",
                "carbon_patterns": f"Found {len(processed_chunks['carbon_patterns'])} Carbon pattern chunks",
                "related_collections": list(processed_chunks["related_chunks"].keys()),
            },
        )

        analysis = state["analysis"]
        next_agent = (
            "html_modifier"
            if analysis["operation_type"] == "modify"
            else "lwc_html_generator"
        )

        return {
            "retrieved_chunks": processed_chunks,
            "current_agent": next_agent,
            "processing_metrics": serializable_metrics,
        }

    except Exception as e:
        log_agent_step("LWC Context Retriever", f"Error in retrieval process: {str(e)}")
        return {
            "retrieved_chunks": {
                "primary_chunks": {"js": [], "html": [], "apex_dependencies": []},
                "carbon_patterns": [],
                "related_chunks": {},
            },
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error retrieving LWC chunks: {str(e)}",
                "location": "retrieve_lwc_context",
            },
        }


async def retrieve_jest_test_chunks(state: AgentState) -> Dict:
    """
    Enhanced agent that retrieves Jest test code from state, query, or database.
    Prioritizes checking state and query content before performing database retrieval.
    Uses specialized Jest test extraction and component name identification.
    """
    log_agent_step(
        "Jest Test Retriever", "Starting retrieval process for Jest test code"
    )

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Retrieving Jest Test Code",
            "details": {
                "description": "Gathering existing Jest test implementations",
                "response": "Analyzing current test structure and implementation patterns",
            },
        },
    )

    try:
        operation_type = state["analysis"].get("operation_type", "generate")
        is_modification = operation_type == "modify"

        # Route to the appropriate next agent based on operation type
        next_agent = (
            "jest_test_context_analyzer" if is_modification else "jest_test_explainer"
        )
        # Initialize context manager and factory
        context_manager = ContextManager(
            avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
        )
        factory = CodeRetrieverFactory()
        chunk_manager = ContextualChunkManager()

        # Initialize the result structure
        jest_test_chunks = {"test": [], "js": [], "html": []}

        # Step 1: Check if Jest test code is already in state
        if state.get("generated_lwc_test_code"):
            log_agent_step(
                "Jest Test Retriever",
                "Jest test code found in state (generated_lwc_test_code)",
            )
            jest_test_doc = Document(
                page_content=state.get("generated_lwc_test_code"),
                metadata={"source": "lwc_test_code", "type": "jest_test"},
            )
            jest_test_chunks["test"] = [jest_test_doc]
            jest_test_chunks = process_document_metadata(jest_test_chunks)
            return {
                "jest_test_chunks": jest_test_chunks,
                "current_agent": next_agent,
            }

        # Step 2: Check if the query contains Jest test code
        query_code = extract_jest_test_code(state["query"])
        if query_code and "test" in query_code:
            log_agent_step("Jest Test Retriever", "Jest test code found in query")

            # Create document structure from query code
            jest_test_doc = Document(
                page_content=query_code.get("test", ""),
                metadata={"source": "lwc_test_code", "type": "jest_test"},
            )

            # Add related component code if available
            component_doc = None
            if query_code.get("component"):
                component_doc = Document(
                    page_content=query_code.get("component", ""),
                    metadata={"source": "lwc_js_code", "type": "component"},
                )

            # Process and prepare final chunks
            jest_test_chunks["test"] = [jest_test_doc]
            if component_doc:
                jest_test_chunks["js"] = [component_doc]

            # Apply metadata processing
            jest_test_chunks = process_document_metadata(jest_test_chunks)

            return {
                "jest_test_chunks": jest_test_chunks,
                "current_agent": next_agent,
            }

        # Step 3: Extract component name using specialized Jest test prompt
        try:
            messages = [
                SystemMessage(content=JEST_TEST_PROMPT),
                HumanMessage(content=state["query"]),
            ]
            structured_llm = llm_provider.query_llm.with_structured_output(JestTestComponentName)
            component_data = await structured_llm.ainvoke(messages)
            component_name = component_data.component_name
            log_agent_step(
                "Jest Test Retriever",
                f"Extracted component: {component_name if component_name else 'None'}",
            )
        except Exception as e:
            log_agent_step(
                "Jest Test Retriever", f"Error extracting component name: {str(e)}"
            )
            component_name = None

        # Step 4: Perform retrieval from vector database
        # Initialize the jest test retriever
        jest_retriever = None
        chunks = None

        # Try filtered retrieval first if we have a component name
        if component_name:
            log_agent_step(
                "Jest Test Retriever",
                f"Attempting filtered retrieval for component: {component_name}",
            )

            # Try cache first
            cache_key = factory._get_cache_key("jest_test", component_name)
            cached_result = factory._get_from_state_cache(state, cache_key)

            if cached_result:
                log_agent_step(
                    "Jest Test Retriever",
                    f"Retrieved cached test chunks for component: {component_name}",
                )
                chunks = cached_result
            else:
                # Create filter config with component name
                filter_config = {"lwc_name": component_name}

                # Get filtered retriever
                filtered_retriever = factory.get_jest_test_retriever(
                    state=state, filter_config=filter_config
                )

                # Perform filtered retrieval
                chunks = filtered_retriever.invoke(state["query"])

                # Cache the result
                if chunks:
                    factory._store_in_state_cache(state, cache_key, chunks)

        # Fall back to regular retrieval if no results from filtered retrieval
        if not chunks or not any(chunks.values()):
            log_agent_step(
                "Jest Test Retriever",
                "No results with component filter, falling back to regular retrieval",
            )

            # Get regular retriever without filter
            regular_retriever = factory.get_jest_test_retriever(state=state)

            # Perform regular retrieval
            chunks = regular_retriever.invoke(state["query"])

        # Step 5: Process retrieved chunks with deduplication and context management
        if not chunks or not any(chunks.values()):
            log_agent_step(
                "Jest Test Retriever",
                "No Jest test code found after all retrieval attempts",
            )
            return {
                "final_response": "No Jest test implementation found for the requested component.",
                "current_agent": "end",
            }

        # Process different types of chunks in parallel
        async def process_chunk_type(
            chunk_type: str, chunks_list: List[Document]
        ) -> List[Document]:
            if not chunks_list:
                return []

            # Deduplicate chunks
            unique_chunks = [
                chunk for chunk in chunks_list if not chunk_manager.is_duplicate(chunk)
            ]

            if not unique_chunks:
                return []

            # Combine chunks for processing
            combined_content = "\n".join(chunk.page_content for chunk in unique_chunks)

            # Process content with context manager
            processed_content = await context_manager.process_large_context(
                combined_content, max_tokens=2000, chunk_size=1000
            )

            # Create new documents with processed content
            processed_chunks = []

            if isinstance(processed_content, str):
                # Single chunk result
                processed_chunks = [
                    Document(
                        page_content=processed_content,
                        metadata={
                            "source": f"lwc_{chunk_type}_code",
                            "type": "jest_test" if chunk_type == "test" else chunk_type,
                        },
                    )
                ]
            else:
                # Multiple chunk results
                processed_chunks = [
                    Document(
                        page_content=content,
                        metadata={
                            "source": f"lwc_{chunk_type}_code",
                            "type": "jest_test" if chunk_type == "test" else chunk_type,
                        },
                    )
                    for content in processed_content
                ]

            return processed_chunks

        # Process all chunk types in parallel
        processing_tasks = {
            "test": process_chunk_type("test", chunks.get("test", [])),
            "js": process_chunk_type("js", chunks.get("js", [])),
            "html": process_chunk_type("html", chunks.get("html", [])),
        }

        # Execute processing tasks
        results = await asyncio.gather(
            *processing_tasks.values(), return_exceptions=True
        )

        # Combine results
        for chunk_type, result in zip(processing_tasks.keys(), results):
            if not isinstance(result, Exception):
                jest_test_chunks[chunk_type] = result

        # Apply final metadata processing
        jest_test_chunks = process_document_metadata(jest_test_chunks)

        # Log retrieval summary
        log_state_update(
            "Retrieved Jest Test Chunks",
            {
                "test_chunks": f"Found {len(jest_test_chunks.get('test', []))} test chunks",
                "js_chunks": f"Found {len(jest_test_chunks.get('js', []))} JS chunks",
                "html_chunks": f"Found {len(jest_test_chunks.get('html', []))} HTML chunks",
            },
        )

        # Get performance metrics
        metrics = context_manager.get_metrics()
        serializable_metrics = {
            k: float(v) if isinstance(v, (np.float32, np.float64)) else v
            for k, v in metrics.items()
        }

        # Verify we have test chunks
        if not jest_test_chunks.get("test"):
            log_agent_step("Jest Test Retriever", "No Jest test implementation found")
            return {
                "final_response": "No Jest test implementation found for the requested component.",
                "current_agent": "end",
            }

        return {
            "jest_test_chunks": jest_test_chunks,
            "current_agent": next_agent,
            "processing_metrics": serializable_metrics,
        }

    except Exception as e:
        log_agent_step("Jest Test Retriever", f"Error retrieving test chunks: {str(e)}")
        return {
            "final_response": f"Error retrieving Jest test implementation: {str(e)}",
            "current_agent": "end",
            "error_state": {"message": str(e), "location": "retrieve_jest_test_chunks"},
        }


def check_needs_stubbing(query: str, code_content: Optional[str] = None) -> bool:
    """Helper to check if test needs stubbing support"""
    query_lower = query.lower()

    # Check for standalone stubbing terms
    stub_terms = [
        r"\bstub\b",
        r"\bmock\b",
        r"\bstubbing\b",
        r"\bmocking\b",
        r"\btest stub\b",
        r"\bapex stub",
    ]

    if any(re.search(term, query_lower) for term in stub_terms):
        return True

    # Check code for TestVisible if available
    if code_content:
        if "@TestVisible" in code_content and "private static" in code_content:
            return True

    return False


def get_project_root() -> Path:
    """Get the project root directory"""
    # Start from current file's directory and go up until finding project root
    current_path = Path(__file__).resolve()
    while current_path.parent != current_path:  # Stop at root directory
        # Check for markers of project root (like .git, pyproject.toml, etc)
        if any(
            (current_path / marker).exists()
            for marker in [".git", "pyproject.toml", "setup.py"]
        ):
            return current_path
        current_path = current_path.parent
    return current_path


async def retrieve_apex_test_context(state: AgentState) -> Dict:
    """Optimized retrieval of test patterns with efficient batch processing"""
    log_agent_step("Test Context Retriever", "Retrieving test patterns")

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Finding Test Patterns",
            "details": {
                "description": "Gathering code examples for test implementation",
                "response": "Retrieving relevant test patterns and mocking strategies",
            },
        },
    )

    try:
        # Initialize retrieval components
        factory = CodeRetrieverFactory()
        chunk_manager = ContextualChunkManager()

        # Get queries and code structure
        context_queries = state.get("context_queries", [])
        code_structure = state.get("code_structure", {})
        test_approach = state.get("test_approach", {})

        if not context_queries:
            return {
                "current_agent": "error_handler",
                "error_state": {
                    "message": "No context queries available for retrieval"
                },
            }

        # Define the structure to organize results - added general_patterns for uncategorized chunks
        organized_chunks = {
            "test_structure": [],
            "data_setup": [],
            "mocking": [],
            "stubbing": [],
            "assertions": [],
            "method_specific": [],
            "general_patterns": [],  # New category for uncategorized chunks
        }

        # Perform batch retrieval
        retriever = factory.get_batch_retriever("apex_test_code", state, top_n=3)
        batch_results = await retriever.batch_invoke(context_queries)

        # Log total raw chunks from retrieval
        total_raw_chunks = sum(len(chunks) for chunks in batch_results.values())
        log_agent_step(
            "Diagnostic", f"Total raw chunks before processing: {total_raw_chunks}"
        )

        # Initialize chunk tracking (no deduplication)
        chunks_added = 0

        # Process results by query step - no deduplication, no limits
        for query_info in context_queries:
            step = query_info["step"]
            query = query_info["query"]

            if query in batch_results:
                chunks = batch_results[query]
                log_agent_step(
                    "Diagnostic", f"Step '{step}' has {len(chunks)} raw chunks"
                )

                # Process chunks and assign to appropriate category
                for chunk in chunks:
                    chunks_added += 1

                    # Determine which category this chunk belongs to
                    category = "general_patterns"  # Default to general patterns
                    if "class" in step.lower() or "structure" in step.lower():
                        category = "test_structure"
                    elif "data" in step.lower() or "setup" in step.lower():
                        category = "data_setup"
                    elif "mock" in step.lower():
                        category = "mocking"
                    elif "stub" in step.lower():
                        category = "stubbing"
                    elif "assert" in step.lower():
                        category = "assertions"
                    elif "method" in step.lower() or "functionality" in step.lower():
                        category = "method_specific"

                    # Add metadata
                    chunk.metadata["query_step"] = step
                    chunk.metadata["priority"] = query_info.get("priority", "medium")

                    # Add to organized chunks (no limit)
                    organized_chunks[category].append(chunk)

        # Log processing results
        log_agent_step(
            "Diagnostic",
            f"Processing results: Added {chunks_added} chunks with no deduplication",
        )

        # Log category counts
        category_counts = {
            category: len(chunks) for category, chunks in organized_chunks.items()
        }
        log_agent_step(
            "Diagnostic", f"Category counts after processing: {category_counts}"
        )

        # Apply final metadata processing to all chunks
        all_chunks = []
        for category, chunks in organized_chunks.items():
            all_chunks.extend(chunks)

        all_chunks = process_document_metadata(all_chunks)

        # Extract only page_content for context_chunks (excluding metadata)
        context_chunks = [chunk.page_content for chunk in all_chunks]

        # Log unique file paths from chunk metadata to show context sources
        unique_file_paths = set()
        for chunk in all_chunks:
            if hasattr(chunk, "metadata") and chunk.metadata:
                file_path = (
                    chunk.metadata.get("file_path")
                    or chunk.metadata.get("source")
                    or chunk.metadata.get("filename")
                )
                if file_path:
                    unique_file_paths.add(file_path)

        if unique_file_paths:
            log_agent_step(
                "Context Sources",
                f"Context built from {len(unique_file_paths)} unique files: {sorted(list(unique_file_paths))}",
            )
        else:
            log_agent_step("Context Sources", "No file path metadata found in chunks")

        # Log retrieval statistics - updated to include general_patterns
        log_agent_step(
            "Test Context Retriever",
            f"Retrieved chunks - Total: {len(all_chunks)}, "
            f"Test Structure: {len(organized_chunks['test_structure'])}, "
            f"Data Setup: {len(organized_chunks['data_setup'])}, "
            f"Mocking: {len(organized_chunks['mocking'])}, "
            f"Stubbing: {len(organized_chunks['stubbing'])}, "
            f"Assertions: {len(organized_chunks['assertions'])}, "
            f"Method Specific: {len(organized_chunks['method_specific'])}, "
            f"General Patterns: {len(organized_chunks['general_patterns'])}",
        )

        # Format contexts for different test generation stages
        formatted_contexts = {}

        # Setup context (for test class structure and data setup)
        setup_chunks = (
            organized_chunks["test_structure"] + organized_chunks["data_setup"]
        )
        if setup_chunks:
            setup_context = "\n\n".join(
                f"```apex\n{chunk.page_content}\n```" for chunk in setup_chunks
            )
            formatted_contexts["setup_context"] = setup_context

        # Stubbing context (if needed)
        if organized_chunks["stubbing"] or organized_chunks["mocking"]:
            stub_chunks = organized_chunks["stubbing"] + organized_chunks["mocking"]
            stub_context = "\n\n".join(
                f"```apex\n{chunk.page_content}\n```" for chunk in stub_chunks
            )
            formatted_contexts["stub_context"] = stub_context

        # Methods context (assertions, method-specific patterns, and general patterns)
        method_chunks = (
            organized_chunks["assertions"]
            + organized_chunks["method_specific"]
            + organized_chunks["general_patterns"]
        )
        if method_chunks:
            method_context = "\n\n".join(
                f"```apex\n{chunk.page_content}\n```" for chunk in method_chunks
            )
            formatted_contexts["method_context"] = method_context

        # Determine next agent based on test approach
        next_agent = "apex_test_generator"
        if test_approach.get("staged_generation", False):
            next_agent = "apex_test_planner"

        return {
            "context_chunks": context_chunks,
            "organized_chunks": organized_chunks,
            "formatted_contexts": formatted_contexts,
            "current_agent": next_agent,
        }

    except Exception as e:
        log_agent_step("Test Context Retriever", f"Error retrieving context: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {
                "message": str(e),
                "location": "retrieve_apex_test_context",
            },
        }


async def retrieve_apex_code_by_name(state: AgentState) -> Dict:
    """Retrieve Apex code by class name for test generation or modification"""
    log_agent_step("Apex Code Retriever", "Retrieving apex code by class name")

    try:

        is_test_request = state["analysis"].get("is_test_class", False)
        query = state.get("original_query") or state.get("query", "")

        # Determine next agent based on whether this is a test or modification request
        next_agent = (
            "analyze_test_needs" if is_test_request else "modification_context_analyzer"
        )
        query_code = extract_apex_code(query)

        print(f"Query code: {query_code}")

        if query_code:
            return {
                "current_agent": next_agent,
                "apex_code_for_test": [Document(page_content=query, metadata={})],
            }

        # Check if we already have apex code from other sources
        if state.get("generated_apex_code") or state.get("apex_code_for_test"):
            # Skip retrieval if we already have code
            return {
                "current_agent": next_agent,
                "apex_code_for_test": state.get("generated_apex_code")
                or state.get("apex_code_for_test"),
            }

        # Initialize factory and context manager
        factory = CodeRetrieverFactory()
        context_manager = ContextManager(
            avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
        )

        # Extract class name using structured output
        try:
            messages = [
                SystemMessage(content=APEX_CLASS_PROMPT),
                HumanMessage(content=state["query"]),
            ]
            structured_llm = llm_provider.query_llm.with_structured_output(ApexClassName)
            class_data = await structured_llm.ainvoke(messages)
            extracted_class_name = (
                class_data.class_name if hasattr(class_data, "class_name") else None
            )
            log_agent_step(
                "Apex Code Retriever",
                f"Extracted class name: {extracted_class_name if extracted_class_name else 'None'}",
            )
        except Exception as e:
            log_agent_step(
                "Apex Code Retriever", f"Error extracting class name: {str(e)}"
            )
            extracted_class_name = None

        # Try filtered retrieval first if we have a class name
        chunks = []
        if extracted_class_name:
            filter_config = {"class_name": extracted_class_name}
            filtered_retriever = factory.get_retriever(
                collection_name="apex_code",
                state=state,
                filter_config=filter_config,
            )
            chunks = filtered_retriever.invoke(query)

        # Fall back to regular retrieval if no results
        if not chunks:
            retriever = factory.get_retriever(
                collection_name="apex_code",
                state=state,
            )
            chunks = retriever.invoke(query)

        if not chunks:
            return {
                "current_agent": "error_handler",
                "error_state": {
                    "message": f"No code found after all retrieval attempts",
                    "location": "retrieve_apex_code_by_name",
                },
            }

        # Process metadata before reordering
        chunks = process_document_metadata(chunks)

        # Process chunks
        processed_content = await context_manager.process_large_context(
            "\n".join(chunk.page_content for chunk in chunks),
            max_tokens=2000,
            chunk_size=1000,
        )

        # Create a list of documents from processed content
        if isinstance(processed_content, str):
            processed_chunks = [Document(page_content=processed_content, metadata={})]
        else:
            processed_chunks = [
                Document(page_content=content, metadata={})
                for content in processed_content
            ]

        return {
            "apex_code_for_test": processed_chunks,
            "context_chunks": processed_chunks,
            "current_agent": next_agent,
        }

    except Exception as e:
        log_agent_step("Apex Code Retriever", f"Error: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error retrieving apex code: {str(e)}",
                "location": "retrieve_apex_code_by_name",
            },
        }


async def retrieve_test_code_by_name(state: AgentState) -> Dict:
    """Retrieve Apex test code by class name for modifications with optimized routing"""
    log_agent_step("Test Code Retriever", "Retrieving test code by class name")

    try:
        # Check if we already have test code in state from other sources
        if state.get("generated_test_code"):
            apex_test_doc = Document(
                page_content=state.get("generated_test_code"),
                metadata={"source": "apex_test_code", "type": "apex_test"},
            )
            apex_test_chunks = process_document_metadata(apex_test_doc)
            return {
                "generated_test_code": [apex_test_chunks],
                "current_agent": "analyze_test_needs",
            }

        # Check if there's test code in the query
        query_code = extract_apex_code(state["query"])
        if query_code and is_test_class(query_code):
            return {
                "generated_test_code": [Document(page_content=query_code, metadata={})],
                "current_agent": "analyze_test_needs",
            }

        # Initialize retriever for test code collection
        factory = CodeRetrieverFactory()
        context_manager = ContextManager(
            avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
        )

        # Extract test class name using structured output
        try:
            messages = [
                SystemMessage(content=TEST_CLASS_PROMPT),
                HumanMessage(content=state["query"]),
            ]
            structured_llm = llm_provider.query_llm.with_structured_output(TestClassName)
            class_data = await structured_llm.ainvoke(messages)
            extracted_class_name = (
                class_data.class_name if hasattr(class_data, "class_name") else None
            )
            log_agent_step(
                "Test Code Retriever",
                f"Extracted test class name: {extracted_class_name if extracted_class_name else 'None'}",
            )
        except Exception as e:
            log_agent_step(
                "Test Code Retriever", f"Error extracting test class name: {str(e)}"
            )
            extracted_class_name = None

        # Try filtered retrieval first if we have a class name
        chunks = []
        if extracted_class_name:
            filter_config = {"test_class_name": extracted_class_name}
            filtered_retriever = factory.get_retriever(
                collection_name="apex_test_code",
                state=state,
                filter_config=filter_config,
            )
            chunks = filtered_retriever.invoke(state["query"])

        # Fall back to regular retrieval if no results
        if not chunks:
            retriever = factory.get_retriever(
                collection_name="apex_test_code",
                state=state,
            )
            chunks = retriever.invoke(state["query"])

        if not chunks:
            return {
                "current_agent": "error_handler",
                "error_state": {
                    "message": "No test code found for the given class name",
                    "location": "retrieve_test_code_by_name",
                },
            }

        # Process metadata before processing content
        chunks = process_document_metadata(chunks)

        # Process chunks
        processed_content = await context_manager.process_large_context(
            "\n".join(chunk.page_content for chunk in chunks),
            max_tokens=2000,
            chunk_size=1000,
        )

        # Create a list of documents from processed content
        if isinstance(processed_content, str):
            processed_chunks = [Document(page_content=processed_content, metadata={})]
        else:
            processed_chunks = [
                Document(page_content=content, metadata={})
                for content in processed_content
            ]

        # Ensure metrics are serializable
        metrics = context_manager.get_metrics()
        serializable_metrics = {
            k: float(v) if isinstance(v, (np.float32, np.float64)) else v
            for k, v in metrics.items()
        }

        return {
            "generated_test_code": processed_chunks,
            "context_chunks": processed_chunks,
            "current_agent": "analyze_test_needs",
            "processing_metrics": serializable_metrics,
        }

    except Exception as e:
        log_agent_step("Test Code Retriever", f"Error retrieving test code: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error retrieving test code: {str(e)}",
                "location": "retrieve_test_code_by_name",
            },
        }


def is_test_class(code: str) -> bool:
    """Check if the given code is an Apex test class"""
    # Look for common test indicators
    test_indicators = [
        r"@isTest",
        r"testMethod",
        r"@TestVisible",
        r"Test\s+class",
        r"class\s+\w+Test\b",
        r"class\s+Test\w+\b",
    ]

    for indicator in test_indicators:
        if re.search(indicator, code, re.IGNORECASE):
            return True

    return False


async def retrieve_lwc_code_by_name(state: AgentState) -> Dict:
    """Retrieves LWC code and routes to appropriate analyzer based on operation type"""
    log_agent_step("LWC Code Retriever", "Retrieving LWC code by component name")

    try:
        # Check if we already have LWC code in state
        if state.get("lwc_code"):
            return _determine_lwc_next_agent(state, state["lwc_code"])

        # Check if there's LWC code in the query
        query_code = extract_lwc_code(state["query"])
        if query_code:
            # Convert extracted code to Documents
            lwc_docs = {
                "js": [Document(page_content=query_code.get("js", ""), metadata={})],
                "html": [
                    Document(page_content=query_code.get("html", ""), metadata={})
                ],
                "apex_dependencies": [],
            }
            return _determine_lwc_next_agent(state, process_document_metadata(lwc_docs))

        factory = CodeRetrieverFactory()

        # Extract LWC component name using structured output
        try:
            messages = [
                SystemMessage(content=LWC_COMPONENT_PROMPT),
                HumanMessage(content=state["query"]),
            ]
            structured_llm = llm_provider.query_llm.with_structured_output(LWCComponentName)
            component_data = await structured_llm.ainvoke(messages)
            log_agent_step(
                "LWC Code Retriever",
                f"Extracted component name: {component_data.component_name if component_data.component_name else 'None'}",
            )
        except Exception as e:
            log_agent_step(
                "LWC Code Retriever", f"Error extracting component name: {str(e)}"
            )
            component_data = LWCComponentName(component_name=None)

        # Try filtered retrieval first if we have a component name
        chunks = {}
        component_name = component_data.component_name

        # Retrieve chunks (with or without filter)
        if component_name:
            filter_config = {"lwc_name": component_name}
            filtered_retriever = factory.get_retriever(
                collection_name=["lwc_js_code", "lwc_html_code"],
                state=state,
                filter_config=filter_config,
            )
            chunks = filtered_retriever.invoke(state["query"])
        else:
            # No component name, retrieve without filter
            retriever = factory.get_retriever(
                collection_name=["lwc_js_code", "lwc_html_code"],
                state=state,
            )
            chunks = retriever.invoke(state["query"])

        if not any(chunks.values()):
            return {
                "current_agent": "error_handler",
                "error_state": {
                    "message": "No LWC code found for the given component name",
                    "location": "retrieve_lwc_code_by_name",
                },
            }

        # Process Documents metadata
        processed_chunks = process_document_metadata(chunks)

        # Process Documents with context manager
        context_manager = ContextManager(
            avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
        )

        processed_docs = {"js": [], "html": [], "apex_dependencies": []}

        # For both JS and HTML documents
        for type_key in ["js", "html"]:
            if chunk_list := processed_chunks.get(type_key, []):
                # If component name is available, filter by it
                if component_name:
                    # Filter chunks that match the component name in metadata
                    matching_chunks = [
                        chunk
                        for chunk in chunk_list
                        if (
                            chunk.metadata.get("lwc_name") == component_name
                            or chunk.metadata.get("class_name") == component_name
                        )
                    ]

                    # Use matching chunks if any, otherwise fall back to relevance
                    relevant_chunks = matching_chunks if matching_chunks else chunk_list
                else:
                    # No component name, use all chunks for processing
                    relevant_chunks = chunk_list

                # Process the selected chunks
                content = "\n".join(chunk.page_content for chunk in relevant_chunks)
                processed_content = await context_manager.process_large_context(
                    content, max_tokens=2000, chunk_size=1000
                )

                if isinstance(processed_content, str):
                    processed_docs[type_key] = [
                        Document(
                            page_content=processed_content,
                            metadata={"source": f"lwc_{type_key}_code"},
                        )
                    ]
                else:
                    processed_docs[type_key] = [
                        Document(
                            page_content=content,
                            metadata={"source": f"lwc_{type_key}_code"},
                        )
                        for content in processed_content
                    ]

        # Handle Apex dependencies
        if processed_chunks.get("js"):
            try:
                # Use the filtered JS chunks for apex dependency retrieval
                js_chunks_for_apex = processed_docs["js"]
                apex_chunks = await factory.apex_dependency_retriever.ainvoke(
                    js_chunks_for_apex
                )

                if apex_chunks:
                    # Process metadata for apex chunks - no need to limit if we've already filtered
                    processed_docs["apex_dependencies"] = process_document_metadata(
                        apex_chunks
                    )
            except Exception as e:
                log_agent_step(
                    "Warning", f"Non-critical error retrieving dependencies: {str(e)}"
                )

        # Final metadata processing for all documents
        processed_docs = process_document_metadata(processed_docs)
        return _determine_lwc_next_agent(state, processed_docs)

    except Exception as e:
        log_agent_step("LWC Code Retriever", f"Error: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error retrieving LWC code: {str(e)}",
                "location": "retrieve_lwc_code_by_name",
            },
        }


def _determine_lwc_next_agent(state: AgentState, lwc_code: Dict) -> Dict:
    """Helper function to determine next agent based on operation type"""
    analysis = state["analysis"]
    result = {"lwc_code": lwc_code}

    if analysis.get("is_jest_test") and not analysis["operation_type"] == "modify":
        # Route to Jest test context analyzer
        result["current_agent"] = "jest_test_context_analyzer"
    elif analysis["operation_type"] == "modify" and not analysis.get("is_jest_test"):
        # Route to LWC modification analyzer
        result["current_agent"] = "lwc_mod_analyzer"
    elif analysis.get("is_jest_test") and analysis["operation_type"] == "modify":
        result["current_agent"] = "jest_test_retriever"

    return result


async def retrieve_lwc_modification_context(state: AgentState) -> Dict:
    """Specialized retriever for LWC modification that focuses on retrieving only modification-relevant chunks"""
    log_agent_step(
        "LWC Modification Retriever", "Retrieving modification-specific context"
    )

    try:
        # Initialize required components - SAME AS CREATION FLOW
        factory = CodeRetrieverFactory()
        context_manager = ContextManager(
            avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
        )
        chunk_manager = ContextualChunkManager()

        # Initialize results structure - SAME AS CREATION FLOW
        all_chunks = {
            "primary_chunks": {"js": [], "html": [], "apex_dependencies": []},
            "carbon_patterns": [],
            "related_chunks": {},
        }

        # Get queries from state
        context_queries = state.get("context_queries", [])

        if not context_queries:
            log_agent_step(
                "LWC Modification Retriever", "No context queries found in state"
            )
            return {
                "retrieved_chunks": all_chunks,
                "current_agent": "html_modifier",
            }

        # Group queries by collection - ALIGNED WITH CREATION FLOW
        collection_queries = {}
        carbon_queries = []

        for query_info in context_queries:
            collection = query_info["collection"]
            if "carbon" in query_info.get("step", "").lower():
                carbon_queries.append(query_info)
            else:
                if collection not in collection_queries:
                    collection_queries[collection] = []
                collection_queries[collection].append(query_info)

        # Process each collection's queries in parallel - MATCHING CREATION FLOW
        async def process_collection_queries(
            collection: str, queries: List[Dict]
        ) -> Tuple[str, List[Document]]:
            try:
                # Get batch retriever for collection
                retriever = factory.get_batch_retriever(collection, state)
                batch_results = await retriever.batch_invoke(queries)

                # Process results - SAME PATTERN AS CREATION FLOW
                processed_results = []
                for query_info in queries:
                    query = query_info["query"]
                    if query in batch_results:
                        chunks = batch_results[query]
                        # Add metadata and deduplicate
                        for chunk in chunks:
                            if not chunk_manager.is_duplicate(chunk):
                                # Create new Document with updated metadata
                                try:
                                    metadata = getattr(chunk, "metadata", {}) or {}
                                    chunk.metadata = metadata  # Ensure metadata exists
                                    chunk.metadata.update(
                                        {
                                            "query_step": query_info.get(
                                                "step", "general"
                                            ),
                                            "priority": query_info.get(
                                                "priority", "medium"
                                            ),
                                        }
                                    )
                                    processed_results.append(chunk)
                                except Exception as e:
                                    # If metadata update fails, create a new Document
                                    if hasattr(chunk, "page_content"):
                                        processed_results.append(
                                            Document(
                                                page_content=chunk.page_content,
                                                metadata={
                                                    "query_step": query_info.get(
                                                        "step", "general"
                                                    ),
                                                    "priority": query_info.get(
                                                        "priority", "medium"
                                                    ),
                                                },
                                            )
                                        )
                                    elif isinstance(chunk, str):
                                        processed_results.append(
                                            Document(
                                                page_content=chunk,
                                                metadata={
                                                    "query_step": query_info.get(
                                                        "step", "general"
                                                    ),
                                                    "priority": query_info.get(
                                                        "priority", "medium"
                                                    ),
                                                },
                                            )
                                        )

                return collection, process_document_metadata(processed_results)

            except Exception as e:
                log_agent_step(
                    "Warning", f"Error processing collection {collection}: {str(e)}"
                )
                return collection, []

        # Create tasks for all collections - MATCHING CREATION FLOW
        collection_tasks = []

        # Add main collection tasks
        for collection, queries in collection_queries.items():
            collection_tasks.append(process_collection_queries(collection, queries))

        # Add Carbon pattern task if needed
        if carbon_queries:
            collection_tasks.append(
                process_collection_queries("lwc_html_code", carbon_queries)
            )

        # Log task counts
        log_agent_step(
            "Collection Tasks", f"Created {len(collection_tasks)} collection tasks"
        )

        # Execute all retrievals in parallel - SAME AS CREATION FLOW
        collection_results = await asyncio.gather(*collection_tasks)

        # Log collection results
        for collection, chunks in collection_results:
            log_agent_step(f"{collection} Results", f"Retrieved {len(chunks)} chunks")

        # Process JS chunks first - MATCHING CREATION FLOW PATTERN
        js_chunks = []
        for collection, chunks in collection_results:
            if collection == "lwc_js_code":
                js_chunks.extend(chunks)
                all_chunks["primary_chunks"]["js"] = chunks
            elif collection == "lwc_html_code":
                # Add all HTML chunks to primary chunks first - SAME AS CREATION FLOW
                all_chunks["primary_chunks"]["html"].extend(chunks)

                # Additionally add Carbon-related chunks to carbon_patterns - SAME APPROACH
                carbon_chunks = [
                    chunk
                    for chunk in chunks
                    if any(
                        pattern in chunk.page_content.lower()
                        for pattern in [
                            "c-carbon-",
                            "carbon design",
                            "carbon component",
                        ]
                    )
                ]

                if carbon_chunks:
                    for chunk in carbon_chunks:
                        chunk.metadata["carbon_component"] = True
                    all_chunks["carbon_patterns"].extend(carbon_chunks)
            elif collection == "apex_code":
                all_chunks["primary_chunks"]["apex_dependencies"].extend(chunks)
            else:
                all_chunks["related_chunks"][collection] = chunks

        # Get Apex dependencies for JS chunks - SAME AS CREATION FLOW
        if js_chunks:
            try:
                log_agent_step(
                    "Apex Dependencies", f"Retrieving for {len(js_chunks)} JS chunks"
                )
                apex_dependencies = await factory.apex_dependency_retriever.ainvoke(
                    js_chunks
                )
                if apex_dependencies:
                    # Deduplicate and process metadata
                    unique_deps = [
                        chunk
                        for chunk in apex_dependencies
                        if not chunk_manager.is_duplicate(chunk)
                    ]
                    log_agent_step(
                        "Apex Dependencies",
                        f"Found {len(unique_deps)} unique dependencies",
                    )
                    all_chunks["primary_chunks"]["apex_dependencies"].extend(
                        process_document_metadata(unique_deps)
                    )
            except Exception as e:
                log_agent_step(
                    "Warning", f"Error retrieving Apex dependencies: {str(e)}"
                )

        # Get performance metrics
        metrics = context_manager.get_metrics()
        serializable_metrics = {
            k: float(v) if isinstance(v, (np.float32, np.float64)) else v
            for k, v in metrics.items()
        }

        # Check if we have any valid chunks
        has_chunks = (
            any(all_chunks["primary_chunks"].values())
            or bool(all_chunks["carbon_patterns"])
            or bool(all_chunks["related_chunks"])
        )

        if not has_chunks:
            log_agent_step(
                "LWC Modification Retriever", "No chunks found for modification"
            )
            return {
                "retrieved_chunks": all_chunks,
                "current_agent": "error_handler",
                "error_state": {
                    "message": "No relevant implementation patterns found for the LWC component",
                    "location": "retrieve_lwc_modification_context",
                },
            }

        # Process chunks with context manager - SIMPLIFIED VERSION OF CREATION FLOW
        # We skip this part to avoid introducing potential new issues
        # and because the raw chunks are working fine in the creation flow

        # Process final metadata
        processed_chunks = process_document_metadata(all_chunks)

        # Log actual chunk counts
        actual_counts = {
            "js_chunks": len(processed_chunks["primary_chunks"]["js"]),
            "html_chunks": len(processed_chunks["primary_chunks"]["html"]),
            "carbon_patterns": len(processed_chunks["carbon_patterns"]),
            "apex_dependencies": len(
                processed_chunks["primary_chunks"]["apex_dependencies"]
            ),
            "related_collections": list(processed_chunks["related_chunks"].keys()),
        }

        # Log counts for debugging
        log_agent_step("Final Chunk Counts", str(actual_counts))

        # Log retrieval summary
        log_state_update(
            "Retrieved Modification Chunks",
            {
                "js_chunks": f"Found {actual_counts['js_chunks']} JS chunks",
                "html_chunks": f"Found {actual_counts['html_chunks']} HTML chunks",
                "carbon_patterns": f"Found {actual_counts['carbon_patterns']} Carbon pattern chunks",
                "apex_dependencies": f"Found {actual_counts['apex_dependencies']} Apex dependencies",
                "related_collections": actual_counts["related_collections"],
            },
        )

        return {
            "retrieved_chunks": processed_chunks,
            "current_agent": "html_modifier",
            "processing_metrics": serializable_metrics,
        }

    except Exception as e:
        log_agent_step(
            "LWC Modification Retriever", f"Error in retrieval process: {str(e)}"
        )
        return {
            "retrieved_chunks": {
                "primary_chunks": {"js": [], "html": [], "apex_dependencies": []},
                "carbon_patterns": [],
                "related_chunks": {},
            },
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error retrieving modification context: {str(e)}",
                "location": "retrieve_lwc_modification_context",
            },
        }


def extract_lwc_code(query: str) -> Dict[str, str]:
    """
    Enhanced function to extract LWC code components from the query.
    Detects JavaScript, HTML, and Apex controller code with improved pattern matching
    and better handling of unformatted code snippets.

    Args:
        query: User query text that may contain code

    Returns:
        Dictionary with keys 'js', 'html', and 'apex' containing the respective code
    """
    log_agent_step("Code Extractor", "Analyzing query for code content")

    js_code = ""
    html_code = ""
    apex_code = ""
    result = {}

    # Step 1: Check for code blocks with markdown formatting
    code_block_patterns = {
        "js": [
            r"```javascript\s*(.*?)\s*```",
            r"```js\s*(.*?)\s*```",
            r"```jsx\s*(.*?)\s*```",
            r"```lwc\s*(.*?)\s*```",
        ],
        "html": [
            r"```html\s*(.*?)\s*```",
            r"```template\s*(.*?)\s*```",
            r"```xml\s*(.*?)\s*```",
        ],
        "apex": [
            r"```apex\s*(.*?)\s*```",
            r"```java\s*(.*?)\s*```",
        ],
    }

    # Check for formatted code blocks first
    for code_type, patterns in code_block_patterns.items():
        for pattern in patterns:
            matches = re.findall(pattern, query, re.DOTALL)
            if matches:
                if code_type == "js":
                    js_code = "\n".join(matches)
                    log_agent_step(
                        "Code Extractor", f"Found JS code block: {len(js_code)} chars"
                    )
                elif code_type == "html":
                    html_code = "\n".join(matches)
                    log_agent_step(
                        "Code Extractor",
                        f"Found HTML code block: {len(html_code)} chars",
                    )
                elif code_type == "apex":
                    apex_code = "\n".join(matches)
                    log_agent_step(
                        "Code Extractor",
                        f"Found Apex code block: {len(apex_code)} chars",
                    )
                break

    # Step 2: If no JS code found in marked blocks, check for raw code
    if not js_code:
        # First check if this might be an unformatted JS code snippet
        js_indicators = [
            # Function definitions and calls
            (r"\w+\s*\(\s*[\w\s,]*\)\s*\{", 3),  # Function definition
            (r"function\s+\w+\s*\(", 3),  # Named function
            (r"=>\s*\{", 2),  # Arrow function
            (r"console\.log\(", 2),  # Console logging
            # Variable declarations
            (r"const\s+\w+\s*=", 2),  # Const declaration
            (r"let\s+\w+\s*=", 2),  # Let declaration
            (r"var\s+\w+\s*=", 2),  # Var declaration
            (r"this\.\w+", 1),  # This reference
            # Control structures
            (r"if\s*\(\s*.+?\s*\)\s*\{", 2),  # If statement
            (r"else\s*\{", 1),  # Else statement
            (r"for\s*\(\s*.+?\s*\)\s*\{", 2),  # For loop
            (r"while\s*\(\s*.+?\s*\)\s*\{", 2),  # While loop
            # LWC specific patterns
            (r"@api\s+\w+", 3),  # API decorator
            (r"@track\s+\w+", 3),  # Track decorator
            (r"@wire\s*\(", 3),  # Wire decorator
            (r"import\s+.+?\s+from\s+['\"]lightning/", 3),  # LWC import
        ]

        # Count code indicators and calculate confidence score
        code_score = 0
        for pattern, weight in js_indicators:
            matches = re.findall(pattern, query, re.DOTALL)
            code_score += len(matches) * weight

        # Check for JS syntax elements
        has_curly_braces = "{" in query and "}" in query
        has_semicolons = query.count(";") >= 2
        has_multiple_lines = query.count("\n") >= 2

        # Calculate code-to-text ratio (higher ratio suggests more code content)
        code_chars = sum(len(m) for m in re.findall(r"[{}();=.]", query))
        total_chars = max(1, len(query.strip()))
        code_ratio = code_chars / total_chars

        log_agent_step(
            "Code Extractor",
            f"JS code detection - Score: {code_score}, "
            f"Braces: {has_curly_braces}, "
            f"Semicolons: {has_semicolons}, "
            f"Multiple lines: {has_multiple_lines}, "
            f"Code ratio: {code_ratio:.2f}",
        )

        # Decision logic: If high confidence this is code, extract it
        if (
            (code_score >= 5 and (has_curly_braces or has_semicolons))
            or (code_score >= 3 and has_curly_braces and has_semicolons)
            or (code_ratio > 0.1 and code_score >= 3)
        ):

            # This is likely JavaScript code - clean it up
            js_code = clean_extracted_code(query)
            log_agent_step(
                "Code Extractor", f"Detected raw JS code: {len(js_code)} chars"
            )

    # Step 3: If no HTML code found in blocks, check for raw HTML
    if not html_code:
        # Look for HTML patterns
        html_indicators = [
            r"<template>.*?</template>",
            r"<lightning-[\w-]+[^>]*>.*?</lightning-[\w-]+>",
            r"<div[^>]*>.*?</div>",
        ]

        for pattern in html_indicators:
            matches = re.findall(pattern, query, re.DOTALL)
            if matches:
                html_code = "\n".join(matches)
                log_agent_step(
                    "Code Extractor", f"Found raw HTML: {len(html_code)} chars"
                )
                break

    # Step 4: Look for Apex code if not already found
    if not apex_code:
        # For Apex, we'll rely on the existing extract_apex_code function if available
        try:
            apex_code = extract_apex_code(query)
            if apex_code:
                log_agent_step(
                    "Code Extractor", f"Found Apex code via extract_apex_code"
                )
        except (NameError, Exception):
            # Function not available, use basic detection
            apex_indicators = [
                r"@AuraEnabled",
                r"public\s+(?:with\s+sharing\s+)?class\s+\w+",
                r"public\s+static\s+\w+\s+\w+\s*\(",
            ]

            for pattern in apex_indicators:
                if re.search(pattern, query):
                    apex_code = query  # Consider entire query as Apex
                    log_agent_step(
                        "Code Extractor", f"Found Apex code via basic detection"
                    )
                    break

    # Step 5: Create results dictionary
    if js_code:
        result["js"] = js_code.strip()
    if html_code:
        result["html"] = html_code.strip()
    if (
        apex_code and apex_code != query
    ):  # Avoid setting apex_code if it's just the whole query
        result["apex"] = apex_code.strip()

    log_agent_step("Code Extractor", f"Final extraction results: {list(result.keys())}")
    return result


def clean_extracted_code(text: str) -> str:
    """
    Clean extracted code by removing non-code parts and normalizing formatting.

    Args:
        text: Raw text that may contain code mixed with natural language

    Returns:
        Cleaned code text
    """
    # Split into lines and process
    lines = text.split("\n")
    code_lines = []
    in_code_block = False

    # Common prefixes in user messages that shouldn't be part of code
    non_code_prefixes = [
        "here's the code:",
        "here is the code:",
        "can you fix this code:",
        "this is my code:",
        "please review this:",
        "code:",
    ]

    # Skip initial non-code lines
    start_index = 0
    for i, line in enumerate(lines):
        line_lower = line.lower().strip()
        if any(line_lower.startswith(prefix) for prefix in non_code_prefixes):
            start_index = i + 1
            break

    # Process remaining lines
    for line in lines[start_index:]:
        line = line.rstrip()

        # Skip empty lines at beginning
        if not line.strip() and not code_lines:
            continue

        # Skip lines that look like natural language instructions
        if (
            line.strip()
            and not re.search(r"[{};()=]", line)  # No code symbols
            and len(line.split()) > 7  # More than 7 words
            and not line.strip().startswith("//")
        ):  # Not a comment
            continue

        code_lines.append(line)

    return "\n".join(code_lines)


def extract_apex_code(query: str) -> Optional[str]:
    """
    Extract Apex code from query using multiple strategies.
    If Apex code is detected, returns the entire query.
    Otherwise, returns None.
    """
    # Clean the query first
    cleaned_query = (
        query.replace("```java", "").replace("```apex", "").replace("```", "")
    )

    # Pattern to match Apex method or class
    apex_patterns = [
        # Method pattern (captures full method block)
        r"(public|private|protected|global)(?:\s+static)?(?:\s+\w+(?:<[^>]+>)?)+\s+\w+\s*\([^{]*\)\s*\{[^}]*\}",
        # Class pattern (captures class block)
        r"(public|private|global)\s+(?:with\s+sharing\s+)?(?:without\s+sharing\s+)?class\s+\w+\s*\{[^}]*\}",
        # Inner class or method that might be part of larger code
        r"(public|private|protected|global)(?:\s+static)?(?:\s+\w+(?:<[^>]+>)?)+\s+\w+\s*\([^{]*\)\s*\{(?:[^{}]|\{[^{}]*\})*\}",
        # SOQL query pattern
        r"\[\s*SELECT\s+.+?\s+FROM\s+\w+.*?\]",
        # Variable declaration pattern
        r"(List|Map|Set|String|Integer|Boolean|Decimal|Date|DateTime|Id|SObject)<?\w*>?\s+\w+\s*=",
        # For loop pattern
        r"for\s*\(\s*(Integer|String|Id|\w+)\s+\w+\s*:\s*.+?\)\s*\{",
        # If statement pattern
        r"if\s*\(\s*.+?\s*\)\s*\{",
    ]

    # Check for code presence
    for pattern in apex_patterns:
        if re.search(pattern, cleaned_query, re.DOTALL | re.IGNORECASE):
            return query  # Return the entire query if code is detected

    # Check for common markers that indicate code presence
    markers = [
        "here's the code:",
        "here is the code:",
        "this code:",
        "this method:",
        "write test for",
        "write tests for",
        "write an apex test for",
        "this piece of apex code",
    ]

    lower_query = query.lower()
    for marker in markers:
        if marker in lower_query:
            # Get text after marker
            code_part = query[lower_query.index(marker) + len(marker) :].strip()
            # Check if there's potential code after the marker
            for pattern in apex_patterns:
                if re.search(pattern, code_part, re.DOTALL | re.IGNORECASE):
                    return query  # Return the entire query

    # Check for multiple lines with semicolons (common in Apex code)
    if cleaned_query.count(";") > 3 and "\n" in cleaned_query:
        return query

    # Check for system.debug statements
    if re.search(r"system\.debug\s*\(", cleaned_query, re.IGNORECASE):
        return query

    # Check for Database operations
    if re.search(
        r"Database\.(insert|update|delete|upsert)", cleaned_query, re.IGNORECASE
    ):
        return query

    return None  # No code detected


def extract_jest_test_code(query: str) -> Dict[str, str]:
    """
    Extract Jest test code from the query if present.
    Specifically looks for Jest test patterns in JavaScript code blocks.
    """
    test_code = ""
    component_code = ""

    # Look for JavaScript/Jest code blocks
    code_patterns = [
        r"```javascript\s*(.*?)\s*```",
        r"```js\s*(.*?)\s*```",
        r"```jest\s*(.*?)\s*```",
        r"```test\s*(.*?)\s*```",
    ]

    for pattern in code_patterns:
        matches = re.findall(pattern, query, re.DOTALL)
        if matches:
            code = "\n".join(matches)

            # Check if this is Jest test code
            jest_indicators = [
                "describe(",
                "it(",
                "test(",
                "expect(",
                "beforeEach(",
                "afterEach(",
                "jest.fn(",
                "jest.mock(",
                "jest.spyOn(",
            ]

            if any(indicator in code for indicator in jest_indicators):
                test_code = code
            else:
                # This might be component code
                component_code = code

    # If no test code found in code blocks, try to find code in the text body
    if not test_code:
        # More aggressive pattern to find Jest test code not in code blocks
        for indicator in ["describe(", "it(", "test("]:
            if indicator in query:
                # Extract code from this point to the end of the query
                start_idx = query.find(indicator)
                potential_code = query[start_idx:]
                # Clean it up - remove non-code parts
                lines = potential_code.split("\n")
                code_lines = []
                for line in lines:
                    if any(i in line for i in jest_indicators):
                        code_lines.append(line)
                if code_lines:
                    test_code = "\n".join(code_lines)
                    break

    if not test_code and not component_code:
        return {}

    return {"test": test_code, "component": component_code}


async def retrieve_modification_context(
    state: AgentState,
) -> Command[Literal["apex_code_modifier"]]:
    """Specialized retriever for Apex modifications that focuses on retrieving relevant patterns"""
    log_agent_step("Modification Retriever", "Retrieving modification patterns")

    try:
        # Initialize managers
        context_manager = ContextManager(
            avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
        )
        chunk_manager = ContextualChunkManager()
        factory = CodeRetrieverFactory()

        # Initialize results structure
        all_chunks = {
            "existing_code": [],
            "modification_patterns": {},
            "related_patterns": {},
        }

        # Get existing code
        code_to_modify = state.get("apex_code_for_test") or state.get(
            "generated_apex_code"
        )
        if code_to_modify:
            if isinstance(code_to_modify, list):
                all_chunks["existing_code"] = process_document_metadata(code_to_modify)
            else:
                all_chunks["existing_code"] = [
                    Document(
                        page_content=str(code_to_modify),
                        metadata={"type": "existing_code"},
                    )
                ]

        # Get queries from state
        context_queries = state.get("context_queries", [])

        if not context_queries:
            return Command(
                update={
                    "retrieved_chunks": all_chunks,
                },
                goto="apex_code_modifier",
            )

        # Group queries by step
        step_queries = {}
        for query_info in context_queries:
            step = query_info["step"]
            if step not in step_queries:
                step_queries[step] = []
            step_queries[step].append(query_info)

        # Process each step's queries in parallel
        async def process_step_queries(
            step: str, queries: List[Dict]
        ) -> Tuple[str, List[Document]]:
            try:
                # Get batch retriever for collection
                retriever = factory.get_batch_retriever(queries[0]["collection"], state)
                batch_results = await retriever.batch_invoke(queries)

                # Process results
                processed_chunks = []
                for query_info in queries:
                    query = query_info["query"]
                    if query in batch_results:
                        chunks = batch_results[query]
                        # Add metadata and deduplicate
                        for chunk in chunks:
                            if not chunk_manager.is_duplicate(chunk):
                                chunk.metadata.update(
                                    {
                                        "query_step": step,
                                        "priority": query_info.get(
                                            "priority", "medium"
                                        ),
                                        "collection": query_info["collection"],
                                    }
                                )
                                processed_chunks.append(chunk)

                return step, process_document_metadata(processed_chunks)

            except Exception as e:
                log_agent_step("Warning", f"Error processing step {step}: {str(e)}")
                return step, []

        # Execute all step retrievals in parallel
        step_tasks = [
            process_step_queries(step, queries)
            for step, queries in step_queries.items()
        ]

        step_results = await asyncio.gather(*step_tasks)

        # Process results
        for step, chunks in step_results:
            if chunks:
                priority = max(
                    (chunk.metadata.get("priority", "medium") for chunk in chunks),
                    key=lambda p: {"high": 3, "medium": 2, "low": 1}.get(p, 0),
                )

                target_dict = (
                    all_chunks["modification_patterns"]
                    if priority == "high"
                    else all_chunks["related_patterns"]
                )

                target_dict[step] = chunks

        # Get performance metrics
        metrics = context_manager.get_metrics()
        serializable_metrics = {
            k: float(v) if isinstance(v, (np.float32, np.float64)) else v
            for k, v in metrics.items()
        }

        return Command(
            update={
                "retrieved_chunks": all_chunks,
            },
            goto="apex_code_modifier",
        )

    except Exception as e:
        log_agent_step("Modification Retriever", f"Error in retrieval: {str(e)}")
        return Command(
            update={
                "retrieved_chunks": all_chunks,
                "error_state": {
                    "message": f"Error retrieving modification patterns: {str(e)}",
                    "location": "retrieve_modification_context",
                },
            },
            goto="error_handler",
        )


async def retrieve_apex_test_modification_context(state: AgentState) -> Dict:
    """Specialized retriever for Apex test modification that focuses on retrieving relevant test patterns"""
    log_agent_step(
        "Test Modification Context Retriever", "Retrieving test modification patterns"
    )

    try:
        # Initialize managers
        context_manager = ContextManager(
            avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
        )
        chunk_manager = ContextualChunkManager()
        factory = CodeRetrieverFactory()

        # Initialize all_chunks list
        all_chunks = []

        # Get analysis results
        context_queries = state.get("context_queries", [])
        if not context_queries:
            return {
                "current_agent": "error_handler",
                "error_state": {
                    "message": "No context queries available for retrieval"
                },
            }

        # Get test code to modify
        test_code = state.get("generated_test_code", "")
        if isinstance(test_code, list):
            test_code_content = "\n".join(
                doc.page_content if hasattr(doc, "page_content") else str(doc)
                for doc in test_code
            )
        else:
            test_code_content = str(test_code)

        # Initialize test pattern retriever
        test_retriever = factory.get_apex_test_retriever(state=state)

        # Get all retrieved chunks with parallel processing
        start_time = time.time()
        retrieved_chunks = await test_retriever.batch_invoke(context_queries)
        end_time = time.time()

        # Process retrieved chunks with deduplication
        for query_result in retrieved_chunks.values():
            # Handle test patterns
            if "test_patterns" in query_result:
                patterns = process_document_metadata(query_result["test_patterns"])
                for chunk in patterns:
                    if not chunk_manager.is_duplicate(chunk):
                        all_chunks.append(chunk)

            # Handle implementations
            if "implementations" in query_result:
                impls = process_document_metadata(query_result["implementations"])
                for chunk in impls:
                    if not chunk_manager.is_duplicate(chunk):
                        all_chunks.append(chunk)

        # Process all chunks through context manager
        processed_context = await context_manager.process_large_context(
            "\n".join(chunk.page_content for chunk in all_chunks),
            max_tokens=2000,
            chunk_size=1000,
        )

        # Format context with clear code blocks
        formatted_context = ""
        if isinstance(processed_context, str):
            formatted_context = f"```apex\n{processed_context}\n```"
        else:
            formatted_context = "\n".join(
                f"```apex\n{chunk}\n```" for chunk in processed_context
            )

        # Log metrics
        log_state_update(
            "Test Modification Context Retrieval",
            {
                "total_chunks": len(all_chunks),
                "retrieval_time": end_time - start_time,
            },
        )

        # Return all needed data
        return {
            "context_chunks": all_chunks,
            "context": formatted_context,
            "current_agent": "apex_test_modifier",
        }

    except Exception as e:
        log_agent_step(
            "Test Modification Context Retriever", f"Error retrieving context: {str(e)}"
        )
        return {
            "current_agent": "error_handler",
            "error_state": {
                "message": str(e),
                "location": "retrieve_apex_test_modification_context",
            },
        }
