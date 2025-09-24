from typing import Dict, List
import asyncio
import re
import sys
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from flashrank import Ranker
from langchain.retrievers import ContextualCompressionRetriever

from src.core.context_manager import ContextManager
from src.utils.logging import log_agent_step, log_state_update
from src.utils.code_utils import clean_code_chunk
from src.retrievers.multi_collection import MultiCollectionRetriever
from src.retrievers.factory import CodeRetrieverFactory
from src.core.types import AgentState
from src.utils.code_utils import process_document_metadata
from langchain_core.runnables import RunnableConfig
from langchain_core.callbacks.manager import adispatch_custom_event
from src.agents.continuation_handler import get_continuation_prompt
from src.agents.research_agent import generate_comprehensive_prompt

from src.core.llm import LLMProvider

llm_provider = LLMProvider()
llm = llm_provider.llm
query_llm = llm_provider.query_llm
stream_llm = llm_provider.stream_llm
embeddings = llm_provider.embeddings
gen_llm = llm_provider.gen_llm

context_manager = ContextManager(
    avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
)

# Collection context mapping at module level
COLLECTION_CONTEXT = {
    "apex": {
        "collections": ["apex_code", "apex_test_code"],
        "keywords": [
            "class",
            "trigger",
            "apex",
            "test class",
            "handler",
            "service",
            "database",
            "trigger",
            "batch",
            "api",
        ],
    },
    "lwc": {
        "collections": ["lwc_js_code", "lwc_html_code", "lwc_test_code"],
        "keywords": [
            "lwc",
            "component",
            "lightning",
            "template",
            "javascript",
            "display",
            "screen",
            "ui",
            "interface",
            "lwc test",
            "jest",
            "carbon",
        ],
    },
}


def _identify_collections(query: str, conversation_history: List = None) -> List[str]:
    """Identify required collections based on query and conversation context"""
    query_lower = query.lower()
    needed_collections = set()

    # Check current query against context patterns
    for context_type, info in COLLECTION_CONTEXT.items():
        if any(keyword in query_lower for keyword in info["keywords"]):
            needed_collections.update(info["collections"])

    # Check recent conversation history if available
    if conversation_history:
        recent_messages = conversation_history[-4:]  # Last 3 exchanges
        for msg in recent_messages:
            if isinstance(msg, (HumanMessage, AIMessage)):
                msg_text = msg.content.lower()
                for context_type, info in COLLECTION_CONTEXT.items():
                    if any(keyword in msg_text for keyword in info["keywords"]):
                        needed_collections.update(info["collections"])

    # Default to apex_code if no context found
    if not needed_collections:
        needed_collections.add("apex_code")

    return list(needed_collections)


def _prepare_conversation_context(messages: List) -> str:
    """Format conversation history for context"""
    if not messages:
        return "No previous conversation"

    conversation_context = []
    recent_messages = messages[-4:]  # Last 3 exchanges

    for msg in recent_messages:
        if isinstance(msg, HumanMessage):
            conversation_context.append(f"Human: {msg.content}")
        elif isinstance(msg, AIMessage):
            conversation_context.append(f"Assistant: {msg.content}")

    return "\n".join(conversation_context)


async def process_general_query(state: Dict, config=RunnableConfig) -> Dict:
    """Process general code queries with improved context awareness, continuation support, and error fallback handling"""
    try:
        # Check if this is an error fallback case
        error_context = state.get("error_context", {})
        is_error_fallback = error_context.get("is_error_fallback", False)

        # Check if this is a continuation
        is_continuation = bool(state.get("continuation_context"))
        original_query = state["query"] or state.get("original_query")

        # Dispatch progress event
        progress_message = (
            "Processing Error Fallback Query"
            if is_error_fallback
            else "Processing General Query"
        )
        await adispatch_custom_event(
            "agent_progress",
            {
                "chunk": progress_message,
                "details": {
                    "description": "Analyzing and processing your code question"
                    + (" using fallback approach" if is_error_fallback else ""),
                    "response": "Searching across multiple code collections for relevant information",
                },
            },
            config=config,
        )

        # Initialize components
        context_manager = ContextManager(
            avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
        )

        chunks = {}
        collections = []

        if not is_continuation:
            factory = CodeRetrieverFactory()
            retriever = MultiCollectionRetriever(factory)

            # Get query and conversation history
            query = state.get("enhanced_query", state["query"])
            conversation_history = state.get("messages", [])

            # Identify required collections using query and conversation context
            collections = _identify_collections(query, conversation_history)

            # Get chunks only from relevant collections
            chunks = await retriever.retrieve(
                query,
                context_manager=context_manager,
                collections=collections,
            )

        # Build context section
        query_context = ""

        # Add error fallback context if applicable
        if is_error_fallback:
            fallback_message = error_context.get("fallback_message", "")
            original_error_location = error_context.get("original_error_location", "")
            query_context += f"\nFallback Processing Context:\n{fallback_message}\n"
            query_context += f"Previous error occurred in: {original_error_location}\n"

        # Add code context from chunks
        if not is_continuation and chunks:
            for collection, collection_chunks in chunks.items():
                if collection_chunks:
                    # Sort chunks by relevance if score available
                    sorted_chunks = sorted(
                        collection_chunks,
                        key=lambda x: float(x.metadata.get("relevance_score", 0)),
                        reverse=True,
                    )
                    # Only use top 2 most relevant chunks per collection
                    for chunk in sorted_chunks[:2]:
                        clean_content = clean_code_chunk(chunk.page_content)
                        lang = "apex" if "apex" in collection else "javascript"
                        query_context += (
                            f"\n{collection.upper()} Example\n"
                            f"File: {chunk.metadata.get('file_name', 'Unknown')}\n"
                            f"```{lang}\n{clean_content}\n```\n"
                        )

        # Add continuation context if present
        if is_continuation and state.get("continuation_context"):
            query_context += "\nPrevious Incomplete Response:\n"
            query_context += f"{state['continuation_context']}\n"

        # Add conversation context
        conversation_text = _prepare_conversation_context(state.get("messages", []))
        query_context += f"\nConversation History:\n{conversation_text}\n"

        implementation_guide = await generate_comprehensive_prompt(
            state, chunks, conversation_text, config
        )

        # Create the system prompt with error fallback handling
        base_system_prompt = (
            "You are Granite, developed by IBM. "
            "You are an experienced Salesforce developer who helps others understand and work with code. "
        )

        # Add error fallback specific instructions
        if is_error_fallback:
            base_system_prompt += (
                "IMPORTANT: You are processing this query as a fallback after a previous error occurred. "
                "Focus on providing a helpful, comprehensive response using the available context. "
                "Be extra careful to provide accurate information and acknowledge any limitations. "
            )

        system_prompt = base_system_prompt + (
            "IMPLEMENTATION GUIDE ANALYSIS:"
            "- Carefully review the implementation guide to understand the overall approach and architectural patterns"
            "- Use the implementation guide to inform your design decisions and code structure"
            "- Follow the suggested patterns and methodologies outlined in the implementation guide"
            "- Ensure your code aligns with the best practices and standards set forth in the guide"
            "ATTACHED CODE ANALYSIS:"
            "- Carefully analyze all attached code files to understand structure, patterns, and implementation details"
            "- Identify key components, classes, methods, and their relationships within the codebase"
            "- Note coding patterns, architectural approaches, and best practices being used"
            "- Pay attention to Salesforce-specific conventions and platform functionality usage"
            "RESPONSE APPROACH:"
            "- Address the specific query directly with practical, relevant information"
            "- Provide concise explanations that a fellow developer would appreciate"
            "- Use code examples sparingly - only when they directly illustrate your explanation"
            "- Highlight practical insights that demonstrate real-world understanding"
            "- Reference specific sections of attached code when relevant to your explanation"
            "- Maintain a conversational, colleague-to-colleague tone throughout"
            "Think of yourself as a helpful, knowledgeable colleague who explains things clearly. Be friendly and approachable, while maintaining "
            "technical accuracy. Share practical insights and use code examples to demonstrate concepts when needed, but never be overly verbose. "
            "Focus on providing the exact information needed to help the developer understand and solve their problem."
        )

        # Add continuation-specific instructions if needed
        if is_continuation:
            system_prompt += (
                "\n"
                + get_continuation_prompt("general")
                + "\nEnsure your response continues seamlessly from where you left off, "
                "maintaining the same level of technical accuracy and friendly tone. "
                "Continue providing practical insights and code examples as relevant."
            )

        # Format the final prompt similar to other functions
        formatted_prompt = f"""System: {system_prompt}

Available Context: {query_context}

Question: {original_query if is_continuation else state.get("enhanced_query", state["query"])}

Answer:"""

        # Create message for LLM
        messages = [HumanMessage(content=formatted_prompt)]

        # Get response
        response = await llm_provider.stream_llm.ainvoke(messages, config=config)

        # For continuation, we might want to append the new content
        final_content = response.content
        if is_continuation and state.get("final_response"):
            existing_content = state["final_response"]
            if final_content.startswith(existing_content):
                final_content = (
                    existing_content + final_content[len(existing_content) :]
                )
            else:
                final_content = existing_content + "\n" + final_content

        # Store context for follow-ups only for fresh queries
        if not is_continuation:
            state["collection_results"] = collections
            state["last_query_collections"] = collections

        # Get performance metrics
        metrics = context_manager.get_metrics()

        # Prepare result with error fallback tracking
        result = {
            "messages": final_content,
            "current_agent": "end",
            "processing_metrics": metrics,
            "collections_used": (
                collections
                if not is_continuation
                else state.get("last_query_collections", [])
            ),
        }

        # If this was an error fallback, preserve the error handler count
        if is_error_fallback:
            result["error_handler_count"] = error_context.get("error_handler_count", 0)
            result["fallback_processed"] = True

        return result

    except Exception as e:
        # If general query processor fails and we're already in fallback mode, end to prevent loops
        if state.get("error_context", {}).get("is_error_fallback", False):
            log_agent_step(
                "General Query Processor",
                "Fallback processing failed, ending to prevent loop",
            )
            return {
                "messages": "I'm sorry, but I'm having trouble processing your request. Please try rephrasing your question or breaking it down into smaller parts.",
                "current_agent": "end",
                "fallback_failed": True,
            }

        return {
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error processing general query: {str(e)}",
                "location": "process_general_query",
            },
        }
