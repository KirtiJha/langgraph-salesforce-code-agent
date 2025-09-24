# __import__("pysqlite3")
# import sys

# sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")

import nltk
from typing import Dict, Optional, Any
from langchain_core.documents import Document
import numpy as np
import asyncio
import time
import os
import uuid
import pprint
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.checkpoint.memory import MemorySaver
from src.core.graph import create_graph
from src.core.context_manager import ContextManager
from src.core.types import AgentState
from src.utils.logging import log_agent_step
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from src.retrievers.milvus_manager import MilvusConnectionManager

# Download required NLTK data
try:
    nltk.download("punkt_tab")
except Exception as e:
    print(f"Warning: Failed to download NLTK data: {e}")


def create_default_analysis():
    """Create default analysis state structure"""
    return {
        "is_lwc": False,
        "is_apex": False,
        "is_test_class": False,
        "is_jest_test": False,
        "operation_type": None,
        "collection_name": None,
        "modification_context": {
            "refers_to_previous_code": False,
            "target_code_type": None,  # can be "main", "test", or "both"
        },
    }


def process_document_metadata(doc: Document) -> Document:
    """Process document metadata to ensure all values are serializable"""
    processed_metadata = {}
    for key, value in doc.metadata.items():
        if isinstance(value, np.float32):
            processed_metadata[key] = float(value)
        elif isinstance(value, np.integer):
            processed_metadata[key] = int(value)
        elif isinstance(value, np.ndarray):
            processed_metadata[key] = value.tolist()
        else:
            processed_metadata[key] = value
    doc.metadata = processed_metadata
    return doc


class SalesforceRAGAssistant:
    def __init__(self):
        """Initialize the assistant"""
        self.graph = None
        self.context_manager = ContextManager(
            avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
        )
        self._current_analysis = create_default_analysis()
        self._thread_map = {}
        self.milvus_manager = None  # Add this line
        print("🚀 Initializing Salesforce RAG Assistant...")

    def get_thread_id(self, user_name: str, session_id: str) -> str:
        """Get or create thread ID for user session"""
        thread_id = f"{user_name}_{session_id}"
        if thread_id not in self._thread_map:
            self._thread_map[thread_id] = True
        return thread_id

    def clean_state_for_serialization(self, state: Dict) -> Dict:
        """Clean state dictionary to ensure all values are serializable"""

        def clean_value(v):
            if isinstance(v, Document):
                return process_document_metadata(v)
            elif isinstance(v, list):
                return [clean_value(item) for item in v]
            elif isinstance(v, dict):
                return {k: clean_value(val) for k, val in v.items()}
            elif isinstance(v, np.float32):
                return float(v)
            elif isinstance(v, np.integer):
                return int(v)
            elif isinstance(v, np.ndarray):
                return v.tolist()
            return v

        return {k: clean_value(v) for k, v in state.items()}

    async def initialize(self):
        """Initialize the assistant and establish all required connections"""
        try:
            # Initialize Milvus connections first
            print("Initializing Milvus connections...")
            try:
                self.milvus_manager = (
                    await MilvusConnectionManager.initialize_connections()
                )
                print("✅ Milvus connections initialized successfully")
            except Exception as e:
                print(f"❌ Error initializing Milvus connections: {str(e)}")
                raise

            # Then create the graph
            self.graph = await create_graph()
            print("✅ Graph workflow created successfully")
            print("=" * 50)
            return self

        except Exception as e:
            print(f"❌ Error initializing assistant: {str(e)}")
            raise

    async def stream_response(
        self, query: str, thread_id: str, selected_model: str = None
    ):
        """Stream the RAG workflow response"""
        print("\n📝 New Streaming Query Received:", query)
        if selected_model:
            print(f"📋 Selected Model: {selected_model}")
        print("=" * 50)

        try:
            # Set the selected model if provided
            if selected_model:
                from src.core.llm import LLMProvider

                llm_provider = LLMProvider()
                llm_provider.set_model(selected_model)
                print(f"✅ LLM model set to: {selected_model}")

            print("\n1️⃣ Getting existing state...")
            config = {"configurable": {"thread_id": thread_id}}
            current_state = self.graph.get_state(config)

            # Preserve existing state values
            existing_messages = []
            existing_generated_code = None
            existing_generated_test_code = None
            existing_generated_lwc_code = None
            existing_generated_lwc_test_code = None
            existing_original_query = None
            existing_chunk_cache = {"data": {}, "last_accessed": {}}
            existing_cache_stats = {"hits": 0, "misses": 0}

            if current_state and hasattr(current_state, "values"):
                print(f"Has existing values: {list(current_state.values.keys())}")
                existing_messages = current_state.values.get("messages", [])
                existing_generated_code = current_state.values.get(
                    "generated_apex_code"
                )
                existing_generated_test_code = current_state.values.get(
                    "generated_apex_test_code"
                )
                existing_generated_lwc_code = current_state.values.get("lwc_code")
                existing_generated_lwc_test_code = current_state.values.get(
                    "generated_lwc_test_code"
                )
                existing_original_query = current_state.values.get("original_query")
                existing_chunk_cache = current_state.values.get(
                    "chunk_cache", {"data": {}, "last_accessed": {}}
                )
                existing_cache_stats = current_state.values.get(
                    "cache_stats", {"hits": 0, "misses": 0}
                )

            # Initialize state with preserved values
            state = AgentState(
                messages=existing_messages,
                query=query,
                original_query=existing_original_query,
                analysis=self._current_analysis.copy(),
                chat_analysis=None,
                retrieved_chunks=None,
                current_agent="router",
                is_reset=False,
                final_response=None,
                context_queries=None,
                context_chunks=None,
                query_type=None,
                collection_results={},
                search_metadata={},
                lwc_code=existing_generated_lwc_code,
                generated_lwc_test_code=existing_generated_lwc_test_code,
                generated_apex_code=existing_generated_code,
                generated_apex_test_code=existing_generated_test_code,
                apex_code_for_test=None,
                jest_test_chunks=None,
                jest_test_context=None,
                test_context_chunks=None,
                processing_metrics={
                    "start_time": time.time(),
                    "cache_hits": 0,
                    "cache_misses": 0,
                    "parallel_operations": 0,
                },
                async_status={"retry_count": 0, "max_retries": 3, "last_error": None},
                error_state=None,
                is_followup=False,
                step_chunks=None,
                supervisor_active=False,
                supervisor_stages=None,
                current_stage_index=None,
                total_stages=None,
                stage_results=None,
                stage_query=None,
                supervisor_completed=False,
                followup_component_name=None,
                previous_analysis=self._current_analysis.copy(),
                chunk_cache=existing_chunk_cache,
                cache_stats=existing_cache_stats,
                is_fallback_attempt=False,
                original_error=None,
                continuation_context=None,
                continuation_type=None,
                modified_html=None,
                modified_js=None,
                modified_apex=None,
                generated_html=None,
                generated_js=None,
                generated_apex=None,
                query_steps=None,
                is_modification=False,
                mocking_needs=None,
                primary_chunks=None,
                related_chunks=None,
                context=None,
                test_implementation_plan=None,
                total_method_batches=None,
                current_batch_index=None,
                generated_setup=None,
                generated_stubs=None,
                generated_methods=None,
                generated_test_code=None,
                code_analysis=None,
                setup_metrics=None,
                stub_metrics=None,
                test_method_metrics=None,
                validation_results=None,
                final_test_code=None,
                component_structure=None,
                partial_test_code=None,
                continuation_count=None,
                validation_result=None,
                original_analysis=None,
                query_context=None,
                response=None,
                test_request_type=None,
                methods_to_test=None,
                explicitly_needs_mocking=None,
                needs_stubbing=None,
                code_structure=None,
                test_approach=None,
                test_plan=None,
                test_method_batches=None,
                formatted_contexts=None,
                organized_chunks=None,
                implementation_guide=None,
                error_handler_count=0,
            )

            try:
                print("Starting stream processing...")

                STREAMING_NODES = {
                    "error_handler",
                    "chat_handler",
                    "general_query_processor",
                    "explainer",
                    "apex_generator",
                    "apex_test_generator",
                    "lwc_generator",
                    "lwc_modifier",
                    "jest_test_generator",
                    "jest_test_explainer",
                    "jest_test_generator_direct",
                    "html_modifier",
                    "js_modifier",
                    "apex_modifier",
                    "lwc_html_generator",
                    "lwc_js_generator",
                    "lwc_apex_generator",
                    "evaluator",
                    # "apex_test_planner",
                    # "test_setup_generator",
                    # "test_stub_generator",
                    "apex_code_modifier",
                    # "test_method_generator",
                    "jest_test_modifier",
                    "apex_test_modifier",
                    "incomplete_query_handler",
                    "generate_method_test",
                    "finalize_apex_test_code",
                }
                # accumulated_response = ""
                async for event in self.graph.astream_events(
                    state, version="v2", config=config
                ):
                    # Stream content if it's from an allowed node
                    if (
                        event["event"] == "on_custom_event"
                        and event["name"] == "agent_progress"
                    ):
                        data = event["data"]
                        progress_message = data["chunk"]
                        print(f"Progress event: {progress_message}")

                        # Create the yield object with required structure
                        progress_data = {
                            "content": progress_message,
                            "type": "progress",
                            "done": False,
                        }

                        # Add details object if it exists in the custom event data
                        if "details" in data:
                            progress_data["details"] = data["details"]
                        # If no details but we have a response, create the details object
                        elif "response" in data:
                            progress_data["details"] = {
                                "description": data.get("description", "Step Details"),
                                "response": data["response"],
                            }

                        yield progress_data

                    elif (
                        event["event"] == "on_custom_event"
                        and event["name"] == "apex_test_code"
                    ):
                        data = event["data"]
                        apex_test_code = data["chunk"]
                        print(f"Progress event: {apex_test_code}")

                        # Create the yield object with required structure
                        code_data = {
                            "content": apex_test_code,
                            "type": "code",
                            "done": False,
                        }

                        # Add details object if it exists in the custom event data
                        if "details" in data:
                            code_data["details"] = data["details"]
                        # If no details but we have a response, create the details object
                        elif "response" in data:
                            code_data["details"] = {
                                "description": data.get("description", "Step Details"),
                                "response": data["response"],
                            }

                        yield code_data
                    elif event["event"] == "on_chat_model_stream":
                        current_node = event.get("metadata", {}).get("langgraph_node")
                        if current_node in STREAMING_NODES:
                            data = event["data"]
                            chunk = data["chunk"]
                            if chunk.content:
                                yield {
                                    "content": chunk.content,
                                    "type": "content",
                                    "done": False,
                                }

                        # Handle tool calls
                        # if chunk.additional_kwargs.get("tool_calls"):
                        #     tool_call = chunk.additional_kwargs["tool_calls"][0]
                        #     if (
                        #         "function" in tool_call
                        #         and "arguments" in tool_call["function"]
                        #     ):
                        #         arguments = tool_call["function"]["arguments"]
                        #         if arguments:
                        #             yield {"content": arguments, "done": False}

                final_state = self.graph.get_state(config)
                print("Updating analysis in state...")
                analysis = final_state.values.get("analysis")
                self._current_analysis = analysis
                self.graph.update_state(config, {"analysis": analysis})
                self.graph.update_state(
                    config,
                    {"previous_analysis": self._current_analysis.copy()},
                )
                print("✅ Successfully updated analysis")

                print("Updating generated apex code in state...")
                generated_apex_code = str(final_state.values.get("generated_apex_code"))
                self.graph.update_state(
                    config, {"generated_apex_code": generated_apex_code}
                )
                print("✅ Successfully updated generated_apex_code")

                print("Updating generated apex test code in state...")
                generated_apex_test_code = str(
                    final_state.values.get("generated_apex_test_code")
                )
                self.graph.update_state(
                    config,
                    {"generated_apex_test_code": generated_apex_test_code},
                )
                print("✅ Successfully updated generated_apex_test_code")

                # print("Updating final_response in state...")
                # final_response = str(final_state.values.get("final_response"))
                # self.graph.update_state(config, {"messages": final_response})
                # print("✅ Successfully updated final_response")

                print("Stream processing completed")
                yield {"content": "", "type": "content", "done": True}

            except Exception as e:
                print(f"Error in streaming loop: {str(e)}")
                error_msg = f"Error in streaming: {str(e)}"
                print(f"\n❌ {error_msg}")
                yield {"content": error_msg, "done": True}

        except Exception as e:
            print(f"Critical error in workflow: {str(e)}")
            error_msg = f"Critical error in workflow: {str(e)}"
            print(f"\n❌ {error_msg}")
            yield {"content": error_msg, "done": True}

    async def execute_with_timeout(self, state: AgentState, config: dict):
        """Execute graph with timeout and detailed logging"""
        try:
            print("\n⚙️ Executing graph with timeout...")

            result = await asyncio.wait_for(
                self.graph.ainvoke(state, config),
                timeout=300,
            )

            if isinstance(result, dict):
                # Clean the result before processing
                cleaned_result = self.clean_state_for_serialization(result)

                for key, value in cleaned_result.items():

                    try:
                        print("\nAttempting to update state:")
                        # First update analysis if present, as it's needed for context
                        if "analysis" in cleaned_result:
                            print("Updating analysis in state...")
                            analysis = cleaned_result["analysis"]
                            self._current_analysis = analysis
                            self.graph.update_state(config, {"analysis": analysis})
                            self.graph.update_state(
                                config,
                                {"previous_analysis": self._current_analysis.copy()},
                            )
                            print("✅ Successfully updated analysis")

                        # Update generated_apex_code regardless of final_response
                        # This ensures code is preserved for follow-ups
                        if "generated_apex_code" in cleaned_result:
                            print("Updating generated apex code in state...")
                            generated_apex_code = str(
                                cleaned_result["generated_apex_code"]
                            )
                            self.graph.update_state(
                                config, {"generated_apex_code": generated_apex_code}
                            )
                            print("✅ Successfully updated generated_apex_code")

                        # Update generated_apex_test_code regardless of final_response
                        # This ensures code is preserved for follow-ups
                        if "generated_apex_test_code" in cleaned_result:
                            print("Updating generated apex test code in state...")
                            generated_apex_test_code = str(
                                cleaned_result["generated_apex_test_code"]
                            )
                            self.graph.update_state(
                                config,
                                {"generated_apex_test_code": generated_apex_test_code},
                            )
                            print("✅ Successfully updated generated_apex_test_code")

                        # Finally handle the response and messages
                        if "final_response" in cleaned_result:
                            print("Updating final_response in state...")
                            final_response = str(cleaned_result["final_response"])
                            self.graph.update_state(
                                config, {"messages": final_response}
                            )
                            print("✅ Successfully updated final_response")
                            return final_response
                        else:
                            print("❌ No final_response found in result")
                            return "No response generated"

                    except Exception as e:
                        print(f"\n❌ Error updating state: {str(e)}")
                        if "final_response" in cleaned_result:
                            return str(cleaned_result["final_response"])
                        return f"Error updating state: {str(e)}"

        except asyncio.TimeoutError:
            print("\n❌ Query processing timed out")
            return "Query processing timed out"
        except Exception as e:
            print(f"\n❌ Error in execution: {str(e)}")
            return f"Error in execution: {str(e)}"

    async def run(self, query: str, thread_id: str, selected_model: str = None) -> str:
        """Run the RAG workflow with enhanced debugging"""
        print("\n📝 New Query Received:", query)
        if selected_model:
            print(f"📋 Selected Model: {selected_model}")
        print("=" * 50)

        try:
            # Set the selected model if provided
            if selected_model:
                from src.core.llm import LLMProvider

                llm_provider = LLMProvider()
                llm_provider.set_model(selected_model)
                print(f"✅ LLM model set to: {selected_model}")

            print("\n1️⃣ Getting existing state...")
            config = {"configurable": {"thread_id": thread_id}}
            current_state = self.graph.get_state(config)

            # Log current state
            print(f"\nCurrent State Info:")
            print(f"Thread ID: {thread_id}")

            # Initialize variables to preserve from existing state
            existing_messages = []
            existing_generated_code = None
            existing_generated_test_code = None
            existing_generated_lwc_code = None
            existing_generated_lwc_test_code = None
            existing_query = None
            existing_original_query = None

            if current_state and hasattr(current_state, "values"):
                print(f"Has existing values: {list(current_state.values.keys())}")
                # Preserve messages from previous state
                existing_messages = current_state.values.get("messages", [])
                print(f"Existing messages count: {len(existing_messages)}")
                # Preserve generated code from previous state
                existing_generated_code = current_state.values.get(
                    "generated_apex_code"
                )
                existing_generated_test_code = current_state.values.get(
                    "generated_apex_test_code"
                )
                existing_generated_lwc_code = current_state.values.get("lwc_code")
                existing_generated_lwc_test_code = current_state.values.get(
                    "generated_lwc_test_code"
                )
                existing_query = current_state.values.get("query")
                existing_original_query = current_state.values.get("original_query")

                # Get existing cache data
                existing_chunk_cache = current_state.values.get(
                    "chunk_cache", {"data": {}, "last_accessed": {}}
                )
                existing_cache_stats = current_state.values.get(
                    "cache_stats", {"hits": 0, "misses": 0}
                )

                if existing_chunk_cache.get("data"):
                    print(
                        f"Found existing cache with {len(existing_chunk_cache['data'])} entries"
                    )
                    print(
                        f"Cache stats - Hits: {existing_cache_stats['hits']}, Misses: {existing_cache_stats['misses']}"
                    )

                if existing_generated_code:
                    print("Found existing generated Apex code")
                if existing_generated_test_code:
                    print("Found existing generated Apex test code")
                if existing_generated_lwc_code:
                    print("Found existing generated LWC code")
                if existing_generated_lwc_test_code:
                    print("Found existing generated LWC test code")
            else:
                print("No existing state found")

            print("\n2️⃣ Initializing new state...")
            state = AgentState(
                messages=existing_messages,
                query=query,
                original_query=existing_original_query,  # Preserve original query if it exists
                analysis=self._current_analysis.copy(),
                chat_analysis=None,
                retrieved_chunks=None,
                current_agent="router",
                final_response=None,
                context_queries=None,
                context_chunks=None,
                query_type=None,
                collection_results={},
                search_metadata={},
                lwc_code=existing_generated_lwc_code,
                generated_lwc_test_code=existing_generated_lwc_test_code,
                generated_apex_code=existing_generated_code,
                generated_apex_test_code=existing_generated_test_code,
                apex_code_for_test=None,
                jest_test_chunks=None,
                jest_test_context=None,
                test_context_chunks=None,
                processing_metrics={
                    "start_time": time.time(),
                    "cache_hits": 0,
                    "cache_misses": 0,
                    "parallel_operations": 0,
                },
                async_status={"retry_count": 0, "max_retries": 3, "last_error": None},
                error_state=None,
                is_followup=False,
                followup_component_name=None,
                previous_analysis=self._current_analysis.copy(),
                # Add cache preservation
                chunk_cache=existing_chunk_cache or {"data": {}, "last_accessed": {}},
                cache_stats=existing_cache_stats or {"hits": 0, "misses": 0},
                is_fallback_attempt=False,
                original_error=None,
                continuation_context=None,
                continuation_type=None,
            )

            print("\n3️⃣ Starting execution loop...")
            print(f"Thread ID: {thread_id}")
            print(f"Current Analysis Context: {self._current_analysis}")

            max_retries = 1
            current_retry = 0

            while current_retry < max_retries:
                try:
                    print(f"\n🔄 Attempt {current_retry + 1}/{max_retries}")
                    final_response = await self.execute_with_timeout(state, config)
                    # Update state with any enhanced query
                    if state.get("is_followup") and state.get("query") != query:
                        self.graph.update_state(
                            config, {"query": state["query"], "original_query": query}
                        )
                    print("\n✅ Execution completed successfully")
                    print("Final response type:", type(final_response))
                    print("Final response length:", len(str(final_response)))
                    return final_response

                except Exception as e:
                    current_retry += 1
                    if current_retry >= max_retries:
                        error_msg = (
                            f"Failed after {max_retries} attempts. Last error: {str(e)}"
                        )
                        print(f"\n❌ {error_msg}")
                        print(f"Error type: {type(e)}")
                        print(
                            f"Error location: {e.__traceback__.tb_frame.f_code.co_name}"
                        )
                        return error_msg

                    wait_time = 2**current_retry
                    print(
                        f"\n⏳ Retry {current_retry}/{max_retries} after {wait_time}s"
                    )
                    print(f"Error was: {str(e)}")
                    await asyncio.sleep(wait_time)

        except Exception as e:
            error_msg = f"Critical error in workflow: {str(e)}"
            print(f"\n❌ {error_msg}")
            print(f"Error type: {type(e)}")
            print(f"Error traceback: {e.__traceback__}")
            return error_msg

    async def cleanup(self, thread_id: str = None):
        """Cleanup resources and reset thread"""
        try:
            if self.graph and thread_id:
                # Use the provided thread_id for cleanup
                config = {"configurable": {"thread_id": thread_id}}
                empty_state = AgentState(
                    messages=[],
                    query="",
                    original_query="",
                    analysis=create_default_analysis(),
                    chat_analysis=None,
                    retrieved_chunks=None,
                    current_agent="router",
                    is_reset=True,
                    final_response=None,
                    context_queries=None,
                    context_chunks=None,
                    query_type=None,
                    collection_results={},
                    search_metadata={},
                    lwc_code=None,
                    generated_lwc_test_code=None,
                    generated_apex_code=None,
                    generated_apex_test_code=None,
                    apex_code_for_test=None,
                    jest_test_chunks=None,
                    jest_test_context=None,
                    test_context_chunks=None,
                    processing_metrics={},
                    async_status={
                        "retry_count": 0,
                        "max_retries": 3,
                        "last_error": None,
                    },
                    error_state=None,
                    is_followup=False,
                    followup_component_name=None,
                    previous_analysis=None,
                    # Add cache preservation
                    chunk_cache={"data": {}, "last_accessed": {}},
                    cache_stats={"hits": 0, "misses": 0},
                    is_fallback_attempt=False,
                    original_error=None,
                    continuation_context=None,
                    continuation_type=None,
                )
                await self.graph.ainvoke(empty_state, config)

            # Close Milvus connections with better error handling
            if self.milvus_manager:
                try:
                    self.milvus_manager.close_all_connections()
                    print("✅ Milvus connections closed successfully")
                except Exception as e:
                    print(f"⚠️ Error closing Milvus connections: {str(e)}")

            # Reset analysis state
            self._current_analysis = create_default_analysis()

            # Clear cached data
            if hasattr(self, "context_manager"):
                self.context_manager.token_cache.clear()
                self.context_manager.context_cache.clear()

            print("✨ Resources cleaned up successfully")

        except Exception as e:
            print(f"⚠️ Error during cleanup: {str(e)}")

    async def reset_chat(self, thread_id: str):
        """Reset the chat state and generate new thread ID"""
        try:
            print("\n🔄 Resetting chat state...")
            print(f"Thread ID: {thread_id}")
            # Generate new thread ID

            # Reset analysis state
            self._current_analysis = create_default_analysis()

            # Reset graph state with empty state
            config = {"configurable": {"thread_id": thread_id}}
            empty_state = AgentState(
                messages=[],
                query="",
                original_query="",
                analysis=create_default_analysis(),
                chat_analysis=None,
                retrieved_chunks=None,
                current_agent="router",
                is_reset=True,
                final_response=None,
                context_queries=None,
                context_chunks=None,
                query_type=None,
                collection_results={},
                search_metadata={},
                lwc_code=None,
                generated_lwc_test_code=None,
                generated_apex_code=None,
                generated_apex_test_code=None,
                apex_code_for_test=None,
                jest_test_chunks=None,
                jest_test_context=None,
                test_context_chunks=None,
                processing_metrics={},
                async_status={"retry_count": 0, "max_retries": 3, "last_error": None},
                error_state=None,
                is_followup=False,
                followup_component_name=None,
                previous_analysis=None,
                # Add cache preservation
                chunk_cache={"data": {}, "last_accessed": {}},
                cache_stats={"hits": 0, "misses": 0},
                is_fallback_attempt=False,
                original_error=None,
                continuation_context=None,
                continuation_type=None,
                code_structure=None,
                test_approach=None,
                test_plan=None,
                test_method_batches=None,
                formatted_contexts=None,
                organized_chunks=None,
                step_chunks=None,
                implementation_guide=None,
                error_handler_count=0,
            )
            if self.graph:
                await self.graph.ainvoke(empty_state, config)
                print("✅ Graph state reset successfully")

            # Clear cached data
            if hasattr(self, "context_manager"):
                self.context_manager.token_cache.clear()
                self.context_manager.context_cache.clear()
                print("✅ Context manager caches cleared")

            return {"status": "success", "new_thread_id": thread_id}

        except Exception as e:
            error_msg = f"Error resetting chat state: {str(e)}"
            print(f"❌ {error_msg}")
            return {"status": "error", "message": error_msg}

    async def new_chat(self, thread_id: str):
        """Start a new chat session with fresh state"""
        return await self.reset_chat(thread_id)

    async def __aenter__(self):
        """Async context manager entry"""
        await self.initialize()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        await self.cleanup(thread_id=None)
        if exc_val:
            print(f"⚠️ Error during execution: {str(exc_val)}")
