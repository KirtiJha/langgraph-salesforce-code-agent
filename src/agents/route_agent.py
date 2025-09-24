from typing import Dict, Optional, List, Literal
import json
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage
from src.prompts.analysis_prompts import (
    QUERY_ANALYZER_PROMPT,
    GENERAL_QUERY_ANALYZER_PROMPT,
)
from src.core.context_manager import ContextManager
from src.utils.logging import log_agent_step, log_state_update
from src.core.types import AgentState
from src.core.llm import LLMProvider
from src.retrievers.factory import CodeRetrieverFactory
from src.agents.follow_up_handler import (
    process_followup,
    FollowUpRetriever,
    _extract_conversation_history,
)
from src.agents.chat_handler import (
    analyze_chat_query,
    handle_chat_query,
    handle_history_query,
)

llm_provider = LLMProvider()
llm = llm_provider.llm
query_llm = llm_provider.query_llm


# Pydantic models for structured output
class SpecialHandling(BaseModel):
    """Special handling flags for query processing."""

    needs_performance_context: bool = Field(
        description="Whether performance context is needed for this query"
    )
    needs_security_context: bool = Field(
        description="Whether security context is needed for this query"
    )
    needs_test_context: bool = Field(
        description="Whether testing context is needed for this query"
    )


class GeneralQueryAnalysis(BaseModel):
    """Analysis of a general Salesforce code-related query."""

    query_type: Literal["specific", "general"] = Field(
        description="'specific' for named components/classes/tests, 'general' for patterns/functionality"
    )
    technical_focus: List[str] = Field(
        description="Technical areas like security, performance, architecture, testing, UI/UX, data"
    )
    relevant_collections: List[str] = Field(
        description="Collections to search: apex_code, apex_test_code, lwc_js_code, lwc_html_code, lwc_test_code"
    )
    search_scope: Literal["broad", "narrow"] = Field(
        description="'broad' for wide-ranging queries, 'narrow' for focused queries"
    )
    special_handling: SpecialHandling = Field(
        description="Special handling flags for query processing"
    )


class QueryAnalysis(BaseModel):
    """Analysis of a Salesforce code-related query."""

    operation_type: str = Field(
        description="Type of operation: 'query' for questions about existing components, 'create' for new component requests, 'modify' for changes"
    )
    component_name: Optional[str] = Field(
        default=None,
        description="Name of the component being referenced, or null for new components",
    )
    collection_name: str | List[str] = Field(
        description="Collection(s) to search: 'apex_code', 'apex_test_code', ['lwc_js_code', 'lwc_html_code'], or 'lwc_test_code'"
    )
    is_test_class: bool = Field(description="Whether this is about a test class")
    is_lwc: bool = Field(description="Whether this is about a Lightning Web Component")
    is_apex: bool = Field(description="Whether this is about Apex code")
    is_jest_test: bool = Field(description="Whether this is about a Jest test")


def _is_direct_apex_code(query: str) -> bool:
    """Check if query contains direct Apex code"""
    code_indicators = ("public", "private", "global", "@istest", "class", "interface")
    query_start = query.strip().lower()
    return any(query_start.startswith(indicator) for indicator in code_indicators)


def _is_combined_request(query: str) -> bool:
    """Check if query requests both code and test generation"""
    query_lower = query.lower()
    return (
        "test" in query_lower
        and "generate" in query_lower
        and not "jest" in query_lower  # Exclude Jest test requests
    )


def _is_test_creation_request(query: str, analysis: Dict) -> bool:
    """Determine if this is a test creation request"""
    query_lower = query.lower()

    # Add debug logging
    log_agent_step(
        "Test Creation Check", f"Checking query: {query_lower}\nAnalysis: {analysis}"
    )

    # Modified test indicators to be more flexible
    test_phrases = [
        "test for",  # Catches "write test for X"
        "test class",  # Catches "create test class"
        "unit test",  # Catches "write unit test"
    ]

    # Check if any test phrase is in the query
    has_test_phrase = any(phrase in query_lower for phrase in test_phrases)

    # Check for creation words
    creation_words = ["write", "create", "generate", "implement"]
    has_creation_word = any(word in query_lower for word in creation_words)

    # Add debug logging for conditions
    is_test_class = analysis.get("is_test_class", False)
    has_indicators = has_test_phrase and has_creation_word
    is_not_modification = not _is_modification_request(query)

    log_agent_step(
        "Test Creation Conditions",
        f"""
        is_test_class: {is_test_class}
        has_test_phrase: {has_test_phrase}
        has_creation_word: {has_creation_word}
        is_not_modification: {is_not_modification}
        """,
    )

    result = (
        (is_test_class or has_test_phrase) and has_creation_word and is_not_modification
    )

    log_agent_step("Test Creation Result", f"Is test creation request: {result}")

    return result


def _is_modification_request(query: str) -> bool:
    """Determine if query is requesting code modification"""
    modification_terms = {
        "update",
        "modify",
        "change",
        "refactor",
        "enhance",
        "append",
        "extend",
        "insert",
        "alter",
        "adjust",
        "revise",
    }
    # Don't count these terms as modifications
    exclusion_terms = {"create", "generate", "write", "implement", "add new"}

    # Info query terms should not be considered modifications
    info_terms = {"how", "what", "why", "where", "when", "explain", "describe", "show"}

    query_words = set(query.lower().split())

    # If any info term is present, it's likely not a modification
    if info_terms & query_words:
        return False

    # If any exclusion term is present, it's likely not a modification
    if exclusion_terms & query_words:
        return False

    return bool(modification_terms & query_words)


def _is_method_implementation_request(query: str, state: AgentState) -> bool:
    """Determine if query is specifically about implementing a method/function"""
    query_lower = query.lower()

    if "test class" in query_lower:
        return False

    method_terms = {
        "method",
        "function",
        "logic",
        "handler",
        "callback",
    }

    return (
        state.get("generated_apex_code")
        and any(term in query_lower for term in method_terms)
        and not _is_test_creation_request(query, state.get("analysis", {}))
    )


def _get_code_type_from_state(state: AgentState) -> Dict[str, bool]:
    """Determine what type of code exists in state"""
    return {
        "has_apex_code": bool(state.get("generated_apex_code")),
        "has_test_code": bool(state.get("generated_apex_test_code")),
        "has_lwc_code": bool(state.get("lwc_code")),
    }


def _is_direct_lwc_code(query: str) -> bool:
    """Check if query contains direct LWC code"""
    code_indicators = (
        "<template>",
        "import {",
        "@api",
        "@track",
        "@wire",
        "export default",
        "class extends LightningElement",
    )
    query_start = query.strip().lower()
    return any(indicator.lower() in query_start for indicator in code_indicators)


def _is_direct_jest_test_code(query: str) -> bool:
    """Check if query contains direct Jest test code"""
    code_indicators = (
        "describe(",
        "it(",
        "test(",
        "expect(",
        "beforeEach(",
        "afterEach(",
        "jest.mock(",
    )
    query_start = query.strip().lower()
    return any(indicator.lower() in query_start for indicator in code_indicators)


def _is_lwc_modification_request(query: str, state: AgentState) -> bool:
    """Determine if query is requesting LWC code modification"""
    query_lower = query.lower()

    modification_terms = {"update", "modify", "change", "add", "fix"}

    # Don't count these terms as modifications
    exclusion_terms = {"create", "generate", "write"}

    has_modification = any(term in query_lower for term in modification_terms)
    is_new_request = any(term in query_lower for term in exclusion_terms)

    return (
        has_modification
        and not is_new_request
        and (state.get("lwc_code") or state.get("lwc_test_code"))
    )


def _handle_modification_analysis(
    query: str, state: AgentState, analysis: Dict
) -> Dict:
    """Handle analysis updates for modification requests"""
    query_lower = query.lower()

    # Existing information query check
    if any(
        word in query_lower
        for word in ["how", "what", "why", "explain", "describe", "show"]
    ):
        analysis["operation_type"] = "query"
        # Remove modification_context for query operations
        analysis.pop("modification_context", None)
        return analysis

    # Handle test creation separately
    if _is_test_creation_request(query, analysis):
        analysis["operation_type"] = "create"
        analysis["is_test_class"] = True
        # Remove modification_context for create operations
        analysis.pop("modification_context", None)
        return analysis

    # Handle method implementation
    if _is_method_implementation_request(query, state):
        analysis["operation_type"] = "modify"
        analysis["is_test_class"] = False
        analysis["modification_context"] = {
            "refers_to_previous_code": True,
            "operation_type": "modify",
            "target_code_type": "main",
        }
        return analysis

    # Handle LWC modifications
    if analysis.get("is_lwc") and _is_lwc_modification_request(query, state):
        analysis["operation_type"] = "modify"
        if "test" in query_lower and state.get("lwc_test_code"):
            analysis["is_jest_test"] = True
            analysis["modification_context"] = {
                "refers_to_previous_code": True,
                "operation_type": "modify",
                "target_code_type": "test",
            }
        else:
            analysis["modification_context"] = {
                "refers_to_previous_code": True,
                "operation_type": "modify",
                "target_code_type": "main",
            }
        return analysis

    # Check for explicit modifications
    if _is_modification_request(query):
        analysis["operation_type"] = "modify"
        code_types = _get_code_type_from_state(state)

        # Initialize modification context
        modification_context = {
            "refers_to_previous_code": bool(
                code_types["has_apex_code"]
                or code_types["has_test_code"]
                or code_types["has_lwc_code"]
            ),
            "operation_type": "modify",
            "target_code_type": "main",  # default
        }

        # Determine target code type
        if "test" in query_lower:
            if code_types["has_test_code"]:
                analysis["is_test_class"] = True
                modification_context["target_code_type"] = "test"
            elif code_types["has_lwc_code"] and "jest" in query_lower:
                analysis["is_lwc"] = True
                analysis["is_jest_test"] = True
                modification_context["target_code_type"] = "test"
        elif code_types["has_apex_code"] and code_types["has_test_code"]:
            modification_context["target_code_type"] = "both"
        elif code_types["has_apex_code"]:
            analysis["is_test_class"] = False
            modification_context["target_code_type"] = "main"
        elif code_types["has_lwc_code"]:
            analysis["is_lwc"] = True
            modification_context["target_code_type"] = "main"

        analysis["modification_context"] = modification_context
    else:
        # Remove modification_context for non-modification operations
        analysis.pop("modification_context", None)

    return analysis


def determine_next_agent(state: AgentState) -> str:
    """Enhanced router logic handling all flows"""
    analysis = state["analysis"]
    query = state["query"].lower()

    log_agent_step("Next Agent Determination", f"Query: {query}\nAnalysis: {analysis}")

    # If it's explicitly a query operation, route accordingly
    if analysis["operation_type"] == "query":
        if analysis.get("is_apex"):
            return "apex_retriever"
        elif analysis.get("is_lwc"):
            if analysis.get("is_jest_test"):
                return "jest_test_retriever"
            return "lwc_retriever"
        return "general_query_processor"

    # Handle LWC-specific routes
    if analysis.get("is_lwc"):
        if _is_direct_jest_test_code(query):
            return "jest_test_generator_direct"
        elif analysis.get("is_jest_test"):
            if analysis["operation_type"] == "modify":
                return "jest_test_context_analyzer"
            return "jest_test_context_analyzer"
        elif _is_direct_lwc_code(query):
            return "lwc_context_analyzer"
        elif analysis["operation_type"] == "modify":
            return "lwc_context_analyzer"
        return "lwc_context_analyzer"

    # Handle Apex test creation
    if _is_test_creation_request(query, analysis):
        log_agent_step("Next Agent", "Handling test creation request")

        if state.get("generated_apex_code"):
            log_agent_step(
                "Next Agent", "Has generated apex code - routing to analyze_test_needs"
            )
            return "analyze_test_needs"
        elif analysis.get("component_name"):
            log_agent_step(
                "Next Agent",
                f"Has component name {analysis['component_name']} - routing to apex_code_retriever",
            )
            return "apex_code_retriever"

        log_agent_step(
            "Next Agent",
            "No component name or generated code - routing to error_handler",
        )
        return "error_handler"

    # Enhanced modification request handling
    if analysis["operation_type"] == "modify":
        if analysis.get("is_apex"):
            analysis["is_apex"] = True
            mod_context = analysis.get("modification_context", {})

            # Handle method implementation through context_analyzer
            if _is_method_implementation_request(query, state):
                return "context_analyzer"

            # Route based on modification context
            if mod_context:
                if mod_context.get("target_code_type") == "test":
                    return "analyze_test_needs"
                elif mod_context.get("target_code_type") in ["main", "both"]:
                    return "context_analyzer"
                elif mod_context.get("refers_to_previous_code"):
                    return "context_analyzer"

            # Default to context_analyzer for Apex modifications
            return "context_analyzer"

    # Handle creation requests
    if analysis["operation_type"] == "create":
        if analysis.get("is_apex", False):
            if _is_combined_request(query):
                state["is_combined_request"] = True
                return "apex_combined_generator"
            elif not analysis.get("is_test_class"):
                return "context_analyzer"

    return "error_handler"


async def route_query(state: AgentState) -> Dict:
    """Enhanced query router with integrated chat, retrieval and modification handling"""
    log_agent_step("Query Router", "Analyzing user query...")

    try:
        original_query = state["query"]
        chat_history = (
            _extract_conversation_history(state) if "messages" in state else []
        )

        # First analyze chat intent
        chat_analysis = await analyze_chat_query(original_query, chat_history)
        state["chat_analysis"] = chat_analysis

        # Handle pure chat or history-based queries
        if (
            chat_analysis["query_type"] == "chat"
            and not chat_analysis["requires_retrieval"]
        ):
            return await handle_chat_query(state)
        elif (
            chat_analysis["answer_in_history"]
            and chat_analysis["relevant_history_indices"]
            and not chat_analysis["requires_retrieval"]
        ):
            return await handle_history_query(state)

        # Initialize retriever for follow-ups if needed
        followup_retriever = None
        if chat_analysis["requires_retrieval"] and chat_analysis["requires_history"]:
            factory = CodeRetrieverFactory()
            followup_retriever = FollowUpRetriever(factory.stores)

        # Process potential followup
        enhanced_query = await process_followup(
            state, original_query, followup_retriever
        )

        # Update state with enhanced query
        state["query"] = enhanced_query
        state["is_followup"] = enhanced_query != original_query

        # Handle followup routing
        if (
            state.get("is_followup")
            and state.get("collection_results")
            and chat_analysis["requires_retrieval"]
            and chat_analysis["requires_history"]
            and not _is_modification_request(enhanced_query)
            and not _is_test_creation_request(enhanced_query, state.get("analysis", {}))
        ):
            return {
                "current_agent": "explainer",
                "retrieved_chunks": state["collection_results"],
                "query": enhanced_query,
                "analysis": state.get("analysis", {}),
                "chat_analysis": chat_analysis,
            }

        # Initialize context manager
        context_manager = ContextManager(
            avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
        )
        processed_query = await context_manager.manage_context_window(
            prompt=GENERAL_QUERY_ANALYZER_PROMPT,
            context=enhanced_query,
            max_tokens=2000,
        )
        # General analysis with structured output
        try:
            structured_general_llm = llm_provider.query_llm.with_structured_output(
                GeneralQueryAnalysis
            )
            general_analysis = await structured_general_llm.ainvoke(
                [HumanMessage(content=processed_query)]
            )
            general_analysis_dict = general_analysis.dict()

            state["query_type"] = general_analysis_dict["query_type"]
            state["search_metadata"] = {
                "technical_focus": general_analysis_dict["technical_focus"],
                "relevant_collections": general_analysis_dict["relevant_collections"],
                "search_scope": general_analysis_dict["search_scope"],
                "special_handling": general_analysis_dict["special_handling"],
            }

            if state["query_type"] == "general":
                return {
                    "analysis": general_analysis_dict,
                    "current_agent": "general_query_processor",
                    "query_type": "general",
                    "search_metadata": state["search_metadata"],
                }

        except Exception:
            state["query_type"] = "specific"

        # Process query for specific analysis
        processed_query = await context_manager.manage_context_window(
            prompt=QUERY_ANALYZER_PROMPT, context=enhanced_query, max_tokens=2000
        )

        # Specific analysis with structured output
        try:
            structured_llm = llm_provider.query_llm.with_structured_output(QueryAnalysis)
            analysis = await structured_llm.ainvoke(
                [HumanMessage(content=processed_query)]
            )
            analysis_dict = analysis.dict()

            # Use followup component name if query analyzer didn't provide one
            if not analysis_dict.get("component_name") and state.get(
                "followup_component_name"
            ):
                analysis_dict["component_name"] = state["followup_component_name"]
                log_agent_step(
                    "Query Router",
                    f"Using component name from followup: {state['followup_component_name']}",
                )

            # Handle direct code inputs
            if _is_direct_apex_code(enhanced_query):
                analysis_dict["is_test_class"] = True
                analysis_dict["is_apex"] = True
                analysis_dict["operation_type"] = "create"
            elif _is_direct_lwc_code(enhanced_query):
                analysis_dict["is_lwc"] = True
                analysis_dict["operation_type"] = "create"
                if _is_direct_jest_test_code(enhanced_query):
                    analysis_dict["is_jest_test"] = True

            # Handle Jest test requests
            elif "test" in enhanced_query.lower():
                if "jest" in enhanced_query.lower():
                    analysis_dict["is_jest_test"] = True
                    analysis_dict["is_lwc"] = True
                    if not analysis_dict.get("operation_type") == "create":
                        analysis_dict["operation_type"] = "query"

            # Preserve modification context from follow-up analysis
            if state.get("analysis", {}).get("modification_context"):
                analysis_dict["modification_context"] = state["analysis"][
                    "modification_context"
                ]

            # Handle test creation requests
            if _is_test_creation_request(enhanced_query, analysis_dict):
                log_agent_step("Route Query", "Test creation request detected")

                analysis_dict["is_test_class"] = True
                analysis_dict["operation_type"] = "create"
                if state.get("generated_apex_code"):
                    state["apex_code_for_test"] = state["generated_apex_code"]

                component_name = analysis_dict.get("component_name") or state.get(
                    "followup_component_name"
                )

                if component_name:
                    analysis_dict["component_name"] = component_name
                    log_agent_step(
                        "Query Router",
                        f"Using component name in test creation: {component_name}",
                    )
                else:
                    log_agent_step(
                        "Query Router", "No component name found for test creation"
                    )

                log_agent_step(
                    "Route Query", f"Final analysis for test creation: {analysis_dict}"
                )

            # Handle modification requests
            elif state.get("is_followup"):
                analysis_dict = _handle_modification_analysis(
                    enhanced_query, state, analysis_dict
                )

            # Get metrics and next agent
            metrics = context_manager.get_metrics()
            next_agent = determine_next_agent(
                {
                    "analysis": analysis_dict,
                    "query": enhanced_query,
                    "apex_code_for_test": state.get("apex_code_for_test"),
                    "generated_apex_code": state.get("generated_apex_code"),
                    "generated_apex_test_code": state.get("generated_apex_test_code"),
                    "lwc_code": state.get("lwc_code"),
                    "lwc_test_code": state.get("lwc_test_code"),
                    "is_followup": state["is_followup"],
                    "chat_analysis": chat_analysis,
                }
            )

            return {
                "analysis": analysis_dict,
                "current_agent": next_agent,
                "query_type": "specific",
                "query": enhanced_query,
                "is_followup": state["is_followup"],
                "search_metadata": state.get("search_metadata", {}),
                "processing_metrics": metrics,
                "chat_analysis": chat_analysis,
                "apex_code_for_test": state.get("apex_code_for_test"),
            }

        except Exception as e:
            log_agent_step("Query Router", f"Error in query routing: {str(e)}")
            return {
                "current_agent": "error_handler",
                "error_state": {
                    "message": f"Error in query routing: {str(e)}",
                    "location": "route_query",
                },
            }

    except Exception as e:
        log_agent_step("Query Router", f"Error in query routing: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error in query routing: {str(e)}",
                "location": "route_query",
            },
        }
