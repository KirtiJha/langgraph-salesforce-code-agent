import re
import uuid
import datetime
from typing import Dict
from langchain_core.messages import SystemMessage, HumanMessage
from src.core.types import AgentState
from src.utils.logging import log_agent_step
from src.core.context_manager import ContextManager
from src.agents.chat_handler import analyze_chat_query
from src.agents.unified_query_analysis import analyze_query
from langchain_core.callbacks.manager import adispatch_custom_event
from src.core.llm import LLMProvider
from src.agents.continuation_handler import (
    prepare_continuation_context,
    get_last_incomplete_response,
    is_continuation_request,
)
from src.agents.alternate_followup_handler import FollowUpHandler, FollowUpRetriever
from src.retrievers.factory import CodeRetrieverFactory
from langchain_core.runnables import RunnableConfig

llm_provider = LLMProvider()
query_llm = llm_provider.query_llm


def _is_test_creation_request(query: str, analysis: Dict) -> bool:
    """Determine if this is a test creation request"""
    query_lower = query.lower()
    log_agent_step(
        "Test Creation Check", f"Checking query: {query_lower}\nAnalysis: {analysis}"
    )

    # Check if already identified as test class
    if analysis.get("is_test_class") or analysis.get("is_jest_test"):
        return analysis.get("operation_type") == "create"

    # Check for test creation indicators
    test_phrases = ["test for", "test class", "unit test"]
    creation_words = ["write", "create", "generate", "implement"]

    has_test_phrase = any(phrase in query_lower for phrase in test_phrases)
    has_creation_word = any(word in query_lower for word in creation_words)

    return has_test_phrase and has_creation_word


async def determine_continuation_path(state: AgentState) -> Dict:
    """Determine the appropriate agent for handling continuation"""
    last_response = await get_last_incomplete_response(state)
    if not last_response:
        return {
            "current_agent": "error_handler",
            "error_state": {
                "message": "No previous response found to continue",
                "location": "determine_continuation_path",
            },
        }

    state["continuation_context"] = prepare_continuation_context(state)
    state["continuation_type"] = last_response["type"]
    state["original_query"] = state["query"]

    # Map response types to agents
    type_to_agent = {
        "apex_code": "apex_generator",
        "apex_test": "apex_test_generator",
        "lwc": "lwc_generator",
        "lwc_test": "jest_test_generator",
        "general": "general_query_processor",
    }

    return {
        "current_agent": type_to_agent.get(
            last_response["type"], "general_query_processor"
        ),
        "analysis": state.get("previous_analysis", {}),
    }


async def validate_query_completeness(state: AgentState) -> Dict:
    """
    Uses LLM to validate that the query has all necessary information to be processed correctly.
    Enhanced to understand the full range of operations the Salesforce RAG system can handle.
    """
    analysis = state["analysis"]
    query = state["query"]
    log_agent_step("Query Validator", f"Validating query completeness: {query}")

    # Special handling for empty queries that aren't part of reset/new chat
    if not query or query.strip() == "":
        log_agent_step("Query Validator", "Empty query detected")
        next_agent = state.get("current_agent", "end")

        # Return the proper next agent for empty query
        if next_agent == "router" or next_agent == "query_validator":
            # This is an empty user query, not a reset/new chat
            return {
                "is_complete": False,
                "missing_info": "Your query is empty.",
                "suggestion": "Please provide a specific question or request about Salesforce development.",
            }
        else:
            # This is likely part of reset/new chat flow, pass through
            return {"is_complete": True}

    # Extract query context first using the improved function
    query_context = await extract_query_context(query, analysis, state)
    log_agent_step("Query Context", str(query_context))

    # PRE-VALIDATION CHECKS: Determine if the query is obviously complete based on context

    # 1. Specific case: Test creation for a named method/class that has code provided
    if query_context.get("is_test_creation_request", False) and query_context.get(
        "has_any_code", False
    ):
        log_agent_step(
            "Pre-validation", "Query is complete - test creation with code provided"
        )
        return {"is_complete": True}

    # 2. Method test case with code provided in any form
    if query_context.get("is_method_test_request", False) and query_context.get(
        "has_any_code", False
    ):
        log_agent_step(
            "Pre-validation", "Query is complete - method test with code provided"
        )
        return {"is_complete": True}

    # 3. Named entity references that can be retrieved
    operation_type = analysis.get("operation_type")
    if (
        query_context.get("has_named_entity", False)
        and operation_type in ["query", "modify", "create"]
        and not query_context.get(
            "references_below", False
        )  # Unless they explicitly reference "below" content
    ):
        log_agent_step(
            "Pre-validation", "Query is complete - has named entity for RAG retrieval"
        )
        return {"is_complete": True}

    # 4. If code is requested and code is provided
    references_code = any(
        term in query.lower() for term in ["code", "class", "method", "function"]
    )
    if references_code and query_context.get("has_any_code", False):
        log_agent_step(
            "Pre-validation", "Query is complete - references code and code is provided"
        )
        return {"is_complete": True}

    # 5. Modification requests with named entity or code
    if operation_type == "modify" and (
        query_context.get("has_named_entity", False)
        or query_context.get("has_any_code", False)
    ):
        log_agent_step("Pre-validation", "Query is complete - modification with target")
        return {"is_complete": True}

    # 6. General development questions (no specific code needed)
    general_question_indicators = [
        "how do i",
        "what is",
        "explain",
        "difference between",
        "best practice",
    ]
    is_general_question = any(
        indicator in query.lower() for indicator in general_question_indicators
    )
    if is_general_question and not query_context.get("references_below", False):
        log_agent_step(
            "Pre-validation", "Query is complete - general development question"
        )
        return {"is_complete": True}

    # For cases that don't match the above patterns, use the LLM for validation
    system_prompt = """You are a query validation assistant for a Salesforce code assistant system with advanced RAG (Retrieval-Augmented Generation) capabilities.

IMPORTANT: Our system can handle many types of queries WITHOUT requiring explicit code in the query itself. Here's what our system CAN do:

1. EXPLANATION QUERIES:
   - Explain specific named classes, components, or triggers by retrieving them from our database
   - Example: "Can you explain the IncentiveProcess class?" or "How does the OpportunityLineItem component work?"
   - NO CODE needed if a specific class/component name is mentioned

2. CREATION QUERIES:
   - Create new Apex classes, triggers, LWC components, or Apex test classes based on requirements
   - Example: "Create an Apex class to handle account merges" or "Write an LWC component for displaying contacts"
   - NO CODE needed if the requirements are clearly specified

3. MODIFICATION QUERIES:
   - Modify existing classes or components by retrieving them by name first
   - Example: "Update the AccountTrigger to also handle merges" or "Modify the ContactController to add validation"
   - NO CODE needed if a specific class/component name is mentioned to be modified

4. TEST CREATION QUERIES:
   - Create test classes for specific named classes or methods by retrieving the original code first
   - Example: "Write a test class for OpportunityService" or "Create Jest tests for the accountList LWC"
   - Example: "Generate a test case for the checkFeatureFlag method" (System can retrieve this method)
   - NO CODE needed if the class/component or method to be tested is clearly specified by name

5. GENERAL SALESFORCE DEVELOPMENT QUERIES:
   - Answer questions about patterns, best practices, architecture, and concepts
   - Example: "How do I implement feature toggles in Salesforce?" or "What's the best approach for bulk processing?"
   - NO CODE needed for these conceptual queries

WHEN TO MARK A QUERY AS INCOMPLETE:
A query is ONLY incomplete if:
1. It explicitly references code that isn't provided (e.g., "explain this code" with no code provided AND no named class/component)
2. It refers to "below," "attached," or "following" code that isn't actually present in the query
3. It asks to modify or test something without specifying what to modify/test either by name or by providing code
4. It's so vague that you cannot determine what the user is asking about

When in doubt, err on the side of considering a query COMPLETE. Our RAG system is very good at retrieving relevant information.
"""

    user_prompt = f"""Query: {query}

System Analysis: {analysis}

Query Context:
- Has code blocks (```): {query_context.get("has_code_block", False)}
- Has attached code: {query_context.get("has_attached_code", False)}
- Has unmarked code: {query_context.get("has_unmarked_code", False)}
- Has named entity: {query_context.get("has_named_entity", False)}
- References attachments: {query_context.get("references_attachment", False)}
- References "below" content: {query_context.get("references_below", False)}
- Contains file references: {query_context.get("has_file_references", False)}
- Number of attached code files: {query_context.get("attached_files_count", 0)}
- Query length: {query_context.get("query_length", 0)} characters
- Operation type: {query_context.get("operation_type", "unknown")}
- Is test creation request: {query_context.get("is_test_creation_request", False)}
- Is method test request: {query_context.get("is_method_test_request", False)}

IMPORTANT: Code can be provided in many ways - through code blocks, attached code, or even directly in the query. Our system can also retrieve code by name.

Based on our advanced RAG capabilities, is this query complete enough to be processed correctly? 

Remember:
- If there's a named method/class/component, we can retrieve it
- If there's code in any form (blocks, attached, or inline), we can use it
- For test creation, if a specific method or class is named, we can retrieve it and create tests
- General questions about Salesforce development don't need code

Return your response in JSON format with these fields:
- is_complete: boolean (true if the query has all needed information or can be handled through retrieval, false otherwise)
- missing_info: string (description of what's missing, if anything)
- suggestion: string (a helpful suggestion for what the user should provide)
"""

    # Initialize validation result with a default value
    validation_result = {"is_complete": True}

    try:
        # Using the invoke method with await
        from langchain_core.messages import SystemMessage, HumanMessage

        llm_response = await llm_provider.query_llm.ainvoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ],
        )

        # Parse the response as JSON
        import json

        try:
            # If it's a BaseMessage object with content, parse the content
            if hasattr(llm_response, "content"):
                validation_result = json.loads(llm_response.content)
            # If result is already a dict, use it directly
            elif isinstance(llm_response, dict):
                validation_result = llm_response
            # If it's a string, parse it
            elif isinstance(llm_response, str):
                validation_result = json.loads(llm_response)
        except json.JSONDecodeError:
            # If we can't parse as JSON, assume query is complete
            validation_result = {"is_complete": True}

    except Exception as e:
        log_agent_step("Validation Error", f"Error calling LLM: {str(e)}")
        # Default to complete on error
        validation_result = {"is_complete": True}

    log_agent_step("Validation Result", str(validation_result))

    # POST-VALIDATION SAFETY CHECKS: Override the LLM decision in certain cases

    # 1. If the query references code below/attached and we detected code, mark as complete
    if (
        query_context.get("references_below", False)
        or query_context.get("references_attachment", False)
    ) and query_context.get("has_any_code", False):
        validation_result["is_complete"] = True
        if "missing_info" in validation_result:
            validation_result.pop("missing_info")
        if "suggestion" in validation_result:
            validation_result.pop("suggestion")
        log_agent_step(
            "Post-validation Override",
            "Query marked complete due to presence of referenced code",
        )

    # 2. For test creation requests with method name or code
    if query_context.get("is_test_creation_request", False) and (
        query_context.get("has_named_entity", False)
        or query_context.get("has_any_code", False)
        or bool(re.search(r"\b\w+\s*\([^)]*\)", query))
    ):  # Method signature pattern
        validation_result["is_complete"] = True
        if "missing_info" in validation_result:
            validation_result.pop("missing_info")
        if "suggestion" in validation_result:
            validation_result.pop("suggestion")
        log_agent_step(
            "Post-validation Override",
            "Query marked complete due to test creation with specified target",
        )

    return validation_result


async def handle_incomplete_query(state: AgentState, config=RunnableConfig) -> Dict:
    """
    Uses LLM to generate a helpful response for incomplete queries.
    """
    validation_result = state.get("validation_result", {})
    original_analysis = state.get("original_analysis", {})
    query_context = state.get("query_context", {})
    query = state["query"]

    system_prompt = """You are a Salesforce code assistant helping users with their programming questions.
    The user has submitted a query that's missing some key information. Your job is to explain what's missing
    and guide them to provide what you need to assist them properly.
    
    Be friendly, helpful, and specific about what information is needed. Tailor your response to the specific type
    of request (explanation, modification, test creation, etc.) and the specific Salesforce technology (Apex, LWC, etc.).
    """

    user_prompt = f"""User query: {query}
    
    Our analysis: {original_analysis}
    
    Query context: {query_context}
    
    Missing information: {validation_result.get('missing_info', 'Some information appears to be missing.')}
    
    Suggested action: {validation_result.get('suggestion', 'Please provide more details.')}
    
    Generate a helpful, conversational response that explains the issue and guides the user on what additional information I need.
    For example, if they're asking to explain code without providing code, suggest they paste the code they want explained.
    If they're asking to modify code, explain that I need to see the code they want to modify.
    """

    # Generate a helpful response using the LLM with invoke method
    try:
        from langchain_core.messages import SystemMessage, HumanMessage

        response_message = await llm_provider.gen_llm.ainvoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
            config=config,
        )

        # Extract the text content from the response
        if hasattr(response_message, "content"):
            response = response_message.content
        else:
            response = str(response_message)
    except Exception as e:
        log_agent_step(
            "Response Generation Error", f"Error generating response: {str(e)}"
        )
        response = f"I'm having trouble analyzing your query. Please provide more details or check if you've included all necessary information."

    log_agent_step("Incomplete Query Response", response)

    # Store in state for rendering
    state["response"] = response

    return {"current_agent": "end", "response": response}


async def extract_query_context(query: str, analysis: Dict, state: AgentState) -> Dict:
    """
    Extract contextual clues about the query to improve validation.
    Enhanced to detect code in various formats, not just within code blocks.
    """
    # Check for code blocks with triple backticks
    has_code_block = "```" in query

    # Check for attached code patterns (e.g., "Attached Apex (ClassName.cls):")
    attached_code_pattern = bool(re.search(r"Attached\s+\w+\s+\([^)]+\):", query))

    # Check for code patterns without markup (method signatures, class definitions, etc.)
    code_patterns = [
        r"(public|private|protected)\s+(static\s+)?\w+\s+\w+\s*\([^)]*\)",  # Method signatures
        r"(public|private|protected)\s+class\s+\w+",  # Class definitions
        r"@\w+(\([^)]*\))?\s+",  # Annotations
        r"(if|for|while)\s*\([^)]*\)\s*\{",  # Control structures
        r"(String|Integer|Boolean|List|Map|Set)<",  # Type declarations with generics
        r"\}\s+catch\s*\(",  # Try-catch blocks
        r"trigger\s+\w+\s+on\s+\w+",  # Trigger definitions
    ]
    has_unmarked_code = any(
        bool(re.search(pattern, query)) for pattern in code_patterns
    )

    # References to Salesforce objects and fields
    salesforce_references = bool(
        re.search(r"\b\w+__[crs]\b", query)
    )  # Custom objects/fields

    # Entity references (classes, methods, components)
    entity_references = bool(
        re.search(
            r"\b[A-Z]\w+(?:Controller|Service|Helper|Util|Utils|Factory|Handler|Manager)\b",
            query,
        )
    )

    # Better detection for attachments or inline code
    has_code = has_code_block or attached_code_pattern or has_unmarked_code

    # Named entity that could be retrieved by RAG
    has_named_entity = bool(re.search(r"\b[A-Z]\w+\b", query)) or salesforce_references

    context = {
        "has_code_block": has_code_block,
        "has_attached_code": attached_code_pattern,
        "has_unmarked_code": has_unmarked_code,
        "has_any_code": has_code,
        "has_named_entity": has_named_entity,
        "references_attachment": any(
            term in query.lower() for term in ["attached", "attachment", "file"]
        ),
        "references_below": any(
            term in query.lower() for term in ["below", "following", "this code"]
        ),
        "has_file_references": bool(re.search(r"\b\w+\.\w+\b", query)),
        "has_salesforce_references": salesforce_references,
        "query_length": len(query),
        "operation_type": analysis.get("operation_type"),
    }

    # Count attached code files
    attached_files_count = len(re.findall(r"Attached\s+.+\s+\(.+\):", query))
    context["attached_files_count"] = attached_files_count

    # If we detect any code in the query, we consider it as having code to work with
    if has_code:
        context["has_code_to_work_with"] = True

    # Additional context for specific operation types
    if analysis.get("operation_type") == "query" and "explain" in query.lower():
        context["is_explanation_request"] = True
        context["has_code_to_explain"] = (
            context["has_any_code"]
            or has_named_entity
            or any(
                term in query
                for term in ["class ", "public class", "function", "method", "def "]
            )
        )

    if analysis.get("operation_type") == "modify":
        context["is_modification_request"] = True
        # Check if there's a target name in the modification context or code is provided
        context["has_modification_target"] = (
            bool(analysis.get("modification_context", {}).get("target_name"))
            or context["has_any_code"]
            or has_named_entity
        )

    # Test creation context
    if "test" in query.lower() and any(
        word in query.lower() for word in ["write", "create", "generate"]
    ):
        context["is_test_creation_request"] = True
        # For test creation, we need either code or a named entity to test
        context["has_code_to_test"] = (
            context["has_any_code"]
            or has_named_entity
            or bool(
                re.search(r"test\s+for\s+\w+", query.lower())
            )  # "test for X" pattern
        )

        # Specifically check for method test requests
        is_method_test_request = bool(
            re.search(
                r"test\s+(case\s+)?for\s+(the\s+)?(below\s+)?method", query.lower()
            )
        )
        context["is_method_test_request"] = is_method_test_request

        # If it's a method test request and we have code or a named method, it's complete
        if is_method_test_request and (
            context["has_any_code"] or re.search(r"\b\w+\s*\([^)]*\)", query)
        ):
            context["has_method_to_test"] = True

    return context


async def route_query(state: AgentState, config=RunnableConfig) -> Dict:
    """Enhanced query router using unified analysis with improved chat handling"""
    log_agent_step("Query Router", "Processing query with unified analysis...")

    try:
        await adispatch_custom_event(
            "agent_progress",
            {
                "chunk": "Analyzing your request...",  # Main visible progress message
                "details": {
                    "description": "Understanding your query and routing to the best specialist",  # Extended description for expanded view
                    "response": "Processing your request and routing to the most suitable specialist agent...",  # Actual detailed output
                },
            },
            config=config,
        )

        messages = state.get("messages", [])
        # Special handling for empty query
        # Check for reset/new chat vs empty user query
        if not state["query"] or state["query"].strip() == "":
            # If current_agent is set to "router", this is likely a reset/new chat operation
            if state.get("is_reset") == True:
                return {
                    "current_agent": "end",
                    "analysis": {
                        "query_type": None,
                        "operation_type": None,
                        "is_lwc": False,
                        "is_apex": False,
                        "is_test_class": False,
                        "is_jest_test": False,
                        "requires_retrieval": False,
                        "collection_name": None,
                        "modification_context": None,
                    },
                    "query_type": None,
                    "is_followup": False,
                    "collection_names": [],
                    "processing_metrics": {},
                    "query": "",
                }
            else:
                # This is an empty user query, treat as incomplete
                return {
                    "current_agent": "incomplete_query_handler",
                    "validation_result": {
                        "is_complete": False,
                        "missing_info": "Your query is empty.",
                        "suggestion": "Please provide a specific question or request about Salesforce development.",
                    },
                    "original_analysis": {
                        "query_type": "technical",
                        "operation_type": None,
                    },
                    "query_context": {
                        "query_length": 0,
                        "has_code_block": False,
                        "has_attachments": False,
                    },
                }

        # Check for continuation request
        # is_continuation = await is_continuation_request(state["query"])
        # log_agent_step("Continuation Check", f"Is continuation: {is_continuation}")
        # if is_continuation:
        #     return await determine_continuation_path(state)

        context_manager = ContextManager(
            avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
        )

        # Get initial analysis
        analysis = await analyze_query(state)

        await adispatch_custom_event(
            "agent_progress",
            {
                "chunk": "Analysis complete - routing to specialist",  # Main visible progress message
                "details": {
                    "description": "Query analyzed successfully, routing to the appropriate specialist agent",  # Extended description for expanded view
                    "response": f"I've analyzed your {analysis.get('query_type', 'general')} request and I'm now routing it to the most suitable specialist agent to handle your specific needs.",  # Actual detailed output
                },
            },
            config=config,
        )
        state["analysis"] = analysis
        log_agent_step("Initial Analysis Result", str(analysis))

        # ADD VALIDATION HERE before determining next agent
        # query_context = extract_query_context(state["query"], analysis, state)
        validation_result = await validate_query_completeness(state)
        if not messages:
            if (
                not validation_result.get("is_complete", True)
                and not analysis["query_type"] == "chat"
            ):
                return {
                    "current_agent": "incomplete_query_handler",
                    "validation_result": validation_result,
                    "original_analysis": analysis,
                }

        # Handle chat queries
        if analysis["query_type"] == "chat":
            chat_analysis = await analyze_chat_query(state["query"])
            state["chat_analysis"] = chat_analysis

            if chat_analysis["type"] == "technical":
                # Reroute as technical query
                analysis["query_type"] = "technical"
                next_agent = determine_next_agent(state)
                await adispatch_custom_event(
                    "agent_progress",
                    {
                        "chunk": "Analysing query...",  # Main visible progress message
                        "details": {
                            "description": "Found right agent for the task",  # Extended description for expanded view
                            "response": f"Routing to {str(next_agent)} agent...",  # Actual detailed output
                        },
                    },
                    config=config,
                )
                return {
                    "current_agent": next_agent,
                    "analysis": analysis,
                    "query_type": "technical",
                    "is_followup": False,
                    "collection_names": analysis.get("collection_name", []),
                    "processing_metrics": context_manager.get_metrics(),
                    "query": state["query"],
                }
            elif chat_analysis["type"] in ["regular_chat", "history_analysis"]:
                return {
                    "current_agent": "chat_handler",
                    "analysis": {**analysis, "chat_category": chat_analysis["type"]},
                    "query_type": "chat",
                    "is_followup": False,
                    "collection_names": [],
                }

        # Handle follow-up detection

        # has_previous_technical_query = False
        # if messages:
        #     for msg in reversed(messages):
        #         if isinstance(msg, HumanMessage):
        #             prev_analysis = state.get("previous_analysis", {})
        #             if prev_analysis and prev_analysis.get("query_type") != "chat":
        #                 has_previous_technical_query = True
        #                 break

        # Process as follow-up
        if messages:
            followup_handler = None
            if analysis.get("requires_retrieval", True):
                factory = CodeRetrieverFactory()
                retriever = FollowUpRetriever(factory.stores)
                followup_handler = FollowUpHandler(retriever)
            else:
                followup_handler = FollowUpHandler()

            enhanced_query = await followup_handler.process_followup(state)

            if enhanced_query != state["query"]:
                state["original_query"] = state["query"]
                state["query"] = enhanced_query
                updated_analysis = await analyze_query(state)
                state["analysis"].update(updated_analysis)
                analysis = state["analysis"]

        # Store analysis in state
        state["previous_analysis"] = analysis.copy()

        # Determine next agent
        next_agent = determine_next_agent(state)
        await adispatch_custom_event(
            "agent_progress",
            {
                "chunk": "Connecting you to the right specialist...",  # Main visible progress message
                "details": {
                    "description": "I've identified the best specialist for your request",  # Extended description for expanded view
                    "response": f"Perfect! I've analyzed your request and I'm now connecting you to our {next_agent.replace('_', ' ').title()} specialist who has the expertise to handle your specific needs. They'll take over from here to provide you with the most accurate and helpful response.",  # Actual detailed output
                },
            },
            config=config,
        )
        log_agent_step("Next Agent", next_agent)

        return {
            "current_agent": next_agent,
            "analysis": analysis,
            "query_type": "technical" if analysis["query_type"] != "chat" else "chat",
            "is_followup": state.get("is_followup", False),
            "collection_names": analysis.get("collection_name", []),
            "processing_metrics": context_manager.get_metrics(),
            "query": state["query"],
        }

    except Exception as e:
        log_agent_step("Query Router", f"Error in query routing: {str(e)}")
        import traceback

        log_agent_step("Detailed Error", traceback.format_exc())
        return {
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error in query routing: {str(e)}",
                "location": "route_query",
                "traceback": traceback.format_exc(),
            },
        }


def determine_next_agent(state: AgentState) -> str:
    """Determine next agent based on analysis context"""
    analysis = state["analysis"]
    query = state["query"].lower()

    # Direct routing for chat queries
    if analysis["query_type"] == "chat":
        chat_analysis = state.get("chat_analysis", {})
        if chat_analysis.get("type") == "technical":
            # Re-route as technical query
            if analysis.get("is_apex"):
                return "apex_retriever"
            elif analysis.get("is_lwc"):
                if analysis.get("is_jest_test"):
                    return "jest_test_retriever"
                return "lwc_retriever"
            return "general_query_processor"
        return "chat_handler"

    # Handle query operations
    if analysis["operation_type"] == "query":
        # General queries without specific code focus
        if not any(
            [
                analysis.get("is_apex"),
                analysis.get("is_lwc"),
                analysis.get("is_jest_test"),
                analysis.get("is_jest_test"),
            ]
        ):
            if any(
                term in query
                for term in [
                    "pattern",
                    "practice",
                    "architecture",
                    "design",
                    "approach",
                    "implement",
                    "structure",
                    "organize",
                    "difference between",
                    "compare",
                    "versus",
                    "vs",
                    "when to use",
                    "best approach",
                    "recommend",
                    "possible to",
                    "capable of",
                    "support",
                    "limitation",
                    "constraint",
                    "feature",
                ]
            ):
                return "general_query_processor"

        # Code-specific queries
        if analysis.get("is_apex"):
            return "apex_retriever"
        elif analysis.get("is_lwc"):
            if analysis.get("is_jest_test"):
                return "jest_test_retriever"
            return "lwc_retriever"
        return "general_query_processor"

    # Handle create operations
    elif analysis["operation_type"] == "create":
        if analysis.get("is_apex"):
            if analysis.get("is_test_class"):
                return "apex_code_retriever"
            return "context_analyzer"
        elif analysis.get("is_lwc"):
            if analysis.get("is_jest_test"):
                return "lwc_code_retriever"
            return "lwc_context_analyzer"

    # Handle modify operations
    elif analysis["operation_type"] == "modify":
        mod_context = analysis.get("modification_context", {})

        if analysis.get("is_lwc"):
            if analysis.get("is_jest_test"):
                return "lwc_code_retriever"
            return "lwc_code_retriever"
        elif analysis.get("is_apex"):
            if (
                analysis.get("is_test_class")
                or mod_context.get("target_code_type") == "test"
            ):
                return "test_code_retriever"
            return "apex_code_retriever"

    return "error_handler"
