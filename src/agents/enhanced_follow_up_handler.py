import sys
from typing import Dict, List, Optional
from dataclasses import dataclass
import json
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.documents import Document
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from langchain_community.vectorstores import Chroma
from langchain.retrievers import ContextualCompressionRetriever
from src.core.types import AgentState
from src.utils.logging import log_agent_step
from src.utils.code_utils import process_document_metadata
from src.core.llm import LLMProvider
from src.agents.chat_handler import handle_history_query
from src.config.settings import settings

llm_provider = LLMProvider()
llm = llm_provider.llm
query_llm = llm_provider.query_llm

FOLLOWUP_ANALYZER_PROMPT = """You are a specialized follow-up analyzer for a Salesforce code assistant. Given the conversation history and a new query, your primary tasks are:
1. Determine if the query is a follow-up question
2. Create a complete, self-contained enhanced version of the query
3. Determine how the query should be handled (from history, needs retrieval, or needs routing)

QUERY ENHANCEMENT RULES:

1. Enhanced Query Creation:
   - Must be completely self-contained (understandable without chat history)
   - Must include specific class/component names from context
   - Must replace pronouns (this, that, it) with actual names
   - Must maintain technical precision
   - Must preserve the intent of the original query

2. Enhancement Examples:
   Previous: "Explain the AccountTrigger class"
   Query: "Show me where this is used"
   Enhanced: "Show me all implementations and usage patterns of AccountTrigger class in the codebase"

   Previous: "How do I implement the CustomerService interface?"
   Query: "What methods should I add?"
   Enhanced: "What methods need to be implemented in a class that implements the CustomerService interface?"

   Previous: "Create a Lightning Web Component called userProfile"
   Query: "Add error handling to this component"
   Enhanced: "Add error handling to the userProfile Lightning Web Component"

FOLLOW-UP DETECTION RULES:

1. Strong Follow-up Indicators:
   - Explicit references to previous content
   - Pronouns referring to previous components/code
   - Questions about previously shown code
   - Questions about implementation details just discussed
   - Questions about modifying previously created code

2. Non-Follow-up Indicators:
   - First message in conversation
   - New, unrelated technical questions
   - Questions about different components
   - Fresh implementation requests with explicit names
   Examples:
   - "How do I write an Apex trigger?"
   - "Create a test class for AccountTrigger"
   - "What are Salesforce governor limits?"

3. Context Preservation Rules:
   - Track component names precisely
   - Maintain awareness of code type (Apex/LWC)
   - Remember test context if present
   - Track modification vs creation context

ROUTING RULES:

1. Direct History Answer (routing_type: "answer"):
   - Question is about existing code/implementation in history
   - Complete answer exists in previous messages
   - No action words (create/modify/update)

2. Retrieval Needed (routing_type: "retrieve"):
   - References previous context but needs more information
   - Similar concepts discussed but more details required
   - No action words (create/modify/update)

3. Agent Routing (routing_type: "route"):
   - Contains action words (create/write/generate/modify/update)
   - Requests code changes or new implementation
   - Asks for test creation or modification

OUTPUT SCHEMA:
{
    "is_followup": boolean,  // True if query references previous conversation
    "enhanced_query": string,  // Complete technical question including all context
    "can_answer_from_history": boolean,  // True if complete answer exists in history
    "needs_additional_context": boolean,  // True if more context needed
    "requires_specific_agent": boolean,  // True if needs specific processing
    "routing_type": "answer" | "retrieve" | "route",  // How to handle the query
    "relevant_history_indices": [int] | null,  // Indices of relevant messages
    "preserve_context": {
        "component_name": string | null,  // Name of referenced component
        "is_lwc": boolean,  // True for Lightning Web Components
        "is_apex": boolean,  // True for Apex code
        "is_test_class": boolean,  // True for test classes
        "operation_type": "query" | "create" | "modify",  // Type of operation
        "modification_context": {  // Only for modifications
            "refers_to_previous_code": boolean,
            "target_code_type": "main" | "test" | "both" | null,
            "operation_type": "modify"
        } | null
    }
}

EXAMPLE ANALYSES:

1. Code Usage Query:
Input History: "Explain the FeatureSwitch class implementation"
Current Query: "Show me where this class is used"
{
    "is_followup": true,
    "enhanced_query": "Show me all implementations and usages of the FeatureSwitch class in the codebase",
    "can_answer_from_history": false,
    "needs_additional_context": true,
    "requires_specific_agent": false,
    "routing_type": "retrieve",
    "relevant_history_indices": [0],
    "preserve_context": {
        "component_name": "FeatureSwitch",
        "is_lwc": false,
        "is_apex": true,
        "is_test_class": false,
        "operation_type": "query",
        "modification_context": null
    }
}

2. Component Modification:
Input History: "Create a Lightning Web Component called userProfile"
Current Query: "Add error handling to this component"
{
    "is_followup": true,
    "enhanced_query": "Add error handling to the userProfile Lightning Web Component",
    "can_answer_from_history": false,
    "needs_additional_context": false,
    "requires_specific_agent": true,
    "routing_type": "route",
    "relevant_history_indices": [0],
    "preserve_context": {
        "component_name": "userProfile",
        "is_lwc": true,
        "is_apex": false,
        "is_test_class": false,
        "operation_type": "modify",
        "modification_context": {
            "refers_to_previous_code": true,
            "target_code_type": "main",
            "operation_type": "modify"
        }
    }
}

3. Test Implementation Query:
Input History: "Generate test class for AccountTrigger"
Current Query: "What assertions are in this test?"
{
    "is_followup": true,
    "enhanced_query": "What assertions are implemented in the AccountTrigger test class",
    "can_answer_from_history": true,
    "needs_additional_context": false,
    "requires_specific_agent": false,
    "routing_type": "answer",
    "relevant_history_indices": [0, 1],
    "preserve_context": {
        "component_name": "AccountTrigger",
        "is_lwc": false,
        "is_apex": true,
        "is_test_class": true,
        "operation_type": "query",
        "modification_context": null
    }
}

IMPORTANT: Return ONLY a JSON object matching the schema exactly. No additional text, explanation, or markdown."""


@dataclass
class FollowUpContext:
    """Context container for follow-up processing"""

    original_query: str
    conversation_history: List[dict]
    last_analysis: Optional[Dict] = None


class FollowUpRetriever:
    """Direct retrieval handler for follow-up queries"""

    def __init__(self, vectorstores: Dict[str, Chroma]):
        self.vectorstores = vectorstores
        self.compressor = FlashrankRerank(
            top_n=3, score_threshold=0.65, model="ms-marco-TinyBERT-L-2-v2"
        )
        FlashrankRerank.model_rebuild()

    async def retrieve_relevant_chunks(
        self, query: str, collection_names: List[str], k: int = sys.maxsize
    ) -> Dict[str, List[Document]]:
        results = {}
        for collection in collection_names:
            if collection in self.vectorstores:
                try:
                    base_retriever = self.vectorstores[collection].as_retriever(
                        search_type="mmr",
                        search_kwargs={
                            "k": k,
                            "fetch_k": settings.FETCH_K,
                            "param": {"ef": settings.EF},
                            "lambda_mult": 0.7,
                        },
                    )
                    compression_retriever = ContextualCompressionRetriever(
                        base_compressor=self.compressor, base_retriever=base_retriever
                    )
                    chunks = await compression_retriever.aget_relevant_documents(query)
                    if chunks:
                        results[collection] = chunks
                except Exception as e:
                    log_agent_step(
                        "Follow-up Retriever",
                        f"Error retrieving from {collection}: {str(e)}",
                    )
        return results


def _analyze_code_request_type(query: str, state: Dict) -> Dict:
    """Analyze the type of code request to ensure proper routing"""
    query_lower = query.lower()

    # Action words
    create_words = ["write", "create", "generate", "implement"]
    modify_words = ["update", "modify", "change", "add", "fix"]

    # Determine request type
    is_creation = any(word in query_lower for word in create_words)
    is_modification = any(word in query_lower for word in modify_words)
    is_test_related = "test" in query_lower

    # Reference indicators
    reference_words = ["this", "that", "the", "above"]
    has_reference = any(word in query_lower for word in reference_words)

    # Check existing code
    has_apex_code = bool(state.get("generated_apex_code"))
    has_lwc_code = bool(state.get("lwc_code"))

    result = {
        "is_test_request": False,
        "operation_type": "query",  # default
        "code_type": None,
    }

    # Determine code type
    if has_apex_code:
        result["code_type"] = "apex"
    elif has_lwc_code:
        result["code_type"] = "lwc"

    # Determine operation type
    if is_creation or (is_test_related and has_reference):
        result["operation_type"] = "create"
        if is_test_related:
            result["is_test_request"] = True
    elif is_modification:
        result["operation_type"] = "modify"

    return result


async def analyze_followup(query: str, state: AgentState) -> Dict:
    """Analyze if follow-up can be answered from history or needs context"""
    try:
        chat_history = _extract_conversation_history(state)

        chat_analysis = state.get("chat_analysis", {})

        # Early check for history-based answers
        if chat_analysis.get("query_type") == "history_based" and chat_analysis.get(
            "answer_in_history"
        ):
            # Check if it's an action request
            action_words = [
                "create",
                "write",
                "generate",
                "modify",
                "update",
                "implement",
                "add",
            ]
            is_action_request = any(word in query.lower() for word in action_words)

            if not is_action_request:
                log_agent_step(
                    "Follow-up Analyzer", "Query can be answered from history"
                )
                return {
                    "is_followup": True,
                    "can_answer_from_history": True,
                    "needs_additional_context": False,
                    "requires_specific_agent": False,
                    "routing_type": "answer",
                    "enhanced_query": query,
                    "relevant_history_indices": chat_analysis.get(
                        "relevant_history_indices"
                    ),
                    "preserve_context": {
                        "component_name": state.get("followup_component_name"),
                        "is_lwc": bool(state.get("lwc_code")),
                        "is_apex": bool(state.get("generated_apex_code")),
                        "is_test_class": bool("test" in query.lower()),
                        "operation_type": "query",
                        "modification_context": None,
                    },
                }

        # Analyze request type early
        code_request = _analyze_code_request_type(query, state)

        # If it's an action request (create/modify), route through main workflow
        if code_request["operation_type"] in ["create", "modify"]:
            preserve_context = {
                "component_name": state.get("followup_component_name"),
                "is_lwc": code_request["code_type"] == "lwc",
                "is_apex": code_request["code_type"] == "apex",
                "is_test_class": code_request.get("is_test_request", False),
                "operation_type": code_request["operation_type"],
                "modification_context": None,
            }

            if code_request["operation_type"] == "modify" and code_request.get(
                "modification_context"
            ):
                preserve_context["modification_context"] = code_request[
                    "modification_context"
                ]

            # Add test-specific flags
            if code_request["is_test_request"]:
                if code_request["code_type"] == "apex":
                    preserve_context["is_test_class"] = True
                else:
                    preserve_context["is_jest_test"] = True

            # Set apex_code_for_test if needed
            if code_request["is_test_request"] and code_request["code_type"] == "apex":
                state["apex_code_for_test"] = state.get("generated_apex_code")

            return {
                "is_followup": True,
                "can_answer_from_history": False,
                "needs_additional_context": False,
                "requires_specific_agent": True,
                "routing_type": "route",
                "enhanced_query": query,
                "relevant_history_indices": None,
                "preserve_context": preserve_context,
            }

        # Format conversation history
        history_text = "\n".join(
            f"[{i}] {msg['role'].title()}: {msg['content']}"
            for i, msg in enumerate(chat_history[-6:])
        )

        # Include existing analysis for context preservation
        existing_analysis = state.get("analysis", {})
        analysis_context = f"""Current Analysis Context: {json.dumps(existing_analysis) if existing_analysis else "None"}"""

        analysis_prompt = f"""Analyze this follow-up query: "{query}"

{analysis_context}

Chat history:
{history_text}

Remember: Return ONLY the JSON object. No other text."""

        messages = [
            SystemMessage(content=FOLLOWUP_ANALYZER_PROMPT),
            HumanMessage(content=analysis_prompt),
        ]

        response = llm_provider.query_llm.invoke(messages)
        analysis = json.loads(response.content.strip())

        # Validate analysis
        analysis = _validate_followup_analysis(analysis)

        return analysis

    except Exception as e:
        log_agent_step("Follow-up Analyzer", f"Error analyzing follow-up: {str(e)}")
        return {
            "is_followup": False,
            "can_answer_from_history": False,
            "needs_additional_context": False,
            "requires_specific_agent": True,
            "routing_type": "route",
            "enhanced_query": query,
            "relevant_history_indices": None,
            "preserve_context": {},
        }


def _validate_followup_analysis(analysis: Dict) -> Dict:
    """Ensure analysis has all required fields with valid values"""
    defaults = {
        "is_followup": False,
        "can_answer_from_history": False,
        "needs_additional_context": False,
        "requires_specific_agent": True,
        "routing_type": "route",
        "enhanced_query": None,
        "relevant_history_indices": None,
        "preserve_context": {},
    }

    # Ensure all required fields exist
    for key, default_value in defaults.items():
        if key not in analysis:
            analysis[key] = default_value

    # Validate routing_type
    if analysis["routing_type"] not in ["answer", "retrieve", "route"]:
        analysis["routing_type"] = "route"

    # Ensure preserve_context has required fields
    preserve_context = analysis["preserve_context"]
    if preserve_context:
        preserve_context.setdefault("component_name", None)
        preserve_context.setdefault("is_lwc", False)
        preserve_context.setdefault("is_apex", False)
        preserve_context.setdefault("is_test_class", False)
        preserve_context.setdefault("operation_type", "query")

    return analysis


async def handle_retrieved_context_query(
    state: AgentState, query: str, retrieved_chunks: Dict[str, List[Document]]
) -> Dict:
    """Handle queries that need both history and retrieved context"""
    try:
        chat_history = _extract_conversation_history(state)

        # Format conversation history
        history_text = "\n".join(
            f"{msg['role'].title()}: {msg['content']}" for msg in chat_history[-6:]
        )

        # Format retrieved chunks
        context_text = ""
        for collection, chunks in retrieved_chunks.items():
            context_text += f"\nRelevant {collection} context:\n"
            context_text += "\n".join(chunk.page_content for chunk in chunks[:3])

        messages = [
            SystemMessage(
                content="""You are a Salesforce code assistant. Answer the question using both the chat history and retrieved context.
Guidelines:
- Use information from both chat history and retrieved context
- Be precise and technical
- If you can't answer completely, say so"""
            ),
            HumanMessage(
                content=f"""Query: {query}

Chat History:
{history_text}

Retrieved Context:
{context_text}"""
            ),
        ]

        response = llm_provider.llm.invoke(messages)
        return {"final_response": response.content}

    except Exception as e:
        log_agent_step(
            "Context Handler", f"Error processing context-based answer: {str(e)}"
        )
        return {}


async def process_followup(
    state: AgentState, query: str, retriever: Optional[FollowUpRetriever] = None
) -> str:
    """Enhanced process_followup that properly integrates with agent routing"""
    try:
        # Analyze follow-up requirements
        followup_analysis = await analyze_followup(query, state)

        log_agent_step(
            "Follow-up Handler",
            f"Analysis results: {json.dumps(followup_analysis, indent=2)}",
        )

        # Update state with analysis results
        state["is_followup"] = followup_analysis["is_followup"]

        if not followup_analysis["is_followup"]:
            return query

        # Get enhanced query
        enhanced_query = followup_analysis["enhanced_query"] or query

        # Update preserved context in state
        if followup_analysis["preserve_context"]:
            existing_analysis = state.get("analysis", {})
            preserved_context = followup_analysis["preserve_context"]

            if (
                existing_analysis.get("modification_context")
                and preserved_context.get("modification_context") is None
            ):
                preserved_context["modification_context"] = existing_analysis[
                    "modification_context"
                ]

            state["analysis"] = {**existing_analysis, **preserved_context}

            # Preserve code type context
            if state.get("generated_apex_code"):
                preserved_context["is_apex"] = True
                preserved_context["is_lwc"] = False
                if "test" in query.lower():
                    preserved_context["is_test_class"] = True
                    preserved_context["operation_type"] = "create"
                    state["apex_code_for_test"] = state["generated_apex_code"]

            elif state.get("lwc_code"):
                preserved_context["is_lwc"] = True
                preserved_context["is_apex"] = False
                if "test" in query.lower():
                    preserved_context["is_jest_test"] = True
                    if any(
                        word in query.lower()
                        for word in ["write", "create", "generate"]
                    ):
                        preserved_context["operation_type"] = "create"

            state["analysis"] = {**existing_analysis, **preserved_context}

            if preserved_context.get("component_name"):
                state["followup_component_name"] = preserved_context["component_name"]

        # Handle pure history-based answers (only for explanations/queries, not actions)
        if followup_analysis["routing_type"] == "answer":
            log_agent_step("Follow-up Handler", "Using history-based answer")
            result = await handle_history_query(state)
            if result.get("final_response"):
                state["final_response"] = result["final_response"]
                state["current_agent"] = "end"
                return enhanced_query

        # Handle queries needing additional context
        elif followup_analysis["routing_type"] == "retrieve" and retriever:
            collections = _determine_collections(state.get("analysis", {}))
            chunks = await retriever.retrieve_relevant_chunks(
                enhanced_query, collections
            )

            if chunks:
                state["collection_results"] = process_document_metadata(chunks)
                log_agent_step(
                    "Follow-up Handler",
                    f"Retrieved chunks from collections: {list(chunks.keys())}",
                )

                # Only process retrieval here if it's not an action request
                if not any(
                    action in query.lower()
                    for action in [
                        "create",
                        "write",
                        "generate",
                        "modify",
                        "update",
                        "test",
                    ]
                ):
                    result = await handle_retrieved_context_query(
                        state, enhanced_query, chunks
                    )
                    if result.get("final_response"):
                        state["final_response"] = result["final_response"]
                        state["current_agent"] = "end"

        # Let route_query and determine_next_agent handle the routing
        log_agent_step("Follow-up Handler", f"Routing follow-up through main workflow")
        return enhanced_query

    except Exception as e:
        log_agent_step("Follow-up Handler", f"Error processing follow-up: {str(e)}")
        return query


def _determine_collections(analysis: Dict) -> List[str]:
    """Determine which collections to query based on analysis"""
    collections = []

    # Enhanced LWC collection handling
    if analysis.get("is_lwc"):
        collections.extend(["lwc_js_code", "lwc_html_code"])
        if analysis.get("is_jest_test"):
            collections.append("lwc_test_code")
            if analysis.get("operation_type") in ["create", "modify"]:
                collections.extend(["lwc_js_code", "lwc_html_code"])

    # Existing Apex collections handling
    elif analysis.get("is_apex"):
        collections.append("apex_code")
        if analysis.get("is_test_class"):
            collections.append("apex_test_code")

    # Enhanced modification context handling
    if analysis.get("operation_type") == "modify":
        modification_context = analysis.get("modification_context", {})
        target_type = modification_context.get("target_code_type")

        if target_type == "both":
            if analysis.get("is_lwc"):
                collections.extend(["lwc_js_code", "lwc_html_code", "lwc_test_code"])
            elif analysis.get("is_apex"):
                collections.extend(["apex_code", "apex_test_code"])
        elif target_type == "test":
            if analysis.get("is_lwc"):
                collections.append("lwc_test_code")
            elif analysis.get("is_apex"):
                collections.append("apex_test_code")

    return list(set(collections))


def _extract_conversation_history(state: Dict) -> List[dict]:
    """Extract relevant conversation history with technical context"""
    conversation = []
    try:
        messages = state.get("messages", [])[-6:]
        for msg in messages:
            if isinstance(msg, (HumanMessage, AIMessage)):
                role = "human" if isinstance(msg, HumanMessage) else "assistant"
                content = msg.content.strip()
                if role == "assistant":
                    content = _extract_technical_content(content)
                content = (
                    content.removeprefix("Human:").removeprefix("Assistant:").strip()
                )
                conversation.append({"role": role, "content": content})
    except Exception as e:
        log_agent_step(
            "Follow-up Handler", f"Error extracting conversation history: {str(e)}"
        )
    return conversation


def _extract_technical_content(content: str) -> str:
    """Extract relevant technical content with enhanced code support"""
    technical_terms = {
        # Apex terms
        "class",
        "method",
        "function",
        "interface",
        "implementation",
        "service",
        "trigger",
        "handler",
        "controller",
        # LWC specific terms
        "component",
        "lwc",
        "lightning web component",
        "@api",
        "@track",
        "@wire",
        "template",
        "jest",
        "test suite",
        "describe",
        "it block",
    }

    lines = content.split("\n")
    technical_lines = []

    for line in lines:
        lower_line = line.lower()
        # Keep lines with technical terms
        if any(term in lower_line for term in technical_terms):
            technical_lines.append(line)
        # Keep lines with class/component names (PascalCase)
        elif any(word for word in line.split() if word and word[0].isupper()):
            technical_lines.append(line)
        # Keep code-specific syntax
        elif any(
            indicator in line
            for indicator in [
                "@api",
                "@track",
                "@wire",
                "<template",
                "public",
                "private",
                "global",
                "@istest",
                "class",
            ]
        ):
            technical_lines.append(line)
        # Keep test-related content
        elif any(term in lower_line for term in ["test", "assert", "verify", "mock"]):
            technical_lines.append(line)

    return " ".join(technical_lines) if technical_lines else content
