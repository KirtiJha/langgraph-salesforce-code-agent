# unified_analyzer.py
from typing import Dict, List
from langchain_core.messages import SystemMessage, HumanMessage
from src.core.types import AgentState
from src.utils.logging import log_agent_step
from src.core.llm import LLMProvider
import json
import re
from src.agents.follow_up_handler import _extract_conversation_history

llm_provider = LLMProvider()
query_llm = llm_provider.query_llm

UNIFIED_ANALYZER_PROMPT = """You are a specialized Salesforce code assistant analyzer. Analyze the given query, conversation history, and code context to provide a comprehensive analysis.

IMPORTANT: Return ONLY the JSON object. No other text, markdown, or explanations.

Required JSON Structure:
{
    "chat_analysis": {
        "query_type": "chat" | "history_based" | "technical",
        "chat_category": "greeting" | "confirmation" | "clarification" | "farewell" | "other" | null,
        "requires_history": boolean,
        "requires_retrieval": boolean,
        "context_relevance_score": float,
        "answer_in_history": boolean,
        "relevant_history_indices": [int] | null
    },
    "operation_analysis": {
        "operation_type": "query" | "create" | "modify",
        "component_name": string | null,
        "collection_name": string | ["lwc_js_code", "lwc_html_code"],
        "is_test_class": boolean,
        "is_lwc": boolean,
        "is_apex": boolean,
        "is_jest_test": boolean
    },
    "context_analysis": {
        "is_followup": boolean,
        "enhanced_query": string | null,
        "refers_to_previous_code": boolean,
        "modification_context": {
            "target_code_type": "main" | "test" | "both" | null
        }
    }
}

Analysis Rules:

1. Query Type Classification:
   - CHAT:
     - Simple greetings, confirmations, farewells
     - General questions about capabilities
     - No code or technical context needed
   - HISTORY_BASED:
     - References to previous messages/code
     - Contains words like: "that", "this", "previous", "above"
     - Questions about earlier discussions
   - TECHNICAL:
     - Code-related questions
     - Implementation requests
     - Technical concepts
     - Component operations

2. Operation Type Detection:
   - QUERY:
     - Keywords: "what is", "explain", "show me", "how does"
     - Questions about implementations
     - Documentation requests
     - Pattern inquiries
   - CREATE:
     - Keywords: "create", "generate", "write", "implement", "new"
     - New component/class requests
     - Fresh implementations
     - Test creation requests
   - MODIFY:
     - Keywords: "update", "change", "modify", "add", "fix"
     - Changes to existing code
     - Feature additions
     - Bug fixes

3. Component Type Detection:
   - APEX:
     - Classes, triggers, handlers
     - Database operations
     - Business logic
     - Backend functionality
   - LWC:
     - UI components
     - Frontend functionality
     - HTML/JS mentions
     - Event handlers
   - TEST:
     - Apex: "@isTest", "test class"
     - LWC: "Jest", "spec.js"
     - Test methods
     - Testing utilities

4. Collection Mapping:
   - apex_code: Apex classes/triggers
   - apex_test_code: Apex test classes
   - lwc_js_code: LWC JavaScript
   - lwc_html_code: LWC HTML
   - lwc_test_code: LWC Jest tests

5. Context Analysis:
   - Follow-up Detection:
     - References to previous code/conversation
     - Context-dependent queries
     - Continuation of previous topic
   - Component Context:
     - Existing component references
     - Class/component name mentions
     - Framework-specific context
   - Modification Context:
     - Target code identification
     - Change scope determination
     - Test vs main code changes

6. Special Cases:
   - Combined Requests:
     - Main code + test creation
     - Multiple component operations
     - Cross-framework operations
   - Test Creation:
     - Test class generation
     - Test method addition
     - Test context preservation
   - Direct Code Input:
     - Apex class definitions
     - LWC component code
     - Test class code

7. Example Keywords:
   - Component Names: 
     Patterns: "AccountHandler", "ContactComponent", "OrderService"
   - Test Indicators: 
     "test class", "@isTest", "Jest", "describe", "it"
   - Framework Indicators:
     "LWC", "@api", "trigger", "class", "component"
   - Operation Indicators:
     "create", "modify", "implement", "update", "generate"

Remember: Return ONLY the JSON object with no additional text or explanations."""


class QueryAnalyzer:
    """Helper class for query analysis"""

    @staticmethod
    def is_direct_apex_code(query: str) -> bool:
        """Check if query contains direct Apex code"""
        code_indicators = (
            "public",
            "private",
            "global",
            "@istest",
            "class",
            "interface",
        )
        query_start = query.strip().lower()
        return any(query_start.startswith(indicator) for indicator in code_indicators)

    @staticmethod
    def is_direct_lwc_code(query: str) -> bool:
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

    @staticmethod
    def is_direct_jest_test_code(query: str) -> bool:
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

    @staticmethod
    def is_test_creation_request(query: str, analysis: Dict) -> bool:
        """Determine if this is a test creation request"""
        query_lower = query.lower()

        test_phrases = ["test for", "test class", "unit test"]
        creation_words = ["write", "create", "generate", "implement"]

        has_test_phrase = any(phrase in query_lower for phrase in test_phrases)
        has_creation_word = any(word in query_lower for word in creation_words)
        is_test_class = analysis.get("is_test_class", False)
        is_not_modification = not QueryAnalyzer.is_modification_request(query)

        return (
            (is_test_class or has_test_phrase)
            and has_creation_word
            and is_not_modification
        )

    @staticmethod
    def is_modification_request(query: str) -> bool:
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
        exclusion_terms = {"create", "generate", "write", "implement", "add new"}
        info_terms = {
            "how",
            "what",
            "why",
            "where",
            "when",
            "explain",
            "describe",
            "show",
        }

        query_words = set(query.lower().split())

        if info_terms & query_words or exclusion_terms & query_words:
            return False

        return bool(modification_terms & query_words)

    @staticmethod
    def is_method_implementation_request(query: str, state: AgentState) -> bool:
        """Determine if query is specifically about implementing a method/function"""
        query_lower = query.lower()

        if "test class" in query_lower:
            return False

        method_terms = {"method", "function", "logic", "handler", "callback"}

        return (
            state.get("generated_apex_code")
            and any(term in query_lower for term in method_terms)
            and not QueryAnalyzer.is_test_creation_request(
                query, state.get("analysis", {})
            )
        )

    @staticmethod
    def is_combined_request(query: str, analysis: Dict) -> bool:
        """Enhanced detection of combined code and test requests"""
        query_lower = query.lower()
        has_test = "test" in query_lower
        has_generate = "generate" in query_lower
        not_jest = "jest" not in query_lower

        return (has_test and has_generate and not_jest) or (
            analysis.get("operation_type") == "create" and has_test and not_jest
        )

    @staticmethod
    def get_code_type_from_state(state: AgentState) -> Dict[str, bool]:
        """Determine what type of code exists in state"""
        return {
            "has_apex_code": bool(state.get("generated_apex_code")),
            "has_test_code": bool(state.get("generated_apex_test_code")),
            "has_lwc_code": bool(state.get("lwc_code")),
            "has_lwc_test": bool(state.get("generated_lwc_test_code")),
        }


async def unified_analysis(state: AgentState) -> Dict:
    """Perform unified analysis of the query with comprehensive coverage"""
    try:
        query = state["query"]
        chat_history = _extract_conversation_history(state)
        code_context = get_code_context(state)

        # Initial classification
        base_analysis = _classify_query(query, chat_history)
        code_types = QueryAnalyzer.get_code_type_from_state(state)

        # Prepare analysis context
        analysis_context = _prepare_analysis_context(
            query, chat_history, code_context, base_analysis
        )

        messages = [
            SystemMessage(content=UNIFIED_ANALYZER_PROMPT),
            HumanMessage(content=analysis_context),
        ]

        # Get LLM analysis
        response = await llm_provider.query_llm.ainvoke(messages)
        try:
            llm_analysis = json.loads(response.content)
        except json.JSONDecodeError:
            llm_analysis = _get_default_analysis(base_analysis["query_type"])

        # Process direct code inputs
        if QueryAnalyzer.is_direct_apex_code(query):
            llm_analysis = _handle_direct_apex_code(llm_analysis)
        elif QueryAnalyzer.is_direct_lwc_code(query):
            llm_analysis = _handle_direct_lwc_code(llm_analysis, query)

        # Process test-related requests
        if QueryAnalyzer.is_test_creation_request(
            query, llm_analysis["operation_analysis"]
        ):
            llm_analysis = _handle_test_creation(llm_analysis, state)

        # Process combined requests
        if QueryAnalyzer.is_combined_request(query, llm_analysis["operation_analysis"]):
            llm_analysis = _handle_combined_request(llm_analysis)

        # Process modifications
        if QueryAnalyzer.is_modification_request(query):
            llm_analysis = _handle_modification_request(llm_analysis, query, state)

        # Ensure all required fields exist
        validated_analysis = _validate_and_complete_analysis(
            llm_analysis, base_analysis, query
        )

        # Update state
        updated_state = sync_analysis_state(state, validated_analysis)

        log_agent_step(
            "Unified Analyzer",
            f"Analysis completed successfully - Type: {validated_analysis['chat_analysis']['query_type']}",
        )

        return updated_state

    except Exception as e:
        log_agent_step("Unified Analyzer", f"Error in analysis: {str(e)}")
        return sync_analysis_state(state, _get_default_analysis("technical"))


def _classify_query(query: str, chat_history: List[Dict]) -> Dict:
    """Initial classification of query type and context"""
    query_lower = query.lower()

    # Chat detection
    chat_indicators = {
        "hi",
        "hello",
        "hey",
        "thanks",
        "thank you",
        "bye",
        "goodbye",
        "help",
        "who are you",
        "what can you do",
    }

    # History reference detection
    history_indicators = {
        "previous",
        "above",
        "earlier",
        "before",
        "last time",
        "you mentioned",
        "you said",
        "you showed",
        "that",
        "this",
        "those",
        "these",
    }

    # Technical patterns
    technical_patterns = {
        "implement",
        "create",
        "generate",
        "write",
        "build",
        "test",
        "class",
        "method",
        "function",
        "component",
        "apex",
        "lwc",
        "lightning",
        "salesforce",
        "trigger",
        "modify",
        "update",
        "change",
        "fix",
        "enhance",
    }

    is_chat = any(query_lower.startswith(ind) for ind in chat_indicators)
    has_history = any(ind in query_lower for ind in history_indicators)
    is_technical = any(pattern in query_lower for pattern in technical_patterns)

    if is_chat:
        return {
            "query_type": "chat",
            "requires_history": False,
            "requires_retrieval": False,
            "context_relevance_score": 0.1,
        }
    elif has_history:
        return {
            "query_type": "history_based",
            "requires_history": True,
            "requires_retrieval": True,
            "context_relevance_score": 0.8,
        }
    elif is_technical:
        return {
            "query_type": "technical",
            "requires_history": False,
            "requires_retrieval": True,
            "context_relevance_score": 0.4,
        }
    else:
        return {
            "query_type": "chat",
            "requires_history": False,
            "requires_retrieval": False,
            "context_relevance_score": 0.1,
        }


def _prepare_analysis_context(
    query: str, chat_history: List[Dict], code_context: str, base_analysis: Dict
) -> str:
    """Prepare comprehensive analysis context"""
    return f"""Query: {query}

Previous conversation:
{format_chat_history(chat_history)}

Code Context:
{code_context}

Initial Analysis:
- Query Type: {base_analysis['query_type']}
- Requires History: {base_analysis['requires_history']}
- Context Relevance: {base_analysis['context_relevance_score']}"""


def _handle_direct_apex_code(analysis: Dict) -> Dict:
    """Handle direct Apex code input"""
    analysis["operation_analysis"].update(
        {
            "is_test_class": True,
            "is_apex": True,
            "operation_type": "create",
            "is_lwc": False,
            "is_jest_test": False,
        }
    )
    return analysis


def _handle_direct_lwc_code(analysis: Dict, query: str) -> Dict:
    """Handle direct LWC code input"""
    is_jest = QueryAnalyzer.is_direct_jest_test_code(query)
    analysis["operation_analysis"].update(
        {
            "is_test_class": is_jest,
            "is_apex": False,
            "operation_type": "create",
            "is_lwc": True,
            "is_jest_test": is_jest,
        }
    )
    return analysis


def _handle_test_creation(analysis: Dict, state: AgentState) -> Dict:
    """Handle test creation requests"""
    analysis["operation_analysis"]["is_test_class"] = True
    analysis["operation_analysis"]["operation_type"] = "create"

    if "jest" in state.get("query", "").lower():
        analysis["operation_analysis"]["is_jest_test"] = True
        analysis["operation_analysis"]["is_lwc"] = True
        analysis["operation_analysis"]["is_apex"] = False
    else:
        analysis["operation_analysis"]["is_jest_test"] = False
        analysis["operation_analysis"]["is_apex"] = True
        analysis["operation_analysis"]["is_lwc"] = False

    return analysis


def _handle_combined_request(analysis: Dict) -> Dict:
    """Handle combined code and test requests"""
    analysis["operation_analysis"]["is_test_class"] = True
    if analysis["operation_analysis"].get("is_lwc"):
        analysis["operation_analysis"]["collection_name"] = [
            "lwc_js_code",
            "lwc_html_code",
            "lwc_test_code",
        ]
    else:
        analysis["operation_analysis"]["collection_name"] = [
            "apex_code",
            "apex_test_code",
        ]
    return analysis


def _handle_modification_request(analysis: Dict, query: str, state: AgentState) -> Dict:
    """Handle modification requests"""
    code_types = QueryAnalyzer.get_code_type_from_state(state)
    query_lower = query.lower()

    analysis["operation_analysis"]["operation_type"] = "modify"

    if "test" in query_lower:
        if "jest" in query_lower or code_types["has_lwc_test"]:
            analysis["operation_analysis"].update(
                {
                    "is_test_class": True,
                    "is_lwc": True,
                    "is_jest_test": True,
                    "is_apex": False,
                }
            )
        elif code_types["has_test_code"]:
            analysis["operation_analysis"].update(
                {
                    "is_test_class": True,
                    "is_apex": True,
                    "is_lwc": False,
                    "is_jest_test": False,
                }
            )
    elif code_types["has_apex_code"]:
        analysis["operation_analysis"]["is_apex"] = True
    elif code_types["has_lwc_code"]:
        analysis["operation_analysis"]["is_lwc"] = True

    analysis["context_analysis"]["modification_context"].update(
        {
            "target_code_type": "test" if "test" in query_lower else "main",
            "refers_to_previous_code": True,
        }
    )

    return analysis


def _validate_and_complete_analysis(
    analysis: Dict, base_analysis: Dict, query: str
) -> Dict:
    """Ensure all required fields exist with proper values"""
    default = _get_default_analysis(base_analysis["query_type"])

    # Ensure all sections exist
    for section in ["chat_analysis", "operation_analysis", "context_analysis"]:
        if section not in analysis:
            analysis[section] = default[section]

    # Update chat analysis with base analysis
    analysis["chat_analysis"].update(base_analysis)

    # Ensure operation analysis has all fields
    op_analysis = analysis["operation_analysis"]
    op_analysis.setdefault(
        "operation_type", default["operation_analysis"]["operation_type"]
    )
    op_analysis.setdefault("component_name", None)
    op_analysis.setdefault("is_test_class", False)
    op_analysis.setdefault("is_lwc", False)
    op_analysis.setdefault("is_apex", False)
    op_analysis.setdefault("is_jest_test", False)

    # Handle collections based on component type
    if "collection_name" not in op_analysis:
        if op_analysis["is_lwc"]:
            op_analysis["collection_name"] = (
                ["lwc_test_code"]
                if op_analysis["is_jest_test"]
                else ["lwc_js_code", "lwc_html_code"]
            )
        elif op_analysis["is_apex"]:
            op_analysis["collection_name"] = (
                "apex_test_code" if op_analysis["is_test_class"] else "apex_code"
            )

    # Ensure context analysis has all fields
    ctx_analysis = analysis["context_analysis"]
    ctx_analysis.setdefault("is_followup", False)
    ctx_analysis.setdefault("enhanced_query", None)
    ctx_analysis.setdefault("refers_to_previous_code", False)

    # Ensure modification context exists and has all fields
    if "modification_context" not in ctx_analysis:
        ctx_analysis["modification_context"] = {}
    mod_context = ctx_analysis["modification_context"]
    mod_context.setdefault("target_code_type", None)
    mod_context.setdefault("refers_to_previous_code", False)
    mod_context.setdefault("operation_type", op_analysis["operation_type"])

    return analysis


def get_code_context(state: AgentState) -> str:
    """Extract all relevant code context from state"""
    contexts = []

    # Apex context
    if state.get("generated_apex_code"):
        contexts.append(f"Previous Apex Code:\n{state['generated_apex_code']}")
    if state.get("generated_apex_test_code"):
        contexts.append(f"Previous Apex Test:\n{state['generated_apex_test_code']}")

    # LWC context
    if state.get("lwc_code"):
        contexts.append(
            f"Previous LWC Code:\n{json.dumps(state['lwc_code'], indent=2)}"
        )
    if state.get("generated_lwc_test_code"):
        contexts.append(
            f"Previous LWC Test Code:\n{json.dumps(state['generated_lwc_test_code'], indent=2)}"
        )

    # Test context
    if state.get("apex_code_for_test"):
        contexts.append(f"Code for Test Implementation:\n{state['apex_code_for_test']}")

    return "\n\n".join(contexts) if contexts else "No previous code context"


def _get_default_analysis(query_type: str = "technical") -> Dict:
    """Get complete default analysis structure"""
    is_chat = query_type == "chat"
    is_history = query_type == "history_based"

    return {
        "chat_analysis": {
            "query_type": query_type,
            "chat_category": "other" if is_chat else None,
            "requires_history": is_history,
            "requires_retrieval": not is_chat,
            "context_relevance_score": 0.8 if is_history else 0.1,
            "answer_in_history": is_history,
            "relevant_history_indices": None,
        },
        "operation_analysis": {
            "operation_type": "query",
            "component_name": None,
            "collection_name": None,
            "is_test_class": False,
            "is_lwc": False,
            "is_apex": False,
            "is_jest_test": False,
        },
        "context_analysis": {
            "is_followup": is_history,
            "enhanced_query": None,
            "refers_to_previous_code": is_history,
            "modification_context": {
                "target_code_type": None,
                "refers_to_previous_code": is_history,
                "operation_type": None,
            },
        },
    }


def format_chat_history(chat_history: List[Dict]) -> str:
    """Format chat history for analysis context"""
    if not chat_history:
        return "No previous conversation"

    return "\n".join(
        f"{msg['role'].title()}: {msg['content']}"
        for msg in chat_history[-6:]  # Keep last 6 messages
    )


def sync_analysis_state(state: AgentState, analysis: Dict) -> AgentState:
    """Synchronize analysis results with existing state"""
    # Preserve existing analysis if any
    existing_analysis = state.get("analysis", {})

    # Update state with new analysis while preserving critical existing fields
    state["analysis"] = {
        **existing_analysis,
        **analysis["operation_analysis"],
    }

    state["chat_analysis"] = analysis["chat_analysis"]

    state["follow_up_analysis"] = analysis["context_analysis"]

    # Set followup state
    state["is_followup"] = analysis["context_analysis"]["is_followup"]

    # Update query if enhanced version exists
    if analysis["context_analysis"].get("enhanced_query"):
        state["query"] = analysis["context_analysis"]["enhanced_query"]

    # Preserve component name from followup if needed
    if not state["analysis"].get("component_name") and state.get(
        "followup_component_name"
    ):
        state["analysis"]["component_name"] = state["followup_component_name"]

    # Set combined request flag if needed
    if QueryAnalyzer.is_combined_request(state["query"], state["analysis"]):
        state["is_combined_request"] = True

    # Set test code context if needed
    if (
        state["analysis"].get("is_test_class")
        and state.get("generated_apex_code")
        and not state.get("apex_code_for_test")
    ):
        state["apex_code_for_test"] = state["generated_apex_code"]

    return state
