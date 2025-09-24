from typing import Dict, Optional, List, Tuple
import json
import re
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from src.core.types import AgentState
from src.utils.logging import log_agent_step
from src.core.llm import LLMProvider

llm_provider = LLMProvider()
llm = llm_provider.llm
query_llm = llm_provider.query_llm


async def is_continuation_request(query: str) -> bool:
    """Enhanced detection of genuine continuation requests vs modification/enhancement requests"""

    continuation_prompt = """Determine if this is SPECIFICALLY a request to continue an incomplete or cut-off response.

Key Guidelines:
1. Return TRUE only if the user is explicitly asking to:
   - Continue a cut-off or incomplete response
   - Complete an unfinished response
   - Proceed with the remaining part of a response that was stopped mid-way

2. Return FALSE for:
   - Requests to modify/enhance existing code
   - Requests to add new features/functionality
   - Follow-up questions about previous responses
   - Requests to refine or improve previous code
   - Requests to extend functionality
   - Questions about previous explanations

Examples - TRUE cases:
- "Please continue from where you left off"
- "Can you complete the rest of the response?"
- "Please proceed with the remaining implementation"
- "You were cut off, can you continue?"
- "Please finish generating the rest of the code"

Examples - FALSE cases:
- "Can you add error handling to this code?"
- "Please refine the class to include additional members"
- "Could you modify this to handle bulk processing?"
- "Can you enhance this with better logging?"
- "Please add documentation to the methods"
- "Could you improve the exception handling?"
- "Can you refactor this to use a different pattern?"
- "Please update the class with new fields"
- "Can you extend this class with more functionality?"
- "Add validation checks to the method"

Think step by step:
1. Is this asking to continue something that was interrupted?
2. Or is it asking for modifications/improvements?
3. Look for explicit continuation keywords vs modification keywords

Respond with ONLY 'true' or 'false' (lowercase).

Query: {query}
Response:"""

    try:
        # Preprocessing to check for strong continuation indicators
        query_lower = query.lower()
        explicit_continue_phrases = [
            "you were cut off",
            "got cut off",
            "continue from where",
            "continue where",
            "finish generating",
            "complete the rest",
            "proceed with the remaining",
            "continue with the rest",
        ]

        # Quick return for explicit continuation phrases
        if any(phrase in query_lower for phrase in explicit_continue_phrases):
            return True

        # Check for modification indicators that should immediately return False
        modification_indicators = [
            "add",
            "modify",
            "update",
            "change",
            "enhance",
            "improve",
            "refine",
            "refactor",
            "extend",
            "include",
        ]
        if any(indicator in query_lower for indicator in modification_indicators):
            return False

        # Use LLM for more nuanced cases
        response = await llm_provider.query_llm.ainvoke(
            [HumanMessage(content=continuation_prompt.format(query=query))]
        )
        result = response.content.strip().lower() == "true"

        log_agent_step(
            "Continuation Detection",
            f"Query: {query}\nDetected as continuation: {result}",
        )
        return result

    except Exception as e:
        log_agent_step(
            "Continuation Detection",
            f"Error in detection: {str(e)}. Defaulting to false.",
        )
        return False


async def get_last_incomplete_response(state: AgentState) -> Optional[Dict]:
    """Enhanced method to get the last incomplete response using multiple sources"""
    try:
        # First try state values
        state_response = _get_response_from_state(state)
        if state_response:
            return state_response

        # If no state values, analyze message history
        message_response = await _get_response_from_messages(state)
        if message_response:
            return message_response

        return None
    except Exception as e:
        log_agent_step("Continuation Handler", f"Error getting last response: {str(e)}")
        return None


def _get_response_from_state(state: AgentState) -> Optional[Dict]:
    """Get response from state values with code completion check"""
    response_mapping = [
        ("final_response", "general"),
        ("generated_apex_code", "apex_code"),
        ("generated_apex_test_code", "apex_test"),
        ("lwc_code", "lwc"),
        ("generated_lwc_test_code", "lwc_test"),
    ]

    for state_key, response_type in response_mapping:
        content = state.get(state_key)
        if content:
            if _check_code_completion(str(content)):
                return {"content": content, "type": response_type, "source": "state"}

    return None


async def _get_response_from_messages(state: AgentState) -> Optional[Dict]:
    """Extract last incomplete response from message history"""
    if not state.get("messages"):
        return None

    # Get last assistant message and user message pair
    last_exchange = _get_last_message_exchange(state["messages"])
    if not last_exchange:
        return None

    last_assistant_msg, last_user_msg = last_exchange

    # Analyze the last response for incompleteness
    response_info = await _analyze_response_completion(
        last_assistant_msg.content, last_user_msg.content if last_user_msg else None
    )

    if response_info["is_incomplete"]:
        return {
            "content": last_assistant_msg.content,
            "type": response_info["response_type"],
            "source": "messages",
            "completion_indicator": response_info["completion_indicator"],
        }

    return None


def _get_last_message_exchange(
    messages: List,
) -> Optional[Tuple[AIMessage, Optional[HumanMessage]]]:
    """Get the last assistant-user message pair"""
    last_assistant_msg = None
    last_user_msg = None

    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and not last_assistant_msg:
            last_assistant_msg = msg
        elif isinstance(msg, HumanMessage) and last_assistant_msg and not last_user_msg:
            last_user_msg = msg
            break

    return (last_assistant_msg, last_user_msg) if last_assistant_msg else None


async def _analyze_response_completion(
    content: str, user_query: Optional[str] = None
) -> Dict:
    """Analyze if a response is incomplete and determine its type"""
    prompt = SystemMessage(
        content="""Analyze if this response is incomplete and determine its type.
    Consider:
    1. Code completion: Check for unmatched brackets, incomplete class/method definitions
    2. Natural language: Look for cut-off sentences, ellipsis, or continuation markers
    3. Response context: Consider if the response fully addresses the query intention
    
    Return JSON with:
    {
        "is_incomplete": boolean,
        "completion_indicator": string describing why it's considered incomplete,
        "response_type": "apex_code" | "apex_test" | "lwc" | "lwc_test" | "general"
    }"""
    )

    context = f"User Query: {user_query}\n" if user_query else ""
    context += f"Response to analyze:\n{content}"

    response = await llm_provider.query_llm.ainvoke([prompt, HumanMessage(content=context)])

    try:
        return json.loads(response.content)
    except:
        # Fallback to basic analysis if LLM parsing fails
        is_incomplete = _check_code_completion(content)
        response_type = _determine_response_type(content)
        return {
            "is_incomplete": is_incomplete,
            "completion_indicator": (
                "Basic analysis fallback" if is_incomplete else None
            ),
            "response_type": response_type,
        }


def _check_code_completion(content: str) -> bool:
    """Enhanced code completion check"""
    content = str(content)

    # Check for basic code block completion
    brace_stack = []
    bracket_stack = []
    paren_stack = []
    in_string = False
    string_char = None

    for i, char in enumerate(content):
        # Handle string literals
        if char in ["'", '"'] and (i == 0 or content[i - 1] != "\\"):
            if not in_string:
                in_string = True
                string_char = char
            elif string_char == char:
                in_string = False
            continue

        if not in_string:
            if char == "{":
                brace_stack.append(i)
            elif char == "}" and brace_stack:
                brace_stack.pop()
            elif char == "[":
                bracket_stack.append(i)
            elif char == "]" and bracket_stack:
                bracket_stack.pop()
            elif char == "(":
                paren_stack.append(i)
            elif char == ")" and paren_stack:
                paren_stack.pop()

    has_unclosed_blocks = bool(brace_stack or bracket_stack or paren_stack)

    # Check for incomplete patterns
    code_patterns = {
        "class": r"class\s+\w+\s*{?\s*$",
        "method": r"(public|private|protected)\s+\w+\s+\w+\s*\(.*\)\s*{?\s*$",
        "variable": r"(let|const|var)\s+\w+\s*=\s*$",
        "return": r"return\s+[^;]*$",
        "if": r"if\s*\([^)]*\)\s*{?\s*$",
        "function": r"function\s+\w+\s*\([^)]*\)\s*{?\s*$",
    }

    has_incomplete_pattern = any(
        re.search(pattern, content.strip(), re.MULTILINE)
        for pattern in code_patterns.values()
    )

    # Check for trailing incomplete indicators
    trailing_indicators = ["...", "=>", "+", "-", "*", "/", "&&", "||", "?", ":"]
    has_trailing_indicator = any(
        content.strip().endswith(indicator) for indicator in trailing_indicators
    )

    return has_unclosed_blocks or has_incomplete_pattern or has_trailing_indicator


def _determine_response_type(content: str) -> str:
    """Determine response type based on content patterns"""
    content_lower = content.lower()

    # Check for test patterns
    if "@istest" in content_lower or "testmethod" in content_lower:
        return "apex_test"
    elif "describe(" in content_lower or "it(" in content_lower:
        return "lwc_test"

    # Check for LWC patterns
    if "@track" in content_lower or "@api" in content_lower or "<template>" in content:
        return "lwc"

    # Check for Apex patterns
    if any(
        word in content_lower
        for word in ["public class", "private class", "@auraenabled"]
    ):
        return "apex_code"

    return "general"


async def prepare_continuation_context(state: AgentState) -> str:
    """Prepare enhanced context for continuation"""
    last_response = await get_last_incomplete_response(state)
    if not last_response:
        return ""

    context_parts = []
    response_type = last_response["type"]

    # Add the incomplete response
    context_parts.append(
        "Previous Incomplete Response:\n" + str(last_response["content"])
    )

    # Add relevant chunks based on response type
    if response_type == "apex_code" and state.get("context_chunks"):
        chunks = state["context_chunks"]
        if isinstance(chunks, list):
            context_parts.append(
                "\nRelevant Context:\n"
                + "\n".join(chunk.page_content for chunk in chunks)
            )
    elif response_type == "apex_test" and state.get("test_context_chunks"):
        chunks = state["test_context_chunks"]
        if isinstance(chunks, list):
            context_parts.append(
                "\nTest Context:\n" + "\n".join(chunk.page_content for chunk in chunks)
            )
    elif response_type == "lwc" and state.get("context_chunks"):
        chunks = state["context_chunks"]
        if isinstance(chunks, dict):
            for chunk_type, chunk_list in chunks.items():
                if chunk_list:
                    context_parts.append(
                        f"\n{chunk_type.upper()} Context:\n"
                        + "\n".join(chunk.page_content for chunk in chunk_list)
                    )

    # Add conversation context
    conversation_context = _get_conversation_context(state)
    if conversation_context:
        context_parts.append(conversation_context)

    return "\n\n".join(context_parts)


def _get_conversation_context(state: AgentState) -> str:
    """Extract relevant conversation context"""
    if not state.get("messages"):
        return ""

    conversation = []
    for msg in state["messages"][-4:]:  # Last 2 exchanges
        if isinstance(msg, (HumanMessage, AIMessage)):
            role = "human" if isinstance(msg, HumanMessage) else "assistant"
            content = _clean_message_content(msg.content)
            conversation.append(f"{role}: {content}")

    return "\nConversation Context:\n" + "\n".join(conversation) if conversation else ""


def _clean_message_content(content: str) -> str:
    """Clean and format message content"""
    # Remove common prefixes
    content = content.strip()
    content = content.removeprefix("Human:").removeprefix("Assistant:").strip()

    # Preserve code blocks
    if "```" in content:
        parts = []
        in_code = False
        for line in content.split("\n"):
            if line.startswith("```"):
                in_code = not in_code
                parts.append(line)
            elif in_code or _has_technical_content(line):
                parts.append(line)
        content = "\n".join(parts)

    return content


def _has_technical_content(line: str) -> bool:
    """Check if line contains technical content"""
    technical_patterns = [
        r"class\s+\w+",
        r"@\w+",
        r"function\s+\w+",
        r"public|private|protected",
        r"import\s+",
        r"<\w+>",
        r"\w+\(\)",
        r"return\s+",
        r"if\s*\(",
        r"for\s*\(",
    ]

    return any(re.search(pattern, line) for pattern in technical_patterns)


def get_continuation_prompt(response_type: str) -> str:
    """Get appropriate continuation prompt based on response type"""
    prompts = {
        "apex_code": (
            "Continue generating the Apex code implementation from where it was left off. "
            "Maintain consistency with the previously generated code and context. "
            "Ensure proper code structure and completion of any incomplete methods or classes."
        ),
        "apex_test": (
            "Continue generating the Apex test code from where it was left off. "
            "Ensure consistency with test methods and patterns established in the previous response. "
            "Complete any incomplete test methods and maintain proper test coverage."
        ),
        "lwc": (
            "Continue generating the Lightning Web Component code from where it was left off. "
            "Maintain consistency with the previously generated JavaScript and HTML components. "
            "Ensure proper component structure and completion of any incomplete features."
        ),
        "lwc_test": (
            "Continue generating the Jest test code from where it was left off. "
            "Maintain consistency with test suites and assertions established in the previous response. "
            "Complete any incomplete test cases and ensure proper test coverage."
        ),
        "general": (
            "Continue the previous explanation from where it was left off. "
            "Maintain consistency with the context and previous response. "
            "Ensure all points are fully addressed and explained."
        ),
    }
    return prompts.get(response_type, prompts["general"])
