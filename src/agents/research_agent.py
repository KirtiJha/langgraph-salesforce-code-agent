import re
from typing import List, Union, Dict, Any, Optional
import dataclasses
from langchain_core.documents import Document
import numpy as np
from src.utils.logging import log_agent_step, log_state_update
from src.core.llm import LLMProvider
from src.core.types import AgentState
from langchain_core.runnables import RunnableConfig

llm_provider = LLMProvider()
llm = llm_provider.llm
query_llm = llm_provider.query_llm
stream_llm = llm_provider.stream_llm
gen_llm = llm_provider.gen_llm


# ===========================
# Main Entry Point Functions
# ===========================


async def generate_comprehensive_prompt(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config=RunnableConfig,
    existing_code: Optional[str | List | Dict] = None,
) -> str:
    """
    Generate a comprehensive implementation plan by routing to specialized flow handlers.

    This function determines the type of task being requested and routes to the appropriate
    specialized method for focused implementation planning.

    Args:
        state: Agent state containing user query and analysis
        chunks: Retrieved chunks from langgraph 'context_chunks' state
        conversation_history: Previous conversation context
        config: Runnable configuration
        existing_code: Optional code to be explained or modified

    Returns:
        A task-specific implementation plan wrapped in analysis tags
    """
    try:
        log_agent_step("Prompt Generation", "Starting specialized prompt generation")

        # Get analysis information to determine the task type
        analysis = state.get("analysis", {})
        operation_type = analysis.get("operation_type", "query")
        is_apex = analysis.get("is_apex", False)
        is_lwc = analysis.get("is_lwc", False)
        is_test_class = analysis.get("is_test_class", False)
        is_jest_test = analysis.get("is_jest_test", False)

        # Route to specialized methods based on task type
        if is_apex and operation_type == "query":
            return await generate_apex_explanation_plan(
                state, chunks, conversation_history, config, existing_code
            )
        elif is_apex and operation_type == "create" and not is_test_class:
            return await generate_apex_generation_plan(
                state, chunks, conversation_history, config
            )
        elif is_apex and operation_type == "modify" and not is_test_class:
            return await generate_apex_modification_plan(
                state, chunks, conversation_history, config
            )
        elif is_apex and operation_type in ["create", "modify"] and is_test_class:
            return await generate_apex_test_plan(
                state, chunks, conversation_history, config
            )
        elif is_lwc and operation_type == "query":
            return await generate_lwc_explanation_plan(
                state, chunks, conversation_history, config
            )
        elif is_lwc and operation_type == "create" and not is_jest_test:
            return await generate_lwc_generation_plan(
                state, chunks, conversation_history, config
            )
        elif is_lwc and operation_type == "modify" and not is_jest_test:
            return await generate_lwc_modification_plan(
                state, chunks, conversation_history, config
            )
        elif is_lwc and operation_type in ["create", "modify"] and is_jest_test:
            return await generate_lwc_jest_test_plan(
                state, chunks, conversation_history, config
            )
        else:
            # Fallback to general implementation plan
            return await _generate_general_implementation_plan(
                state, chunks, conversation_history, config
            )

    except Exception as e:
        log_agent_step("Prompt Generation", f"Error generating plan: {str(e)}")
        return ""


# ===========================
# Apex Flow Specialized Methods
# ===========================


async def generate_apex_explanation_plan(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    existing_code: Optional[str] = None,
) -> str:
    """Generate analytical guidance plan to support Apex code explanation."""

    context_chunks = chunks or state.get("context_chunks", [])
    user_query = state["query"] or state.get("original_query")
    formatted_context = _format_context_chunks(context_chunks)

    # Get existing or generated code for explanation
    code_to_explain = (
        existing_code
        or state.get("generated_apex_code")
        or state.get("apex_code_for_test")
        or ""
    )

    # Include conversation history if available
    conversation_context = _format_conversation_history(conversation_history)

    prompt = f"""USER REQUEST: {user_query}

CODE TO ANALYZE:
{code_to_explain}

CONTEXT:
{formatted_context}{conversation_context}

Briefly identify the key elements to explain in this code:
- Main classes/methods and their purpose
- Core business logic and data flow
- Key Salesforce objects/features used
- Notable patterns or techniques

Consider any previous conversation context when planning the explanation approach.
Keep response under 200 words. Focus only on what's actually in the code.
STRICT RULE: ALWAYS Wrap response within <start analysis> and <end analysis> tags. For example, <start analysis> ...Response... <end analysis>.
DONT use any other tags or formats."""

    try:
        response = await llm_provider.gen_llm.ainvoke(prompt, config=config)
        return response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        log_agent_step("Apex Explanation", f"Model invocation failed: {str(e)}")
        return f"<start analysis>Unable to generate explanation plan due to error: {str(e)}<end analysis>"


async def generate_apex_generation_plan(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    **additional_inputs,
) -> str:
    """Generate focused implementation plan for Apex code generation."""

    context_chunks = chunks or state.get("context_chunks", [])
    user_query = state["query"] or state.get("original_query")
    formatted_context = _format_context_chunks(context_chunks)

    # Include conversation history if available
    conversation_context = _format_conversation_history(conversation_history)

    prompt = f"""USER REQUEST: {user_query}

AVAILABLE CONTEXT:
{formatted_context}{conversation_context}

Think about this implementation:
1. What Apex classes/methods need to be created?
2. Which Salesforce objects and fields are involved?
3. What existing code from context can be reused or extended?
4. Are there any specific patterns or integrations needed?

Consider any previous conversation context to build upon earlier discussions.
Provide a brief implementation approach (max 250 words) focusing on code structure and components.
No code examples needed, just describe what to build.
STRICT RULE: ALWAYS Wrap response within <start analysis> and <end analysis> tags. For example, <start analysis> ...Response... <end analysis>."""

    try:
        response = await llm_provider.gen_llm.ainvoke(prompt, config=config)
        return response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        log_agent_step("Apex Generation", f"Model invocation failed: {str(e)}")
        return f"<start analysis>Unable to generate implementation plan due to error: {str(e)}<end analysis>"


async def generate_apex_modification_plan(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    existing_code: Optional[str] = None,
    modification_requirements: Optional[str] = None,
) -> str:
    """Generate focused implementation plan for Apex code modification."""

    context_chunks = chunks or state.get("context_chunks", [])
    user_query = state["query"] or state.get("original_query")
    formatted_context = _format_context_chunks(context_chunks)

    # Get existing code for modification
    code_to_modify = (
        existing_code
        or state.get("generated_apex_code")
        or state.get("apex_code_for_test")
        or ""
    )

    # Include conversation history if available
    conversation_context = _format_conversation_history(conversation_history)

    prompt = f"""USER REQUEST: {user_query}

EXISTING CODE:
{code_to_modify}

CONTEXT:
{formatted_context}{conversation_context}

Briefly outline the modifications needed:
1. What specific parts need to change?
2. What new functionality should be added?
3. What existing functionality should be preserved?
4. Any dependencies to consider from the context?

Consider any previous conversation context to understand the full modification requirements.
Keep response under 200 words, focusing on concrete changes.
STRICT RULE: ALWAYS Wrap response within <start analysis> and <end analysis> tags. For example, <start analysis> ...Response... <end analysis>."""

    try:
        response = await llm_provider.gen_llm.ainvoke(prompt, config=config)
        return response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        log_agent_step("Apex Modification", f"Model invocation failed: {str(e)}")
        return f"<start analysis>Unable to generate modification plan due to error: {str(e)}<end analysis>"


async def generate_apex_test_plan(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    target_code: Optional[str] = None,
    test_requirements: Optional[str] = None,
    mocking_strategy: Optional[str] = None,
) -> str:
    """Generate focused implementation plan for Apex test creation/modification."""

    context_chunks = chunks or state.get("context_chunks", [])
    user_query = state["query"] or state.get("original_query")
    formatted_context = _format_context_chunks(context_chunks)

    # Get target code for testing
    code_under_test = (
        target_code
        or state.get("apex_code_for_test")
        or state.get("generated_apex_code")
        or ""
    )

    # Determine if this is modification of existing tests
    operation_type = state.get("analysis", {}).get("operation_type", "create")
    existing_test_code = (
        state.get("generated_apex_test_code", "") if operation_type == "modify" else ""
    )

    # Include conversation history if available
    conversation_context = _format_conversation_history(conversation_history)

    prompt = f"""USER REQUEST: {user_query}

CODE TO TEST:
{code_under_test}

{"EXISTING TEST: " + existing_test_code if existing_test_code else ""}

CONTEXT:
{formatted_context}{conversation_context}

Plan the test implementation:
1. What test methods are needed?
2. What test data should be created?
3. Which methods/scenarios need coverage?
4. Any mocking or test utilities from context to reuse?

Consider any previous conversation context for test strategy and requirements.
Keep response under 200 words, focus on test structure and coverage approach.
STRICT RULE: ALWAYS Wrap response within <start analysis> and <end analysis> tags. For example, <start analysis> ...Response... <end analysis>."""

    try:
        response = await llm_provider.gen_llm.ainvoke(prompt, config=config)
        return response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        log_agent_step("Apex Test Planning", f"Model invocation failed: {str(e)}")
        return f"<start analysis>Unable to generate test plan due to error: {str(e)}<end analysis>"


# ===========================
# LWC Flow Specialized Methods
# ===========================


async def generate_lwc_explanation_plan(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    existing_lwc_code: Optional[Dict[str, str]] = None,
) -> str:
    """Generate analytical guidance plan to support LWC component explanation."""

    context_chunks = chunks or state.get("context_chunks", [])
    user_query = state["query"] or state.get("original_query")
    formatted_context = _format_context_chunks(context_chunks)

    # Get LWC code for explanation
    lwc_code = existing_lwc_code or state.get("lwc_code", {})
    html_code = lwc_code.get("html", "")
    js_code = lwc_code.get("js", "")
    css_code = lwc_code.get("css", "")

    # Include conversation history if available
    conversation_context = _format_conversation_history(conversation_history)

    prompt = f"""USER REQUEST: {user_query}

LWC HTML:
{html_code}

LWC JS:
{js_code}

{"LWC CSS: " + css_code if css_code else ""}

CONTEXT:
{formatted_context}{conversation_context}

Identify key elements to explain:
- Component structure and template features
- JavaScript functionality and data handling
- Component interactions and events
- Any notable patterns or integrations

Consider any previous conversation context when planning the explanation approach.
Keep response under 200 words, focus on what's actually implemented.
STRICT RULE: ALWAYS Wrap response within <start analysis> and <end analysis> tags. For example, <start analysis> ...Response... <end analysis>."""

    try:
        response = await llm_provider.gen_llm.ainvoke(prompt, config=config)
        return response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        log_agent_step("LWC Explanation", f"Model invocation failed: {str(e)}")
        return f"<start analysis>Unable to generate explanation plan due to error: {str(e)}<end analysis>"


async def generate_lwc_generation_plan(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    **additional_inputs,
) -> str:
    """Generate focused implementation plan for LWC component generation."""

    context_chunks = chunks or state.get("context_chunks", [])
    user_query = state["query"] or state.get("original_query")
    formatted_context = _format_context_chunks(context_chunks)

    # Include conversation history if available
    conversation_context = _format_conversation_history(conversation_history)

    prompt = f"""USER REQUEST: {user_query}

AVAILABLE CONTEXT:
{formatted_context}{conversation_context}

Think about this LWC implementation:
1. What component structure is needed (template, controller)?
2. Which Lightning base components or SLDS to use?
3. What data handling (wire adapters, Apex methods)?
4. Any existing components from context to extend or reference?

Consider any previous conversation context to build upon earlier discussions.
Provide a brief approach (max 250 words) for the component structure.
No code needed, just describe the component architecture.
STRICT RULE: ALWAYS Wrap response within <start analysis> and <end analysis> tags. For example, <start analysis> ...Response... <end analysis>."""

    try:
        response = await llm_provider.gen_llm.ainvoke(prompt, config=config)
        return response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        log_agent_step("LWC Generation", f"Model invocation failed: {str(e)}")
        return f"<start analysis>Unable to generate implementation plan due to error: {str(e)}<end analysis>"


async def generate_lwc_modification_plan(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    existing_lwc_code: Optional[Dict[str, str]] = None,
    modification_requirements: Optional[str] = None,
) -> str:
    """Generate focused implementation plan for LWC component modification."""

    context_chunks = chunks or state.get("context_chunks", [])
    user_query = state["query"] or state.get("original_query")
    formatted_context = _format_context_chunks(context_chunks)

    # Get existing LWC code for modification
    lwc_code = existing_lwc_code or state.get("lwc_code", {})

    # Include conversation history if available
    conversation_context = _format_conversation_history(conversation_history)

    prompt = f"""USER REQUEST: {user_query}

EXISTING LWC:
HTML: {lwc_code.get("html", "")}
JS: {lwc_code.get("js", "")}
{"CSS: " + lwc_code.get("css", "") if lwc_code.get("css") else ""}

CONTEXT:
{formatted_context}{conversation_context}

Outline the modifications:
1. What template changes are needed?
2. What JavaScript functionality to add/modify?
3. Any new data handling or events?
4. Components from context to integrate?

Consider any previous conversation context to understand the full modification requirements.
Keep response under 200 words, focus on specific changes.
STRICT RULE: ALWAYS Wrap response within <start analysis> and <end analysis> tags. For example, <start analysis> ...Response... <end analysis>."""

    try:
        response = await llm_provider.gen_llm.ainvoke(prompt, config=config)
        return response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        log_agent_step("LWC Modification", f"Model invocation failed: {str(e)}")
        return f"<start analysis>Unable to generate modification plan due to error: {str(e)}<end analysis>"


async def generate_lwc_jest_test_plan(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    target_lwc_code: Optional[Dict[str, str]] = None,
    test_requirements: Optional[str] = None,
    testing_scenarios: Optional[List[str]] = None,
) -> str:
    """Generate focused implementation plan for LWC Jest test creation/modification."""

    context_chunks = chunks or state.get("context_chunks", [])
    user_query = state["query"] or state.get("original_query")
    formatted_context = _format_context_chunks(context_chunks)

    # Get target LWC code for testing
    lwc_under_test = target_lwc_code or state.get("lwc_code", {})

    # Determine if this is modification of existing tests
    operation_type = state.get("analysis", {}).get("operation_type", "create")
    existing_test_code = (
        state.get("generated_lwc_test_code", "") if operation_type == "modify" else ""
    )

    # Include conversation history if available
    conversation_context = _format_conversation_history(conversation_history)

    prompt = f"""USER REQUEST: {user_query}

LWC TO TEST:
HTML: {lwc_under_test.get("html", "")}
JS: {lwc_under_test.get("js", "")}

{"EXISTING TEST: " + existing_test_code if existing_test_code else ""}

CONTEXT:
{formatted_context}{conversation_context}

Plan the Jest tests:
1. What component behaviors to test?
2. Which user interactions need coverage?
3. What to mock (Apex calls, wire adapters)?
4. Any test utilities from context to use?

Consider any previous conversation context for test strategy and requirements.
Keep response under 200 words, focus on test scenarios and structure.
STRICT RULE: ALWAYS Wrap response within <start analysis> and <end analysis> tags. For example, <start analysis> ...Response... <end analysis>."""

    try:
        response = await llm_provider.gen_llm.ainvoke(prompt, config=config)
        return response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        log_agent_step("LWC Jest Test Planning", f"Model invocation failed: {str(e)}")
        return f"<start analysis>Unable to generate test plan due to error: {str(e)}<end analysis>"


# ===========================
# Helper Methods
# ===========================


async def _generate_general_implementation_plan(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
) -> str:
    """Fallback method for general implementation planning."""

    context_chunks = chunks or state.get("context_chunks", [])
    user_query = state["query"] or state.get("original_query")
    formatted_context = _format_context_chunks(context_chunks)

    # Include conversation history if available
    conversation_context = _format_conversation_history(conversation_history)

    prompt = f"""USER REQUEST: {user_query}

AVAILABLE CONTEXT:
{formatted_context}{conversation_context}

Think about the implementation approach:
1. What components or code need to be created?
2. What existing code from context can be used?
3. Key technical considerations?

Consider any previous conversation context to build upon earlier discussions.
Provide a brief approach (max 200 words) focusing on implementation structure.
STRICT RULE: ALWAYS Wrap response within <start analysis> and <end analysis> tags. For example, <start analysis> ...Response... <end analysis>."""

    try:
        response = await llm_provider.gen_llm.ainvoke(prompt, config=config)
        return response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        log_agent_step(
            "General Implementation Plan", f"Model invocation failed: {str(e)}"
        )
        return f"<start analysis>Unable to generate implementation plan due to error: {str(e)}<end analysis>"


def _format_context_chunks(
    context_chunks: Union[List[Document], Dict[str, Any]],
) -> str:
    """Format context chunks into a clean string for the model."""
    documents = []

    # Handle different chunk formats
    if isinstance(context_chunks, list):
        documents = context_chunks
    elif isinstance(context_chunks, dict):
        for key, value in context_chunks.items():
            if isinstance(value, list):
                documents.extend(value)
            elif isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, list):
                        documents.extend(sub_value)

    if not documents:
        return "No relevant context available."

    # Format documents for the model - limit to 5 most relevant
    formatted_chunks = []
    for i, doc in enumerate(documents[:5]):  # Reduced from 10 to 5
        content = doc.page_content.strip()
        metadata = doc.metadata

        # Create a clean chunk representation
        chunk_info = f"[{metadata.get('source', 'Unknown')}]"
        formatted_chunks.append(f"{chunk_info}\n{content}")

    return "\n\n".join(formatted_chunks)


def _format_conversation_history(conversation_history: str) -> str:
    """
    Format conversation history to be more useful for LLM analysis.
    
    Args:
        conversation_history: Raw conversation history string
        
    Returns:
        Formatted conversation history or empty string if none
    """
    if not conversation_history or not conversation_history.strip():
        return ""
    
    # # Truncate if too long to avoid token limits
    # if len(conversation_history) > 2000:
    #     conversation_history = "..." + conversation_history[-1800:]
    
    return f"\n\nCONVERSATION HISTORY:\n{conversation_history.strip()}"


# ===========================
# Dynamic Task-Specific Planning Utilities
# ===========================


async def generate_task_specific_plan(
    task_type: str,
    operation_type: str,
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    **dynamic_inputs,
) -> str:
    """
    Generate task-specific implementation plans with dynamic inputs.

    Args:
        task_type: "apex" or "lwc"
        operation_type: "explanation", "generation", "modification", or "test"
        state: Agent state
        chunks: Context chunks
        conversation_history: Previous conversation
        config: Runnable configuration
        **dynamic_inputs: Task-specific dynamic parameters

    Returns:
        Task-specific implementation plan
    """

    if task_type == "apex":
        if operation_type == "explanation":
            return await generate_apex_explanation_plan(
                state,
                chunks,
                conversation_history,
                config,
                existing_code=dynamic_inputs.get("existing_code"),
            )
        elif operation_type == "generation":
            return await generate_apex_generation_plan(
                state,
                chunks,
                conversation_history,
                config,
                requirements=dynamic_inputs.get("requirements", ""),
                design_patterns=dynamic_inputs.get("design_patterns", ""),
                integration_points=dynamic_inputs.get("integration_points", ""),
            )
        elif operation_type == "modification":
            return await generate_apex_modification_plan(
                state,
                chunks,
                conversation_history,
                config,
                existing_code=dynamic_inputs.get("existing_code"),
                modification_requirements=dynamic_inputs.get(
                    "modification_requirements"
                ),
            )
        elif operation_type == "test":
            return await generate_apex_test_plan(
                state,
                chunks,
                conversation_history,
                config,
                target_code=dynamic_inputs.get("target_code"),
                test_requirements=dynamic_inputs.get("test_requirements"),
                mocking_strategy=dynamic_inputs.get("mocking_strategy"),
            )

    elif task_type == "lwc":
        if operation_type == "explanation":
            return await generate_lwc_explanation_plan(
                state,
                chunks,
                conversation_history,
                config,
                existing_lwc_code=dynamic_inputs.get("existing_lwc_code"),
            )
        elif operation_type == "generation":
            return await generate_lwc_generation_plan(
                state,
                chunks,
                conversation_history,
                config,
                ui_requirements=dynamic_inputs.get("ui_requirements", ""),
                data_requirements=dynamic_inputs.get("data_requirements", ""),
                interaction_patterns=dynamic_inputs.get("interaction_patterns", ""),
                apex_integration=dynamic_inputs.get("apex_integration", ""),
            )
        elif operation_type == "modification":
            return await generate_lwc_modification_plan(
                state,
                chunks,
                conversation_history,
                config,
                existing_lwc_code=dynamic_inputs.get("existing_lwc_code"),
                modification_requirements=dynamic_inputs.get(
                    "modification_requirements"
                ),
            )
        elif operation_type == "test":
            return await generate_lwc_jest_test_plan(
                state,
                chunks,
                conversation_history,
                config,
                target_lwc_code=dynamic_inputs.get("target_lwc_code"),
                test_requirements=dynamic_inputs.get("test_requirements"),
                testing_scenarios=dynamic_inputs.get("testing_scenarios"),
            )

    # Fallback to general plan
    return await _generate_general_implementation_plan(
        state, chunks, conversation_history, config
    )


def create_research_plan_for_flow(
    flow_type: str,
    user_query: str,
    existing_code: Optional[str] = None,
    requirements: Optional[str] = None,
    **additional_params,
) -> Dict[str, Any]:
    """
    Create a research plan configuration for specific flows.

    Args:
        flow_type: One of ["apex_explanation", "apex_generation", "apex_modification",
                          "apex_test", "lwc_explanation", "lwc_generation",
                          "lwc_modification", "lwc_jest_test"]
        user_query: The user's request
        existing_code: Code for explanation/modification flows
        requirements: Additional requirements
        **additional_params: Flow-specific parameters

    Returns:
        Configuration dictionary for the research agent
    """

    # Parse flow type
    if "_" in flow_type:
        task_type, operation_type = flow_type.split("_", 1)
    else:
        task_type = flow_type
        operation_type = "explanation"

    # Base configuration
    config = {
        "task_type": task_type,
        "operation_type": operation_type,
        "user_query": user_query,
        "existing_code": existing_code,
        "requirements": requirements,
    }

    # Add flow-specific parameters
    if flow_type == "apex_generation":
        config.update(
            {
                "design_patterns": additional_params.get("design_patterns", ""),
                "integration_points": additional_params.get("integration_points", ""),
            }
        )
    elif flow_type == "apex_modification":
        config.update(
            {
                "modification_requirements": additional_params.get(
                    "modification_requirements", ""
                )
            }
        )
    elif flow_type == "apex_test":
        config.update(
            {
                "target_code": additional_params.get("target_code", existing_code),
                "test_requirements": additional_params.get("test_requirements", ""),
                "mocking_strategy": additional_params.get(
                    "mocking_strategy", "standard"
                ),
            }
        )
    elif flow_type == "lwc_generation":
        config.update(
            {
                "ui_requirements": additional_params.get("ui_requirements", ""),
                "data_requirements": additional_params.get("data_requirements", ""),
                "interaction_patterns": additional_params.get(
                    "interaction_patterns", ""
                ),
                "apex_integration": additional_params.get("apex_integration", ""),
            }
        )
    elif flow_type == "lwc_modification":
        config.update(
            {
                "existing_lwc_code": additional_params.get("existing_lwc_code", {}),
                "modification_requirements": additional_params.get(
                    "modification_requirements", ""
                ),
            }
        )
    elif flow_type == "lwc_jest_test":
        config.update(
            {
                "target_lwc_code": additional_params.get("target_lwc_code", {}),
                "test_requirements": additional_params.get("test_requirements", ""),
                "testing_scenarios": additional_params.get("testing_scenarios", []),
            }
        )

    return config


# ===========================
# Flow Detection and Auto-routing
# ===========================


def detect_flow_from_state(state: AgentState) -> tuple[str, str]:
    """
    Automatically detect the flow type from agent state.

    Returns:
        Tuple of (task_type, operation_type)
    """
    analysis = state.get("analysis", {})

    # Determine task type
    if analysis.get("is_apex", False):
        task_type = "apex"
    elif analysis.get("is_lwc", False):
        task_type = "lwc"
    else:
        task_type = "general"

    # Determine operation type
    operation = analysis.get("operation_type", "query")
    is_test = analysis.get("is_test_class", False) or analysis.get(
        "is_jest_test", False
    )

    if operation == "query":
        operation_type = "explanation"
    elif operation == "create":
        operation_type = "test" if is_test else "generation"
    elif operation == "modify":
        operation_type = "test" if is_test else "modification"
    else:
        operation_type = "explanation"

    return task_type, operation_type


# ===========================
# Legacy Methods (for backward compatibility)
# ===========================


async def _generate_implementation_plan(
    user_query: str,
    formatted_context: str,
    conversation_history: str,
    config: RunnableConfig,
) -> str:
    """Legacy method for backward compatibility - redirects to general plan."""

    # Create a minimal state for the general implementation plan
    mock_state = {
        "original_query": user_query,
        "query": user_query,
        "context_chunks": [],
        "analysis": {},
    }

    return await _generate_general_implementation_plan(
        mock_state, [], conversation_history, config
    )
