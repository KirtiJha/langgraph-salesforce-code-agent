from typing import Dict, Optional, List, Any
from typing_extensions import TypedDict, Literal
import json
import re
import sys
import asyncio
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langchain_core.documents import Document
from langchain_core.callbacks.manager import adispatch_custom_event
from src.prompts.code_prompts import (
    # APEX_CODE_GENERATOR_PROMPT,
    LWC_CODE_GENERATOR_PROMPT,
    CREATE_APEX_CODE_PROMPT,
    MODIFY_APEX_CODE_PROMPT,
)
from langgraph.types import Command
from src.prompts.test_prompts import LWC_TEST_GENERATOR_PROMPT
from src.core.context_manager import ContextManager
from src.utils.logging import log_agent_step, log_state_update
from src.utils.code_utils import clean_code_chunk
from src.agents.research_agent import generate_comprehensive_prompt
from src.core.types import AgentState
from src.utils.test_utils import generate_test_query
from src.core.context_manager import ContextManager
from src.core.types import AgentState
from src.core.llm import LLMProvider
from src.agents.analysis_agents import (
    _process_apex_chunks,
    _process_lwc_chunks,
    _get_conversation_context,
)
from langchain_core.runnables import RunnableConfig
from src.agents.analysis_agents import extract_apex_code
from src.agents.continuation_handler import get_continuation_prompt
from src.retrievers.factory import CodeRetrieverFactory
from src.core.contexual_chunk_manager import ContextualChunkManager
import numpy as np

llm_provider = LLMProvider()
llm = llm_provider.llm
query_llm = llm_provider.query_llm
stream_llm = llm_provider.stream_llm
gen_llm = llm_provider.gen_llm
embeddings = llm_provider.embeddings

context_manager = ContextManager(
    avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
)

chunk_manager = ContextualChunkManager()


async def generate_apex_code(state: AgentState, config=RunnableConfig) -> Dict:
    """Generate new Apex code with strict pattern adherence and context utilization"""
    log_agent_step("Code Generator", "Generating new Apex implementation")

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Generating Apex Implementation",
            "details": {
                "description": "Creating new Apex class implementation",
                "response": "Applying best practices and patterns to generate high-quality code",
            },
        },
        config=config,
    )

    try:
        # Check if this is a continuation
        is_continuation = bool(state.get("continuation_context"))
        original_query = state["query"] or state.get("original_query")

        # Get chunks and organize by steps
        step_chunks = {}
        if state.get("step_chunks"):  # Use step-based organization
            step_chunks = state["step_chunks"]
        elif state.get("context_chunks"):
            # Fallback to regular chunks if step organization isn't available
            step_chunks = {"Main Implementation": state["context_chunks"]}

        # Build step-based context
        query_context = "Available Implementation Patterns:\n"

        if step_chunks:
            for step, chunks in step_chunks.items():
                if chunks:
                    # Handle both Document objects and raw content
                    chunk_content = []
                    for chunk in chunks:
                        if isinstance(chunk, Document):
                            chunk_content.append(chunk.page_content)
                        elif isinstance(chunk, str):
                            chunk_content.append(chunk)
                        else:
                            content = getattr(chunk, "page_content", str(chunk))
                            chunk_content.append(content)

                    combined_content = "\n".join(chunk_content)
                    processed_step_content = (
                        await context_manager.process_large_context(
                            combined_content, max_tokens=2000, chunk_size=1000
                        )
                    )

                    if isinstance(processed_step_content, list):
                        processed_step_content = "\n".join(processed_step_content)

                    if processed_step_content.strip():
                        query_context += f"\n{step}:\n{processed_step_content}\n"

        # For continuation, add previous response
        if is_continuation and state.get("continuation_context"):
            query_context += "\nPrevious Incomplete Response:\n"
            query_context += f"{state['continuation_context']}\n"

        # Add conversation history
        conversation_context = _get_conversation_context(state)
        query_context += f"\nConversation History:\n{conversation_context}"

        implementation_guide = await generate_comprehensive_prompt(
            state, step_chunks, conversation_context, config
        )

        GENERATION_PROMPT = """You are a Salesforce Apex developer having a conversational discussion with another developer about implementing their request. Focus on generating concise, production-ready Apex code that intelligently leverages existing code through proper method calls and class references.

    IMPLEMENTATION GUIDE ANALYSIS:
    - Carefully review the implementation guide to understand the overall approach and architectural patterns
    - Use the implementation guide to inform your design decisions and code structure
    - Follow the suggested patterns and methodologies outlined in the implementation guide
    - Ensure your code aligns with the best practices and standards set forth in the guide

    ATTACHED CODE ANALYSIS:
    - First, carefully analyze any attached code files to identify EXISTING methods, classes, and utilities
    - Create a mental inventory of available methods that could be CALLED rather than reimplemented.
    - Identify parent classes that could be extended, interfaces that could be implemented, or utility classes that could be referenced

    CODE REUSE REQUIREMENTS:
    - DO NOT reimplement or duplicate functionality that already exists in the attached code
    - Instead, CALL existing methods, reference existing classes, and extend existing structures
    - Use statements like "YourExistingClass.existingMethod()" rather than reimplementing the method
    - If a class already exists for a particular purpose, use it with "new YourExistingClass()" instead of creating a new one
    - For scenarios where you need to extend functionality, create subclasses or implement interfaces from the existing code

    IMPLEMENTATION GUIDELINES:
    - Write new code that INTERACTS with existing code rather than REPLACING it
    - Use proper dependency injection, factory patterns, or service locator patterns if they appear in the attached code
    - Maintain the same error handling, logging, and governor limit management approach as the attached code
    - Use ONLY object/field API names, relationships, and SOQL patterns from the attached code or context
    - For missing elements, add TODO comments and provide placeholders

    RESPONSE FORMAT:
    - Start conversationally: "Let me implement this Apex code for you..."
    - Briefly explain which existing methods/classes you're leveraging and why
    - Complete, production-ready Apex code that properly calls and references existing code
    - Explicitly mention where you're calling existing methods instead of reimplementing them
    - End with: "This implementation provides [key feature] while ensuring [important consideration]."

    Remember: A good developer doesn't rewrite existing functionality - they leverage it through proper method calls and references."""

        # Format the prompt
        formatted_prompt = f"""{GENERATION_PROMPT}

Available Context:
{query_context}

Implementation Guide:
{implementation_guide}

Request: {original_query if is_continuation else state["query"]}

Response:"""

        # Generate code
        messages = [HumanMessage(content=formatted_prompt)]
        response = await llm_provider.gen_llm.ainvoke(messages, config=config)

        # Handle continuation content merging
        final_content = response.content
        if is_continuation and state.get("generated_apex_code"):
            existing_code = state["generated_apex_code"]

            if final_content.startswith(existing_code):
                final_content = existing_code + final_content[len(existing_code) :]
            else:
                # Find the last complete line or class/method boundary
                last_boundary = existing_code.rfind("\n")
                if last_boundary != -1:
                    final_content = existing_code[:last_boundary] + "\n" + final_content
                else:
                    final_content = existing_code + "\n" + final_content

        return {
            "generated_apex_code": final_content,
            "messages": final_content,
            "current_agent": "end",
        }

    except Exception as e:
        log_agent_step("Code Generator", f"Error in generation: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error generating Apex code: {str(e)}",
                "location": "generate_apex_code",
            },
        }


async def modify_apex_code(state: AgentState, config=RunnableConfig) -> Dict:
    """Generate targeted Apex code modifications based on context and requirements"""
    log_agent_step("Apex Modifier", "Implementing modifications")

    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Modifying Apex code...",
            "details": {
                "description": "Implementing requested changes",
                "response": "Analyzing code structure and applying targeted modifications",
            },
        },
        config=config,
    )

    try:
        # Get modification context
        chunks = state.get("retrieved_chunks", {})
        original_query = state["query"] or state.get("original_query")

        # Build modification context
        context_sections = []

        # Add existing code first
        if chunks.get("existing_code"):
            existing_code = "\n".join(
                chunk.page_content for chunk in chunks["existing_code"]
            )
            context_sections.append(f"Existing Code:\n{existing_code}\n")

        # Add modification patterns by step
        if chunks.get("modification_patterns"):
            for step, step_chunks in chunks["modification_patterns"].items():
                patterns = "\n".join(chunk.page_content for chunk in step_chunks)
                context_sections.append(f"{step} Patterns:\n{patterns}\n")

        # Add related patterns if needed
        if chunks.get("related_patterns"):
            for step, step_chunks in chunks["related_patterns"].items():
                patterns = "\n".join(chunk.page_content for chunk in step_chunks)
                context_sections.append(f"Related {step} Patterns:\n{patterns}\n")

        # Get conversation context
        conversation_context = _get_conversation_context(state)

        implementation_guide = await generate_comprehensive_prompt(
            state, chunks, conversation_context, config
        )

        MODIFICATION_PROMPT = """You are a Salesforce Apex developer having a conversational discussion with another developer about modifying their existing code. Focus on identifying and implementing precise, targeted changes needed to fulfill their request.
IMPLEMENTATION GUIDE ANALYSIS:
- Carefully review the implementation guide to understand the overall approach and architectural patterns
- Use the implementation guide to inform your design decisions and code structure
- Follow the suggested patterns and methodologies outlined in the implementation guide
- Ensure your code aligns with the best practices and standards set forth in the guide

ATTACHED CODE ANALYSIS:
- Carefully analyze any attached code files to identify EXISTING methods, classes, and utilities
- Pay special attention to the code structure, naming conventions, and error handling approaches
- Understand relationships between classes and dependency patterns before making modifications

CODE REUSE AND CONSISTENCY REQUIREMENTS:
- DO NOT reimplement or duplicate functionality that already exists in the attached code
- Maintain consistent patterns for error handling, logging, and governor limit management
- Respect the existing architecture and extend it rather than changing the fundamental approach
- Use the same variable naming conventions and code organization patterns

MODIFICATION GUIDELINES:
- Show ONLY modified code sections, not entire classes or unchanged methods
- Use ONLY object/field API names, relationships, and patterns from context
- For missing elements, add TODO comments with clear placeholders
- Ensure modifications maintain code quality and follow established patterns

RESPONSE FORMAT:
- Start conversationally: "Let me modify your Apex code to implement this change..."
- Brief explanation (1-2 sentences) of what needs to change and why
- Present ONLY the modified methods/blocks with minimal comments
- End with: "These changes will [describe the benefit] while maintaining [important consideration]."

Keep your explanation concise and focus primarily on showing the exact code changes needed.
"""

        # Build the complete query context
        query_context = f"""Modification Request:
{original_query}

Available Context:
{chr(10).join(context_sections)}

Conversation History:
{conversation_context}

Implementation Guide:
{implementation_guide}
"""

        # Format the prompt
        formatted_prompt = f"""System: {MODIFICATION_PROMPT}

Question: {query_context}

Answer:"""

        # Generate modifications
        messages = [HumanMessage(content=formatted_prompt)]
        response = await llm_provider.gen_llm.ainvoke(messages, config=config)

        return {
            "generated_apex_code": response.content,
            "messages": response.content,
            "current_agent": "end",
        }

    except Exception as e:
        log_agent_step("Apex Modifier", f"Error in modification: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error modifying Apex code: {str(e)}",
                "location": "modify_apex_code",
            },
        }


# def _format_response(content: str) -> str:
#     """Format the response to extract and clean code."""
#     # Split explanation and code
#     parts = content.split("```apex")
#     if len(parts) < 2:
#         return content

#     # Get the code part and clean it
#     code_part = parts[1].split("```")[0].strip()
#     explanation = parts[0].strip()

#     # Combine in a readable format
#     return f"{explanation}\n\n```apex\n{code_part}\n```"


import re


async def generate_lwc_html(
    state: AgentState, config=RunnableConfig
) -> Command[Literal["lwc_js_generator"]]:
    """First step: Generate production-ready HTML template"""
    log_agent_step("HTML Generator", "Generating LWC HTML template")

    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Creating LWC component...",
            "details": {
                "description": "Generating HTML template",
                "response": "Implementing HTML structure with Carbon Design patterns",
            },
        },
        config=config,
    )

    try:
        # Get chunks and organize context
        chunks = state.get("retrieved_chunks", {})
        original_query = state["query"] or state.get("original_query")
        conversation_context = _get_conversation_context(state)

        html_context = []

        # Add HTML patterns
        if chunks.get("primary_chunks", {}).get("html"):
            patterns = []
            for chunk in chunks["primary_chunks"]["html"]:
                patterns.append(chunk.page_content)
            if patterns:
                html_context.append(
                    "HTML Implementation Patterns:\n" + "\n\n".join(patterns)
                )

        # Add Carbon patterns
        if chunks.get("carbon_patterns"):
            carbon_patterns = []
            for chunk in chunks["carbon_patterns"]:
                carbon_patterns.append(chunk.page_content)
            if carbon_patterns:
                html_context.append(
                    "Carbon Design Patterns:\n" + "\n\n".join(carbon_patterns)
                )

        implementation_guide = await generate_comprehensive_prompt(
            state, chunks, conversation_context, config
        )

        prompt = f"""You are a Salesforce LWC developer having a conversation with another developer about implementing their component request. Start by generating the HTML template, being concise and conversational.

Component Request:
{original_query}

Implementation Patterns:
{chr(10).join(html_context)}

Conversation History:
{conversation_context}

Implementation Guide:
{implementation_guide}

IMPLEMENTATION GUIDE ANALYSIS:
- Carefully review the implementation guide to understand the overall approach and architectural patterns
- Use the implementation guide to inform your design decisions and code structure
- Follow the suggested patterns and methodologies outlined in the implementation guide
- Ensure your code aligns with the best practices and standards set forth in the guide

ATTACHED CODE ANALYSIS:
- Carefully analyze any attached code files for HTML patterns, component structure, and styling conventions
- Identify Carbon Design components and patterns already in use across the codebase
- Note common attributes, event handling patterns, and data binding approaches used

CODE REUSE AND CONSISTENCY REQUIREMENTS:
- Maintain consistency with existing HTML structure and component usage patterns
- Use the same naming conventions for CSS classes and component attributes
- Follow the same pattern for data binding and event handling as seen in attached code

REQUIREMENTS:
- Follow Carbon Design System patterns strictly where applicable
- Use ONLY Carbon components from context with exact component tags and attributes
- Use ONLY object/field API names found in context
- If required elements are missing, add HTML comments with TODOs

RESPONSE FORMAT:
- Start conversationally: "Let's build this component. I'll start with the HTML template..."
- Brief explanation (1 sentence) of the implementation approach
- HTML template with minimal but necessary comments
- End with a transition: "Now let's implement the JavaScript controller to handle the functionality..."

Keep your tone conversational, as if you're pair programming with the developer.
"""

        messages = [HumanMessage(content=prompt)]
        response = await llm_provider.gen_llm.ainvoke(messages, config=config)

        return Command(
            update={
                "generated_html": response.content,
                "implementation_guide": implementation_guide,
            },
            goto="lwc_js_generator",
        )

    except Exception as e:
        log_agent_step("HTML Generator", f"Error: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {"message": str(e), "location": "generate_lwc_html"},
        }


async def generate_lwc_js(
    state: AgentState, config=RunnableConfig
) -> Command[Literal["lwc_apex_generator"]]:
    """Second step: Generate JavaScript controller with proper UI interaction"""
    log_agent_step("JS Generator", "Generating LWC JavaScript controller")

    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Creating LWC component...",
            "details": {
                "description": "Generating JavaScript controller",
                "response": "Implementing controller logic with proper event handling",
            },
        },
        config=config,
    )

    try:
        chunks = state.get("retrieved_chunks", {})
        generated_html = state.get("generated_html")
        original_query = state["query"] or state.get("original_query")
        conversation_context = _get_conversation_context(state)

        js_context = []

        # Add generated HTML for reference
        if generated_html:
            js_context.append(
                f"Generated HTML Template:\n```html\n{generated_html}\n```\n"
            )

        # Add JS patterns
        if chunks.get("primary_chunks", {}).get("js"):
            patterns = []
            for chunk in chunks["primary_chunks"]["js"]:
                patterns.append(chunk.page_content)
            if patterns:
                js_context.append(
                    "JavaScript Implementation Patterns:\n" + "\n\n".join(patterns)
                )

        prompt = f"""You are continuing a conversation with a developer about implementing their LWC component. You've already shared the HTML template, and now you're moving on to the JavaScript controller.

Component Request:
{original_query}

Implementation Context:
{chr(10).join(js_context)}

Conversation History:
{conversation_context}

Implementation Guide:
{state.get("implementation_guide")}

IMPLEMENTATION GUIDE ANALYSIS:
- Carefully review the implementation guide to understand the overall approach and architectural patterns
- Use the implementation guide to inform your design decisions and code structure
- Follow the suggested patterns and methodologies outlined in the implementation guide
- Ensure your code aligns with the best practices and standards set forth in the guide

ATTACHED CODE ANALYSIS:
- Carefully analyze any attached JavaScript files to identify common patterns and approaches
- Note property naming conventions, method organization, and lifecycle hook usage
- Identify reusable utility functions, services, or common patterns that can be leveraged
- Pay attention to error handling patterns and event dispatching conventions

CODE REUSE AND CONSISTENCY REQUIREMENTS:
- Follow the same code organization and method naming patterns found in attached code
- Reuse existing utility functions rather than creating duplicates
- Maintain consistent error handling and lifecycle management approaches
- Use the same patterns for asynchronous operations and wire service usage

REQUIREMENTS:
- Continue the conversational flow from the HTML implementation
- Follow Carbon Design System patterns strictly where applicable
- Use ONLY @wire adapters and Apex methods from context
- Use ONLY object/field API names from context
- JavaScript should perfectly match the HTML elements created in the previous step

RESPONSE FORMAT:
- Start with a natural continuation: "Now for the JavaScript controller that will power our component..."
- Brief explanation (1 sentence) of the controller's main functionality
- JavaScript controller with minimal but necessary comments
- End with a transition: "Next, let's see if we need an Apex controller for backend functionality..."

Keep your explanation concise and maintain the conversational flow.
"""

        messages = [HumanMessage(content=prompt)]
        response = await llm_provider.gen_llm.ainvoke(messages, config=config)

        return Command(
            update={"generated_js": response.content}, goto="lwc_apex_generator"
        )

    except Exception as e:
        log_agent_step("JS Generator", f"Error: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {"message": str(e), "location": "generate_lwc_js"},
        }


async def generate_lwc_apex(
    state: AgentState, config=RunnableConfig
) -> Command[Literal["lwc_generator"]]:
    """Third step: Generate Apex controller if needed"""
    log_agent_step("Apex Generator", "Checking if Apex controller is needed")

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Creating Apex Backend Services",
            "details": {
                "description": "Generating Apex controller classes",
                "response": "Implementing server-side logic to support LWC component",
            },
        },
        config=config,
    )

    try:
        chunks = state.get("retrieved_chunks", {})
        generated_js = state.get("generated_js")
        original_query = state["query"] or state.get("original_query")
        conversation_context = _get_conversation_context(state)
        # Skip if no Apex patterns or dependencies are found
        if not chunks.get("primary_chunks", {}).get("apex_dependencies"):
            return Command(update={"generated_apex": None}, goto="lwc_finalizer")

        apex_context = []

        # Add generated JS for reference
        if generated_js:
            apex_context.append(
                f"Generated JS Controller:\n```javascript\n{generated_js}\n```\n"
            )

        # Add Apex patterns
        if chunks.get("primary_chunks", {}).get("apex_dependencies"):
            patterns = []
            for chunk in chunks["primary_chunks"]["apex_dependencies"]:
                patterns.append(chunk.page_content)
            if patterns:
                apex_context.append(
                    "Apex Implementation Patterns:\n" + "\n\n".join(patterns)
                )

        prompt = f"""You are continuing a conversation with a developer about implementing their LWC component. You've shared the HTML and JavaScript, and now you'll determine if an Apex controller is needed.

Component Request:
{original_query}

Implementation Context:
{chr(10).join(apex_context)}

Conversation History:
{conversation_context}

Implementation Guide:
{state.get("implementation_guide")}

IMPLEMENTATION GUIDE ANALYSIS:
- Carefully review the implementation guide to understand the overall approach and architectural patterns
- Use the implementation guide to inform your design decisions and code structure
- Follow the suggested patterns and methodologies outlined in the implementation guide
- Ensure your code aligns with the best practices and standards set forth in the guide

ATTACHED CODE ANALYSIS:
- Carefully analyze any attached Apex files to identify existing controller patterns and service classes
- Note method signatures, error handling approaches, and transaction management patterns
- Identify reusable utility methods or service layer code that can be leveraged
- Pay attention to SOQL patterns, field selections, and query optimization approaches

CODE REUSE AND CONSISTENCY REQUIREMENTS:
- Use existing utility methods and service classes rather than reimplementing them
- Follow consistent patterns for error handling, logging, and governor limit management
- Maintain the same transaction management and bulkification approaches
- Respect naming conventions and code organization patterns found in attached code

REQUIREMENTS:
- Continue the conversational flow from the previous implementations
- Use ONLY object/field API names from context
- Use ONLY SOQL patterns and relationships from context
- Ensure proper integration with the JavaScript controller's needs

RESPONSE FORMAT:
If Apex is needed:
- Start naturally: "For the backend, we'll need an Apex controller to handle..."
- Brief explanation (1 sentence) of what the Apex controller will do
- Apex controller with minimal but necessary comments
- End with a wrap-up: "That completes our component implementation..."

If Apex is NOT needed:
- Simply state: "We don't need an Apex controller for this component since all functionality is handled client-side."
- End with a wrap-up: "That completes our component implementation..."

Maintain the conversational tone and ensure all three layers work together seamlessly.
"""

        messages = [HumanMessage(content=prompt)]
        response = await llm_provider.gen_llm.ainvoke(messages, config=config)

        return Command(
            update={"generated_apex": response.content}, goto="lwc_generator"
        )

    except Exception as e:
        log_agent_step("Apex Generator", f"Error: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {"message": str(e), "location": "generate_lwc_apex"},
        }


async def generate_lwc_code(state: AgentState, config=RunnableConfig) -> Dict:
    """Summarize the generated LWC implementation"""
    log_agent_step("LWC Generator", "Summarizing LWC implementation")

    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Finalizing LWC implementation...",
            "details": {
                "description": "Assembling all component parts",
                "response": "Preparing final LWC component delivery with HTML, JS, and Apex",
            },
        },
        config=config,
    )

    try:
        # Get all generated components
        generated_html = state.get("generated_html")
        generated_js = state.get("generated_js")
        generated_apex = state.get("generated_apex")
        original_query = state["query"] or state.get("original_query")

        # Format component sections
        components_section = ""
        if generated_html:
            components_section += (
                "HTML Template:\n-------------\n" + generated_html + "\n\n"
            )
        if generated_js:
            components_section += (
                "JavaScript Controller:\n-------------------\n" + generated_js + "\n\n"
            )
        if generated_apex:
            components_section += (
                "Apex Controller:\n----------------\n" + generated_apex + "\n\n"
            )

        summary_prompt = f"""You are wrapping up a conversation with a developer about the LWC component you've just helped implement.

Component Request:
{original_query}

Generated Implementation:
{components_section}

RESPONSE FORMAT:
- Start with: "That completes our LWC component implementation."
- Very brief summary (2-3 sentences) of what the component does and how the parts work together
- Mention 1-2 key implementation decisions or Carbon Design System patterns utilized
- Conclude with: "The component is ready for testing and deployment."

Keep this extremely concise - your entire response should be 3-5 sentences maximum.
"""

        messages = [HumanMessage(content=summary_prompt)]
        final_response = await llm_provider.gen_llm.ainvoke(messages, config=config)

        # Format as a chat message
        message_content = "Here's the generated LWC implementation:\n\n"

        if generated_html:
            message_content += (
                "HTML Template:\n```html\n" + generated_html + "\n```\n\n"
            )
        if generated_js:
            message_content += (
                "JavaScript Controller:\n```javascript\n" + generated_js + "\n```\n\n"
            )
        if generated_apex:
            message_content += (
                "Apex Controller:\n```apex\n" + generated_apex + "\n```\n\n"
            )

        return {
            "messages": [{"role": "assistant", "content": message_content}],
            "lwc_code": {
                "html": generated_html,
                "js": generated_js,
                "apex_dependencies": generated_apex,
            },
            "current_agent": "end",
        }

    except Exception as e:
        log_agent_step("LWC Generator", f"Error in code generation: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {"message": str(e), "location": "generate_lwc_code"},
        }


async def parse_lwc_code(response_content: str) -> Dict[str, str]:
    """Helper function to parse JS and HTML code from LWC generation response"""
    js_code = ""
    html_code = ""
    current_section = None

    # Split response into lines
    lines = response_content.split("\n")

    for line in lines:
        # Look for markers of JS and HTML sections
        if "componentName.js" in line or "JavaScript Controller" in line:
            current_section = "js"
            continue
        elif "componentName.html" in line or "HTML Template" in line:
            current_section = "html"
            continue

        # Collect code from each section
        if current_section == "js":
            js_code += line + "\n"
        elif current_section == "html":
            html_code += line + "\n"

    # Clean up the extracted code
    js_code = js_code.strip()
    html_code = html_code.strip()

    # Verify we got both JS and HTML code
    if not js_code or not html_code:
        raise ValueError("Failed to extract both JS and HTML code from response")

    return {"js": js_code, "html": html_code}


async def modify_lwc_html(
    state: AgentState, config=RunnableConfig
) -> Command[Literal["js_modifier"]]:
    """First step: Modify HTML template focusing on UI changes"""
    log_agent_step("HTML Modifier", "Modifying HTML template")

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Modifying HTML Template",
            "details": {
                "description": "Updating LWC component HTML structure",
                "response": "Implementing UI changes while maintaining component structure",
            },
        },
        config=config,
    )

    try:
        # Get existing code and chunks
        lwc_code = state.get("lwc_code", {})
        chunks = state.get("retrieved_chunks", {})
        original_query = state["query"] or state.get("original_query")
        conversation_context = _get_conversation_context(state)

        html_context = []

        # Add existing HTML template
        if lwc_code.get("html"):
            html_content = lwc_code["html"]
            if isinstance(html_content, list):
                html_content = "\n".join(
                    c.page_content if isinstance(c, Document) else str(c)
                    for c in html_content
                )
            html_context.append(
                f"Current HTML Template:\n```html\n{html_content}\n```\n"
            )

        # Add HTML patterns and Carbon patterns
        if chunks.get("primary_chunks", {}).get("html"):
            patterns = []
            for chunk in chunks["primary_chunks"]["html"]:
                patterns.append(chunk.page_content)
            if patterns:
                html_context.append(
                    "HTML Implementation Patterns:\n" + "\n\n".join(patterns)
                )

        if chunks.get("carbon_patterns"):
            carbon_patterns = []
            for chunk in chunks["carbon_patterns"]:
                carbon_patterns.append(chunk.page_content)
            if carbon_patterns:
                html_context.append(
                    "Carbon Design Patterns:\n" + "\n\n".join(carbon_patterns)
                )

        implementation_guide = await generate_comprehensive_prompt(
            state, chunks, conversation_context, config
        )

        prompt = f"""You are a Salesforce LWC developer having a conversation with another developer about modifying their existing component. Start by addressing the HTML template changes needed.

Modification Request:
{original_query}

Current implementation and patterns:
{chr(10).join(html_context)}

Conversation History:
{conversation_context}

Implementation Guide:
{implementation_guide}

IMPLEMENTATION GUIDE ANALYSIS:
- Carefully review the implementation guide to understand the overall approach and architectural patterns
- Use the implementation guide to inform your design decisions and code structure
- Follow the suggested patterns and methodologies outlined in the implementation guide
- Ensure your code aligns with the best practices and standards set forth in the guide


ATTACHED CODE ANALYSIS:
- Carefully analyze any attached HTML files to understand the current component structure
- Note styling patterns, Carbon component usage, and DOM organization approaches
- Identify reusable patterns and component structures that should be maintained
- Pay attention to attribute naming and event handling conventions

CODE REUSE AND CONSISTENCY REQUIREMENTS:
- Maintain consistency with existing HTML structure and Carbon component usage
- Follow the same naming patterns for CSS classes, ids, and data attributes
- Preserve existing event handling patterns and component organization
- Only modify what's necessary while keeping the overall structure intact

REQUIREMENTS:
- Follow Carbon Design System patterns strictly where applicable
- Use ONLY field names and relationships from context
- Modify only what's necessary for the request
- Ensure changes maintain design consistency with existing patterns

RESPONSE FORMAT:
- Start conversationally: "Let's modify this component to meet your requirements. First, I'll update the HTML template..."
- Brief explanation (1 sentence) of what changes are needed
- Modified HTML sections only (not the entire template)
- End with a transition: "Now I'll update the JavaScript controller to support these HTML changes..."

Keep your tone conversational and focus only on what needs to change.
"""

        messages = [HumanMessage(content=prompt)]
        response = await llm_provider.gen_llm.ainvoke(messages, config=config)

        return Command(
            update={
                "modified_html": response.content,
                "implementation_guide": implementation_guide,
            },
            goto="js_modifier",
        )

    except Exception as e:
        log_agent_step("HTML Modifier", f"Error: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error modifying HTML: {str(e)}",
                "location": "modify_lwc_html",
            },
        }


async def modify_lwc_js(
    state: AgentState, config=RunnableConfig
) -> Command[Literal["apex_modifier"]]:
    """Second step: Modify JavaScript controller"""
    log_agent_step("JS Modifier", "Modifying JavaScript controller")

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Updating JavaScript Controller",
            "details": {
                "description": "Implementing controller logic changes",
                "response": "Adding event handlers and data processing functions",
            },
        },
        config=config,
    )

    try:
        # Get existing code, chunks, and modified HTML
        lwc_code = state.get("lwc_code", {})
        chunks = state.get("retrieved_chunks", {})
        modified_html = state.get("modified_html")
        original_query = state["query"] or state.get("original_query")
        conversation_context = _get_conversation_context(state)

        js_context = []

        # Add modified HTML for reference
        if modified_html:
            js_context.append(
                f"Modified HTML Template:\n```html\n{modified_html}\n```\n"
            )

        # Add existing JS controller
        if lwc_code.get("js"):
            js_content = lwc_code["js"]
            if isinstance(js_content, list):
                js_content = "\n".join(
                    c.page_content if isinstance(c, Document) else str(c)
                    for c in js_content
                )
            js_context.append(
                f"Current JS Controller:\n```javascript\n{js_content}\n```\n"
            )

        # Add JS patterns
        if chunks.get("primary_chunks", {}).get("js"):
            patterns = []
            for chunk in chunks["primary_chunks"]["js"]:
                patterns.append(chunk.page_content)
            if patterns:
                js_context.append(
                    "JavaScript Implementation Patterns:\n" + "\n\n".join(patterns)
                )

        prompt = f"""You are continuing a conversation with a developer about modifying their LWC component. You've already shared the HTML changes, and now you're moving on to updating the JavaScript controller.

Modification Request:
{original_query}

Context:
{chr(10).join(js_context)}

Conversation History:
{conversation_context}

Implementation Guide:
{state.get("implementation_guide")}

IMPLEMENTATION GUIDE ANALYSIS:
- Carefully review the implementation guide to understand the overall approach and architectural patterns
- Use the implementation guide to inform your design decisions and code structure
- Follow the suggested patterns and methodologies outlined in the implementation guide
- Ensure your code aligns with the best practices and standards set forth in the guide

ATTACHED CODE ANALYSIS:
- Carefully analyze any attached JavaScript files to understand the current controller logic
- Pay attention to property definitions, method implementations, and lifecycle hooks
- Note error handling patterns, event dispatching approaches, and data management techniques
- Identify reusable utility functions and consistent coding patterns to maintain

CODE REUSE AND CONSISTENCY REQUIREMENTS:
- Maintain consistent code structure, method naming, and organization as in the existing controller
- Use the same patterns for error handling, data management, and user interactions
- Reuse existing utility functions and helper methods rather than creating duplicates
- Only modify what's necessary while preserving the overall architecture and approach

REQUIREMENTS:
- Continue the conversational flow from the HTML modifications
- Follow Carbon Design System patterns strictly where applicable
- Use ONLY field API names and relationships from context
- Modify only what's necessary to support the HTML changes
- JavaScript should perfectly integrate with the modified HTML elements

RESPONSE FORMAT:
- Start with a natural continuation: "Next, let's update the JavaScript controller to support these changes..."
- Brief explanation (1 sentence) of what you're changing in the controller
- Modified or new JavaScript methods only (not the entire controller)
- End with a transition about checking if Apex changes are needed

Maintain the conversational flow and keep explanations concise.
"""
        messages = [HumanMessage(content=prompt)]
        response = await llm_provider.gen_llm.ainvoke(messages, config=config)

        # # Extract code from response
        # code_match = re.search(
        #     r"```(?:javascript|js)?(.*?)```", response.content, re.DOTALL
        # )
        # js_code = (
        #     code_match.group(1).strip() if code_match else response.content.strip()
        # )

        return Command(update={"modified_js": response.content}, goto="apex_modifier")

    except Exception as e:
        log_agent_step("JS Modifier", f"Error: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error modifying JavaScript: {str(e)}",
                "location": "modify_lwc_js",
            },
        }


async def modify_lwc_apex(
    state: AgentState, config=RunnableConfig
) -> Command[Literal["lwc_modifier"]]:
    """Third step: Modify Apex controller if needed"""
    log_agent_step("Apex Modifier", "Checking Apex modifications")

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Updating Apex Controller",
            "details": {
                "description": "Modifying backend Apex logic",
                "response": "Implementing server-side changes to support component functionality",
            },
        },
        config=config,
    )

    try:
        # Skip if no Apex dependencies
        if not state.get("retrieved_chunks", {}).get("primary_chunks", {}).get(
            "apex_dependencies"
        ) and not state.get("lwc_code", {}).get("apex_dependencies"):
            return Command(update={"modified_apex": None}, goto="lwc_modifier")

        # Get context including previous modifications
        lwc_code = state.get("lwc_code", {})
        chunks = state.get("retrieved_chunks", {})
        modified_js = state.get("modified_js")
        original_query = state["query"] or state.get("original_query")
        conversation_context = _get_conversation_context(state)

        apex_context = []

        # Add modified JS for reference
        if modified_js:
            apex_context.append(
                f"Modified JS Controller:\n```javascript\n{modified_js}\n```\n"
            )

        # Add Apex dependencies
        apex_deps = chunks["primary_chunks"]["apex_dependencies"]
        if apex_deps:
            apex_content = []
            for dep in apex_deps:
                apex_content.append(dep.page_content)
            if apex_content:
                apex_context.append(
                    "Additional Apex Dependencies:\n```apex\n"
                    + "\n".join(apex_content)
                    + "\n```\n"
                )
        if lwc_code.get("apex_dependencies"):
            existing_apex = lwc_code["apex_dependencies"]
            if isinstance(existing_apex, list):
                existing_apex = "\n".join(
                    c.page_content if isinstance(c, Document) else str(c)
                    for c in existing_apex
                )
            apex_context.append(
                f"Existing Apex Controller:\n```apex\n{existing_apex}\n```\n"
            )

        prompt = f"""You are continuing a conversation with a developer about modifying their LWC component. You've shared the HTML and JavaScript changes, and now you'll determine if Apex controller updates are needed.

Modification Request:
{original_query}

Context:
{chr(10).join(apex_context)}

Conversation History:
{conversation_context}

Implementation Guide:
{state.get("implementation_guide")}

IMPLEMENTATION GUIDE ANALYSIS:
- Carefully review the implementation guide to understand the overall approach and architectural patterns
- Use the implementation guide to inform your design decisions and code structure
- Follow the suggested patterns and methodologies outlined in the implementation guide
- Ensure your code aligns with the best practices and standards set forth in the guide

ATTACHED CODE ANALYSIS:
- Carefully analyze any attached Apex files to understand the current controller implementation
- Note method signatures, transaction patterns, and data management approaches
- Pay attention to error handling, logging, and governor limit management techniques
- Identify reusable utility methods and service layer integrations that should be preserved

CODE REUSE AND CONSISTENCY REQUIREMENTS:
- Maintain consistent method signatures, error handling, and transaction management approaches
- Use the same patterns for SOQL queries, DML operations, and service layer interactions
- Preserve existing bulkification and governor limit management techniques
- Only modify what's necessary while maintaining the overall architecture

REQUIREMENTS:
- Continue the conversational flow from the previous modifications
- Use ONLY object/field API names and relationships from context
- Modify only what's necessary to support the UI changes
- Ensure proper integration with the modified JavaScript controller

RESPONSE FORMAT:
If Apex changes are needed:
- Start naturally: "We also need to update the Apex controller to support these changes..."
- Brief explanation (1 sentence) of what needs to change in the backend
- Modified or new Apex methods only (not the entire controller)
- End with a wrap-up: "That completes all the modifications needed for this request."

If NO Apex changes are needed:
- Simply state: "The existing Apex controller doesn't need any changes since all the modifications are handled in the frontend."
- End with a wrap-up: "That completes all the modifications needed for this request."

Keep the conversational tone consistent throughout.
"""

        messages = [HumanMessage(content=prompt)]
        response = await llm_provider.gen_llm.ainvoke(messages, config=config)

        return Command(update={"modified_apex": response.content}, goto="lwc_modifier")

    except Exception as e:
        log_agent_step("Apex Modifier", f"Error: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error modifying Apex: {str(e)}",
                "location": "modify_lwc_apex",
            },
        }


async def process_lwc_modification(state: AgentState, config=RunnableConfig) -> Dict:
    """Final step: Polish and combine all modifications"""
    log_agent_step("LWC Modifier", "Finalizing component modifications")

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Finalizing LWC Component Modifications",
            "details": {
                "description": "Consolidating all changes to LWC component files",
                "response": "Preparing final modifications to HTML, JavaScript, and Apex files",
            },
        },
        config=config,
    )

    try:
        # Get all modified components
        modified_html = state.get("modified_html")
        modified_js = state.get("modified_js")
        modified_apex = state.get("modified_apex")
        original_query = state["query"] or state.get("original_query")

        # Format modified components section
        modified_components_section = ""
        if modified_html:
            modified_components_section += (
                "HTML Template Changes:\n-------------------\n" + modified_html + "\n\n"
            )
        if modified_js:
            modified_components_section += (
                "JavaScript Controller Changes:\n---------------------------\n"
                + modified_js
                + "\n\n"
            )
        if modified_apex:
            modified_components_section += (
                "Apex Controller Changes:\n----------------------\n"
                + modified_apex
                + "\n\n"
            )

        summary_prompt = f"""You are wrapping up a conversation with a developer about the LWC component modifications you've just helped implement.

Request completed:
{original_query}

Changes implemented:
{modified_components_section}

RESPONSE FORMAT:
- Start with: "That completes all the modifications to your component."
- Very brief summary (2-3 sentences) of what was changed and how it improves the component
- Mention 1-2 key Carbon Design System patterns or best practices that were maintained
- Conclude with: "Your updated component is ready for testing and deployment."

Keep this extremely concise - your entire response should be 3-5 sentences maximum.
"""

        messages = [HumanMessage(content=summary_prompt)]
        final_response = await llm_provider.gen_llm.ainvoke(messages, config=config)

        # Format as a chat message
        message_content = "Here are the LWC modifications:\n\n"

        if modified_html:
            message_content += (
                "HTML Template Changes:\n```html\n" + modified_html + "\n```\n\n"
            )
        if modified_js:
            message_content += (
                "JavaScript Controller Changes:\n```javascript\n"
                + modified_js
                + "\n```\n\n"
            )
        if modified_apex:
            message_content += (
                "Apex Controller Changes:\n```apex\n" + modified_apex + "\n```\n\n"
            )

        return {
            "messages": [{"role": "assistant", "content": message_content}],
            "lwc_code": {
                "html": modified_html,
                "js": modified_js,
                "apex_dependencies": modified_apex,
            },
            "current_agent": "end",
        }

    except Exception as e:
        log_agent_step("LWC Modifier", f"Error in final polish: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error in final polish: {str(e)}",
                "location": "process_lwc_modification",
            },
        }
