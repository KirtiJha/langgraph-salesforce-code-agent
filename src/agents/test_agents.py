from typing import Dict, Optional, List
from typing_extensions import TypedDict, Literal
import asyncio
import sys
import json
import re
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.documents import Document
from langchain_core.callbacks.manager import adispatch_custom_event
from langchain.retrievers import ContextualCompressionRetriever
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from flashrank import Ranker
from src.agents.generator_agents import generate_apex_code
from src.agents.analysis_agents import analyze_apex_test_needs
from src.utils.test_utils import generate_test_query
from src.agents.analysis_agents import _process_apex_chunks, _get_conversation_context
from src.prompts.query_focused_prompts import QUERY_FOCUSED_JEST_TEST_PROMPT
from src.prompts.code_prompts import APEX_TEST_GENERATOR_PROMPT
from src.prompts.test_prompts import LWC_TEST_GENERATOR_PROMPT
from src.agents.research_agent import generate_comprehensive_prompt
from src.core.context_manager import ContextManager
from src.utils.logging import log_agent_step, log_state_update
from src.retrievers.factory import CodeRetrieverFactory
from src.core.types import AgentState
from src.core.llm import LLMProvider
import logging
from src.config.settings import settings
from langchain_core.runnables import RunnableConfig
from src.core.contexual_chunk_manager import ContextualChunkManager
from src.agents.continuation_handler import get_continuation_prompt
from langgraph.types import Command
from pydantic import BaseModel, Field
from typing import List, Optional


llm_provider = LLMProvider()
llm = llm_provider.llm
query_llm = llm_provider.query_llm
stream_llm = llm_provider.stream_llm
embeddings = llm_provider.embeddings
gen_llm = llm_provider.gen_llm

context_manager = ContextManager(
    avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
)
import numpy as np


class TestScenario(BaseModel):
    """Model for test scenario details"""

    testMethod: str = Field(description="Name of the test method")
    description: str = Field(description="What this test verifies")
    assertions: List[str] = Field(
        description="GWT assertions (Given, When, Then)", min_items=3, max_items=3
    )


class TestPlan(BaseModel):
    """Model for complete test implementation plan"""

    TEST_SCENARIOS: List[TestScenario] = Field(
        description="List of test scenarios to implement", max_items=4
    )
    STUBS_NEEDED: List[str] = Field(
        description="List of stub classes needed", default=[]
    )
    TEST_DATA: List[str] = Field(
        description="List of test data objects needed", default=[]
    )


async def explain_jest_tests(state: AgentState, config=RunnableConfig) -> Dict:
    """Jest test explainer focused on answering specific queries with continuation support"""
    log_agent_step("Jest Test Explainer", "Processing test explanation query")

    try:
        # Check if this is a continuation
        is_continuation = bool(state.get("continuation_context"))
        original_query = state["query"] or state.get("original_query")

        chunks = state["jest_test_chunks"]

        # Initialize context manager
        context_manager = ContextManager(
            avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
        )

        # For fresh queries, verify required test chunks exist
        if not is_continuation:
            test_chunks = chunks.get("test", [])
            if not test_chunks:
                return {
                    "final_response": "No test implementation found to explain.",
                    "current_agent": "end",
                }

        async def process_code_section(
            section_type: str, chunks_list: List[Document], index: int = None
        ) -> str:
            try:
                header = {
                    "test": "Jest Test Implementation:",
                    "js": "Component JavaScript Implementation:",
                    "html": "Component Template:",
                }.get(section_type, f"{section_type.capitalize()} Implementation:")

                if index is not None:
                    header = f"\nTest File Chunk {index + 1}:"

                if not chunks_list:
                    return f"{header}\nNo {section_type} code available\n"

                content = (
                    chunks_list[0].page_content
                    if index is not None
                    else "\n".join(chunk.page_content for chunk in chunks_list)
                )

                processed_content = await context_manager.process_large_context(
                    content, max_tokens=2000, chunk_size=1000
                )

                return f"{header}\n```javascript\n{processed_content}\n```\n"
            except Exception as e:
                log_agent_step(
                    "Jest Test Explainer",
                    f"Error processing {section_type} chunk: {str(e)}",
                )
                return f"{header}\nError processing {section_type} code\n"

        # Build context section
        query_context = ""

        # Create tasks for parallel processing only for fresh queries
        if not is_continuation:
            processing_tasks = []

            # Process test chunks individually
            test_chunks = chunks.get("test", [])
            for i, chunk in enumerate(test_chunks):
                processing_tasks.append(process_code_section("test", [chunk], i))

            # Process component code
            js_chunks = chunks.get("js", [])
            html_chunks = chunks.get("html", [])

            if js_chunks:
                processing_tasks.append(process_code_section("js", js_chunks))
            if html_chunks:
                processing_tasks.append(process_code_section("html", html_chunks))

            # Execute all processing tasks in parallel
            processed_sections = await asyncio.gather(*processing_tasks)

            # Add test code sections to context
            test_sections = [
                section
                for section in processed_sections
                if "Test File Chunk" in section or "Jest Test Implementation" in section
            ]
            for section in test_sections:
                query_context += f"\n{section}"

            # Add component code sections to context
            component_sections = [
                section for section in processed_sections if "Component" in section
            ]
            for section in component_sections:
                query_context += f"\n{section}"

        # Add continuation context if present
        if is_continuation and state.get("continuation_context"):
            query_context += "\nPrevious Incomplete Response:\n"
            query_context += f"{state['continuation_context']}\n"

        # Add conversation context
        conversation_context = _get_conversation_context(state)
        query_context += f"\nConversation History:\n{conversation_context}\n"

        implementation_guide = await generate_comprehensive_prompt(
            state, chunks, conversation_context, config
        )

        # Create the system prompt for explanation
        system_prompt = (
            "You are Granite, developed by IBM. " + QUERY_FOCUSED_JEST_TEST_PROMPT
        )

        # Add continuation-specific instructions if needed
        if is_continuation:
            system_prompt += (
                "\n"
                + get_continuation_prompt("general")
                + "\nEnsure your explanation continues seamlessly from the previous response, "
                "maintaining consistency in terminology and concepts."
            )

        # Format the final prompt similar to other functions
        formatted_prompt = f"""System: {system_prompt}

Available Context: {query_context}

Question: {original_query}

Implementation Guide:
{implementation_guide}

Answer:"""

        # Create message for LLM
        messages = [HumanMessage(content=formatted_prompt)]

        log_state_update("Generating Response", "Processing test query with context...")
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

        # Get performance metrics
        metrics = context_manager.get_metrics()
        log_agent_step(
            "Performance Metrics",
            f"Cache hits: {metrics['cache_hits']}, "
            f"Parallel ops: {metrics['parallel_operations']}, "
            f"Avg time: {metrics['average_processing_time']:.2f}s",
        )

        return {
            "messages": final_content,
            "current_agent": "end",
            "processing_metrics": metrics,
        }

    except Exception as e:
        log_agent_step("Jest Test Explainer", f"Error in explanation process: {str(e)}")
        return {
            "final_response": f"Error generating explanation: {str(e)}",
            "current_agent": "end",
            "error_state": {"message": str(e), "location": "explain_jest_tests"},
        }


async def generate_jest_tests(state: AgentState, config=None) -> Dict:
    """Agent that generates Jest tests using LWC code and test patterns with smart continuation support"""
    log_agent_step("Jest Test Generator", "Generating Jest test implementation")

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Creating Jest Tests for LWC",
            "details": {
                "description": "Generating comprehensive Jest tests for LWC components",
                "response": "Building test suite with mocks and proper assertions",
            },
        },
        config=config,
    )

    try:
        # Track continuation attempts to prevent infinite loops
        continuation_count = state.get("continuation_count", 0)
        if continuation_count > 3:  # Limit continuation attempts
            # Return the best version we have so far
            final_code = state.get("generated_lwc_test_code", "")
            # Try to fix the code to at least close all open brackets
            final_code = _fix_incomplete_code(final_code)

            return {
                "messages": "Generated Jest test code (partial implementation):\n\n"
                + final_code,
                "generated_lwc_test_code": final_code,
                "current_agent": "end",
            }

        # Check if this is a continuation
        is_continuation = bool(state.get("partial_test_code"))
        original_query = state["query"] or state.get("original_query")

        # Get LWC code
        lwc_code = state.get("lwc_code", {})

        # Handle both Document objects and strings
        js_docs = lwc_code.get("js", [])
        js_content = "\n".join(
            [
                doc.page_content if hasattr(doc, "page_content") else str(doc)
                for doc in js_docs
            ]
        )

        html_docs = lwc_code.get("html", [])
        html_content = "\n".join(
            [
                doc.page_content if hasattr(doc, "page_content") else str(doc)
                for doc in html_docs
            ]
        )

        # js_content = lwc_code.get("js", [])
        # html_content = lwc_code.get("html", [])

        # Get component structure
        component_structure = state.get("component_structure", {})
        if not component_structure and not is_continuation:
            component_structure = extract_lwc_structure(js_content, html_content)
            state["component_structure"] = component_structure

        # Get context queries and previous results
        context_queries = state.get("context_queries", [])
        chunk_results = state.get("chunk_results", [])

        conversation_context = _get_conversation_context(state)

        implementation_guide = await generate_comprehensive_prompt(
            state, chunk_results, conversation_context, config
        )

        # Process chunks only if not a continuation or if we don't have chunks yet
        if not is_continuation and not chunk_results:
            # Set up retriever
            factory = CodeRetrieverFactory()
            compressor = FlashrankRerank(top_n=3, model="ms-marco-TinyBERT-L-2-v2")
            retriever = ContextualCompressionRetriever(
                base_compressor=compressor,
                base_retriever=factory.stores["lwc_test_code"].as_retriever(
                    search_type="mmr",
                    search_kwargs={
                        "k": 10,
                        "fetch_k": settings.FETCH_K,
                        "param": {"ef": settings.EF},
                    },
                ),
            )

            # Process queries in parallel
            async def get_pattern_chunks(query_obj: Dict) -> List[Document]:
                try:
                    return await retriever.ainvoke(query_obj["query"])
                except Exception as e:
                    log_agent_step(
                        "Jest Test Generator",
                        f"Error retrieving pattern chunks: {str(e)}",
                    )
                    return []

            # Create tasks for parallel retrieval
            tasks = [get_pattern_chunks(query) for query in context_queries]
            chunk_results = await asyncio.gather(*tasks)

            # Save chunks for future continuations
            state["chunk_results"] = chunk_results

        # Determine what's already been generated and what needs to be continued
        partial_code = state.get("partial_test_code", "")

        # For continuation, analyze where the partial code ends to provide better context
        continuation_point = ""
        if is_continuation:
            # Find the last complete line that's not a comment
            lines = partial_code.split("\n")
            last_line = ""
            for line in reversed(lines):
                stripped = line.strip()
                if stripped and not stripped.startswith("//"):
                    last_line = line
                    break

            # Get the last 5 non-empty lines for context
            non_empty_lines = [line for line in lines if line.strip()]
            last_few_lines = "\n".join(non_empty_lines[-10:])

            continuation_point = f"""
The code ends with:
```javascript
{last_few_lines}
```

Continue writing from exactly after this point.
"""

        # Build the prompt differently for continuation vs. initial generation
        system_prompt = """You are a Salesforce LWC testing expert. Your task is to generate complete Jest test code for the provided LWC component.

Follow these strict guidelines:
1. Generate COMPLETE Jest test code that follows the exact patterns shown in the reference examples
2. Only use imports, mocks, and APIs that are shown in the example code or the component code
3. Never use or assume APIs that aren't explicitly shown in the context
4. Create comprehensive tests that cover all main functionality of the component
5. Include mocks for all Apex methods, LDS operations, and other external dependencies
6. Structure the tests following the pattern: describe -> beforeEach/afterEach -> individual test cases
7. Make tests specific to the component's actual functionality, not generic boilerplate
8. Include proper assertions for each test case that verify the component's behavior
9. Include setup code for creating the component and preparing test data
10. Only provide the Jest test code - no explanations or comments in the code itself
"""

        # Build context section differently based on continuation status
        query_context = ""

        if is_continuation:
            # For continuation, we use a specialized prompt with minimal context
            system_prompt = """You are a Salesforce LWC testing expert tasked with CONTINUING a partially written Jest test.

IMPORTANT INSTRUCTIONS:
1. You'll be shown the EXACT ending point of the current code
2. Start writing immediately after that point - do NOT repeat any existing code
3. Focus ONLY on completing the code
4. Ensure all describe/it blocks are properly closed
5. Maintain the same style, variables, and patterns as the existing code
6. Don't introduce new concepts that aren't already in the code
7. Generate production-quality Jest test code following Salesforce standards
8. Don't add any explanations or comments in the code itself
"""

            # First, check if we have repetition in our partial code
            # This can happen if the model keeps repeating the same sections
            cleaned_partial_code = _clean_repeated_sections(partial_code)
            if len(cleaned_partial_code) < len(partial_code):
                partial_code = cleaned_partial_code
                log_agent_step(
                    "Jest Test Generator",
                    "Detected and removed repeated sections in the partial code",
                )

            # For continuation, only show the last part of the partial code plus the continuation point
            last_few_hundred_chars = (
                partial_code[-1000:] if len(partial_code) > 1000 else partial_code
            )
            query_context = f"""
Last part of the partial test implementation:
```javascript
{last_few_hundred_chars}
```

{continuation_point}

Component Structure (For Reference Only):
```json
{json.dumps(component_structure, indent=2)}
```
"""
            # Extract a small sample of the component code for reference
            component_summary = _extract_important_parts(js_content)
            query_context += (
                f"\nComponent Summary:\n```javascript\n{component_summary}\n```\n"
            )

        else:
            # For initial generation, provide full context
            query_context = (
                f"LWC Component JavaScript Code:\n```javascript\n{js_content}\n```\n"
            )
            if html_content:
                query_context += (
                    f"\nLWC Component HTML Template:\n```html\n{html_content}\n```\n"
                )

            # Add component structure
            query_context += f"\nComponent Structure Analysis:\n```json\n{json.dumps(component_structure, indent=2)}\n```\n"

            # Add test patterns
            for i, (query, chunks) in enumerate(zip(context_queries, chunk_results)):
                if i >= 3:  # Limit to 3 patterns
                    break

                query_context += f"\nReference Test Pattern for: {query['query']}\n"
                query_context += f"Rationale: {query['rationale']}\n"

                for j, chunk in enumerate(
                    chunks[:2]
                ):  # Limit to top 2 chunks per query
                    query_context += (
                        f"Example {j+1}:\n```javascript\n{chunk.page_content}\n```\n"
                    )

            # conversation_context = _get_conversation_context(state)
            query_context += f"\nConversation History:\n{conversation_context}"

        # Format the final prompt based on whether it's continuation
        if is_continuation:
            formatted_prompt = f"""System: {system_prompt}

{query_context}

Implementation Guide:
{implementation_guide}

IMPLEMENTATION GUIDE ANALYSIS:
- Carefully review the implementation guide to understand the overall approach and architectural patterns
- Use the implementation guide to inform your design decisions and code structure
- Follow the suggested patterns and methodologies outlined in the implementation guide
- Ensure your code aligns with the best practices and standards set forth in the guide

IMPORTANT: CONTINUE the Jest test code exactly from where it currently ends. DO NOT repeat any existing code. Just write what comes next.
"""
        else:
            formatted_prompt = f"""System: {system_prompt}

Available Context:
{query_context}

Implementation Guide:
{implementation_guide}

User Query: {original_query}

Generate complete, production-ready Jest test code for this LWC component. Focus on creating tests for all functionality, including error paths, and follow the patterns in the examples:
"""

        # Use streaming LLM for response
        if config is None:
            config = {}
        response = await llm_provider.stream_llm.ainvoke(
            [HumanMessage(content=formatted_prompt)], config=config
        )

        # Extract content
        new_content = response.content.strip()

        # Process the response
        if is_continuation:
            # For continuation, intelligently append content
            # Check for common continuation issues
            if new_content.startswith("```javascript"):
                # Remove code block markers
                new_content = re.sub(r"^```javascript\s*", "", new_content)
                new_content = re.sub(r"```\s*$", "", new_content)

            # Check if the model repeated the last few lines
            last_lines = partial_code.strip().split("\n")[-5:]  # Get last 5 lines
            joined_last_lines = "\n".join(last_lines)

            if new_content.startswith(joined_last_lines):
                # Remove the repeated part
                new_content = new_content[len(joined_last_lines) :].strip()
                log_agent_step(
                    "Jest Test Generator",
                    "Detected and removed repeated lines at continuation point",
                )

            # Join with a newline only if needed
            if (
                partial_code.strip().endswith(";")
                or partial_code.strip().endswith("}")
                or partial_code.strip().endswith("{")
            ):
                complete_code = f"{partial_code}\n{new_content}"
            else:
                complete_code = f"{partial_code} {new_content}"
        else:
            # First generation attempt
            complete_code = new_content

        # Check if code seems complete
        is_complete = _check_jest_completion(complete_code)

        if not is_complete and continuation_count < 3:
            # Need to continue - set up state for next iteration
            log_agent_step(
                "Jest Test Generator",
                f"Code generation incomplete, continuing... (attempt {continuation_count + 1})",
            )
            return {
                "messages": "I'm generating the Jest test code in parts due to length constraints. Let me continue...",
                "partial_test_code": complete_code,
                "generated_lwc_test_code": complete_code,  # Save current progress
                "original_query": original_query,
                "continuation_count": continuation_count + 1,
                "current_agent": "jest_test_generator",  # Return to self for continuation
            }

        # Either code is complete or we've reached max attempts
        if is_complete:
            log_agent_step(
                "Jest Test Generator", "Successfully generated complete Jest test code"
            )
        else:
            log_agent_step(
                "Jest Test Generator",
                "Maximum continuation attempts reached; returning best effort",
            )
            # Try to fix the code to at least close all open brackets
            complete_code = _fix_incomplete_code(complete_code)

        return {
            "messages": complete_code,
            "generated_lwc_test_code": complete_code,
            "current_agent": "end",
        }

    except Exception as e:
        log_agent_step("Jest Test Generator", f"Error: {str(e)}")
        return {
            "final_response": f"Error generating Jest tests: {str(e)}",
            "current_agent": "end",
            "error_state": {"message": str(e), "location": "generate_jest_tests"},
        }


def _extract_important_parts(js_content: str) -> str:
    """Extract important parts of the component code for continuation context"""
    # Extract imports, method signatures, and wire configurations
    important_parts = []

    # Get all import statements
    import_lines = re.findall(r"import.*?;", js_content, re.DOTALL)
    if import_lines:
        important_parts.append("// Imports")
        important_parts.extend(import_lines)

    # Get method signatures
    method_signatures = re.findall(
        r"(async\s+)?([a-zA-Z_$][a-zA-Z0-9_$]*)\s*\([^)]*\)\s*{", js_content
    )
    if method_signatures:
        important_parts.append("\n// Methods")
        for async_prefix, method_name in method_signatures:
            prefix = "async " if async_prefix else ""
            important_parts.append(f"{prefix}{method_name}(...) {{...}}")

    # Get wire decorators
    wire_decorators = re.findall(r"@wire\s*\([^)]+\)[^;]*", js_content, re.DOTALL)
    if wire_decorators:
        important_parts.append("\n// Wire configurations")
        important_parts.extend(wire_decorators)

    return "\n".join(important_parts)


def _clean_repeated_sections(code: str) -> str:
    """Clean repeated sections in the partial code that may occur during continuation"""
    lines = code.split("\n")

    # Check for large duplicated blocks
    cleaned_lines = []
    i = 0
    while i < len(lines):
        # Skip if this line is already processed
        if i in [idx for idx, _ in enumerate(cleaned_lines)]:
            i += 1
            continue

        # Look for duplicated blocks (minimum 5 lines)
        found_duplicate = False
        for block_size in range(5, 20):  # Check blocks from 5 to 20 lines
            if i + block_size * 2 <= len(lines):
                block1 = "\n".join(lines[i : i + block_size])
                block2 = "\n".join(lines[i + block_size : i + block_size * 2])

                if block1 == block2:
                    # Found a duplicated block, only keep one copy
                    cleaned_lines.extend(lines[i : i + block_size])
                    i += block_size * 2
                    found_duplicate = True
                    break

        if not found_duplicate:
            cleaned_lines.append(lines[i])
            i += 1

    return "\n".join(cleaned_lines)


def _fix_incomplete_code(code: str) -> str:
    """Fix incomplete code by closing all open brackets and blocks"""
    # Count unclosed brackets and parentheses
    open_braces = code.count("{") - code.count("}")
    open_parens = code.count("(") - code.count(")")

    # If no issues, return original code
    if open_braces <= 0 and open_parens <= 0:
        return code

    # Add missing closing brackets and parentheses
    fixed_code = code

    # First check if we're in the middle of a test case
    if "it('" in fixed_code or 'it("' in fixed_code:
        # Get the last test case
        test_matches = list(re.finditer(r'it\s*\(\s*[\'"]([^\'"]+)[\'"]', fixed_code))
        if test_matches:
            last_test = test_matches[-1]
            # Check if this test is closed properly
            test_start_pos = last_test.start()
            code_after_test = fixed_code[test_start_pos:]

            # If the test doesn't have enough closing brackets, add an assertion and close it
            if code_after_test.count("{") > code_after_test.count("}"):
                fixed_code += (
                    "\n    expect(true).toBe(true); // Auto-completed assertion"
                )

    # Close any remaining open constructs
    for _ in range(open_parens):
        fixed_code += ")"

    for _ in range(open_braces):
        fixed_code += "\n}"

    # If we're closing a describe block, add the trailing semicolon
    if open_braces > 0 and "describe(" in fixed_code:
        fixed_code += ";"

    return fixed_code


def _check_jest_completion(code: str) -> bool:
    """Check if the Jest test code looks complete"""
    if not code:
        return False

    # Check for closing patterns
    code_lines = code.rstrip().split("\n")
    last_line = code_lines[-1] if code_lines else ""
    has_closing_describe = last_line.strip().endswith("});")

    # Check for essential components
    has_imports = "import" in code
    has_describe = "describe(" in code
    has_it = "it(" in code

    # Check for proper structure with matching brackets
    stack = []
    for char in code:
        if char in "{(":
            stack.append(char)
        elif char == "}" and stack and stack[-1] == "{":
            stack.pop()
        elif char == ")" and stack and stack[-1] == "(":
            stack.pop()

    balanced_brackets = len(stack) == 0

    # Count test cases - should have at least 2 for a complete suite
    test_count = code.count("it(")
    sufficient_tests = test_count >= 2

    # Count mocks - should have mocks for external dependencies
    has_mocks = "jest.mock" in code

    return (
        has_imports
        and has_describe
        and has_it
        and balanced_brackets
        and sufficient_tests
        and has_mocks
        and has_closing_describe
    )


def extract_lwc_structure(js_content: str, html_content: str = "") -> Dict:
    """Extracts key structural information from LWC component code to guide test generation"""
    structure = {
        "imports": [],
        "apex_methods": [],
        "event_handlers": [],
        "lifecycle_hooks": [],
        "properties": [],
        "tracked_properties": [],
        "wire_services": [],
    }

    # Extract imports
    import_pattern = r'import\s+([^;]+)\s+from\s+[\'"]([^\'"]+)[\'"]'
    for match in re.finditer(import_pattern, js_content):
        structure["imports"].append(
            {"name": match.group(1).strip(), "source": match.group(2).strip()}
        )

    # Extract Apex methods
    apex_pattern = r'import\s+{([^}]+)}\s+from\s+[\'"]@salesforce/apex/([^\'"]+)[\'"]'
    for match in re.finditer(apex_pattern, js_content):
        methods = [m.strip() for m in match.group(1).split(",")]
        controller = match.group(2).strip()
        for method in methods:
            structure["apex_methods"].append(
                {"method": method, "controller": controller}
            )

    # Extract wire services
    wire_pattern = r"@wire\s*\(\s*([^,)]+)(?:\s*,\s*({[^}]+}))?\s*\)"
    for match in re.finditer(wire_pattern, js_content):
        service = match.group(1).strip()
        params = match.group(2) if match.group(2) else ""
        structure["wire_services"].append({"service": service, "params": params})

    # Extract tracked properties
    tracked_pattern = r"@track\s+([a-zA-Z0-9_]+)"
    for match in re.finditer(tracked_pattern, js_content):
        structure["tracked_properties"].append(match.group(1))

    # Extract event handlers from JS
    event_handler_pattern = r"(handle[A-Z][a-zA-Z0-9_]*)\s*\("
    for match in re.finditer(event_handler_pattern, js_content):
        structure["event_handlers"].append(match.group(1))

    # Extract event handlers from HTML
    if html_content:
        html_event_pattern = r'on([a-z]+)="([^"]+)"'
        for match in re.finditer(html_event_pattern, html_content):
            handler = match.group(2).strip()
            if "(" in handler:
                handler = handler.split("(")[0]
            structure["event_handlers"].append(handler)

    # Extract lifecycle hooks
    lifecycle_pattern = (
        r"(connectedCallback|disconnectedCallback|renderedCallback|errorCallback)\s*\("
    )
    for match in re.finditer(lifecycle_pattern, js_content):
        structure["lifecycle_hooks"].append(match.group(1))

    return structure


def format_test_patterns(patterns: List[Document]) -> str:
    """Format test patterns in a consistent way with markdown code blocks

    Args:
        patterns: List of retrieved test pattern documents

    Returns:
        Formatted string with test patterns in code blocks
    """
    return "\n".join(
        [f"```javascript\n{pattern.page_content}\n```" for pattern in patterns]
    )


async def jest_test_modifier(state: AgentState, config=RunnableConfig) -> Dict:
    """Agent that modifies existing Jest tests based on user request"""
    log_agent_step("Jest Test Modifier", "Modifying existing Jest test implementation")

    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Modifying Jest tests...",
            "details": {
                "description": "Analyzing test code for modification",
                "response": f"Processing request: {state['query']}",
            },
        },
        config=config,
    )

    try:
        # Get required state
        original_query = state["query"] or state.get("original_query")
        jest_test_chunks = state.get("jest_test_chunks", {})
        lwc_code = state.get("lwc_code", {})
        component_structure = state.get("component_structure", {})
        context_queries = state.get("context_queries", [])

        implementation_guide = await generate_comprehensive_prompt(
            state, jest_test_chunks, conversation_context, config
        )

        # Get existing test code
        existing_test_code = ""
        if "test" in jest_test_chunks and jest_test_chunks["test"]:
            existing_test_code = "\n".join(
                [doc.page_content for doc in jest_test_chunks["test"]]
            )

        if not existing_test_code:
            return {
                "messages": "No existing Jest test code found to modify. Please provide the test code or specify the component name.",
                "current_agent": "end",
                "error_state": {
                    "message": "No existing Jest test code found to modify",
                    "location": "jest_test_modifier",
                },
            }

        # Get component code
        js_content = (
            "\n".join([doc.page_content for doc in lwc_code.get("js", [])])
            if lwc_code.get("js")
            else ""
        )
        html_content = (
            "\n".join([doc.page_content for doc in lwc_code.get("html", [])])
            if lwc_code.get("html")
            else ""
        )

        # Retrieve context examples
        modification_examples = []

        if context_queries:
            # Set up retriever
            factory = CodeRetrieverFactory()
            compressor = FlashrankRerank(top_n=3, model="ms-marco-TinyBERT-L-2-v2")
            retriever = ContextualCompressionRetriever(
                base_compressor=compressor,
                base_retriever=factory.stores["lwc_test_code"].as_retriever(
                    search_type="mmr",
                    search_kwargs={
                        "k": 10,
                        "fetch_k": settings.FETCH_K,
                        "param": {"ef": settings.EF},
                    },
                ),
            )

            # Process queries in parallel
            async def get_examples(query_obj: Dict) -> List[Document]:
                try:
                    return await retriever.ainvoke(query_obj["query"])
                except Exception as e:
                    log_agent_step(
                        "Jest Test Modifier",
                        f"Error retrieving examples: {str(e)}",
                    )
                    return []

            # Create tasks for parallel retrieval
            tasks = [get_examples(query) for query in context_queries]
            example_results = await asyncio.gather(*tasks)

            # Process and format examples
            for i, (query, examples) in enumerate(
                zip(context_queries, example_results)
            ):
                if i >= 2:  # Limit to 2 queries
                    break

                for j, example in enumerate(
                    examples[:1]
                ):  # Limit to 1 example per query
                    modification_examples.append(
                        {
                            "query": query["query"],
                            "rationale": query.get("rationale", "Relevant example"),
                            "code": example.page_content,
                        }
                    )

        # Build modification prompt
        system_prompt = """You are a Salesforce LWC testing expert. Your task is to modify existing Jest test code according to the user's request.

IMPLEMENTATION GUIDE ANALYSIS:
- Carefully review the implementation guide to understand the overall approach and architectural patterns
- Use the implementation guide to inform your design decisions and code structure
- Follow the suggested patterns and methodologies outlined in the implementation guide
- Ensure your code aligns with the best practices and standards set forth in the guide

Follow these guidelines:
1. Focus ONLY on implementing the specific modifications requested by the user
2. Make targeted changes to address the request without rewriting unrelated code
3. Maintain the existing testing style, patterns, and structure
4. Ensure consistent variable naming and mocking approaches
5. Clearly identify what parts of the code you're modifying and why
6. Don't add unnecessary explanations in the code itself
7. Optimize the tests for readability and maintainability

Your response should be:
1. A brief explanation of the changes you're making (2-3 sentences)
2. The relevant modified code blocks (not the entire test file if only portions needed changes)
3. A brief explanation of what you've accomplished (1-2 sentences)

Make your response conversational, precise, and developer-focused."""

        # Build context section
        query_context = f"""Original Jest Test Code:
```javascript
{existing_test_code}
```

LWC Component Code:
```javascript
{js_content}
```

"""

        if html_content:
            query_context += f"""HTML Template:
```html
{html_content}
```

"""

        # Add component structure
        if component_structure:
            query_context += f"""Component Structure (for reference):
```json
{json.dumps(component_structure, indent=2)}
```

"""

        # Add modification examples if available
        if modification_examples:
            query_context += "Reference Examples:\n"
            for i, example in enumerate(modification_examples):
                query_context += f"""
Example {i+1} - {example['rationale']}:
```javascript
{example['code']}
```
"""

        conversation_context = _get_conversation_context(state)
        query_context += f"\nConversation History:\n{conversation_context}"

        # Format the final prompt
        formatted_prompt = f"""System: {system_prompt}

Available Context:
{query_context}

Implementation Guide:
{implementation_guide}

User Modification Request: {original_query}

Please modify the Jest test code to address the user's request. Focus on targeted changes that implement the requested modifications while maintaining the existing code structure and style.
"""

        # Use streaming LLM for response
        response = await llm_provider.stream_llm.ainvoke(
            [HumanMessage(content=formatted_prompt)], config=config
        )

        # Extract content
        response_content = response.content.strip()

        # For better usability, let's extract the modified code from the response
        # First, try to extract code blocks
        code_blocks = re.findall(
            r"```(?:javascript|js)?\s*(.*?)\s*```", response_content, re.DOTALL
        )

        # If we found code blocks, combine them
        modified_code = ""
        if code_blocks:
            modified_code = "\n\n".join(code_blocks)

        # If no code blocks found, use the existing code
        if not modified_code:
            modified_code = existing_test_code

        # Store the modified code in the state
        return {
            "messages": response_content,
            "generated_lwc_test_code": modified_code,
            "current_agent": "end",
        }

    except Exception as e:
        log_agent_step("Jest Test Modifier", f"Error: {str(e)}")
        return {
            "messages": f"Error modifying Jest tests: {str(e)}",
            "current_agent": "end",
            "error_state": {
                "message": str(e),
                "location": "jest_test_modifier",
            },
        }


async def generate_jest_tests_direct(state: AgentState, config=RunnableConfig) -> Dict:
    """Agent that generates Jest tests for provided LWC code with continuation support - Not Used at the moment"""
    log_agent_step("Jest Test Generator", "Generating Jest tests for provided LWC")

    try:
        # Check if this is a continuation
        is_continuation = bool(state.get("continuation_context"))
        original_query = state["query"] or state.get("original_query")

        # Extract LWC code and query
        lwc_code = state.get("lwc_code") or state["query"]

        # Get conversation context
        conversation_context = _get_conversation_context(state)

        test_patterns = []
        if not is_continuation:
            # Set up test pattern retrieval
            factory = CodeRetrieverFactory()
            test_store = factory.stores["lwc_test_code"]
            base_retriever = test_store.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": 20,
                    "fetch_k": settings.FETCH_K,
                    "param": {"ef": settings.EF},
                },
            )
            compressor = FlashrankRerank(top_n=5, model="ms-marco-TinyBERT-L-2-v2")
            FlashrankRerank.model_rebuild()
            compression_retriever = ContextualCompressionRetriever(
                base_compressor=compressor, base_retriever=base_retriever
            )

            # Get relevant test patterns
            test_query = generate_test_query(lwc_code)
            test_patterns = compression_retriever.invoke(test_query)

        # Build context section
        query_context = ""

        # Add LWC code
        query_context += (
            "LWC Implementation:\n" "```javascript\n" f"{lwc_code}\n" "```\n"
        )

        # Add test patterns if not continuation
        if not is_continuation:
            for i, pattern in enumerate(test_patterns):
                query_context += (
                    f"\nTest Pattern {i + 1}:\n"
                    "```javascript\n"
                    f"{pattern.page_content}\n"
                    "```\n"
                )

        # Add continuation context if present
        if is_continuation and state.get("continuation_context"):
            query_context += "\nPrevious Incomplete Response:\n"
            query_context += f"{state['continuation_context']}\n"

        # Add conversation context
        query_context += f"\nConversation History:\n{conversation_context}\n"

        # Create the system prompt
        system_prompt = (
            "You are Granite, developed by IBM. " + LWC_TEST_GENERATOR_PROMPT
        )

        # Add continuation-specific instructions if needed
        if is_continuation:
            system_prompt += (
                "\n"
                + get_continuation_prompt("lwc_test")
                + "\nEnsure your test implementation continues seamlessly from the previous response, "
                "maintaining consistency in test structure and patterns."
            )

        # Format the final prompt similar to other functions
        formatted_prompt = f"""System: {system_prompt}

Available Context: {query_context}

Question: {original_query}

Answer:"""

        # Generate tests
        response = await llm_provider.stream_llm.ainvoke(
            [HumanMessage(content=formatted_prompt)], config=config
        )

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

        return {"messages": final_content, "current_agent": "end"}

    except Exception as e:
        log_agent_step(
            "Jest Test Generator", f"Error in direct test generation: {str(e)}"
        )
        return {
            "final_response": f"Error generating Jest tests: {str(e)}",
            "current_agent": "end",
            "error_state": {
                "message": str(e),
                "location": "generate_jest_tests_direct",
            },
        }


async def generate_method_test(state: AgentState, config=RunnableConfig) -> Dict:
    """
    Specialized agent for generating tests for specific methods.
    Provides a conversational, developer-friendly response with complete implementation.
    Optimized for streaming responses to the user.
    """
    log_agent_step("Method Test Generator", "Generating tests for specified methods")

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Creating Targeted Method Tests",
            "details": {
                "description": "Generating focused test methods for specific functionality",
                "response": "Building precise test cases for the targeted methods",
            },
        },
        config=config,
    )

    try:
        # Get required state
        query = state.get("query", "")
        context_chunks = state.get("context_chunks", [])
        formatted_context = state.get("context", "")
        methods_to_test = state.get("methods_to_test", [])
        explicitly_needs_mocking = state.get("explicitly_needs_mocking", False)

        # Extract code from state
        code_analysis = get_apex_code_for_test(state)
        if "error" in code_analysis:
            return {
                "messages": f"Error: {code_analysis['error']}",
                "current_agent": "end",
                "error_state": {
                    "message": code_analysis["error"],
                    "location": "generate_method_test",
                },
            }

        # If no specific methods were identified, try to extract them again
        if not methods_to_test:
            all_methods = extract_method_names(code_analysis["code"])
            methods_to_test = await extract_methods_with_llm(query, all_methods)

            # If still no methods, default to the first few methods in the class
            if not methods_to_test and all_methods:
                # Limit to first 2-3 methods
                methods_to_test = all_methods[: min(3, len(all_methods))]

        # Create a focused prompt for method test generation
        system_prompt = f"""As a Salesforce developer, create test methods for the Apex code based on this query: "{query}"

Focus on writing complete, production-ready test methods for the following specific methods: {", ".join(methods_to_test)}

Code to Test:
```apex
{code_analysis["code"]}
```

Reference Pattern Examples:
{formatted_context}

Guidelines:
1. Generate complete, robust test methods that follow Salesforce best practices
2. Include all necessary setup, {"mocking/stubbing, " if explicitly_needs_mocking else ""}and assertions
3. Use Test.startTest() and Test.stopTest() boundaries
4. Implement proper Given/When/Then structure with GherkinAssertionBuilder for assertions
5. {"Include mocking with Query.setMock and DML.setMock" if explicitly_needs_mocking else "Use straightforward test data setup"}
6. Include meaningful assertions that validate actual behavior

Important Requirements:
- Each test method should function independently with all necessary setup
- Generate exactly what's needed for the test to work in isolation
- Follow the pattern examples from the context if available
- Base your implementation directly on the query and the Apex code provided
{f"- Include appropriate stub implementation following the StubHelper pattern" if explicitly_needs_mocking else ""}

Structure your response:
1. A brief introduction that directly addresses the developer's request (1-2 sentences)
2. Complete test method implementations with proper comments, setup, and assertions
3. A concise explanation of key testing decisions (e.g., "I used X pattern because...")
4. A brief conclusion noting what the test accomplishes (1 sentence)

Write as if you're responding directly to a colleague who asked for help writing these tests.
"""

        # Generate the test method response
        response = await llm_provider.stream_llm.ainvoke(
            [SystemMessage(content=system_prompt)], config=config
        )

        content = response.content

        # Extract the code blocks for state tracking
        code_blocks = re.findall(r"```apex\s*(.*?)\s*```", content, re.DOTALL)
        test_code = "\n\n".join(code_blocks) if code_blocks else content

        # Store the generated code in state
        return {
            "messages": content,
            "generated_test_code": test_code,
            "current_agent": "end",
        }

    except Exception as e:
        log_agent_step("Method Test Generator", f"Error: {str(e)}")
        return {
            "messages": f"Error generating method tests: {str(e)}",
            "current_agent": "end",
            "error_state": {
                "message": str(e),
                "location": "generate_method_test",
            },
        }


async def plan_apex_test_implementation(
    state: AgentState, config=RunnableConfig
) -> Command[Literal["test_setup_generator"]]:
    """Plan test implementation with focused test scenarios and data requirements"""
    log_agent_step("Test Planner", "Creating test implementation plan")

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Planning Test Implementation",
            "details": {
                "description": "Developing a comprehensive test strategy",
                "response": "Analyzing code to identify key test scenarios and requirements",
            },
        },
        config=config,
    )

    try:
        # Get required data
        code_analysis = state.get("code_analysis", {})
        code_structure = (
            state.get("code_structure", {}) if state.get("code_structure") else {}
        )
        formatted_contexts = state.get("formatted_contexts", {})
        explicitly_needs_mocking = state.get("explicitly_needs_mocking", False)
        original_query = state.get("original_query") or state.get("query", "")
        test_approach = state.get("test_approach", {})

        # Extract context for planning
        setup_context = formatted_contexts.get("setup_context", "")
        stub_context = formatted_contexts.get("stub_context", "")
        context_chunks = state.get("context_chunks", {})

        # Get conversation context
        conversation_history = _get_conversation_context(state)

        # Determine appropriate mocking approach based on code analysis and test_approach
        has_db_operations = len(code_structure.get("database_operations", [])) > 0
        has_queries = "SELECT" in code_analysis.get(
            "code", ""
        ) or "SOQL" in code_analysis.get("code", "")
        has_external_dependencies = (
            len(code_structure.get("external_dependencies", [])) > 0
        )

        # Get approach details from test_approach
        approach_style = test_approach.get("test_style", "standard")
        data_approach = test_approach.get("data_approach", "create")
        focus_methods = test_approach.get("focus_methods", [])

        # Define a mocking approach based on the test_approach
        mocking_approach = ""
        if data_approach == "mock" or approach_style in [
            "advanced",
            "mocking_stubbing",
            "query_abstraction",
        ]:
            mocking_approach += (
                "Use mocking and stubbing to avoid database operations. "
            )

            if has_queries:
                mocking_approach += "Implement Query.setMock for SOQL queries. "

            if has_db_operations:
                mocking_approach += (
                    "Implement DML.setMock to verify database operations. "
                )

            if has_external_dependencies:
                mocking_approach += (
                    "Use Mock implementations for external dependencies. "
                )

            if explicitly_needs_mocking:
                mocking_approach += "Use StubHelper for creating stubs as specifically requested by the user. "

            implementation_guide = await generate_comprehensive_prompt(
                state, context_chunks, conversation_history, config
            )

        # Enhanced planning prompt with RAG-based context patterns
        planning_prompt = f"""You are a Salesforce test architect creating a test plan for Apex code. Use the available context to understand Salesforce objects, fields, relationships, and code patterns while never fabricating non-existent elements.

Code to Test:
```apex
{code_analysis.get('code', '')}
```

Class Analysis:
- Class name: {code_structure.get('class_name', 'Unknown')}
- Methods: {', '.join(code_structure.get('methods', ['None']))}
- SObjects used: {', '.join(code_structure.get('sobject_types', ['None']) if isinstance(code_structure.get('sobject_types'), set) else ['None'])}
- Database operations: {', '.join(code_structure.get('database_operations', ['None']))}
- External dependencies: {', '.join(code_structure.get('external_dependencies', ['None']))}

Available Context for Test Patterns:
{context_chunks}

Reference Test Setup Patterns:
{setup_context}

Stubbing/Mocking Reference:
{stub_context}

User Query:
{original_query}

Test Approach:
- Test Style: {approach_style}
- Data Approach: {data_approach}
{"- Focus Methods: " + ', '.join(focus_methods) if focus_methods else ""}

Conversation History:
{conversation_history}

Implementation Guide:
{implementation_guide}

IMPLEMENTATION GUIDE ANALYSIS:
- Carefully review the implementation guide to understand the overall approach and architectural patterns
- Use the implementation guide to inform your design decisions and code structure
- Follow the suggested patterns and methodologies outlined in the implementation guide
- Ensure your code aligns with the best practices and standards set forth in the guide

IMPORTANT TESTING GUIDELINES:
- Use ONLY Salesforce objects, fields, and relationships from the available context
- NEVER insert test records during database setup - follow mocking approach with DML.setMock
- NEVER call class methods directly in tests - use mocking with Query.setMock instead
- Use appropriate placeholders (e.g., "TODO: Verify specific field mapping") when context is missing
- Follow patterns from context to ensure integration compatibility
- Design test plan that builds upon previous stage outputs

Create a practical test plan with these components:
1. TEST_SCENARIOS: 2-4 key test scenarios covering the main functionality based on available context
2. TEST_DATA_APPROACH: Mock data strategy using patterns from context, avoiding database inserts
3. MOCKING_STRATEGY: How to mock operations and dependencies, specifically:
   {mocking_approach if mocking_approach else "Use mocking patterns from context, avoid direct database operations."}
4. VERIFICATION_STRATEGY: How to verify expected outcomes using GherkinAssertionBuilder and mock verifications

Your plan should leverage available context patterns while being practical for implementation.
Return your plan in a clear, structured format that builds upon previous stage outputs.
"""

        # Get plan from LLM
        messages = [SystemMessage(content=planning_prompt)]
        response = await llm_provider.gen_llm.ainvoke(messages, config=config)

        # Parse the response
        test_plan = response.content

        # Dispatch progress event
        await adispatch_custom_event(
            "agent_progress",
            {
                "chunk": "Test plan completed",
                "details": {
                    "description": "Developed a comprehensive test strategy",
                    "response": str(test_plan),
                },
            },
            config=config,
        )

        # Extract key methods to test (up to 4)
        methods_to_test = []
        if code_structure and code_structure.get("methods"):
            # If we have focus methods in test_approach, prioritize those
            if focus_methods:
                for method in focus_methods[:4]:
                    methods_to_test.append(method)
            else:
                # Otherwise use methods from code structure
                for method in code_structure.get("methods", [])[:4]:
                    if method.lower() not in ["equals", "hashcode", "tostring"]:
                        methods_to_test.append(method)

        # Prepare for staged generation
        test_method_batches = []
        if methods_to_test:
            # Group methods into batches of 2
            for i in range(0, len(methods_to_test), 2):
                batch = methods_to_test[i : i + 2]
                test_method_batches.append(batch)

        return Command(
            update={
                "test_plan": test_plan,
                "methods_to_test": methods_to_test,
                "test_method_batches": test_method_batches,
                "current_batch_index": 0,
                "messages": f"# Test Plan\n\n{test_plan}",
                "implementation_guide": implementation_guide,
            },
            goto="test_setup_generator",
        )

    except Exception as e:
        log_agent_step("Test Planner", f"Error in test planning: {str(e)}")
        import traceback

        log_agent_step("Test Planner", traceback.format_exc())
        return Command(
            update={
                "error_state": {
                    "message": f"Error in test planning: {str(e)}",
                    "location": "plan_apex_test_implementation",
                }
            },
            goto="error_handler",
        )


async def generate_test_setup(
    state: AgentState, config=RunnableConfig
) -> Command[Literal["test_stub_generator"]]:
    """Generate test class setup with fields and data setup methods"""
    log_agent_step("Test Setup Generator", "Generating test setup")

    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Generating test setup...",
            "details": {
                "description": "Creating test class skeleton",
                "response": "Analyzing code structure and generating test setup",
            },
        },
        config=config,
    )

    try:
        # Get required data
        code_analysis = state.get("code_analysis", {})
        code_structure = state.get("code_structure", {})
        test_plan = state.get("test_plan", "")
        formatted_contexts = state.get("formatted_contexts", {})
        explicitly_needs_mocking = state.get("explicitly_needs_mocking", False)
        original_query = state.get("original_query") or state.get("query", "")
        test_approach = state.get("test_approach", {})

        # Extract relevant contexts
        setup_context = formatted_contexts.get("setup_context", "")
        stub_context = formatted_contexts.get("stub_context", "")
        context_chunks = state.get("context_chunks", {})

        # Determine class name
        class_name = code_structure.get("class_name", "Unknown")
        test_class_name = f"{class_name}Test"

        # Detect code patterns requiring specific mocking approaches
        has_db_operations = len(code_structure.get("database_operations", [])) > 0
        has_queries = "SELECT" in code_analysis.get(
            "code", ""
        ) or "SOQL" in code_analysis.get("code", "")
        has_external_dependencies = (
            len(code_structure.get("external_dependencies", [])) > 0
        )
        sobjects = (
            list(code_structure.get("sobject_types", set()))
            if isinstance(code_structure.get("sobject_types"), set)
            else []
        )

        # Determine if the code style suggests query abstraction
        query_abstraction_approach = (
            re.search(
                r"(?:public|private)\s+(?:static\s+)?List<\w+>\s+\w+Query",
                code_analysis.get("code", ""),
            )
            is not None
        )

        # Identify potential stub dependencies from code
        potential_stub_classes = []
        code_lines = code_analysis.get("code", "").split("\n")
        for line in code_lines:
            # Look for dependency injection patterns
            constructor_param_match = re.search(
                r"public\s+\w+\s*\(\s*(\w+)\s+\w+\s*\)", line
            )
            if constructor_param_match:
                param_type = constructor_param_match.group(1)
                if param_type not in [
                    "String",
                    "Integer",
                    "Boolean",
                    "Decimal",
                    "Id",
                    "Date",
                    "DateTime",
                ]:
                    potential_stub_classes.append(param_type)

            # Look for instance variables that might be dependencies
            instance_var_match = re.search(r"private\s+(\w+)\s+\w+;", line)
            if instance_var_match:
                var_type = instance_var_match.group(1)
                if var_type not in [
                    "String",
                    "Integer",
                    "Boolean",
                    "Decimal",
                    "Id",
                    "Date",
                    "DateTime",
                ] and not var_type.endswith("__c"):
                    potential_stub_classes.append(var_type)

        # Get conversation context
        conversation_history = _get_conversation_context(state)

        # Create specialized mocking instructions based on code analysis
        mocking_instructions = ""
        if explicitly_needs_mocking or has_external_dependencies:
            mocking_instructions = """
Include these mocking components:
1. Instance variables for mocks and test data
2. Fields to track DML operations and SOQL query results
"""
            if has_queries:
                mocking_instructions += """
3. QueryMock implementation:
   - For single object queries: `QueryMock mock = new QueryMock(mockRecords);`
   - For multiple objects: `QueryMock.MultiObject mock = new QueryMock.MultiObject();`
   - Set the mock: `Query.setMock(mock);`
"""
            if has_db_operations:
                mocking_instructions += """
4. DmlMocks implementation:
   - Create the mock: `DmlMocks.TrackRecords dmlMock = new DmlMocks.TrackRecords();`
   - Set the mock: `Dml.setMock(dmlMock);`
   - Include verification helpers to check operations were performed
"""
            if has_external_dependencies:
                if "HTTP" in code_structure.get("external_dependencies", []):
                    mocking_instructions += """
5. HttpCalloutMock implementation:
   - Create an inner class implementing HttpCalloutMock
   - Set mock with Test.setMock(HttpCalloutMock.class, mockInstance);
"""
            if potential_stub_classes:
                mocking_instructions += f"""
6. StubHelper preparation for dependency injection:
   - The following dependencies might need stubs: {', '.join(potential_stub_classes)}
   - Include setup code that will be compatible with the stub generation step
   - DO NOT create the actual stub classes yet, only prepare for them
"""
            if query_abstraction_approach:
                mocking_instructions += """
7. Query method stubbing:
   - Create stubs for query utility methods
   - Set up stub behavior to return mock data
"""

        # Create setup generation prompt with RAG-based context integration
        setup_prompt = f"""Generate the test class setup code for {class_name} using available context patterns.

Code to Test:
```apex
{code_analysis.get('code', '')}
```

Test Plan from Previous Stage:
{test_plan}

User Query:
{original_query}

Conversation History:
{conversation_history}

Available Context Patterns:
{context_chunks}

Reference Setup Patterns:
{setup_context}

Stubbing Reference:
{stub_context}

Implementation Guide:
{state.get("implementation_guide")}

IMPLEMENTATION GUIDE ANALYSIS:
- Carefully review the implementation guide to understand the overall approach and architectural patterns
- Use the implementation guide to inform your design decisions and code structure
- Follow the suggested patterns and methodologies outlined in the implementation guide
- Ensure your code aligns with the best practices and standards set forth in the guide

IMPORTANT SETUP GUIDELINES:
- Consider Salesforce objects, fields, relationships, and code patterns from available context
- NEVER insert test records during setup - use mocking approach with DML.setMock
- NEVER call class methods directly - prepare mocks for Query.setMock instead
- Use appropriate placeholders when relevant context is missing (don't fabricate API names)
- Follow patterns from context for integration compatibility with other test stages
- Build setup that supports the test plan from previous stage

Create the test class setup code that includes:
1. Class declaration with @isTest annotation
2. GherkinAssertionBuilder for assertions
{"3. Static fields for mock data and tracking based on context patterns" if explicitly_needs_mocking else "3. Static fields for test data constants"}
{"4. Mock setup methods following context patterns" if explicitly_needs_mocking or has_external_dependencies else "4. Helper methods following context patterns"}
{mocking_instructions if explicitly_needs_mocking or has_external_dependencies else ""}

Only generate the setup portion of the test class - NOT the test methods.
The class declaration should be:
```apex
@isTest
public with sharing class {test_class_name} {{
    // Fields and setup code here following context patterns
    
    // DO NOT include test methods
}}
```

Focus on providing code that follows patterns from context while supporting {test_approach.get('test_style', 'standard')} testing approach.
"""

        # Generate setup code - Fix for streaming error by using non-streaming invoke
        messages = [SystemMessage(content=setup_prompt)]
        response = await llm_provider.gen_llm.ainvoke(messages, config=config)

        # Extract code from response
        content = response.content
        code_blocks = re.findall(r"```apex\s*(.*?)\s*```", content, re.DOTALL)
        setup_code = code_blocks[0] if code_blocks else content

        # Make sure setup code doesn't end with closing brace
        if setup_code.strip().endswith("}"):
            setup_code = setup_code.strip()[:-1]

        # Parse the generated setup code to extract stub classes
        stubs_needed = []

        # Look for dependency classes in the setup code
        services_to_stub = []

        # Check if Test.createStub or StubHelper is used in the code
        if "Test.createStub" in setup_code or "StubHelper" in setup_code:
            # Find class types that are being stubbed
            stub_pattern = re.compile(r"\((\w+)\)\s*Test\.createStub")
            for match in stub_pattern.finditer(setup_code):
                stub_class = match.group(1)
                if stub_class and stub_class not in stubs_needed:
                    stubs_needed.append(stub_class)

        # Check for dependency properties in static fields or class name references
        for potential_class in potential_stub_classes:
            if potential_class in setup_code:
                stubs_needed.append(potential_class)

        # Check for common methods that might need stubbing
        service_types = [
            "Service",
            "Manager",
            "Helper",
            "Provider",
            "Factory",
            "Validator",
            "Controller",
        ]
        service_pattern = re.compile(r"(\w+(?:" + "|".join(service_types) + r"))")

        for match in service_pattern.finditer(setup_code):
            service_name = match.group(1)
            if service_name not in stubs_needed and service_name not in [
                "QueryMock",
                "DmlMocks",
            ]:
                services_to_stub.append(service_name)

        # Check if the query explicitly requests stubbing
        stub_keywords = ["stub", "mock", "test.createstub", "stubbing"]
        explicit_stub_requested = any(
            keyword in original_query.lower() for keyword in stub_keywords
        )

        # Add service classes to stubs if explicitly requested
        if explicit_stub_requested and services_to_stub:
            for service in services_to_stub:
                if service not in stubs_needed:
                    stubs_needed.append(service)

        # Ensure uniqueness
        stubs_needed = list(set(stubs_needed))

        # Check test plan for any mentioned services or classes
        if test_plan:
            test_plan_lower = test_plan.lower()
            for potential_class in potential_stub_classes:
                if (
                    potential_class.lower() in test_plan_lower
                    and potential_class not in stubs_needed
                ):
                    stubs_needed.append(potential_class)

        # Add explicitly mentioned stub fields from the setup code
        stub_field_pattern = re.compile(r"private\s+static\s+(\w+)\s+\w+Stub")
        for match in stub_field_pattern.finditer(setup_code):
            stub_type = match.group(1)
            if stub_type and stub_type not in stubs_needed:
                stubs_needed.append(stub_type)

        log_agent_step(
            "Test Setup Generator",
            f"Identified stub classes: {', '.join(stubs_needed) if stubs_needed else 'None'}",
        )

        await adispatch_custom_event(
            "agent_progress",
            {
                "chunk": "Generated test setup...",
                "details": {
                    "description": "Created test class skeleton",
                    "response": str(setup_code),
                },
            },
            config=config,
        )

        return Command(
            update={
                "generated_setup": setup_code,
                "messages": f"# Test Setup for {test_class_name}\n\n{content}",
            },
            goto="test_stub_generator",
        )

    except Exception as e:
        log_agent_step("Test Setup Generator", f"Error generating test setup: {str(e)}")
        import traceback

        log_agent_step("Test Setup Generator", traceback.format_exc())
        return Command(
            update={
                "error_state": {
                    "message": f"Error generating test setup: {str(e)}",
                    "location": "test_setup_generator",
                }
            },
            goto="error_handler",
        )


async def generate_stubs(
    state: AgentState, config=RunnableConfig
) -> Command[Literal["test_method_generator"]]:
    """Generate required stub implementations for method calls to avoid actual execution during tests"""
    log_agent_step("Stub Generator", "Generating test stubs for method calls")

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Creating Test Mock Objects",
            "details": {
                "description": "Generating stub implementations for external dependencies",
                "response": "Building mocks for database operations and external service calls",
            },
        },
        config=config,
    )

    try:
        # Get necessary data from state
        test_plan = state.get("test_plan", "")
        code_analysis = state.get("code_analysis", {})
        code_structure = state.get("code_structure", {})
        setup_code = state.get("generated_setup", "")
        formatted_contexts = state.get("formatted_contexts", {})
        stub_context = formatted_contexts.get("stub_context", "")
        original_query = state.get("original_query") or state.get("query", "")
        explicitly_needs_mocking = state.get("explicitly_needs_mocking", False)
        context_chunks = state.get("context_chunks", {})

        # Extract class name being tested
        test_class_name = code_structure.get("class_name", "Unknown")

        # Analyze code to find classes and methods that need stubs
        code_content = code_analysis.get("code", "")

        # Identify all class dependencies that might need to be stubbed
        potential_stubs = []

        # Look for constructor parameters to find dependency injection
        constructor_match = re.search(
            rf"public\s+{test_class_name}\s*\(([^)]*)\)", code_content
        )
        if constructor_match:
            params = constructor_match.group(1).strip()
            # Extract all parameter types
            param_parts = params.split(",")
            for part in param_parts:
                part = part.strip()
                if part:
                    param_match = re.search(r"(\w+)\s+\w+", part)
                    if param_match:
                        param_type = param_match.group(1)
                        if param_type not in [
                            "String",
                            "Integer",
                            "Boolean",
                            "Decimal",
                            "Id",
                            "Date",
                            "DateTime",
                            "Object",
                            "List",
                            "Map",
                            "Set",
                        ]:
                            potential_stubs.append(param_type)

        # Look for instance variables to find additional dependencies
        class_lines = code_content.split("\n")
        for line in class_lines:
            line = line.strip()

            # Instance variable pattern
            var_match = re.search(
                r"(?:private|protected)\s+(\w+(?:<[^>]+>)?)\s+\w+\s*;", line
            )
            if var_match:
                var_type = var_match.group(1)
                # Filter built-in types and focus on custom classes
                if (
                    var_type
                    not in [
                        "String",
                        "Integer",
                        "Boolean",
                        "Decimal",
                        "Id",
                        "Date",
                        "DateTime",
                        "Object",
                    ]
                    and not var_type.startswith("List<")
                    and not var_type.startswith("Map<")
                    and not var_type.startswith("Set<")
                    and not var_type.endswith("__c")
                    and not var_type.endswith("__r")
                    and not var_type.endswith("__mdt")
                ):

                    potential_stubs.append(var_type)

        # Look for method calls made to other services
        method_call_pattern = re.compile(r"(\w+)\.\w+\(")
        for line in class_lines:
            for match in method_call_pattern.finditer(line):
                service_var = match.group(1)
                # Find its type definition
                type_pattern = re.compile(
                    rf"(?:private|protected|public)\s+(\w+)\s+{service_var}\s*;"
                )
                for type_line in class_lines:
                    type_match = type_pattern.search(type_line)
                    if type_match:
                        service_type = type_match.group(1)
                        if service_type not in potential_stubs:
                            potential_stubs.append(service_type)

        # Add service-like classes from the setup code
        service_types = [
            "Service",
            "Manager",
            "Helper",
            "Provider",
            "Factory",
            "Validator",
            "Controller",
        ]
        setup_lines = setup_code.split("\n")

        for line in setup_lines:
            # Look for service classes in the setup code
            for service_type in service_types:
                service_pattern = re.compile(rf"\b(\w+{service_type})\b")
                for match in service_pattern.finditer(line):
                    service_name = match.group(1)
                    if service_name not in potential_stubs and service_name not in [
                        "QueryMock",
                        "DmlMocks",
                    ]:
                        potential_stubs.append(service_name)

        # Remove duplicates and ensure unique stubs
        stubs_needed = list(set(potential_stubs))

        # If we don't have any stubs identified, add a generic stub class
        if not stubs_needed and explicitly_needs_mocking:
            stubs_needed.append("DependencyClass")

        log_agent_step(
            "Stub Generator",
            f"Identified {len(stubs_needed)} potential classes to stub: {', '.join(stubs_needed)}",
        )

        # Extract method signatures for each class that needs stubbing
        # First collect all available code to analyze
        all_code = code_content

        # Check for any additional content in the stub_context
        if stub_context:
            all_code += "\n" + stub_context

        # Extract method signatures
        method_signatures = {}
        for stub_class in stubs_needed:
            method_signatures[stub_class] = []

            # Find class definition and extract methods
            class_pattern = re.compile(
                rf"(?:public|private|global)\s+(?:with\s+sharing\s+|without\s+sharing\s+)?(?:virtual\s+|abstract\s+)?class\s+{stub_class}\b"
            )
            class_match = class_pattern.search(all_code)

            if class_match:
                # Extract methods
                start_idx = all_code.find(class_match.group(0))
                # Find opening brace
                open_brace_idx = all_code.find("{", start_idx)
                if open_brace_idx > -1:
                    # Find methods
                    method_pattern = re.compile(
                        r"(?:public|private|protected|global)\s+(?:static\s+)?(\w+(?:<[^>]+>)?)\s+(\w+)\s*\(([^)]*)\)"
                    )

                    # Extract class content (simple approach)
                    class_content = all_code[open_brace_idx:]
                    brace_count = 1
                    end_idx = open_brace_idx + 1

                    while brace_count > 0 and end_idx < len(class_content):
                        if class_content[end_idx] == "{":
                            brace_count += 1
                        elif class_content[end_idx] == "}":
                            brace_count -= 1
                        end_idx += 1

                    class_content = class_content[:end_idx]

                    # Find all methods
                    for method_match in method_pattern.finditer(class_content):
                        return_type = method_match.group(1)
                        method_name = method_match.group(2)
                        params = method_match.group(3).strip()

                        # Skip constructor methods
                        if method_name != stub_class:
                            method_signatures[stub_class].append(
                                {
                                    "name": method_name,
                                    "return_type": return_type,
                                    "params": params,
                                }
                            )

            # If no methods found, add placeholder method
            if not method_signatures[stub_class]:
                method_signatures[stub_class].append(
                    {"name": "validate", "return_type": "Boolean", "params": ""}
                )

        # Prepare method list for each stub
        method_lists = {}
        for stub_class, methods in method_signatures.items():
            method_lists[stub_class] = []
            for method in methods:
                method_lists[stub_class].append(
                    f"{method['return_type']} {method['name']}({method['params']})"
                )

        # Create stub generation prompt with RAG-based context integration
        stub_prompt = f"""# Generate StubHelper Implementations Using Context Patterns

You will generate ONLY the stub implementation code for {test_class_name} test class using available context patterns.

Code to Test:
```apex
{code_analysis.get('code', '')}
```

Test Setup Code from Previous Stage:
```apex
{setup_code}
```

Available Context for Stub Patterns:
{stub_context}

Test Plan from Planning Stage:
{test_plan}

Reference Context Patterns:
{context_chunks} 

Required stubs based on previous stages: {', '.join(stubs_needed)}

Original Query: {original_query}

Method signatures (if available) for each stub:
{json.dumps(method_lists, indent=2)}

Implementation Guide:
{state.get("implementation_guide")}

IMPLEMENTATION GUIDE ANALYSIS:
- Carefully review the implementation guide to understand the overall approach and architectural patterns
- Use the implementation guide to inform your design decisions and code structure
- Follow the suggested patterns and methodologies outlined in the implementation guide
- Ensure your code aligns with the best practices and standards set forth in the guide

IMPORTANT STUBBING GUIDELINES:
- Consider Salesforce objects, fields, relationships, and code patterns from available context
- NEVER make actual method calls in stubs - only track call information
- Use appropriate placeholders when relevant context is missing (don't fabricate method signatures)
- Follow stub patterns from context for integration compatibility
- Build stubs that integrate with setup from previous stage

Follow this exact example pattern for stub implementations:

```apex
private class DisassociatePartnerValidatorStub extends StubHelper {{
    public Boolean validateCalled = false;

    public override Object handleMethodCall(String methodName, List<Object> args) {{
        if (methodName == 'validate') {{
            this.validateCalled = true;
        }}
        return null;
    }}                                                                                                                                                                   
}}

static void createMultiStub() {{
    DisassociatePartnerValidatorStub disassociatePartnerValidatorStub = new DisassociatePartnerValidatorStub();
    UserDisassociationUtil.checkAccess = (DisassociatePartnerValidator) Test.createStub(
        DisassociatePartnerValidator.class,
        disassociatePartnerValidatorStub
    );
}}
```

Follow these requirements exactly:
1. Each stub class must extend StubHelper following context patterns
2. Include handleMethodCall method in each stub class
3. Include a createMultiStub method that initializes all stubs compatible with setup stage
4. Use Test.createStub properly as shown in context
5. Do NOT include class declaration, test methods, or any other code
6. Generate valid Apex code based on context patterns that integrates with previous stages

For each method in the stub classes:
1. Create a boolean field to track if the method was called (methodCalled = false)
2. In handleMethodCall, set the field to true when the method is called following context patterns
3. Keep the implementation simple and focused on tracking method calls

DO NOT include any code outside the stub classes and createMultiStub method.
Ensure your code follows context patterns and integrates with the setup from previous stage.
"""

        # Generate stub code
        messages = [SystemMessage(content=stub_prompt)]
        response = await llm_provider.gen_llm.ainvoke(messages, config=config)

        # Extract code from response
        content = response.content
        code_blocks = re.findall(r"```apex\s*(.*?)\s*```", content, re.DOTALL)
        stub_code = ""

        if code_blocks:
            stub_code = code_blocks[0]
        else:
            # If no code blocks found, try extracting all content between triple backticks
            code_blocks = re.findall(r"```\s*(.*?)\s*```", content, re.DOTALL)
            if code_blocks:
                stub_code = code_blocks[0]
            else:
                # As a fallback, use the entire content
                stub_code = content

        # Remove any class declaration if present
        stub_code = re.sub(
            r"^@isTest\s+(?:public|private)\s+class\s+\w+\s*\{", "", stub_code
        )
        stub_code = re.sub(r"\}\s*$", "", stub_code)

        log_agent_step(
            "Stub Generator", f"Generated stubs for: {', '.join(stubs_needed)}"
        )

        await adispatch_custom_event(
            "agent_progress",
            {
                "chunk": "Created Test Mock Objects",
                "details": {
                    "description": "Generated stub implementations for external dependencies",
                    "response": str(stub_code),
                },
            },
            config=config,
        )

        return Command(
            update={
                "generated_stubs": stub_code.strip(),
                "messages": f"# Test Stubs for {test_class_name}\n\n{content}",
            },
            goto="test_method_generator",
        )

    except Exception as e:
        log_agent_step("Stub Generator", f"Error generating stubs: {str(e)}")
        import traceback

        log_agent_step("Stub Generator", traceback.format_exc())

        return Command(
            update={
                "generated_stubs": "",
                "error_state": {
                    "message": f"Error generating stubs: {str(e)}",
                    "location": "generate_stubs",
                },
            },
            goto="test_method_generator",  # Continue to test methods even if stub generation fails
        )


async def generate_test_methods(
    state: AgentState, config=RunnableConfig
) -> Command[Literal["test_method_generator", "finalize_apex_test_code"]]:
    """Generate test methods for the current batch with proper assertion patterns"""
    log_agent_step("Test Method Generator", "Generating test methods")

    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Creating test methods...",
            "details": {
                "description": "Implementing test methods with assertions",
                "response": "Building test scenarios with appropriate assertions for each method",
            },
        },
        config=config,
    )

    try:
        # Get required data
        code_analysis = state.get("code_analysis", {})
        code_structure = state.get("code_structure", {})
        test_plan = state.get("test_plan", "")
        formatted_contexts = state.get("formatted_contexts", {})
        methods_to_test = state.get("methods_to_test", [])
        test_method_batches = state.get("test_method_batches", [])
        current_batch_index = state.get("current_batch_index", 0)
        generated_setup = state.get("generated_setup", "")
        generated_stubs = state.get("generated_stubs", "")
        previous_methods = state.get("generated_methods", "")
        explicitly_needs_mocking = state.get("explicitly_needs_mocking", False)
        original_query = state.get("original_query") or state.get("query", "")
        test_approach = state.get("test_approach", {})
        context_chunks = state.get("context_chunks", {})

        # Check if we're done with all batches
        if current_batch_index >= len(test_method_batches):
            return Command(goto="finalize_apex_test_code")

        # Get current batch of methods
        current_batch = test_method_batches[current_batch_index]

        # Get class name and method details from code_structure
        class_name = code_structure.get("class_name", "Unknown")

        # Get all method signatures from code_structure if available
        method_signatures = {}
        if code_structure:
            code_content = code_analysis.get("code", "")
            code_lines = code_content.split("\n")

            for method_name in current_batch:
                # Find signature for this method in the code
                method_pattern = re.compile(
                    rf"(?:public|private|protected|global)\s+(?:static\s+)?(\w+(?:<[^>]+>)?)\s+{method_name}\s*\(([^)]*)\)"
                )

                for line in code_lines:
                    method_match = method_pattern.search(line)
                    if method_match:
                        return_type = method_match.group(1)
                        params = method_match.group(2).strip()
                        method_signatures[method_name] = {
                            "return_type": return_type,
                            "params": params,
                        }
                        break

        # Extract relevant contexts
        method_context = formatted_contexts.get("method_context", "")

        # Detect if setup uses mocking based on generated code
        uses_query_mock = "Query.setMock" in generated_setup
        uses_dml_mock = "Dml.setMock" in generated_setup
        uses_stub_helper = (
            "StubHelper" in generated_setup
            or "createStub" in generated_setup
            or "Test.createStub" in generated_setup
        )
        has_http_mock = "HttpCalloutMock" in generated_setup

        # Also check for stubs in the generated_stubs
        if generated_stubs:
            uses_stub_helper = True

        # Determine test approach details based on setup code and test approach
        is_mocking_approach = (
            explicitly_needs_mocking
            or uses_query_mock
            or uses_dml_mock
            or uses_stub_helper
            or has_http_mock
            or test_approach.get("data_approach") == "mock"
            or test_approach.get("test_style")
            in ["advanced", "mocking_stubbing", "query_abstraction"]
        )

        # Get conversation context
        conversation_history = _get_conversation_context(state)

        # Build detailed testing instructions based on approach
        test_approach_instructions = ""
        if is_mocking_approach:
            test_approach_instructions = """
For testing with mocks and stubs:
1. Use the mock setups from the setup section
2. Configure mocks with specific test data for each scenario
"""
            if uses_query_mock:
                test_approach_instructions += """
3. For Query.records verifications:
   - Configure QueryMock to return expected results
   - Use mockData.verify() or verify number of records returned
"""
            if uses_dml_mock:
                test_approach_instructions += """
4. For DML operations verifications:
   - Use dmlMock.inserts, dmlMock.updates, etc. to verify operations
   - Check record counts and field values in tracked records
"""
            if uses_stub_helper:
                test_approach_instructions += """
5. For stub verifications:
   - Check stub.methodCalled to verify methods were called
   - Verify parameters passed to stubbed methods if needed
"""
            if has_http_mock:
                test_approach_instructions += """
6. For HTTP callout verifications:
   - Verify HTTP response was properly handled
   - Check that error scenarios are handled correctly
"""
        else:
            test_approach_instructions = """
For direct testing with database records:
1. Use the test data created in testSetup or create specific test data
2. Perform direct assertions on database state after method execution
3. Query for updated records after Test.stopTest() to verify changes
"""

        # Create method descriptions for the current batch
        method_descriptions = []
        for method_name in current_batch:
            signature = method_signatures.get(method_name, {})
            return_type = signature.get("return_type", "void")
            params = signature.get("params", "")
            method_descriptions.append(f"{return_type} {method_name}({params})")

        # Create method generation prompt with RAG-based context integration
        method_prompt = f"""Generate test methods for the following Apex methods in {class_name} using context patterns and previous stage outputs: {', '.join(current_batch)}

Method Signatures:
```apex
{chr(10).join(method_descriptions)}
```

Code Context:
```apex
{code_analysis.get('code', '')}
```

Test Plan from Planning Stage:
{test_plan}

User Query:
{original_query}

Conversation History:
{conversation_history}

Test Class Setup from Previous Stage:
```apex
{generated_setup}
```

Test Stubs from Previous Stage:
```apex
{generated_stubs}
```

Available Context for Method Patterns:
{method_context}

Reference Context Patterns:
{context_chunks}

Implementation Guide:
{state.get("implementation_guide")}

IMPLEMENTATION GUIDE ANALYSIS:
- Carefully review the implementation guide to understand the overall approach and architectural patterns
- Use the implementation guide to inform your design decisions and code structure
- Follow the suggested patterns and methodologies outlined in the implementation guide
- Ensure your code aligns with the best practices and standards set forth in the guide

IMPORTANT METHOD GENERATION GUIDELINES:
- Consider Salesforce objects, fields, relationships, and code patterns from available context
- NEVER insert test records during database setup - use mocking approach from previous stages
- NEVER call class methods directly - use Query.setMock and verification from previous stages
- Use appropriate placeholders when relevant context is missing (don't fabricate field names)
- Follow patterns from context for integration compatibility
- Build upon setup and stubs from previous stages
- Write code relevant to user query, not generic complete test coverage

Create the test methods with these requirements:
1. Each method should be annotated with @isTest
2. Use GherkinAssertionBuilder with Given/When/Then pattern following context
3. Use Test.startTest() and Test.stopTest() boundaries
4. {"Use mocking with Query.setMock and DML.setMock for verification integrated with previous stages" if is_mocking_approach else "Create appropriate test data and verify database changes following context patterns"}
{test_approach_instructions}
5. Include meaningful assertions that verify actual functionality based on context
6. Follow Salesforce best practices from context patterns
7. Integrate with setup and stubs from previous stages

Generate ONLY the test methods - not the class declaration or setup code.
Each test method should follow this pattern based on context:
```apex
@isTest
static void test{{MethodName}}_{{Scenario}}() {{
    // Given
    assertion.setGiven('clear description based on context patterns');
    // Setup code using previous stage outputs and context patterns
    
    // When
    assertion.setWhen('description of the action being tested');
    Test.startTest();
    // Test execution code using mocks from previous stages
    Test.stopTest();
    
    // Then
    assertion.setThen('description of the expected outcome');
    // {"Mock verification code integrated with previous stages" if is_mocking_approach else "Database state verification code following context patterns"}
}}
```

For each of the methods specified ({', '.join(current_batch)}), create at least one test method, with 
additional methods for important edge cases based on context patterns. Focus on user query requirements.

Remember to use the testing approach consistent with previous stages and context patterns. 
{"Use the stub verifications and mock objects defined in the previous stages." if is_mocking_approach else "Query the database after Test.stopTest() to verify record changes following context patterns."}
"""

        # Generate method code
        messages = [SystemMessage(content=method_prompt)]
        response = await llm_provider.gen_llm.ainvoke(messages, config=config)

        # Extract code from response
        content = response.content
        code_blocks = re.findall(r"```apex\s*(.*?)\s*```", content, re.DOTALL)
        method_code = "\n\n".join(code_blocks) if code_blocks else content

        # Combine with previous methods
        updated_methods = (
            previous_methods + "\n\n" + method_code if previous_methods else method_code
        )

        # Determine next step
        next_batch = current_batch_index + 1

        batch_completion_message = ""
        if next_batch < len(test_method_batches):
            batch_completion_message = f"\n\nGenerating test methods batch {next_batch + 1} of {len(test_method_batches)}..."
        else:
            batch_completion_message = (
                "\n\nAll test methods generated. Finalizing complete test class..."
            )

        # Determine next node
        next_node = (
            "test_method_generator"
            if next_batch < len(test_method_batches)
            else "finalize_apex_test_code"
        )

        return Command(
            update={
                "generated_methods": updated_methods,
                "current_batch_index": next_batch,
                "messages": f"# Test Methods for {', '.join(current_batch)}\n\n{content}{batch_completion_message}",
            },
            goto=next_node,
        )

    except Exception as e:
        log_agent_step(
            "Test Method Generator", f"Error generating test methods: {str(e)}"
        )
        import traceback

        log_agent_step("Test Method Generator", traceback.format_exc())
        return Command(
            update={
                "error_state": {
                    "message": f"Error generating test methods: {str(e)}",
                    "location": "test_method_generator",
                }
            },
            goto="error_handler",
        )


async def finalize_apex_test_code(state: AgentState, config=RunnableConfig) -> Dict:
    """Finalize the test class by combining setup and methods with a summary"""
    log_agent_step("Test Finalizer", "Finalizing test implementation")

    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Finalizing test implementation...",
            "details": {
                "description": "Assembling complete test class",
                "response": "Combining setup, stubs, and test methods into complete test class",
            },
        },
        config=config,
    )

    try:
        # Get required components
        setup_code = state.get("generated_setup", "")
        stubs_code = state.get("generated_stubs", "")
        method_code = state.get("generated_methods", "")
        code_structure = state.get("code_structure", {})
        class_name = code_structure.get("class_name", "Unknown")
        test_plan = state.get("test_plan", "")
        original_query = state.get("original_query") or state.get("query", "")

        # Combine setup, stubs, and methods
        combined_code = setup_code

        # Add stubs if they exist
        if stubs_code.strip():
            # Make sure there's a blank line after setup
            if not combined_code.endswith("\n\n"):
                combined_code += "\n\n"
            combined_code += stubs_code + "\n\n"

        # Add methods
        combined_code += method_code + "\n}"

        await adispatch_custom_event(
            "apex_test_code",
            {
                "chunk": "Finalizing test implementation...",
                "details": {
                    "description": "Assembling complete test class",
                    "response": combined_code,
                },
            },
            config=config,
        )

        # Get conversation context
        conversation_history = _get_conversation_context(state)

        # Create a summary prompt with RAG-based context integration
        summary_prompt = f"""Provide a brief, conversational summary of the complete test implementation for {class_name} based on context patterns and all previous stages.

The test class includes components from all stages:
- Test setup and data preparation following context patterns
- {"Stubbing for method calls and dependency injection using context patterns" if stubs_code.strip() else ""}
- {"Mocking and stubbing for external dependencies based on context" if "StubHelper" in combined_code or "Test.createStub" in combined_code else "Test data creation following context patterns"}
- Test methods with GherkinAssertionBuilder assertions integrated with previous stages
- Test.startTest() and Test.stopTest() boundaries following best practices

User Query:
{original_query}

Test Plan from Planning Stage:
{test_plan}

Conversation History:
{conversation_history}

SUMMARY GUIDELINES:
- Focus on how the implementation addresses specific requirements from the user query
- Mention integration of context patterns with all test generation stages
- Highlight how each stage built upon previous stage outputs
- Note any appropriate placeholders used when context was missing
- Explain the cohesive approach across planning, setup, stub, method, and finalize stages

Keep your summary conversational, brief (3-5 sentences), and developer-focused. 
Explain how the complete test implementation leverages context patterns while addressing the user's specific requirements through integrated stage outputs.
"""

        # Generate the summary
        messages = [SystemMessage(content=summary_prompt)]
        response = await llm_provider.gen_llm.ainvoke(messages, config=config)
        summary = response.content.strip()

        return {
            "messages": summary,
            "generated_test_code": combined_code,
            "current_agent": "end",
        }

    except Exception as e:
        log_agent_step("Test Finalizer", f"Error: {str(e)}")
        import traceback

        log_agent_step("Test Finalizer", traceback.format_exc())
        return {
            "messages": f"Error finalizing test code: {str(e)}",
            "current_agent": "end",
            "error_state": {
                "message": f"Error finalizing test code: {str(e)}",
                "location": "finalize_apex_test_code",
            },
        }


# Single-step generator for simple cases
async def generate_apex_test_code(state: AgentState, config=RunnableConfig) -> Dict:
    """Generate complete test class in one step for simpler cases"""
    log_agent_step("Test Generator", "Generating complete test implementation")

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Creating Complete Test Implementation",
            "details": {
                "description": "Generating a complete Apex test class implementation",
                "response": "Building test methods with proper assertions and mocking",
            },
        },
        config=config,
    )

    try:
        code_analysis = state.get("code_analysis", {})
        formatted_contexts = state.get("formatted_contexts", {})
        explicitly_needs_mocking = state.get("explicitly_needs_mocking", False)
        original_query = state.get("original_query") or state.get("query", "")
        test_approach = state.get("test_approach", {})
        code_structure = state.get("code_structure", {})

        # Extract class name for better messaging
        class_name = "Unknown"
        code_content = code_analysis.get("code", "")
        class_match = re.search(r"class\s+(\w+)", code_content)
        if class_match:
            class_name = class_match.group(1)

        test_class_name = f"{class_name}Test"

        # Combine contexts
        combined_context = ""
        for context_type in ["setup_context", "stub_context", "method_context"]:
            if context_content := formatted_contexts.get(context_type):
                combined_context += f"\n\n{context_content}"

        # Determine test approach based on code characteristics
        has_db_operations = len(code_structure.get("database_operations", [])) > 0
        has_queries = "SELECT" in code_content or "SOQL" in code_content
        has_external_dependencies = (
            len(code_structure.get("external_dependencies", [])) > 0
        )

        # Determine approach based on multiple factors
        needs_mocking = (
            explicitly_needs_mocking
            or has_external_dependencies
            or has_db_operations
            or test_approach.get("data_approach") == "mock"
            or test_approach.get("test_style")
            in ["advanced", "mocking_stubbing", "query_abstraction"]
        )

        # Create mocking instructions based on code analysis
        mocking_instructions = ""
        if needs_mocking:
            mocking_instructions = """
Include these specific mocking implementations:
"""
            if has_queries:
                mocking_instructions += """
- For SOQL queries: 
  ```apex
  QueryMock queryMock = new QueryMock(mockedRecords);
  // OR for multiple objects:
  QueryMock.MultiObject queryMock = new QueryMock.MultiObject();
  queryMock.addResults('ObjectType', mockedRecords);
  Query.setMock(queryMock);
  ```
"""
            if has_db_operations:
                mocking_instructions += """
- For DML operations:
  ```apex
  DmlMocks.TrackRecords dmlMock = new DmlMocks.TrackRecords();
  Dml.setMock(dmlMock);
  // Later verify with:
  System.assertEquals(expectedCount, dmlMock.updates.size(), 'Should have correct number of update operations');
  ```
"""
            if has_external_dependencies:
                if "HTTP" in code_structure.get("external_dependencies", []):
                    mocking_instructions += """
- For HTTP callouts:
  ```apex
  Test.setMock(HttpCalloutMock.class, new MockHttpResponse());
  // Include inner class implementing HttpCalloutMock
  ```
"""
            if explicitly_needs_mocking:
                mocking_instructions += """
- For StubHelper:
  ```apex
  // Create stub of dependency
  SomeClass mockDependency = (SomeClass)StubHelper.createStub(SomeClass.class);
  // Configure stub behavior
  StubHelper.stub(mockDependency, 'methodName').returns(expectedValue);
  // Inject stub into class under test
  ClassUnderTest cut = new ClassUnderTest(mockDependency);
  // Verify stub was called
  StubHelper.verify(mockDependency).called('methodName').withParams(expectedParams);
  ```
"""

        # Get conversation context
        conversation_history = _get_conversation_context(state)

        # Create a focused prompt for test generation with RAG-based context patterns
        system_prompt = f"""You are a Salesforce developer creating comprehensive test code for the Apex class: {class_name} using available context patterns.

Code to Test:
```apex
{code_content}
```

User Query: 
{original_query}

Conversation History:
{conversation_history}

Available Context Patterns:
{combined_context}

IMPORTANT TESTING GUIDELINES:
- Consider Salesforce objects, fields, relationships, and code patterns from available context
- NEVER insert test records during database setup - follow mocking approach with DML.setMock
- NEVER call class methods directly in tests - use mocking with Query.setMock instead
- Use appropriate placeholders when relevant context is missing (don't fabricate API names)
- Follow patterns from context for integration compatibility
- Write code relevant to user query, not generic complete test code

Your task is to create a complete test class following these guidelines:
1. Create a test class named {test_class_name} with proper @isTest annotation
2. Include necessary test setup including {"mock data preparation" if needs_mocking else "test data creation"}
3. {"Use Query.setMock for SOQL queries and DML.setMock for database operations" if needs_mocking else "Create test records that respect object relationships"}
4. {"Include proper StubHelper implementation for dependency mocking" if explicitly_needs_mocking else ""}
5. Create comprehensive test methods that cover the main functionality
6. Use GherkinAssertionBuilder for clear Given/When/Then structure in assertions
7. Include Test.startTest() and Test.stopTest() boundaries
8. Verify results using {"mock verification" if needs_mocking else "database queries"} after Test.stopTest()

{mocking_instructions if needs_mocking else ""}

Generate the complete test class, focusing on testing actual functionality rather than implementation details.
The test class should be well-structured, follow the {test_approach.get('test_style', 'standard')} approach, and be production-ready.
"""

        # Generate the test code
        messages = [SystemMessage(content=system_prompt)]
        response = await llm_provider.gen_llm.ainvoke(messages, config=config)
        content = response.content

        # Extract the code blocks
        code_blocks = re.findall(r"```apex\s*(.*?)\s*```", content, re.DOTALL)
        test_code = "\n\n".join(code_blocks) if code_blocks else content

        # Create a brief summary
        summary_prompt = f"""Provide a brief, conversational summary of the test implementation for {class_name}.
Highlight how the implementation uses {"mocking and stubbing approaches" if needs_mocking else "standard test approaches"} to achieve thorough test coverage.
Keep your summary concise (3-5 sentences) and developer-focused.
"""
        summary_response = await LLMProvider().llm_provider.stream_llm.ainvoke(
            [SystemMessage(content=summary_prompt)], config=config
        )
        return {
            "messages": summary_response.content,
            "generated_test_code": test_code,
            "current_agent": "end",
        }

    except Exception as e:
        log_agent_step("Test Generator", f"Error: {str(e)}")
        import traceback

        log_agent_step("Test Generator", traceback.format_exc())
        return {
            "messages": f"Error finalizing test code: {str(e)}",
            "current_agent": "end",
            "error_state": {
                "message": f"Error finalizing test code: {str(e)}",
                "location": "generate_apex_test_code",
            },
        }


def get_apex_code_for_test(state: AgentState) -> Dict:
    """Enhanced helper to analyze Apex code and provide test generation context"""
    try:
        # Get code from state with priority
        apex_code = state.get("apex_code_for_test") or state.get("generated_apex_code")
        if not apex_code:
            return {"code": None, "error": "No Apex code found in state"}

        # Convert to string if needed
        if isinstance(apex_code, list):
            code_str = "\n".join(
                doc.page_content if hasattr(doc, "page_content") else str(doc)
                for doc in apex_code
            )
        else:
            code_str = str(apex_code)

        # Analyze code structure
        analysis = {
            "code": code_str,
            "class_info": _extract_class_info(code_str),
            "methods": _extract_methods(code_str),
            "dependencies": _extract_dependencies(code_str),
            "data_operations": _extract_data_operations(code_str),
            "test_requirements": _analyze_test_requirements(code_str),
        }

        return analysis

    except Exception as e:
        return {"code": None, "error": str(e)}


def _extract_class_info(code: str) -> Dict:
    """Extract class level information"""
    info = {
        "name": None,
        "sharing": None,
        "interfaces": [],
        "annotations": [],
        "is_inner_class": False,
    }

    # Extract class name and sharing
    class_match = re.search(
        r"(?:@\w+\s+)*"  # Annotations
        r"(public|private|global)\s+"  # Access modifier
        r"(?:(with|without)\s+sharing\s+)?"  # Sharing declaration
        r"class\s+"  # Class keyword
        r"(\w+)",  # Class name
        code,
    )

    if class_match:
        info["name"] = class_match.group(3)
        info["sharing"] = class_match.group(2) if class_match.group(2) else "default"

    # Get annotations
    annotations = re.findall(r"@(\w+)", code)
    info["annotations"] = annotations

    # Check for interfaces
    interface_match = re.search(r"implements\s+([\w\s,]+)", code)
    if interface_match:
        info["interfaces"] = [i.strip() for i in interface_match.group(1).split(",")]

    return info


def _extract_methods(code: str) -> List[Dict]:
    """Extract method information"""
    methods = []

    # Find all method declarations
    method_pattern = re.compile(
        r"(?:@\w+\s+)*"  # Annotations
        r"(public|private|protected|global)\s+"  # Access modifier
        r"(?:static\s+)?"  # Static declaration
        r"(?:(?:virtual|abstract|override)\s+)?"  # Special keywords
        r"(\w+)\s+"  # Return type
        r"(\w+)\s*"  # Method name
        r"\((.*?)\)"  # Parameters
        r"\s*{",  # Opening brace
        re.DOTALL,
    )

    for match in method_pattern.finditer(code):
        method = {
            "name": match.group(3),
            "access": match.group(1),
            "return_type": match.group(2),
            "parameters": _parse_parameters(match.group(4)),
            "annotations": _get_method_annotations(code[: match.start()]),
        }
        methods.append(method)

    return methods


def _parse_parameters(params_str: str) -> List[Dict]:
    """Parse method parameters"""
    if not params_str.strip():
        return []

    params = []
    for param in params_str.split(","):
        parts = param.strip().split()
        if len(parts) >= 2:
            params.append({"type": parts[0], "name": parts[1]})
    return params


def _get_method_annotations(code_before: str) -> List[str]:
    """Get annotations for a method"""
    annotations = []
    # Look for annotations in the previous few lines
    lines = code_before.splitlines()[-3:]  # Look at last 3 lines
    for line in lines:
        if "@" in line:
            annotation = re.search(r"@(\w+)", line)
            if annotation:
                annotations.append(annotation.group(1))
    return annotations


def _extract_dependencies(code: str) -> Dict:
    """Extract class dependencies"""
    dependencies = {
        "classes": [],
        "interfaces": [],
        "static_references": [],
        "test_visible": [],
    }

    # Find class references
    class_refs = re.findall(r"new\s+(\w+)\s*\(", code)
    dependencies["classes"].extend(list(set(class_refs)))

    # Find static references
    static_refs = re.findall(r"(\w+)\.\w+\s*\(", code)
    dependencies["static_references"].extend(list(set(static_refs)))

    # Find TestVisible fields
    test_visible = re.findall(r"@TestVisible\s+(?:static\s+)?(\w+)\s+(\w+)", code)
    dependencies["test_visible"].extend(
        [{"type": t[0], "name": t[1]} for t in test_visible]
    )

    return dependencies


def _extract_data_operations(code: str) -> Dict:
    """Extract data operations from code"""
    operations = {"queries": [], "dml": [], "database_operations": []}

    # Extract SOQL queries
    queries = re.findall(r"\[SELECT[^\]]+\]", code)
    operations["queries"] = [q.strip() for q in queries]

    # Extract DML operations
    dml_pattern = re.compile(
        r"(insert|update|delete|upsert|merge)\s+\w+", re.IGNORECASE
    )
    operations["dml"] = [m.group(0) for m in dml_pattern.finditer(code)]

    # Extract Database operations
    db_pattern = re.compile(
        r"Database\.(insert|update|delete|upsert|merge)\s*\(", re.IGNORECASE
    )
    operations["database_operations"] = [m.group(0) for m in db_pattern.finditer(code)]

    return operations


def _analyze_test_requirements(code: str) -> Dict:
    """Analyze code for test requirements"""
    requirements = {
        "needs_stubbing": False,
        "needs_dml_mocking": False,
        "needs_query_mocking": False,
        "needs_http_mocking": False,
        "recommended_patterns": [],
    }

    # Check for stubbing needs
    stub_indicators = [
        "@TestVisible",
        "private static",
        "@future",
        "Http",
        "WebService",
        "Database.",
        "callout",
    ]
    requirements["needs_stubbing"] = any(
        indicator in code for indicator in stub_indicators
    )

    # Check for DML mocking needs
    requirements["needs_dml_mocking"] = any(
        op in code.lower() for op in ["insert", "update", "delete", "upsert", "merge"]
    )

    # Check for query mocking needs
    requirements["needs_query_mocking"] = "[SELECT" in code

    # Check for HTTP mocking needs
    requirements["needs_http_mocking"] = any(
        call in code for call in ["Http", "HttpRequest", "HttpResponse"]
    )

    # Determine recommended patterns
    if requirements["needs_stubbing"]:
        requirements["recommended_patterns"].append("StubHelper")
    if requirements["needs_dml_mocking"]:
        requirements["recommended_patterns"].append("DML.setMock")
    if requirements["needs_query_mocking"]:
        requirements["recommended_patterns"].append("Query.setMock")
    if requirements["needs_http_mocking"]:
        requirements["recommended_patterns"].append("Test.setMock(HttpCalloutMock)")

    return requirements


def _format_chunks(chunks: Dict) -> str:
    """Helper to format chunks into readable context"""
    formatted_content = []
    if not chunks:
        return ""

    for collection, chunk_list in chunks.items():
        if chunk_list:
            formatted_content.extend(
                chunk.page_content if hasattr(chunk, "page_content") else str(chunk)
                for chunk in chunk_list
            )
    return "\n\n".join(formatted_content)


# Helper functions remain unchanged as they're already handling chunk processing well
async def _get_source_code(state: AgentState) -> Optional[str]:
    """Extract source code from state."""
    try:
        code = state.get("apex_code_for_test")

        # Handle Document objects
        if isinstance(code, Document):
            return code.page_content

        # Handle list of Documents
        if isinstance(code, list):
            if all(isinstance(doc, Document) for doc in code):
                return "\n".join(doc.page_content for doc in code)
            return "\n".join(
                str(doc.get("page_content", doc)) if isinstance(doc, dict) else str(doc)
                for doc in code
            )

        # Handle dictionary of chunks
        if isinstance(code, dict):
            all_content = []
            for chunk_list in code.values():
                if isinstance(chunk_list, list):
                    all_content.extend(
                        (
                            doc.page_content
                            if isinstance(doc, Document)
                            else (
                                doc.get("page_content", str(doc))
                                if isinstance(doc, dict)
                                else str(doc)
                            )
                        )
                        for doc in chunk_list
                    )
                else:
                    all_content.append(str(chunk_list))
            return "\n".join(all_content)

        # Handle string or other types
        if code is not None:
            return str(code)

        # Fallback to other sources
        return state.get("generated_apex_code") or state["query"]

    except Exception as e:
        log_agent_step("Source Code Extraction", f"Error: {str(e)}")
        return state.get("generated_apex_code") or state["query"]


async def _build_context(
    state: AgentState,
    apex_code: str,
    existing_test_code: Optional[str],
    context_queries: List[Dict],
    context_manager: ContextManager,
) -> str:
    """Build context for test generation."""
    context_parts = []

    # If this is a test modification, prioritize existing test code in context
    is_modification = state["analysis"]["operation_type"] == "modify"
    if is_modification:
        # Check for test code from different sources in order of priority
        test_code = state.get(
            "apex_code_for_test"
        )  # From retrieval - already processed
        if not test_code:
            test_code = existing_test_code  # From previous generation

        if test_code:
            # No need to process test_code if it came from retriever
            if state.get("apex_code_for_test"):
                processed_test = test_code
            else:
                processed_test = await context_manager.process_large_context(test_code)

            context_parts.append(
                f"### Existing Test Code:\n```apex\n{processed_test}\n```"
            )

            # For modifications, the original implementation is optional
            if apex_code:
                # Original implementation might need processing
                processed_code = await context_manager.process_large_context(
                    str(apex_code)
                )
                context_parts.append(
                    f"### Original Implementation:\n```apex\n{processed_code}\n```"
                )
    else:
        # For new test generation, start with implementation
        processed_code = await context_manager.process_large_context(str(apex_code))
        context_parts.append(
            f"### Original Implementation:\n```apex\n{processed_code}\n```"
        )

    # Get relevant patterns if available
    if context_queries:
        patterns = await _get_test_patterns(state, context_queries)
        if patterns:
            context_parts.append("\n### Relevant Patterns:")
            context_parts.extend(patterns)

    return "\n\n".join(context_parts)


async def _get_test_patterns(state: AgentState, queries: List[Dict]) -> List[str]:
    """Get relevant test patterns including query-specific chunks with parallel processing."""
    try:
        factory = CodeRetrieverFactory()
        base_retriever = factory.stores["apex_test_code"].as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 20,
                "fetch_k": settings.FETCH_K,
                "param": {"ef": settings.EF},
            },
        )

        # Create compressor for reranking
        compressor = FlashrankRerank(top_n=5, model="ms-marco-TinyBERT-L-2-v2")
        retriever = ContextualCompressionRetriever(
            base_compressor=compressor, base_retriever=base_retriever
        )

        # Track seen chunks to avoid duplicates
        chunk_manager = ContextualChunkManager()

        # Process original query and patterns in parallel
        async def get_chunks(query_text: str):
            try:
                chunks = await retriever.ainvoke(query_text)
                return chunks
            except Exception as e:
                log_agent_step(
                    "Warning",
                    f"Error retrieving chunks for query '{query_text}': {str(e)}",
                )
                return []

        # Create tasks for parallel chunk retrieval
        tasks = [get_chunks(state["query"])]  # Original query
        for pattern in queries:
            pattern_desc = pattern.get("description", "")
            if pattern_desc:
                tasks.append(get_chunks(pattern_desc))

        # Execute all retrievals in parallel
        chunk_results = await asyncio.gather(*tasks)

        # Format chunks into code blocks
        formatted_patterns = []
        for i, chunks in enumerate(chunk_results):
            if not chunks:  # Skip if no chunks returned
                continue

            for chunk in chunks:
                # Safely get metadata values
                class_name = (
                    chunk.metadata.get("class_name", "Unknown Class")
                    if hasattr(chunk, "metadata")
                    else "Unknown Class"
                )
                pattern_desc = (
                    queries[0].get("description", "General test pattern")
                    if queries
                    else "General test pattern"
                )

                formatted_patterns.append(
                    f"```apex\n"
                    f"// From {class_name}\n"
                    f"// Context: {pattern_desc}\n"
                    f"{chunk.page_content}\n"
                    f"```"
                )

        return formatted_patterns

    except Exception as e:
        log_agent_step("Test Pattern Retrieval", f"Error: {str(e)}")
        return []


def _format_response(test_code: str, state: AgentState) -> str:
    """Format final response."""
    if state.get("is_combined_request") and state.get("generated_apex_code"):
        return f"# Original Implementation\n{state['generated_apex_code']}\n\n# Test Implementation\n{test_code}"
    return test_code


async def generate_apex_combined(state: AgentState, config=RunnableConfig) -> Dict:
    """Generate both apex code and test code using enhanced analysis"""
    try:
        # First generate apex code
        apex_result = await generate_apex_code(state, config=config)
        if "error_state" in apex_result:
            return state["final_response"]

        # Update state with generated code
        state["generated_apex_code"] = apex_result["generated_apex_code"]

        # Run test analysis
        analysis_result = await analyze_apex_test_needs(state)
        if "error_state" in analysis_result:
            return analysis_result

        # Update state with analysis
        state["analysis"] = analysis_result["analysis"]
        state["context_queries"] = analysis_result["context_queries"]

        # Generate test code
        test_result = await generate_apex_test_code(state, config=config)

        if "error_state" in test_result:
            return state["final_response"]

        return {
            "final_response": test_result["final_response"],
            "current_agent": "end",
            "processing_metrics": {
                **apex_result.get("processing_metrics", {}),
                **test_result.get("processing_metrics", {}),
            },
        }

    except Exception as e:
        return {
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error in combined generation: {str(e)}",
                "location": "generate_apex_combined",
            },
        }


async def modify_apex_test_code(state: AgentState, config=RunnableConfig) -> Dict:
    """Agent that modifies existing Apex test code based on user request"""
    log_agent_step("Apex Test Modifier", "Modifying existing Apex test implementation")

    try:
        # Get required state
        original_query = state["query"] or state.get("original_query")
        test_code = state.get("generated_test_code", "")
        context_chunks = state.get("context_chunks", [])

        # Ensure we have test code to modify
        if not test_code:
            return {
                "messages": "No existing Apex test code found to modify. Please provide the test code or specify the class name.",
                "current_agent": "end",
                "error_state": {
                    "message": "No existing Apex test code found to modify",
                    "location": "modify_apex_test_code",
                },
            }

        # Process test code - convert to string if it's a list of documents
        if isinstance(test_code, list):
            test_code_content = "\n".join(
                doc.page_content if hasattr(doc, "page_content") else str(doc)
                for doc in test_code
            )
        else:
            test_code_content = str(test_code)

        # Process context chunks
        relevant_patterns = ""
        for chunk in context_chunks:
            if hasattr(chunk, "page_content"):
                content = chunk.page_content
                metadata = getattr(chunk, "metadata", {})
                source = metadata.get("source", "Unknown")

                # Add pattern to context with source information
                relevant_patterns += f"\n\n// From {source}\n{content}"

        implementation_guide = await generate_comprehensive_prompt(
            state, context_chunks, _get_conversation_context(state), config
        )
        # Build modification prompt
        system_prompt = """You are a Salesforce Apex testing expert. Your task is to modify existing Apex test code according to the user's request.

Follow these guidelines:
1. Focus ONLY on implementing the specific modifications requested by the user
2. Make targeted changes to address the request without rewriting unrelated code
3. Maintain the existing testing style, patterns, and structure
4. Ensure consistent variable naming and mocking approaches
5. Clearly identify what parts of the code you're modifying and why
6. Don't add unnecessary explanations in the code itself
7. Optimize the tests for readability and maintainability

Your response should be:
1. A brief explanation of the changes you're making (2-3 sentences)
2. The relevant modified code blocks (not the entire test file if only portions needed changes)
3. A brief explanation of what you've accomplished (1-2 sentences)

Make your response conversational, precise, and developer-focused."""

        # Build context section
        query_context = f"""Original Apex Test Code:
```apex
{test_code_content}
```

Relevant Test Patterns:
```apex
{relevant_patterns}
```

Conversation Context:
{_get_conversation_context(state)}
"""

        # Format the final prompt
        formatted_prompt = f"""System: {system_prompt}

Available Context:
{query_context}

User Modification Request: {original_query}

Implementation Guide:
{implementation_guide}

IMPLEMENTATION GUIDE ANALYSIS:
- Carefully review the implementation guide to understand the overall approach and architectural patterns
- Use the implementation guide to inform your design decisions and code structure
- Follow the suggested patterns and methodologies outlined in the implementation guide
- Ensure your code aligns with the best practices and standards set forth in the guide


Please modify the Apex test code to address the user's request. Focus on targeted changes that implement the requested modifications while maintaining the existing code structure and style.
"""

        # Use streaming LLM for response
        response = await llm_provider.stream_llm.ainvoke(
            [HumanMessage(content=formatted_prompt)], config=config
        )

        # Extract content
        response_content = response.content.strip()

        # For better usability, let's extract the modified code from the response
        # First, try to extract code blocks
        import re

        code_blocks = re.findall(
            r"```(?:apex)?\s*(.*?)\s*```", response_content, re.DOTALL
        )

        # If we found code blocks, combine them
        modified_code = ""
        if code_blocks:
            modified_code = "\n\n".join(code_blocks)

        # If no code blocks found, use the existing code
        if not modified_code:
            modified_code = test_code_content

        # Store the modified code in the state
        return {
            "messages": response_content,
            "generated_test_code": modified_code,
            "current_agent": "end",
        }

    except Exception as e:
        log_agent_step("Apex Test Modifier", f"Error: {str(e)}")
        return {
            "messages": f"Error modifying Apex tests: {str(e)}",
            "current_agent": "end",
            "error_state": {
                "message": str(e),
                "location": "modify_apex_test_code",
            },
        }
