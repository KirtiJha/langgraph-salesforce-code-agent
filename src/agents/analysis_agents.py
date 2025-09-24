from typing import Dict, List, Optional, Union, Any
from typing_extensions import TypedDict, Literal
from pydantic import BaseModel, Field
import json
import re
import asyncio
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableConfig
from langchain_core.callbacks.manager import adispatch_custom_event
from src.agents.continuation_handler import get_continuation_prompt
import numpy as np
from langgraph.types import Command
from src.prompts.analysis_prompts import (
    CONTEXT_ANALYZER_PROMPT,
    LWC_CONTEXT_ANALYZER_PROMPT,
    APEX_TEST_ANALYZER_PROMPT,
)

from src.prompts.query_focused_prompts import (
    QUERY_FOCUSED_LWC_PROMPT,
    QUERY_FOCUSED_APEX_PROMPT,
)
from src.agents.research_agent import generate_comprehensive_prompt
from src.utils.logging import log_agent_step, log_state_update
from src.core.context_manager import ContextManager
from src.core.contexual_chunk_manager import ContextualChunkManager
from src.core.types import AgentState
from src.core.llm import LLMProvider

llm_provider = LLMProvider()
llm = llm_provider.llm
query_llm = llm_provider.query_llm
stream_llm = llm_provider.stream_llm
gen_llm = llm_provider.gen_llm
embeddings = llm_provider.embeddings

context_manager = ContextManager(
    avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
)


class QueryInfo(BaseModel):
    query: str = Field(description="The query text")
    collection: str = Field(description="The collection to search in")
    priority: str = Field(
        default="medium", description="The priority of the query (high, medium, low)"
    )


# Define a structured model for the steps
class AnalysisStep(BaseModel):
    step: str = Field(description="Description of the implementation step")
    queries: List[QueryInfo] = Field(description="List of queries for this step")


# Define the complete structure for the LLM response
class ContextAnalysisResult(BaseModel):
    steps: List[AnalysisStep] = Field(
        description="List of implementation steps with their queries"
    )


class JestTestContextQuery(BaseModel):
    """Model for a single context query for Jest test generation"""

    query: str = Field(
        description="Specific search query focusing on a key testing aspect"
    )
    rationale: str = Field(description="Why this test context would be helpful")


class JestTestContextAnalysis(BaseModel):
    """Model for Jest test context analysis output"""

    queries: List[JestTestContextQuery] = Field(
        description="List of search queries to find helpful test examples",
        max_items=3,
        min_items=1,
    )


class TestQueryInfo(BaseModel):
    query: str = Field(description="The query text")
    collection: str = Field(description="The collection to search in")
    priority: str = Field(
        default="medium", description="The priority of the query (high, medium, low)"
    )


# Define a structured model for the steps
class TestAnalysisStep(BaseModel):
    step: str = Field(description="Description of the test implementation step")
    queries: List[TestQueryInfo] = Field(description="List of queries for this step")


# Define the complete structure for the LLM response
class TestAnalysisResult(BaseModel):
    steps: List[TestAnalysisStep] = Field(
        description="List of test implementation steps with their queries"
    )


# Pydantic models for LWC context analysis with structured output
class LWCQueryInfo(BaseModel):
    query: str = Field(description="The query text")
    collection: str = Field(description="The collection to search in")
    priority: str = Field(
        default="medium", description="The priority of the query (high, medium, low)"
    )
    rationale: str = Field(description="Why this query is relevant")


class LWCAnalysisStep(BaseModel):
    step: str = Field(description="Description of the implementation step")
    queries: List[LWCQueryInfo] = Field(description="List of queries for this step")


class LWCContextAnalysisResult(BaseModel):
    steps: List[LWCAnalysisStep] = Field(
        description="List of implementation steps with their queries"
    )


TEST_QUERY_ANALYZER_PROMPT = """You are an expert Salesforce Technical Architect analyzing a test implementation requirement. Think through the test approach step by step, then create focused search queries to find relevant test patterns.

Analysis Process:
1. First, analyze the test requirement from a technical perspective:
   - Understanding what functionality needs to be tested
   - Identifying which objects and operations are involved
   - Determining what kind of test patterns would be most helpful

2. Break down into test implementation steps considering:
   - Test class setup and structure
   - Test data preparation
   - Mocking and stubbing requirements
   - Test methods and assertion patterns

3. For each step, create specific queries that:
   - Target identified test patterns
   - Include specific keywords relevant to the testing need
   - Focus on reusable test techniques
   - Look for similar test implementations

Available collections:
- apex_test_code: Apex test implementations
- apex_code: Main implementation code (only use if you need implementation references)

After analysis, return exactly 3-4 steps in this JSON format:
{
    "steps": [
        {
            "step": "descriptive test implementation step",
            "queries": [
                {
                    "query": "specific search query for test patterns",
                    "collection": "collection_name",
                    "priority": "high|medium|low"
                }
            ]
        }
    ]
}

Example approach:
For testing a trigger:
1. Identify: "This needs test class structure, data setup, and bulk test patterns"
2. Create queries:
   - "test class structure with GherkinAssertionBuilder"
   - "test data setup for Account Contact"
   - "trigger bulk test pattern"

ALWAYS include queries for:
1. Test class structure
2. Test data or mocking setup
3. Assertion patterns

If the request explicitly mentions mocking or stubbing, include specific queries for those patterns.

Focus queries on production-quality test implementations.
"""


def identify_carbon_components(query: str) -> List[str]:
    """Enhanced Carbon Design System component identification with better pattern matching"""

    # Enhanced mapping with more comprehensive patterns
    carbon_components = {
        # Data display components
        "table": "c-carbon-data-table",
        "datatable": "c-carbon-data-table",
        "data table": "c-carbon-data-table",
        "data-table": "c-carbon-data-table",
        "grid": "c-carbon-data-table",
        "list view": "c-carbon-data-table",
        "listview": "c-carbon-data-table",
        # Form components
        "button": "c-carbon-button",
        "btn": "c-carbon-button",
        "form": "c-carbon-form",
        "input": "c-carbon-text-input",
        "textbox": "c-carbon-text-input",
        "text input": "c-carbon-text-input",
        "text-input": "c-carbon-text-input",
        "field": "c-carbon-text-input",
        "textarea": "c-carbon-text-area",
        "text area": "c-carbon-text-area",
        # Selection components
        "dropdown": "c-carbon-dropdown",
        "select": "c-carbon-dropdown",
        "picklist": "c-carbon-dropdown",
        "combobox": "c-carbon-combo-box",
        "combo box": "c-carbon-combo-box",
        "combo-box": "c-carbon-combo-box",
        "autocomplete": "c-carbon-combo-box",
        "typeahead": "c-carbon-combo-box",
        "multiselect": "c-carbon-multi-select",
        "multi select": "c-carbon-multi-select",
        "multi-select": "c-carbon-multi-select",
        # Input controls
        "checkbox": "c-carbon-checkbox",
        "check box": "c-carbon-checkbox",
        "check-box": "c-carbon-checkbox",
        "radio": "c-carbon-radio-button",
        "radio button": "c-carbon-radio-button",
        "radio-button": "c-carbon-radio-button",
        "toggle": "c-carbon-toggle",
        "switch": "c-carbon-toggle",
        "slider": "c-carbon-slider",
        "date picker": "c-carbon-date-picker",
        "datepicker": "c-carbon-date-picker",
        "date-picker": "c-carbon-date-picker",
        "time picker": "c-carbon-time-picker",
        "timepicker": "c-carbon-time-picker",
        "time-picker": "c-carbon-time-picker",
        # Navigation components
        "tabs": "c-carbon-tabs",
        "tab": "c-carbon-tabs",
        "breadcrumb": "c-carbon-breadcrumb",
        "breadcrumbs": "c-carbon-breadcrumb",
        "pagination": "c-carbon-pagination",
        "menu": "c-carbon-menu",
        "navbar": "c-carbon-header",
        "navigation": "c-carbon-header",
        "header": "c-carbon-header",
        "sidebar": "c-carbon-side-nav",
        "side nav": "c-carbon-side-nav",
        "side-nav": "c-carbon-side-nav",
        "sidenav": "c-carbon-side-nav",
        # Feedback components
        "toast": "c-carbon-toast-notification",
        "notification": "c-carbon-toast-notification",
        "alert": "c-carbon-toast-notification",
        "message": "c-carbon-toast-notification",
        "banner": "c-carbon-toast-notification",
        "modal": "c-carbon-modal",
        "dialog": "c-carbon-modal",
        "popup": "c-carbon-modal",
        "overlay": "c-carbon-modal",
        "tooltip": "c-carbon-tooltip",
        "popover": "c-carbon-tooltip",
        # Status components
        "tag": "c-carbon-tag",
        "label": "c-carbon-tag",
        "badge": "c-carbon-tag",
        "chip": "c-carbon-tag",
        "loading": "c-carbon-loading",
        "spinner": "c-carbon-loading",
        "loader": "c-carbon-loading",
        "progress": "c-carbon-progress-indicator",
        "progress bar": "c-carbon-progress-indicator",
        "progress-bar": "c-carbon-progress-indicator",
        "progressbar": "c-carbon-progress-indicator",
        "stepper": "c-carbon-progress-indicator",
        # Layout components
        "accordion": "c-carbon-accordion",
        "collapsible": "c-carbon-accordion",
        "expandable": "c-carbon-accordion",
        "tile": "c-carbon-tile",
        "card": "c-carbon-tile",
        "panel": "c-carbon-tile",
        # File components
        "file upload": "c-carbon-file-uploader",
        "file-upload": "c-carbon-file-uploader",
        "fileupload": "c-carbon-file-uploader",
        "upload": "c-carbon-file-uploader",
        "attachment": "c-carbon-file-uploader",
        # Search components
        "search": "c-carbon-search",
        "search box": "c-carbon-search",
        "search-box": "c-carbon-search",
        "searchbox": "c-carbon-search",
        "filter": "c-carbon-search",
    }

    # Enhanced pattern matching with context awareness
    matched_components = []
    query_lower = query.lower()

    # Direct keyword matching
    for keyword, component in carbon_components.items():
        if keyword in query_lower and component not in matched_components:
            matched_components.append(component)

    # Context-aware pattern matching for common UI scenarios
    ui_patterns = {
        # Data presentation patterns
        r"\b(?:display|show|list|view)\s+(?:data|records|items|rows)\b": "c-carbon-data-table",
        r"\b(?:create|build|make)\s+(?:a\s+)?(?:table|grid|list)\b": "c-carbon-data-table",
        r"\bsortable\s+(?:table|grid|list)\b": "c-carbon-data-table",
        r"\bpaginated\s+(?:table|grid|list)\b": "c-carbon-data-table",
        # Form patterns
        r"\b(?:create|build|make)\s+(?:a\s+)?form\b": "c-carbon-form",
        r"\b(?:input|enter|capture)\s+(?:data|information|details)\b": "c-carbon-form",
        r"\buser\s+(?:input|entry|form)\b": "c-carbon-form",
        r"\bform\s+(?:validation|submit|submission)\b": "c-carbon-form",
        # Modal patterns
        r"\b(?:show|display|open)\s+(?:a\s+)?(?:popup|modal|dialog)\b": "c-carbon-modal",
        r"\b(?:confirmation|confirm)\s+(?:dialog|modal|popup)\b": "c-carbon-modal",
        r"\boverlay\s+(?:window|dialog|modal)\b": "c-carbon-modal",
        # Navigation patterns
        r"\btab\s+(?:navigation|interface|component)\b": "c-carbon-tabs",
        r"\bmulti(?:-|\s)?step\s+(?:process|wizard|form)\b": "c-carbon-tabs",
        r"\bstep(?:-|\s)?by(?:-|\s)?step\b": "c-carbon-tabs",
        # Notification patterns
        r"\b(?:show|display)\s+(?:success|error|warning|info)\s+(?:message|notification)\b": "c-carbon-toast-notification",
        r"\buser\s+(?:feedback|notification|alert)\b": "c-carbon-toast-notification",
        r"\bstatus\s+(?:message|update|notification)\b": "c-carbon-toast-notification",
        # Selection patterns
        r"\b(?:choose|select)\s+(?:from|an?\s+)?(?:option|choice|item)\b": "c-carbon-dropdown",
        r"\bmultiple\s+(?:selection|choice|option)\b": "c-carbon-multi-select",
        r"\bpicklist\s+(?:field|component|selection)\b": "c-carbon-dropdown",
        # Loading patterns
        r"\bloading\s+(?:state|indicator|spinner)\b": "c-carbon-loading",
        r"\b(?:show|display)\s+(?:progress|loading)\b": "c-carbon-loading",
        r"\basync\s+(?:operation|loading|process)\b": "c-carbon-loading",
        # Search patterns
        r"\bsearch\s+(?:functionality|feature|capability|box|field)\b": "c-carbon-search",
        r"\bfilter\s+(?:data|records|results)\b": "c-carbon-search",
        r"\bfind\s+(?:records|data|items)\b": "c-carbon-search",
    }

    # Apply pattern matching
    import re

    for pattern, component in ui_patterns.items():
        if re.search(pattern, query_lower) and component not in matched_components:
            matched_components.append(component)

    # Prioritize components based on query context
    prioritized_components = []

    # High priority components (specific mentions)
    high_priority = ["c-carbon-data-table", "c-carbon-form", "c-carbon-modal"]
    for component in high_priority:
        if component in matched_components:
            prioritized_components.append(component)

    # Add remaining components
    for component in matched_components:
        if component not in prioritized_components:
            prioritized_components.append(component)

    # Limit to most relevant components (max 4 to avoid noise)
    return prioritized_components[:4]


QUERY_ANALYZER_PROMPT = """You are an expert Salesforce Technical Architect analyzing a development requirement. Think through the implementation approach step by step, then create focused search queries to find relevant code patterns.

Analysis Process:
1. First, analyze the requirement from an architectural perspective:
   - Core functionality needed
   - Data model implications
   - Integration needs
   - Performance considerations
   - Reusability opportunities

2. Break down into implementation steps considering:
   - Required Salesforce components/patterns
   - Data operations involved
   - Integration points
   - Error handling needs
   - Batch vs real-time processing
   - Service layer patterns
   - Required utility functions

3. For each step, create specific queries that:
   - Target identified component patterns
   - Include specific class/component names if recognized
   - Focus on relevant implementation patterns
   - Look for reusable utilities

Available collections:
- apex_code: Main Apex implementation code
- apex_test_code: Apex test implementations
- lwc_html_code: LWC HTML templates
- lwc_js_code: LWC JavaScript controllers
- lwc_test_code: LWC Jest test code

After analysis, return exactly 3 steps in this JSON format:
[
    {
        "step": "descriptive implementation step name",
        "queries": [
            {
                "query": "specific search query incorporating identified components",
                "collection": "collection_name",
                "priority": "high|medium|low"
            }
        ]
    }
]


Example approach:
For a trigger requirement:
1. Think: "This needs trigger framework, bulk processing, and error handling"
2. Identify: "TriggerHandler pattern, BatchableContext for bulk, custom error logging"
3. Create queries:
   - "TriggerHandler implementation pattern bulk processing"
   - "BatchableContext custom error handling pattern"
   - If specific components found: "TriggerHandler AccountTeamTrigger implementation"

DO NOT include test implementations unless explicitly requested.
Focus queries on production code patterns and implementations.
If you identify specific component names (like 'AccountTeamTrigger', 'TeamMemberService'), include them in relevant queries to improve retrieval accuracy."""


async def analyze_context_needs(state: AgentState, config=RunnableConfig) -> Dict:
    """Enhanced context analyzer that decomposes queries into logical steps and filters test context"""
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Analyzing Implementation Requirements",
            "details": {
                "description": "Breaking down your request into implementation steps",
                "response": "I'm analyzing your requirements and identifying the key components needed for implementation. This helps me find the most relevant code patterns and examples.",
            },
        },
        config=config,
    )

    def is_test_related(query: str) -> bool:
        """Check if the query is explicitly related to testing"""
        test_keywords = [
            "test",
            "unittest",
            "testmethod",
            "testing",
            "coverage",
            "assert",
            "mock",
        ]
        return any(keyword in query.lower() for keyword in test_keywords) or state.get(
            "analysis", {}
        ).get("is_test_class", False)

    log_agent_step("Context Analyzer", "Analyzing context requirements")

    try:
        # Generate decomposed queries using LLM with structured output
        messages = [
            SystemMessage(content=QUERY_ANALYZER_PROMPT),
            HumanMessage(
                content=f"Analyze this Apex implementation request:\n{state['query']}"
            ),
        ]

        # Create a structured LLM that outputs the defined model
        structured_llm = llm_provider.query_llm.with_structured_output(ContextAnalysisResult)
        analysis_result = await structured_llm.ainvoke(messages)

        # Log the structured result
        log_agent_step(
            "Context Analyzer", f"Structured analysis result: {analysis_result}"
        )

        # Check if query is test-related
        is_test_request = is_test_related(state["query"])

        # Process the structured steps
        final_queries = []
        seen_queries = set()  # For deduplication

        # Process each step from the structured output
        for step in analysis_result.steps:
            # Filter out test-related steps if not a test request
            if not is_test_request and any(
                test_word in step.step.lower()
                for test_word in ["test", "assert", "mock"]
            ):
                continue

            for query_info in step.queries:
                # Create unique key for deduplication
                query_key = f"{query_info.query}_{query_info.collection}"

                if query_key not in seen_queries:
                    seen_queries.add(query_key)

                    # Skip test collections unless it's a test request
                    if not is_test_request and query_info.collection.endswith(
                        "_test_code"
                    ):
                        continue

                    # Add prefix based on collection
                    prefixed_query = query_info.query
                    if query_info.collection.startswith("apex"):
                        prefixed_query = f"apex {prefixed_query}"
                    elif query_info.collection.startswith("lwc"):
                        prefixed_query = f"lwc {prefixed_query}"

                    final_queries.append(
                        {
                            "query": prefixed_query.strip(),
                            "collection": query_info.collection,
                            "priority": query_info.priority,
                            "step": step.step,
                        }
                    )

        # Ensure we have at least one query
        if not final_queries:
            final_queries.append(
                {
                    "query": f"apex class {state['query']}",
                    "collection": "apex_code",
                    "priority": "high",
                    "step": "Main implementation",
                }
            )

        # Sort queries by priority
        priority_map = {"high": 3, "medium": 2, "low": 1}
        final_queries.sort(
            key=lambda x: priority_map.get(x["priority"], 0), reverse=True
        )

        log_agent_step("Context Analyzer", f"Final queries: {final_queries}")

        return {
            "context_queries": final_queries,
            "query_steps": [step.step for step in analysis_result.steps],
            "current_agent": "context_retriever",
        }

    except Exception as e:
        log_agent_step("Context Analyzer", f"Error in analysis: {str(e)}")

        # Provide a fallback with a single query
        fallback_queries = [
            {
                "query": f"apex class {state['query']}",
                "collection": "apex_code",
                "priority": "high",
                "step": "Main implementation",
            }
        ]

        return {
            "context_queries": fallback_queries,
            "query_steps": ["Main implementation"],
            "current_agent": "context_retriever",
        }

    except Exception as e:
        log_agent_step("Context Analyzer", f"Error in analysis: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {"message": str(e), "location": "analyze_context_needs"},
        }


async def analyze_lwc_context_needs(state: AgentState, config=RunnableConfig) -> Dict:
    """Enhanced context analyzer that decomposes LWC queries into logical steps with Carbon Design System awareness"""
    log_agent_step("LWC Context Analyzer", "Analyzing LWC implementation needs")

    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Analyzing LWC Implementation Requirements",
            "details": {
                "description": "Breaking down your request into implementation steps",
                "response": "I'm analyzing your LWC requirements and identifying the key components needed for implementation. This helps me find the most relevant code patterns and Carbon Design System components.",
            },
        },
        config=config,
    )

    # Import the prompt from the prompts module
    LWC_QUERY_ANALYZER_PROMPT = LWC_CONTEXT_ANALYZER_PROMPT

    try:
        # Identify potential Carbon components based on request
        # Get matched Carbon components
        carbon_components = identify_carbon_components(state["query"])

        if carbon_components:
            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Analyzing Carbon Design System Components",
                    "details": {
                        "description": "Identifying suitable Carbon components for your LWC implementation",
                        "response": f"I've identified relevant Carbon Design System components for your request: {', '.join(carbon_components)}. I'll use these to find the most appropriate implementation patterns and examples for your Lightning Web Component.",
                    },
                },
                config=config,
            )

        # Build messages for LLM
        messages = [
            SystemMessage(content=LWC_QUERY_ANALYZER_PROMPT),
            HumanMessage(
                content=f"""
            Analyze this LWC implementation request:
            {state["query"]}
            
            Identified Carbon Components: {", ".join(carbon_components) if carbon_components else "None identified"}
            """
            ),
        ]

        # Create a structured LLM that outputs the defined model
        structured_llm = llm_provider.query_llm.with_structured_output(LWCContextAnalysisResult)
        analysis_result = await structured_llm.ainvoke(messages)

        # Log the structured result
        log_agent_step(
            "LWC Context Analyzer", f"Structured analysis result: {analysis_result}"
        )

        try:

            # Process the structured steps
            final_queries = []
            seen_queries = set()  # For deduplication

            # Process each step from the structured output
            for step in analysis_result.steps:
                for query_info in step.queries:
                    # Create unique key for deduplication
                    query_key = f"{query_info.query}_{query_info.collection}"

                    if query_key not in seen_queries:
                        seen_queries.add(query_key)

                        # Skip test collections unless specifically requested
                        if not state.get(
                            "is_test_request"
                        ) and query_info.collection.endswith("_test_code"):
                            continue

                        # Add component type prefix
                        prefixed_query = query_info.query
                        if query_info.collection.startswith("apex"):
                            prefixed_query = f"apex {prefixed_query}"
                        elif query_info.collection.startswith("lwc"):
                            prefixed_query = f"lwc {prefixed_query}"

                        final_queries.append(
                            {
                                "query": prefixed_query.strip(),
                                "collection": query_info.collection,
                                "priority": query_info.priority,
                                "step": step.step,
                            }
                        )

            # Ensure we have at least some basic queries
            if not final_queries:
                for component in carbon_components:  # Limit to top 2 Carbon components
                    final_queries.extend(
                        [
                            {
                                "query": f"lwc {component} implementation pattern",
                                "collection": "lwc_html_code",
                                "priority": "high",
                                "step": "Carbon component implementation",
                            },
                            {
                                "query": f"lwc {component} controller pattern",
                                "collection": "lwc_js_code",
                                "priority": "high",
                                "step": "Component controller implementation",
                            },
                        ]
                    )

                # Add basic Apex query if no queries exist
                final_queries.append(
                    {
                        "query": "apex lwc controller standard pattern",
                        "collection": "apex_code",
                        "priority": "medium",
                        "step": "Apex controller implementation",
                    }
                )

            # Sort queries by priority
            priority_map = {"high": 3, "medium": 2, "low": 1}
            final_queries.sort(
                key=lambda x: priority_map.get(x["priority"], 0), reverse=True
            )

            # Add progress update for component steps
            steps_summary = ", ".join([step.step for step in analysis_result.steps])
            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Planning implementation...",
                    "details": {
                        "description": "Identified implementation steps",
                        "response": f"Implementation plan: {steps_summary}",
                    },
                },
                config=config,
            )

            # Log analysis results
            log_state_update(
                "LWC Context Analysis",
                {
                    "identified_carbon_components": carbon_components,
                    "query_steps": [step.step for step in analysis_result.steps],
                    "final_queries": final_queries,
                },
            )

            return {
                "context_queries": final_queries,
                "query_steps": [step.step for step in analysis_result.steps],
                "current_agent": "lwc_context_retriever",
            }

        except Exception as e:
            log_agent_step(
                "LWC Context Analyzer", f"Error processing structured output: {str(e)}"
            )

            # Provide fallback queries with Carbon components if identified
            fallback_queries = []

            # Add Carbon component queries
            for component in carbon_components[:2]:  # Limit to top 2 Carbon components
                fallback_queries.extend(
                    [
                        {
                            "query": f"lwc {component} implementation pattern",
                            "collection": "lwc_html_code",
                            "priority": "high",
                            "step": "Carbon component implementation",
                        }
                    ]
                )

            # Add basic JS and Apex queries
            fallback_queries.extend(
                [
                    {
                        "query": "lwc data loading wire service pattern",
                        "collection": "lwc_js_code",
                        "priority": "high",
                        "step": "Data loading implementation",
                    },
                    {
                        "query": "apex lwc controller standard pattern",
                        "collection": "apex_code",
                        "priority": "medium",
                        "step": "Apex controller implementation",
                    },
                ]
            )

            return {
                "context_queries": fallback_queries,
                "current_agent": "lwc_context_retriever",
            }

    except Exception as e:
        log_agent_step("LWC Context Analyzer", f"Error in analysis: {str(e)}")
        return {
            "context_queries": [],
            "current_agent": "error_handler",
            "error_state": {"message": str(e), "location": "analyze_lwc_context_needs"},
        }


def extract_apex_code(query: str) -> Optional[str]:
    """Extract Apex code from query using multiple strategies."""

    # Clean the query first
    query = query.replace("```java", "").replace("```apex", "").replace("```", "")

    # Pattern to match Apex method or class
    apex_patterns = [
        # Method pattern (captures full method block)
        r"(public|private|protected|global)(?:\s+static)?(?:\s+\w+(?:<[^>]+>)?)+\s+\w+\s*\([^{]*\)\s*\{[^}]*\}",
        # Class pattern (captures class block)
        r"(public|private|global)\s+(?:with\s+sharing\s+)?(?:without\s+sharing\s+)?class\s+\w+\s*\{[^}]*\}",
        # Inner class or method that might be part of larger code
        r"(public|private|protected|global)(?:\s+static)?(?:\s+\w+(?:<[^>]+>)?)+\s+\w+\s*\([^{]*\)\s*\{(?:[^{}]|\{[^{}]*\})*\}",
    ]

    # Try each pattern
    for pattern in apex_patterns:
        matches = re.finditer(pattern, query, re.DOTALL)
        code_blocks = [match.group(0) for match in matches]
        if code_blocks:
            # Return the longest match as it's likely the most complete
            return max(code_blocks, key=len)

    # If no matches found, look for code after common markers
    markers = [
        "here's the code:",
        "here is the code:",
        "this code:",
        "this method:",
        "write test for",
        "write tests for",
        "write an apex test for",
    ]

    lower_query = query.lower()
    for marker in markers:
        if marker in lower_query:
            # Get text after marker
            code_part = query[lower_query.index(marker) + len(marker) :].strip()
            # Try patterns again on this part
            for pattern in apex_patterns:
                match = re.search(pattern, code_part, re.DOTALL)
                if match:
                    return match.group(0)

    return None


async def _normalize_code(code) -> str:
    """Normalize code content from various possible formats"""
    if isinstance(code, list):
        return "\n".join(
            c.get("page_content", str(c)) if isinstance(c, dict) else str(c)
            for c in code
        )
    elif isinstance(code, dict):
        return "\n".join(
            c.get("page_content", str(c)) if isinstance(c, dict) else str(c)
            for chunk in code.values()
            for c in (chunk if isinstance(chunk, list) else [chunk])
        )
    return str(code) if code is not None else ""


async def analyze_apex_test_needs(state: AgentState) -> Dict:
    """Optimized test analyzer that generates targeted queries to retrieve high-quality test patterns
    focusing on different mocking and stubbing approaches"""
    log_agent_step("Test Analyzer", "Analyzing test requirements")

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Analyzing Testing Strategy",
            "details": {
                "description": "Evaluating your Apex code to determine the optimal testing approach",
                "response": "I'm examining the code structure, dependencies, and complexity to identify the most effective testing patterns. This includes analyzing whether mocking, stubbing, or traditional data setup would be most appropriate for comprehensive test coverage.",
            },
        },
    )

    try:
        # Get code to test from state with priority
        code_analysis = get_apex_code_for_test(state)

        log_agent_step("Test Analyzer", f"Code analysis result: {code_analysis}")
        if "error" in code_analysis:
            return {
                "current_agent": "error_handler",
                "error_state": {
                    "message": f"No apex code to test: {code_analysis['error']}",
                    "location": "analyze_test_needs",
                },
            }

        # Extract the original query
        query = state.get("query", "")

        # Check if stubbing/mocking is explicitly requested by the user
        mocking_terms = [
            "mock",
            "stub",
            "test.createstub",
            "stubhelper",
            "query.setmock",
            "dml.setmock",
            "test.setmock",
        ]
        explicitly_needs_mocking = any(term in query.lower() for term in mocking_terms)

        # Initialize code_structure with default values BEFORE trying to analyze
        code_structure = {
            "class_name": "UnknownClass",
            "methods": code_analysis.get(
                "methods", []
            ),  # Use the methods already in code_analysis
            "is_test_class": False,
            "sobject_types": set(),
            "database_operations": code_analysis.get("dml_operations", []),
            "external_dependencies": [],
        }

        # Try to analyze code structure and update the default values
        try:
            analyzed_structure = _analyze_code_structure(code_analysis["code"])
            if analyzed_structure:
                code_structure = (
                    analyzed_structure  # Replace with analyzed structure if successful
                )
        except Exception as e:
            log_agent_step("Test Analyzer", f"Error analyzing code structure: {str(e)}")
            # We already have default code_structure so continue with it

        log_agent_step("Test Analyzer", f"Code structure analysis: {code_structure}")

        # Pre-analyze the code complexity
        methods_count = len(code_structure.get("methods", []))
        sobject_count = len(code_structure.get("sobject_types", set()))
        has_external_dependencies = bool(
            code_structure.get("external_dependencies", [])
        )
        has_db_operations = bool(code_structure.get("database_operations", []))
        complexity = code_structure.get("complexity", "simple")

        # Check for patterns that suggest specific test approaches
        has_constructor_logic = "constructor" in code_analysis["code"].lower() or any(
            method.lower()
            == (
                code_structure.get("class_name") or ""
            ).lower()  # Use or "" to ensure we never get None
            for method in code_structure.get("methods", [])
        )

        has_query_methods = (
            re.search(
                r"(?:public|private)\s+(?:static\s+)?List<\w+>\s+\w+Query",
                code_analysis["code"],
            )
            is not None
        )

        # Log code complexity metrics
        log_agent_step(
            "Test Analysis",
            f"Code complexity metrics - Methods: {methods_count}, "
            f"SObjects: {sobject_count}, "
            f"External dependencies: {has_external_dependencies}, "
            f"Complexity: {complexity}, "
            f"Has constructor logic: {has_constructor_logic}, "
            f"Has query methods: {has_query_methods}",
        )

        # Determine if mocking is needed based on code analysis
        needs_mocking = (
            explicitly_needs_mocking
            or has_external_dependencies
            or has_db_operations
            or has_query_methods
            or complexity == "complex"
        )

        # Determine the most suitable test approach
        test_style = "basic"  # default
        if needs_mocking:
            if has_query_methods:
                test_style = "query_abstraction"
            elif has_constructor_logic:
                test_style = "constructor_based"
            else:
                test_style = "mocking_stubbing"

        # Simplify and consolidate - focus on 4 key areas
        # 1. Test structure & setup
        # 2. Data & mock/stub setup
        # 3. Core functionality test methods
        # 4. Edge cases & assertions
        core_steps = [
            {
                "step": (
                    "Test class structure and setup with mocking and stubbing"
                    if needs_mocking
                    else "Test class structure and setup"
                ),
                "queries": [],
            },
            {
                "step": f"Data preparation and mock/stub setup for {code_structure.get('class_name', 'Apex')} methods",
                "queries": [],
            },
            {
                "step": (
                    f"Core functionality test methods for {code_structure.get('class_name', 'Apex')} with mocking and stubbing"
                    if needs_mocking
                    else f"Core functionality test methods for {code_structure.get('class_name', 'Apex')}"
                ),
                "queries": [],
            },
            {
                "step": (
                    f"Edge cases and error handling test methods for {code_structure.get('class_name', 'Apex')} with mocking and stubbing"
                    if needs_mocking
                    else f"Edge cases and error handling test methods for {code_structure.get('class_name', 'Apex')}"
                ),
                "queries": [],
            },
        ]

        # Generate specific queries for each step based on code analysis and test style
        # Structure & Setup queries
        structure_step = core_steps[0]

        # Basic structure queries for all approaches
        structure_step["queries"].append(
            {
                "query": f"apex test class structure for {code_structure.get('class_name', 'Apex')} class",
                "collection": "apex_test_code",
                "priority": "high",
            }
        )

        # Add style-specific setup queries
        if test_style == "basic":
            structure_step["queries"].append(
                {
                    "query": "apex test class with testSetup method TestDataFactory.createSObject",
                    "collection": "apex_test_code",
                    "priority": "high",
                }
            )
        elif test_style == "mocking_stubbing":
            structure_step["queries"].append(
                {
                    "query": "apex test class with Query.setMock DML.setMock setup pattern",
                    "collection": "apex_test_code",
                    "priority": "high",
                }
            )
            structure_step["queries"].append(
                {
                    "query": "apex test QueryMock setup pattern",
                    "collection": "apex_test_code",
                    "priority": "high",
                }
            )
        elif test_style == "query_abstraction":
            structure_step["queries"].append(
                {
                    "query": "apex test class with query abstraction utility for stubbing",
                    "collection": "apex_test_code",
                    "priority": "high",
                }
            )
            structure_step["queries"].append(
                {
                    "query": "apex test SOQL query utility class pattern",
                    "collection": "apex_test_code",
                    "priority": "high",
                }
            )
        elif test_style == "constructor_based":
            structure_step["queries"].append(
                {
                    "query": "apex test constructor-based testing pattern",
                    "collection": "apex_test_code",
                    "priority": "high",
                }
            )
            structure_step["queries"].append(
                {
                    "query": "apex test class constructor initialization test",
                    "collection": "apex_test_code",
                    "priority": "high",
                }
            )

        # Data & Mock Setup queries
        data_step = core_steps[1]

        # Add style-specific data preparation queries
        if test_style == "basic":
            # Standard data setup queries
            data_step["queries"].append(
                {
                    "query": f"apex test TestDataFactory.createSObject for {', '.join(list(code_structure.get('sobject_types', []))[:2])}",
                    "collection": "apex_test_code",
                    "priority": "high",
                }
            )
            data_step["queries"].append(
                {
                    "query": "apex test data factory pattern",
                    "collection": "apex_test_code",
                    "priority": "medium",
                }
            )
        elif test_style == "mocking_stubbing":
            # Add sobject-specific mocking queries
            for sobject in list(code_structure.get("sobject_types", []))[
                :3
            ]:  # Limit to top 3
                data_step["queries"].append(
                    {
                        "query": f"apex test QueryMock setup for {sobject}",
                        "collection": "apex_test_code",
                        "priority": "high",
                    }
                )

            if has_db_operations:
                data_step["queries"].append(
                    {
                        "query": "apex test DmlMocks.TrackRecords pattern",
                        "collection": "apex_test_code",
                        "priority": "high",
                    }
                )
                data_step["queries"].append(
                    {
                        "query": "apex test using setDataStore for mocking",
                        "collection": "apex_test_code",
                        "priority": "medium",
                    }
                )

            if has_external_dependencies:
                if "HTTP" in code_structure.get("external_dependencies", []):
                    data_step["queries"].append(
                        {
                            "query": "apex test HttpCalloutMock implementation pattern",
                            "collection": "apex_test_code",
                            "priority": "high",
                        }
                    )
        elif test_style == "query_abstraction":
            data_step["queries"].append(
                {
                    "query": "apex test creating stubs for query methods",
                    "collection": "apex_test_code",
                    "priority": "high",
                }
            )
            data_step["queries"].append(
                {
                    "query": "apex test mocking utility class query results",
                    "collection": "apex_test_code",
                    "priority": "high",
                }
            )
            # Include QueryMock for stub methods
            data_step["queries"].append(
                {
                    "query": "apex test QueryMock.MultiObject for query abstraction",
                    "collection": "apex_test_code",
                    "priority": "medium",
                }
            )
        elif test_style == "constructor_based":
            data_step["queries"].append(
                {
                    "query": "apex test data preparation for constructor testing",
                    "collection": "apex_test_code",
                    "priority": "high",
                }
            )
            data_step["queries"].append(
                {
                    "query": "apex test constructor parameter mocking",
                    "collection": "apex_test_code",
                    "priority": "medium",
                }
            )

        # Core methods queries
        methods_step = core_steps[2]

        # Add method-specific test queries
        for method in code_structure.get("methods", [])[:3]:  # Limit to top 3 methods
            methods_step["queries"].append(
                {
                    "query": f"apex test method for {method} functionality",
                    "collection": "apex_test_code",
                    "priority": "high",
                }
            )

        # Add style-specific method test patterns
        if test_style == "basic":
            methods_step["queries"].append(
                {
                    "query": "apex test method with database query verification",
                    "collection": "apex_test_code",
                    "priority": "medium",
                }
            )
        elif test_style == "mocking_stubbing":
            methods_step["queries"].append(
                {
                    "query": "apex test method with QueryMock verification",
                    "collection": "apex_test_code",
                    "priority": "high",
                }
            )
            methods_step["queries"].append(
                {
                    "query": "apex test method with DmlMocks verification",
                    "collection": "apex_test_code",
                    "priority": "medium",
                }
            )
        elif test_style == "query_abstraction":
            methods_step["queries"].append(
                {
                    "query": "apex test method with query abstraction verification",
                    "collection": "apex_test_code",
                    "priority": "high",
                }
            )
            methods_step["queries"].append(
                {
                    "query": "apex test verifying query method calls",
                    "collection": "apex_test_code",
                    "priority": "medium",
                }
            )
        elif test_style == "constructor_based":
            methods_step["queries"].append(
                {
                    "query": "apex test constructor logic verification",
                    "collection": "apex_test_code",
                    "priority": "high",
                }
            )
            methods_step["queries"].append(
                {
                    "query": "apex test constructor internal state assertion",
                    "collection": "apex_test_code",
                    "priority": "medium",
                }
            )

        # Edge cases and assertions
        edge_step = core_steps[3]

        # Common edge case patterns
        edge_step["queries"].append(
            {
                "query": "apex test negative test case with exception handling",
                "collection": "apex_test_code",
                "priority": "high",
            }
        )

        # Add style-specific edge case patterns
        if test_style == "basic":
            edge_step["queries"].append(
                {
                    "query": "apex test method with try-catch pattern",
                    "collection": "apex_test_code",
                    "priority": "medium",
                }
            )
        elif test_style == "mocking_stubbing":
            edge_step["queries"].append(
                {
                    "query": "apex test QueryMock.ExceptionMock error handling",
                    "collection": "apex_test_code",
                    "priority": "high",
                }
            )
            edge_step["queries"].append(
                {
                    "query": "apex test DmlMocks.Error pattern",
                    "collection": "apex_test_code",
                    "priority": "medium",
                }
            )
        elif test_style == "query_abstraction":
            edge_step["queries"].append(
                {
                    "query": "apex test query method exception handling",
                    "collection": "apex_test_code",
                    "priority": "high",
                }
            )
            edge_step["queries"].append(
                {
                    "query": "apex test stubbing exception in query method",
                    "collection": "apex_test_code",
                    "priority": "medium",
                }
            )
        elif test_style == "constructor_based":
            edge_step["queries"].append(
                {
                    "query": "apex test constructor with invalid parameter handling",
                    "collection": "apex_test_code",
                    "priority": "high",
                }
            )
            edge_step["queries"].append(
                {
                    "query": "apex test constructor exception handling",
                    "collection": "apex_test_code",
                    "priority": "medium",
                }
            )

        # Process queries into final format
        context_queries = []
        seen_queries = set()  # For deduplication

        # Process each step and its queries
        for step_info in core_steps:
            log_agent_step(
                "Test Step",
                f"Processing step: {step_info['step']} with {len(step_info['queries'])} queries",
            )

            for query_info in step_info["queries"]:
                # Create unique key for deduplication
                query_key = f"{query_info['query']}_{query_info['collection']}"

                if query_key not in seen_queries:
                    seen_queries.add(query_key)

                    # Add to context queries
                    context_queries.append(
                        {
                            "query": query_info["query"].strip(),
                            "collection": query_info["collection"],
                            "priority": query_info["priority"],
                            "step": step_info["step"],
                        }
                    )

        # Determine test approach based on detected style
        test_approach = {
            "test_style": test_style,
            "data_approach": "create" if test_style == "basic" else "mock",
            "staged_generation": complexity in ["moderate", "complex"]
            or methods_count > 2,
            "focus_methods": code_structure.get("methods", [])[
                :3
            ],  # Focus on top 3 methods
        }

        log_agent_step(
            "Test Analyzer",
            f"Final queries: {len(context_queries)} queries across {len(core_steps)} steps. Selected approach: {test_style}",
        )

        operation_type = state["analysis"].get("operation_type", "generate")
        is_modification = operation_type == "modify"

        # Route to the appropriate next agent based on operation type
        next_agent = (
            "retrieve_apex_test_context"
            if is_modification
            else "retrieve_apex_test_context"
        )

        return {
            "context_queries": context_queries,
            "query_steps": [step["step"] for step in core_steps],
            "code_analysis": code_analysis,
            "code_structure": code_structure,
            "test_approach": test_approach,
            "explicitly_needs_mocking": explicitly_needs_mocking,
            "current_agent": next_agent,
        }

    except Exception as e:
        log_agent_step("Test Analyzer", f"Error in analysis: {str(e)}")
        import traceback

        log_agent_step("Test Analyzer", traceback.format_exc())

        # Provide a fallback with basic queries
        fallback_queries = [
            {
                "query": f"apex test class structure with TestDataFactory pattern",
                "collection": "apex_test_code",
                "priority": "high",
                "step": "Test class structure",
            },
            {
                "query": f"apex test data setup and mocking pattern",
                "collection": "apex_test_code",
                "priority": "high",
                "step": "Test data setup",
            },
            {
                "query": f"apex test method implementation pattern",
                "collection": "apex_test_code",
                "priority": "high",
                "step": "Test methods",
            },
        ]

        return {
            "context_queries": fallback_queries,
            "query_steps": ["Test structure", "Test data", "Test methods"],
            "current_agent": "retrieve_apex_test_context",
            "explicitly_needs_mocking": False,
        }


def _analyze_code_structure(code: str) -> Dict:
    """Analyze the structure of Apex code to understand what needs to be tested"""
    structure = {
        "class_name": None,
        "methods": [],
        "properties": [],
        "sobject_types": set(),
        "database_operations": [],
        "external_dependencies": [],
        "complexity": "simple",  # simple, moderate, complex
    }

    # Extract class name
    # Simplified approach that focuses just on finding any class name
    class_match = re.search(
        r"(?:public|global|private)\s+(?:(?:with|without)\s+sharing\s+)?class\s+(\w+)",
        code,
    )
    if class_match:
        structure["class_name"] = class_match.group(1)

    # Extract methods
    method_matches = re.finditer(
        r"(?:public|private|protected|global)\s+(?:static\s+)?(?:(?:void|[A-Za-z0-9_<>]+)\s+)?(\w+)\s*\([^)]*\)",
        code,
    )
    structure["methods"] = [match.group(1) for match in method_matches]

    # Extract SObject types
    sobject_pattern = r"(?:List<|Map<\w+,\s*|Set<|^|\s+)(\w+__?[crs])\b"
    structure["sobject_types"] = set(re.findall(sobject_pattern, code))

    # Check for standard objects
    standard_objects = ["Account", "Contact", "Opportunity", "Lead", "Case", "User"]
    for obj in standard_objects:
        if re.search(r"\b" + obj + r"\b", code):
            structure["sobject_types"].add(obj)

    # Check for DML operations
    dml_operations = re.findall(r"\b(insert|update|delete|upsert|merge)\b", code)
    database_operations = re.findall(
        r"Database\.(insert|update|delete|upsert|merge)", code
    )
    structure["database_operations"] = dml_operations + database_operations

    # Check for external dependencies
    if re.search(r"Http(Request|Response)", code):
        structure["external_dependencies"].append("HTTP")
    if re.search(r"@future", code):
        structure["external_dependencies"].append("Future")
    if re.search(r"\bBatch\b|\bQueueable\b|\bSchedulable\b", code):
        structure["external_dependencies"].append("Async")

    # Determine complexity
    if (
        len(structure["methods"]) > 5
        or len(structure["sobject_types"]) > 3
        or structure["external_dependencies"]
        or "@TestVisible" in code
    ):
        structure["complexity"] = "complex"
    elif (
        len(structure["methods"]) > 2
        or len(structure["sobject_types"]) > 1
        or structure["database_operations"]
    ):
        structure["complexity"] = "moderate"

    return structure


def get_apex_code_for_test(state: AgentState) -> Dict:
    """Enhanced helper to extract and process code for testing"""
    try:
        # Get code from state with priority
        apex_code = (
            state.get("apex_code_for_test")
            or state.get("generated_apex_code")
            or state.get("generated_test_code")
        )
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

        # Basic class info extraction
        class_info = {}
        class_match = re.search(r"public\s+(?:with sharing\s+)?class\s+(\w+)", code_str)
        if class_match:
            class_info["name"] = class_match.group(1)

        # Method extraction
        methods = []
        method_pattern = re.compile(
            r"(?:public|private|protected|global)\s+(?:static\s+)?(?:(?:void|[A-Za-z0-9_<>]+)\s+)?(\w+)\s*\([^)]*\)",
            re.MULTILINE,
        )
        for match in method_pattern.finditer(code_str):
            methods.append(match.group(1))

        # DML operations
        dml_pattern = re.compile(r"\b(insert|update|delete|upsert|merge)\b")
        dml_operations = [match.group(0) for match in dml_pattern.finditer(code_str)]

        # Analysis results
        analysis = {
            "code": code_str,
            "class_info": class_info,
            "methods": methods,
            "dml_operations": dml_operations,
            "test_requirements": {
                "needs_mocking": bool(dml_operations) or "Http" in code_str
            },
        }

        return analysis

    except Exception as e:
        return {"code": None, "error": str(e)}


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


async def analyze_jest_test_context_needs(
    state: AgentState, config=RunnableConfig
) -> Dict:
    """Agent that analyzes what context would be helpful for Jest test generation or modification"""
    log_agent_step(
        "Jest Test Context Analyzer", "Analyzing context needs for test operation"
    )

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Analyzing Component Testing Strategy",
            "details": {
                "description": "Determining the optimal Jest testing approach for your LWC component",
                "response": "I'm examining your Lightning Web Component to identify the key functionality that needs testing, including event handlers, data operations, and user interactions. I'm also analyzing what mocking strategies would be most effective for your component's dependencies and API calls.",
            },
        },
        config=config,
    )

    lwc_code = state.get("lwc_code", {})
    jest_test_chunks = state.get("jest_test_chunks", {})
    operation_type = state["analysis"].get("operation_type", "generate")
    is_modification = operation_type == "modify"

    # Normalize code content handling for jest test generation
    def normalize_content(code_chunks):
        if not code_chunks:
            return ""
        if isinstance(code_chunks, list):
            return "\n".join(
                chunk.page_content if hasattr(chunk, "page_content") else str(chunk)
                for chunk in code_chunks
            )
        return str(code_chunks)

    # Determine appropriate content for analysis
    js_content = normalize_content(lwc_code.get("js", []))
    html_content = normalize_content(lwc_code.get("html", []))
    test_content = (
        normalize_content(jest_test_chunks.get("test", [])) if is_modification else ""
    )

    # Extract component structure for better analysis
    component_structure = extract_lwc_structure(js_content, html_content)
    state["component_structure"] = component_structure

    # Create appropriate prompt based on operation type
    if is_modification:
        prompt = f"""Analyze the following Jest test code and the user modification request to determine what existing test implementations would be most helpful as context for modifying the Jest tests.
        
        Existing Jest Test Code:
        ```javascript
        {test_content}
        ```
        
        LWC JS Code:
        ```javascript
        {js_content}
        ```
        
        LWC HTML Code:
        ```html
        {html_content}
        ```
        
        User Query:
        {state["query"]}
        
        Focus on finding examples that demonstrate:
        1. Similar test modification patterns
        2. Tests that implement the requested changes or features
        3. Mocking techniques relevant to the requested modifications
        4. Test patterns for the specific aspects mentioned in the modification request
        5. Error handling scenarios relevant to the requested changes
        """
    else:
        prompt = f"""Analyze the following LWC component code and the user query to determine what existing test implementations would be most helpful as context for generating Jest tests.
        
        LWC JS Code:
        ```javascript
        {js_content}
        ```
        
        LWC HTML Code:
        ```html
        {html_content}
        ```
        
        User Query:
        {state["query"]}
        
        Focus on finding tests that demonstrate:
        1. Similar component patterns (tables, forms, data display, etc.)
        2. Similar event handling techniques used in the component
        3. Similar Apex service calls and data operations
        4. Mocking techniques for Lightning/LWC APIs used in the component
        5. Error handling scenarios relevant to the component
        """

    messages = [
        SystemMessage(content=prompt),
        HumanMessage(content=state["query"]),
    ]

    structured_llm = llm_provider.query_llm.with_structured_output(JestTestContextAnalysis)
    response = structured_llm.invoke(messages)

    try:
        # Limit to exactly 3 queries if needed
        if len(response.queries) > 3:
            response.queries = response.queries[:3]

        # Convert to dict for state update
        context_queries = {"queries": [query.dict() for query in response.queries]}

        log_state_update("Jest Test Context Analysis", context_queries)

        # Route to the appropriate next agent based on operation type
        next_agent = "jest_test_modifier" if is_modification else "jest_test_generator"

        return {
            "context_queries": context_queries["queries"],
            "component_structure": component_structure,
            "current_agent": next_agent,
            "continuation_count": 0,
        }

    except json.JSONDecodeError as e:
        log_agent_step(
            "Jest Test Context Analyzer",
            f"Error parsing JSON: {str(e)}\nResponse was: {response.content}",
        )

        # Generate fallback queries based on component structure
        fallback_queries = {"queries": []}

        # Add query for Apex methods if any
        if component_structure.get("apex_methods"):
            apex_method = component_structure["apex_methods"][0]
            fallback_queries["queries"].append(
                {
                    "query": f"jest test mock {apex_method['controller']} salesforce",
                    "rationale": f"Testing components that use Apex controller {apex_method['controller']}",
                }
            )

        # Add query for wire services if any
        if component_structure.get("wire_services"):
            wire_service = component_structure["wire_services"][0]
            fallback_queries["queries"].append(
                {
                    "query": f"jest test {wire_service['service']} wire lwc",
                    "rationale": f"Testing components that use wire service {wire_service['service']}",
                }
            )

        # For modification, add a specific modification query
        if is_modification:
            fallback_queries["queries"].append(
                {
                    "query": "jest test update modify refactor lwc",
                    "rationale": "Test modification patterns for LWC components",
                }
            )
        else:
            # Add general event handling query if any event handlers
            if component_structure.get("event_handlers"):
                fallback_queries["queries"].append(
                    {
                        "query": "jest test lwc event handling",
                        "rationale": "Testing event handling in LWC components",
                    }
                )

        # If we don't have 3 queries yet, add general ones
        while len(fallback_queries["queries"]) < 3:
            if len(fallback_queries["queries"]) == 0:
                fallback_queries["queries"].append(
                    {
                        "query": "jest test lwc component basic",
                        "rationale": "Basic LWC component testing patterns",
                    }
                )
            elif len(fallback_queries["queries"]) == 1:
                fallback_queries["queries"].append(
                    {
                        "query": "jest mock apex salesforce",
                        "rationale": "Patterns for mocking Apex calls in Jest tests",
                    }
                )
            else:
                fallback_queries["queries"].append(
                    {
                        "query": "jest test error handling lwc",
                        "rationale": "Testing error handling in LWC components",
                    }
                )

        # Route to the appropriate next agent based on operation type
        next_agent = "jest_test_modifier" if is_modification else "jest_test_generator"

        return {
            "context_queries": fallback_queries["queries"],
            "component_structure": component_structure,
            "current_agent": next_agent,
        }


async def analyze_lwc_modification_needs(state: AgentState) -> Dict:
    """Specialized analyzer for LWC modification requests that decomposes query into focused retrieval steps"""
    log_agent_step("LWC Modification Analyzer", "Analyzing modification requirements")

    MODIFICATION_ANALYZER_PROMPT = """You are an expert Salesforce Technical Architect analyzing a Lightning Web Component modification request. Think through the required changes step by step, then create focused search queries to find relevant modification patterns.

Analysis Process:
1. First, analyze what specifically needs to change:
   - Which UI components require updates (especially transitioning to Carbon)
   - What data handling needs modification
   - Which controller methods need changes
   - What event handling requires updates
   - Any new integration points needed

2. Break down into modification steps considering:
   - Carbon Design component replacements
   - UI pattern transitions
   - Data operation changes
   - Event handler modifications
   - Controller method updates
   - Error handling adjustments

3. For each step, create specific queries that:
   - Target similar modification patterns
   - Include specific Carbon component names if replacing existing components
   - Focus on transition patterns from existing to new implementation
   - Look for relevant refactoring examples

Available collections:
- lwc_html_code: LWC HTML templates
- lwc_js_code: LWC JavaScript controllers
- apex_code: Apex controller implementations
- lwc_test_code: LWC Jest test implementations (use only if test-related)

After analysis, return exactly 3 steps in this JSON format:
{
    "steps": [
        {
            "step": "descriptive modification step name",
            "queries": [
                {
                    "query": "specific search query for this modification",
                    "collection": "collection_name",
                    "priority": "high|medium|low",
                    "rationale": "why this modification pattern is relevant"
                }
            ]
        }
    ]
}

Example approach:
For converting a modal to Carbon:
1. Think: "Need to replace current modal with c-carbon-modal, update event handling"
2. Identify: "c-carbon-modal structure, event migration, data binding changes"
3. Create queries:
   - "c-carbon-modal template conversion pattern"
   - "modal event handler migration pattern"
   - "carbon modal data binding implementation"

DO NOT include test queries unless explicitly requested.
When converting to a Carbon component, ALWAYS include specific component transition patterns in queries."""

    try:
        # Get carbon components that might be relevant
        carbon_components = identify_carbon_components(state["query"])

        # Build analysis context
        component_info = ""
        if "component_name" in state["analysis"]:
            component_info = (
                f"\nComponent to modify: {state['analysis']['component_name']}"
            )

        modification_type = state["analysis"].get("modification_type", "general")
        mod_info = f"\nModification type: {modification_type}"

        # Add existing code context if available
        code_context = ""
        if state.get("lwc_code"):
            # Add JS code
            if js_code := state["lwc_code"].get("js"):
                code_context += "\nExisting JS Code:\n"
                for chunk in js_code:
                    code_context += chunk.page_content + "\n"

            # Add HTML code
            if html_code := state["lwc_code"].get("html"):
                code_context += "\nExisting HTML Code:\n"
                for chunk in html_code:
                    code_context += chunk.page_content + "\n"

            # Add Apex dependencies
            if apex_deps := state["lwc_code"].get("apex_dependencies"):
                code_context += "\nApex Dependencies:\n"
                for chunk in apex_deps:
                    code_context += chunk.page_content + "\n"

        query_context = f"""Analyze this LWC modification request:
        Query: {state["query"]}
        {component_info}{mod_info}

        Code Context:
        {code_context}

        Identified Carbon Components: {', '.join(carbon_components) if carbon_components else 'None identified'}

        Consider what implementation patterns would be most helpful for this modification."""

        # Generate decomposed queries
        messages = [
            SystemMessage(content=MODIFICATION_ANALYZER_PROMPT),
            HumanMessage(content=query_context),
        ]

        response = llm_provider.query_llm.invoke(messages)

        # Parse response
        content = response.content.strip()
        json_str = content[content.find("{") : content.rfind("}") + 1]
        analysis_steps = json.loads(json_str)

        # Validate and process steps
        if not isinstance(analysis_steps, dict) or "steps" not in analysis_steps:
            raise ValueError("Response missing required 'steps' field")

        # Process queries with deduplication
        final_queries = []
        seen_queries = set()

        for step in analysis_steps["steps"]:
            for query_info in step["queries"]:
                # Skip if missing required fields
                if not all(k in query_info for k in ["query", "collection"]):
                    continue

                # Create unique key for deduplication
                query_key = f"{query_info['query']}_{query_info['collection']}"

                if query_key not in seen_queries:
                    seen_queries.add(query_key)

                    # Add component type prefix
                    query = query_info["query"]
                    if query_info["collection"].startswith("apex"):
                        query = f"apex {query}"
                    elif query_info["collection"].startswith("lwc"):
                        query = f"lwc {query}"
                    query_info["query"] = query

                    final_queries.append(
                        {
                            "query": query,
                            "collection": query_info["collection"],
                            "priority": query_info.get("priority", "medium"),
                            "step": step["step"],
                        }
                    )

        # Sort queries by priority
        priority_map = {"high": 3, "medium": 2, "low": 1}
        final_queries.sort(
            key=lambda x: priority_map.get(x.get("priority", "medium"), 0), reverse=True
        )

        # Log analysis results
        log_state_update(
            "LWC Modification Analysis",
            {
                "identified_carbon_components": carbon_components,
                "query_steps": [step["step"] for step in analysis_steps["steps"]],
                "final_queries": final_queries,
            },
        )

        return {
            "context_queries": final_queries,
            "query_steps": [step["step"] for step in analysis_steps["steps"]],
            "current_agent": "lwc_context_retriever",
        }

    except Exception as e:
        log_agent_step("LWC Modification Analyzer", f"Error in analysis: {str(e)}")
        return {
            "context_queries": [],
            "current_agent": "error_handler",
            "error_state": {
                "message": str(e),
                "location": "analyze_lwc_modification_needs",
            },
        }


async def explain_code(state: AgentState, config=RunnableConfig) -> Dict:
    """Enhanced code explainer that handles both Apex and LWC contexts with Carbon Design System awareness"""
    is_continuation = bool(state.get("continuation_context"))
    original_query = state.get("original_query") or state.get(
        "query", state["original_query"]
    )
    analysis = state["analysis"]

    log_agent_step(
        "Code Explainer",
        f"{'Continuing explanation' if is_continuation else 'Generating focused answer'} for {'LWC' if analysis['is_lwc'] else 'apex'} component query",
    )

    # Dispatch progress event
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Analyzing Code Structure",
            "details": {
                "description": f"Analyzing {'LWC' if analysis['is_lwc'] else 'Apex'} code structure and patterns",
                "response": f"Preparing comprehensive explanation of the {'component' if analysis['is_lwc'] else 'class'}",
            },
        },
        config=config,
    )

    try:
        # Initialize context manager
        context_manager = ContextManager(
            avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
        )

        # Get all chunks from state
        chunks = state.get("retrieved_chunks", {})

        # Process chunks based on type
        context_sections = []

        if analysis["is_lwc"]:
            # Process LWC chunks with Carbon awareness
            primary_chunks = chunks.get("primary_chunks", {})

            # Process primary chunks
            if primary_chunks:
                # Process JS chunks
                if primary_chunks.get("js"):
                    js_context = await _process_lwc_chunks({"js": primary_chunks["js"]})
                    context_sections.append(f"JavaScript Controller:\n{js_context}")

                # Process HTML chunks
                if primary_chunks.get("html"):
                    html_context = await _process_lwc_chunks(
                        {"html": primary_chunks["html"]}
                    )
                    context_sections.append(f"HTML Template:\n{html_context}")

                # Process Apex dependencies
                if primary_chunks.get("apex_dependencies"):
                    apex_context = await _process_apex_chunks(
                        primary_chunks["apex_dependencies"]
                    )
                    context_sections.append(f"Apex Dependencies:\n{apex_context}")

            # Process Carbon pattern examples if available
            if chunks.get("carbon_patterns"):
                carbon_context = await _process_lwc_chunks(
                    {"html": chunks["carbon_patterns"]}
                )
                context_sections.append(f"Carbon Design Patterns:\n{carbon_context}")

        else:
            # Process Apex chunks
            if chunks.get("primary_chunks"):
                primary_context = await _process_apex_chunks(chunks["primary_chunks"])
                context_sections.append(f"Primary Implementation:\n{primary_context}")

            # Process main class chunks for test classes
            if chunks.get("main_class_chunks"):
                main_class_context = await _process_apex_chunks(
                    chunks["main_class_chunks"]
                )
                context_sections.append(
                    f"Main Class Implementation:\n{main_class_context}"
                )

        # Process related chunks from other collections
        for collection, related_chunks in chunks.get("related_chunks", {}).items():
            if related_chunks:
                if collection.startswith("lwc"):
                    processed_content = await _process_lwc_chunks(
                        {"chunks": related_chunks}
                    )
                else:
                    processed_content = await _process_apex_chunks(related_chunks)
                context_sections.append(
                    f"Additional {collection} Context:\n{processed_content}"
                )

        # Get conversation context
        conversation_context = _get_conversation_context(state)

        implementation_guide = await generate_comprehensive_prompt(
            state, chunks, conversation_context, config, context_sections
        )

        # Build the complete query context
        query_context = f"""Code Context:
{chr(10).join(context_sections)}

User Query: {original_query}

Chat History:
{conversation_context}

Implementation Guide:
{implementation_guide}"""

        # Select appropriate prompt based on code type
        system_prompt = (
            QUERY_FOCUSED_LWC_PROMPT
            if analysis["is_lwc"]
            else QUERY_FOCUSED_APEX_PROMPT
        )

        # Format the prompt - add Carbon context if relevant
        if analysis["is_lwc"] and chunks.get("carbon_patterns"):
            formatted_prompt = f"""System: {system_prompt}

Note: The provided context includes Carbon Design System patterns. When relevant, reference these patterns 
and explain how they can be applied to the component implementation.

IMPLEMENTATION GUIDE ANALYSIS:
- Carefully review the implementation guide to understand the overall approach and architectural patterns
- Use the implementation guide to inform your design decisions and code structure
- Follow the suggested patterns and methodologies outlined in the implementation guide
- Ensure your code aligns with the best practices and standards set forth in the guide

Question: {query_context}

Answer:"""
        else:
            formatted_prompt = f"""System: {system_prompt}

Question: {query_context}

Answer:"""

        # Generate explanation
        messages = [HumanMessage(content=formatted_prompt)]
        response = await llm_provider.stream_llm.ainvoke(messages, config=config)

        # Handle continuation content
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
        serializable_metrics = {
            k: float(v) if isinstance(v, (np.float32, np.float64)) else v
            for k, v in metrics.items()
        }

        return {
            "messages": final_content,
            "current_agent": "end",
            "processing_metrics": serializable_metrics,
        }

    except Exception as e:
        log_agent_step("Code Explainer", f"Error in explanation process: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error generating explanation: {str(e)}",
                "location": "explainer",
            },
        }


def _get_conversation_context(state: Dict) -> str:
    """Extract relevant conversation context"""
    if not state.get("messages"):
        return ""

    conversation = []
    for msg in state["messages"][-4:]:  # Last 2 exchanges
        if hasattr(msg, "content"):
            role = "human" if isinstance(msg, HumanMessage) else "assistant"
            conversation.append(f"{role}: {msg.content}")
        elif isinstance(msg, dict) and "role" in msg and "content" in msg:
            conversation.append(f"{msg['role']}: {msg['content']}")

    return (
        "\nPrevious Conversation:\n" + "\n".join(conversation) if conversation else ""
    )


async def _process_lwc_chunks(chunks: Dict) -> str:
    """Process LWC code chunks"""
    sections = {
        "JavaScript": chunks.get("js", []),
        "HTML": chunks.get("html", []),
        "Apex Dependencies": chunks.get("apex_dependencies", []),
    }

    processed_sections = []
    for name, chunk_list in sections.items():
        if chunk_list:
            content = "\n".join(chunk.page_content for chunk in chunk_list)
            processed = await context_manager.process_large_context(content)
            processed_sections.append(f"{name}:\n{processed}")

    return "\n\n".join(processed_sections)


async def _process_apex_chunks(chunks: List) -> str:
    """Process Apex code chunks"""
    return await context_manager.process_large_context(
        "\n\n".join(
            f"Chunk {i+1}:\n{chunk.page_content}" for i, chunk in enumerate(chunks)
        )
    )


# Apex Code Modification
async def analyze_modification_needs(
    state: AgentState,
) -> Command[Literal["modification_retriever"]]:
    """Enhanced context analyzer specifically for Apex code modifications"""
    log_agent_step(
        "Modification Context Analyzer", "Analyzing modification requirements"
    )

    MODIFICATION_ANALYZER_PROMPT = """You are an expert Salesforce Technical Architect analyzing an Apex code modification request. Think through the modification approach step by step, then create focused search queries to find relevant patterns.

Analysis Process:
1. First, analyze what specifically needs to change:
   - Which methods/functionality require updates
   - What data model changes are needed
   - What integration points need modification
   - What error handling needs adjustment
   - Any new requirements to add

2. Break down into modification steps considering:
   - Required code pattern changes
   - Data operation modifications
   - Integration updates
   - Error handling adjustments
   - New functionality additions

3. For each step, create specific queries that:
   - Target similar modification patterns
   - Include specific class/method names if known
   - Focus on relevant implementation patterns
   - Look for reusable utilities

Available collections:
- apex_code: Main Apex implementation code
- apex_test_code: Apex test implementations (use only if test-related)

After analysis, return exactly 3 steps in this JSON format:
{
    "steps": [
        {
            "step": "descriptive modification step name",
            "queries": [
                {
                    "query": "specific search query for this modification",
                    "collection": "collection_name",
                    "priority": "high|medium|low",
                    "rationale": "why this modification pattern is relevant"
                }
            ]
        }
    ]
}

IMPORTANT:
- Focus queries on finding similar modification patterns
- Include specific component names when available
- Look for patterns that match the required changes
- Consider both the existing code and new requirements"""

    try:
        # Get existing code for context
        code_to_modify = state.get("apex_code_for_test") or state.get(
            "generated_apex_code"
        )
        if not code_to_modify:

            return Command(
                update={"error_state": {"message": "No existing code found to modify"}},
                goto="error_handler",
            )

        # Build analysis context
        code_info = ""
        if isinstance(code_to_modify, list):
            code_info = "\n".join(doc.page_content for doc in code_to_modify)
        else:
            code_info = str(code_to_modify)

        query_context = f"""Analyze this Apex modification request:
Query: {state['query']}

Existing Code to Modify:
{code_info}

Consider what implementation patterns would be most helpful for these modifications."""

        # Generate decomposed queries
        messages = [
            SystemMessage(content=MODIFICATION_ANALYZER_PROMPT),
            HumanMessage(content=query_context),
        ]

        response = llm_provider.query_llm.invoke(messages)

        try:
            # Parse response
            content = response.content.strip()
            json_str = content[content.find("{") : content.rfind("}") + 1]
            analysis_steps = json.loads(json_str)

            # Validate structure
            if not isinstance(analysis_steps, dict) or "steps" not in analysis_steps:
                raise ValueError("Response missing required 'steps' field")

            # Process and validate steps
            final_queries = []
            seen_queries = set()

            for step in analysis_steps["steps"]:
                for query_info in step["queries"]:
                    # Skip if missing required fields
                    if not all(k in query_info for k in ["query", "collection"]):
                        continue

                    # Create unique key for deduplication
                    query_key = f"{query_info['query']}_{query_info['collection']}"

                    if query_key not in seen_queries:
                        seen_queries.add(query_key)

                        # Add component type prefix
                        query = query_info["query"]
                        if query_info["collection"].startswith("apex"):
                            query = f"apex {query}"
                        query_info["query"] = query

                        final_queries.append(
                            {
                                "query": query,
                                "collection": query_info["collection"],
                                "priority": query_info.get("priority", "medium"),
                                "step": step["step"],
                            }
                        )

            # Sort queries by priority
            priority_map = {"high": 3, "medium": 2, "low": 1}
            final_queries.sort(
                key=lambda x: priority_map.get(x.get("priority", "medium"), 0),
                reverse=True,
            )

            return Command(
                update={
                    "context_queries": final_queries,
                    "query_steps": [step["step"] for step in analysis_steps["steps"]],
                },
                goto="modification_retriever",
            )

        except json.JSONDecodeError as e:
            # Provide fallback queries
            fallback_queries = [
                {
                    "query": f"apex modification pattern {state['query']}",
                    "collection": "apex_code",
                    "priority": "high",
                    "step": "Main modification",
                }
            ]

            return Command(
                update={"context_queries": fallback_queries},
                goto="modification_retriever",
            )

    except Exception as e:
        log_agent_step("Modification Context Analyzer", f"Error in analysis: {str(e)}")
        return Command(
            update={
                "error_state": {
                    "message": f"Error retrieving modification patterns: {str(e)}",
                    "location": "retrieve_modification_context",
                },
            },
            goto="error_handler",
        )
