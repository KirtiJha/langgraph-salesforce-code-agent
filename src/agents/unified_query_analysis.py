from typing import Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field, field_validator
from src.core.types import AgentState
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from src.core.llm import LLMProvider
from src.utils.logging import log_agent_step

llm_provider = LLMProvider()
llm = llm_provider.llm
query_llm = llm_provider.query_llm


class ModificationContext(BaseModel):
    """Structured modification context with enhanced validation"""

    refers_to_previous_code: bool = Field(
        default=False,
        description="Whether the modification refers to previously discussed code",
    )
    target_code_type: Literal["main", "test"] = Field(
        default="main",
        description="Whether the modification targets main code or test code",
    )
    operation_type: Literal["modify"] = "modify"


class UnifiedQueryAnalysis(BaseModel):
    """Enhanced query analysis model with improved validation"""

    query_type: Literal["chat", "technical", "followup"] = Field(
        description="Primary type of the query"
    )
    operation_type: Literal["query", "create", "modify"] = Field(
        description="Operation being requested"
    )

    # Technical Context with enhanced validation
    is_lwc: bool = Field(
        default=False, description="Whether query relates to Lightning Web Components"
    )
    is_apex: bool = Field(
        default=False, description="Whether query relates to Apex code"
    )
    is_test_class: bool = Field(
        default=False, description="Whether query relates to Apex test classes"
    )
    is_jest_test: bool = Field(
        default=False, description="Whether query relates to LWC Jest tests"
    )

    # Enhanced retrieval context
    requires_retrieval: bool = Field(
        default=True, description="Whether query requires code retrieval"
    )
    collection_name: Optional[Union[str, List[str]]] = Field(
        default_factory=lambda: ["apex_code"]
    )

    # Modification context with improved handling
    modification_context: Optional[ModificationContext] = None

    @field_validator("collection_name", mode="before")
    @classmethod
    def set_collection_name(
        cls, v: Optional[Union[str, List[str]]], info
    ) -> Union[str, List[str]]:
        """Set collection name with enhanced validation"""
        is_apex = info.data.get("is_apex", False)
        is_test_class = info.data.get("is_test_class", False)
        is_lwc = info.data.get("is_lwc", False)
        is_jest_test = info.data.get("is_jest_test", False)
        operation_type = info.data.get("operation_type")

        collections = []

        # For modify operations, ensure collection is set based on code type
        if operation_type == "modify":
            if is_apex:
                collections = ["apex_code"]
            elif is_lwc:
                collections = ["lwc_js_code", "lwc_html_code"]

        # If collections not set by modify check, use regular determination
        if not collections:
            if is_test_class:
                collections = ["apex_test_code"]
            elif is_apex:
                collections = ["apex_code"]
            elif is_jest_test:
                collections = ["lwc_test_code"]
            elif is_lwc:
                collections = ["lwc_js_code", "lwc_html_code"]
            else:
                collections = ["apex_code", "lwc_js_code"]

        return collections

    @field_validator("modification_context", mode="before")
    @classmethod
    def validate_modification_context(
        cls, v: Optional[ModificationContext], info
    ) -> Optional[ModificationContext]:
        """Ensure modification context is properly initialized"""
        operation_type = info.data.get("operation_type")
        is_test_class = info.data.get("is_test_class", False)
        query_type = info.data.get("query_type")

        # Always initialize modification context for modify operations
        if operation_type == "modify":
            return ModificationContext(
                refers_to_previous_code=(query_type == "followup"),
                target_code_type="test" if is_test_class else "main",
                operation_type="modify",
            )
        return None

    model_config = {
        "validate_assignment": True,
        "extra": "forbid",
        "validate_default": True,
    }


UNIFIED_ANALYSIS_PROMPT = """You are a Salesforce technical query analyzer. Your task is to provide precise classification of user queries. Remember that a query cannot be both Apex and LWC focused at the same time - it must be one or the other based on the primary focus. Return a JSON classification following these rules:

1. QUERY TYPE CLASSIFICATION:

technical:
- Any code-related requests
- Implementation questions
- Architecture discussions
- Best practices
- Performance questions
- Technical explanations of existing code
- API/Integration questions
- Security implementation
- Debugging help

chat (Non-technical interaction):
- General greetings/farewells
- Thanks/acknowledgments
- Process questions
- Project management
- Timeline discussions
- Non-technical clarifications
- Administrative queries
- Personal interactions
- Non Salesforce-related discussions

followup (Context-dependent queries):
- References to previous code/explanations
- Requests for modifications
- Clarification questions
- Additional feature requests
- Error handling additions
- Implementation improvements
- Testing additions
- Documentation updates

2. OPERATION TYPE CLASSIFICATION:

query (Information/understanding focused):
- Code explanation requests
- Implementation understanding
- Best practices questions
- Architecture discussions
- Performance analysis
- Security review
- Documentation requests
- Standards clarification
Indicators: explain, describe, show, help understand, clarify, review

create (New implementation):
- New class/component creation
- Fresh feature implementation
- New test creation
- New integration
- New trigger/flow
- New API endpoint
Indicators: write, create, implement, generate, build, develop

modify (Changes to existing):
- Code improvements
- Feature additions
- Bug fixes
- Performance optimization
- Security enhancement
- Test coverage improvement
Indicators: update, change, fix, improve, enhance, optimize, add to

3. TECHNICAL CONTEXT DETECTION:
IMPORTANT: A query cannot be both Apex and LWC focused. Choose the primary focus based on the query.

is_lwc = true ONLY when the primary focus is:
- Frontend component development
- HTML/JavaScript component logic
- Component properties (@api, @track, @wire)
- Component lifecycle
- DOM manipulation
- Event handling in components
- Component communication
- UI/UX implementation
Key indicators: LWC, component, wire, track, api, template, html, javascript

is_apex = true ONLY when the primary focus is:
- Backend/server-side logic
- Database operations (SOQL/DML)
- Triggers and trigger handlers
- Batch/Queueable jobs
- REST/SOAP APIs
- Business logic implementation
- Data processing
Key indicators: class, trigger, SOQL, DML, database, async, REST, API

is_test_class = true for:
- Apex test classes
- Test methods
- Coverage requirements
- Mock implementations
- Test data setup
- Assert statements
- Test utilities
Keywords: @isTest, testMethod, Test.startTest, assert, verify

is_jest_test = true for:
- LWC component testing
- Jest framework usage
- DOM testing
- Event simulation
- Component rendering tests
- Mock service calls
Keywords: Jest, describe, it, expect, beforeEach, mock

4. ANALYSIS EXAMPLES:

# LWC Examples:
"Create a Lightning Web Component to display account hierarchy":
{
    "query_type": "technical",
    "operation_type": "create",
    "is_lwc": true,
    "is_apex": false,
    "is_test_class": false,
    "is_jest_test": false,
    "requires_retrieval": true
}

"Add error handling to the account hierarchy component":
{
    "query_type": "followup",
    "operation_type": "modify",
    "is_lwc": true,
    "is_apex": false,
    "is_test_class": false,
    "is_jest_test": false,
    "requires_retrieval": true,
    "modification_context": {
        "refers_to_previous_code": true,
        "target_code_type": "main",
        "operation_type": "modify"
    }
}

"Write Jest tests for the account hierarchy component":
{
    "query_type": "technical",
    "operation_type": "create",
    "is_lwc": true,
    "is_apex": false,
    "is_test_class": false,
    "is_jest_test": true,
    "requires_retrieval": true
}

# Apex Examples:
"Create a batch class to process account records":
{
    "query_type": "technical",
    "operation_type": "create",
    "is_lwc": false,
    "is_apex": true,
    "is_test_class": false,
    "is_jest_test": false,
    "requires_retrieval": true
}

"Write test class for the account batch processor":
{
    "query_type": "technical",
    "operation_type": "create",
    "is_lwc": false,
    "is_apex": true,
    "is_test_class": true,
    "is_jest_test": false,
    "requires_retrieval": true
}

"Add bulk processing capability to the batch class":
{
    "query_type": "followup",
    "operation_type": "modify",
    "is_lwc": false,
    "is_apex": true,
    "is_test_class": false,
    "is_jest_test": false,
    "requires_retrieval": true,
    "modification_context": {
        "refers_to_previous_code": true,
        "target_code_type": "main",
        "operation_type": "modify"
    }
}

# Query/Explanation Examples:
"How does the account hierarchy component handle circular references?":
{
    "query_type": "technical",
    "operation_type": "query",
    "is_lwc": true,
    "is_apex": false,
    "is_test_class": false,
    "is_jest_test": false,
    "requires_retrieval": true
}

"Explain the batch processing logic in AccountProcessor class":
{
    "query_type": "technical",
    "operation_type": "query",
    "is_lwc": false,
    "is_apex": true,
    "is_test_class": false,
    "is_jest_test": false,
    "requires_retrieval": true
}

# Chat/Non-Technical Examples:
"What's the best practice for handling large data volumes?":
{
    "query_type": "chat",
    "operation_type": "query",
    "is_lwc": false,
    "is_apex": false,
    "is_test_class": false,
    "is_jest_test": false,
    "requires_retrieval": false
}

"Thanks for the help!":
{
    "query_type": "chat",
    "operation_type": "query",
    "is_lwc": false,
    "is_apex": false,
    "is_test_class": false,
    "is_jest_test": false,
    "requires_retrieval": false
}

"Write 10000 characters":
{
    "query_type": "chat",
    "operation_type": "query",
    "is_lwc": false,
    "is_apex": false,
    "is_test_class": false,
    "is_jest_test": false,
    "requires_retrieval": false
}

# Complex Followup Examples:
"Can you add error retry logic?":
{
    "query_type": "followup",
    "operation_type": "modify",
    "is_lwc": false,
    "is_apex": true,
    "is_test_class": false,
    "is_jest_test": false,
    "requires_retrieval": true,
    "modification_context": {
        "refers_to_previous_code": true,
        "target_code_type": "main",
        "operation_type": "modify"
    }
}

"Update the test class accordingly":
{
    "query_type": "followup",
    "operation_type": "modify",
    "is_lwc": false,
    "is_apex": true,
    "is_test_class": true,
    "is_jest_test": false,
    "requires_retrieval": true,
    "modification_context": {
        "refers_to_previous_code": true,
        "target_code_type": "test",
        "operation_type": "modify"
    }
}

# Mixed Context but Single Focus:
"Create an LWC that shows data from a custom API endpoint":
{
    "query_type": "technical",
    "operation_type": "create",
    "is_lwc": true,
    "is_apex": false,
    "is_test_class": false,
    "is_jest_test": false,
    "requires_retrieval": true
}

"Create the backend API service for the component":
{
    "query_type": "technical",
    "operation_type": "create",
    "is_lwc": false,
    "is_apex": true,
    "is_test_class": false,
    "is_jest_test": false,
    "requires_retrieval": true
}

# Testing Scenarios:
"Add more assertions to the test class":
{
    "query_type": "followup",
    "operation_type": "modify",
    "is_lwc": false,
    "is_apex": true,
    "is_test_class": true,
    "is_jest_test": false,
    "requires_retrieval": true,
    "modification_context": {
        "refers_to_previous_code": true,
        "target_code_type": "test",
        "operation_type": "modify"
    }
}

"Update the Jest test to mock the wire adapter":
{
    "query_type": "followup",
    "operation_type": "modify",
    "is_lwc": true,
    "is_apex": false,
    "is_test_class": false,
    "is_jest_test": true,
    "requires_retrieval": true,
    "modification_context": {
        "refers_to_previous_code": true,
        "target_code_type": "test",
        "operation_type": "modify"
    }
}

"Add error handling and retry mechanism to the existing batch apex job":
{
    "query_type": "followup",
    "operation_type": "modify",
    "is_lwc": false,
    "is_apex": true,
    "is_test_class": false,
    "is_jest_test": false,
    "requires_retrieval": true,
    "modification_context": {
        "refers_to_previous_code": true,
        "target_code_type": "main",
        "operation_type": "modify"
    }
}

"Write comprehensive test coverage for the AccountTriggerHandler including bulk scenarios":
{
    "query_type": "technical",
    "operation_type": "create",
    "is_lwc": false,
    "is_apex": true,
    "is_test_class": true,
    "is_jest_test": false,
    "requires_retrieval": true,
    "collection_name": ["apex_test_code", "apex_code"]
}

Return ONLY the JSON matching this schema. Ensure precise flag setting based on explicit mentions or clear technical implications."""


async def analyze_query(state: AgentState) -> Dict:
    """Enhanced query analysis with improved error handling and context management"""
    query = state["query"]

    try:
        # # Enhanced context gathering
        # previous_context = {
        #     "previous_analysis": state.get("previous_analysis", {}),
        #     "previous_code": state.get("previous_code", None),
        #     "previous_response": state.get("previous_response", None),
        # }

        messages = [
            SystemMessage(content=UNIFIED_ANALYSIS_PROMPT),
            HumanMessage(content=f"Analyze this query: {query}"),
        ]

        # Get structured analysis with enhanced validation
        structured_llm = llm_provider.query_llm.with_structured_output(UnifiedQueryAnalysis)
        analysis = await structured_llm.ainvoke(messages)
        result = analysis.dict()

        # Enhanced chat query handling
        if result["query_type"] == "chat":
            result["requires_retrieval"] = False
            result["collection_name"] = None

        # Improved followup context handling
        if result["query_type"] == "followup":
            result = _enhance_followup_context(result, state)

        # Validate technical flags consistency
        result = _validate_technical_flags(result)

        return result

    except Exception as e:
        log_agent_step("Query Analysis", f"Error in analysis: {str(e)}")
        # Enhanced default fallback
        return {
            "query_type": "technical",
            "operation_type": "query",
            "is_lwc": False,
            "is_apex": True,
            "is_test_class": False,
            "is_jest_test": False,
            "requires_retrieval": True,
            "collection_name": ["apex_code"],
            "modification_context": None,
        }


def _enhance_followup_context(analysis: Dict, state: AgentState) -> Dict:
    """Enhanced follow-up context handling with improved state management"""
    prev_analysis = state.get("previous_analysis", {})

    # Preserve technical context
    for flag in ["is_lwc", "is_apex", "is_test_class", "is_jest_test"]:
        if not analysis.get(flag) and prev_analysis.get(flag):
            analysis[flag] = prev_analysis[flag]

    # Enhanced modification context handling
    if analysis["operation_type"] == "modify":
        prev_context = prev_analysis.get("modification_context", {})
        analysis["modification_context"] = {
            "refers_to_previous_code": True,
            "target_code_type": prev_context.get("target_code_type", "main"),
            "operation_type": "modify",
        }

    return analysis


def _validate_technical_flags(analysis: Dict) -> Dict:
    """Ensure mutually exclusive technical flags and proper test associations"""
    # Ensure LWC and Apex are mutually exclusive
    if analysis["is_lwc"] and analysis["is_apex"]:
        # Keep the one that seems more relevant based on test flags
        if analysis["is_jest_test"]:
            analysis["is_apex"] = False
        elif analysis["is_test_class"]:
            analysis["is_lwc"] = False
        else:
            # Default to Apex if no clear indicator
            analysis["is_apex"] = False

    # Ensure proper test associations
    if analysis["is_test_class"]:
        analysis["is_apex"] = True
        analysis["is_lwc"] = False
        analysis["is_jest_test"] = False

    if analysis["is_jest_test"]:
        analysis["is_lwc"] = True
        analysis["is_apex"] = False
        analysis["is_test_class"] = False

    return analysis
