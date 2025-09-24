"""
Salesforce RAG Requirement Analyzer (Optimized Version)
==============================================
This system analyzes user requirements, retrieves relevant code from Milvus vector collections,
and produces executable tasks for Salesforce development.

The system follows a ReACT (Reasoning and Acting) pattern with these core components:
1. Requirement Parser - Extracts key information from user requirements
2. Context Evaluator - Assesses if current information is sufficient
3. Retrieval Planner - Decides which collections to query and how
4. Task Generator - Creates developer-friendly task descriptions
"""

import os
import json
import numpy as np
import types
from typing import List, Dict, Any, Optional, Tuple, Literal, Set
from dataclasses import dataclass, field
from enum import Enum
import re
import asyncio
import time
from pydantic import BaseModel, Field

from src.core.llm import LLMProvider
from src.retrievers.milvus_manager import MilvusConnectionManager
from src.retrievers.factory import CodeRetrieverFactory
from src.config.settings import settings
from src.utils.code_utils import process_document_metadata
from src.utils.logging import log_agent_step


# Let's avoid initializing FlashrankRerank here since it's already handled in the CodeRetrieverFactory
# The factory already initializes any components it needs

# Initialize providers - using existing instances if possible
llm_provider = LLMProvider()
milvus_manager = MilvusConnectionManager()
# Create a reusable factory instance to avoid multiple FlashrankRerank initializations
code_retriever_factory = CodeRetrieverFactory()


# ===============================
# Data Models
# ===============================

COLLECTION_TYPES = [
    "apex_code",
    "apex_test_code",
    "lwc_html_code",
    "lwc_js_code",
    "lwc_test_code",
]

# Define collection descriptions for LLM context
COLLECTION_DESCRIPTIONS = {
    "apex_code": "Contains Salesforce Apex classes, which handle server-side logic and database operations.",
    "apex_test_code": "Contains Apex test classes used for testing Apex class implementations.",
    "lwc_html_code": "Contains HTML templates for Lightning Web Components (LWC) which define UI structure.",
    "lwc_js_code": "Contains JavaScript controllers for Lightning Web Components (LWC) which implement client-side logic.",
    "lwc_test_code": "Contains Jest test files for testing Lightning Web Components (LWC) implementations.",
}


# Pydantic models for structured LLM outputs
class InitialQuerySuggestion(BaseModel):
    """Suggested query for retrieving initial context"""

    collection_type: Literal[
        "apex_code", "apex_test_code", "lwc_html_code", "lwc_js_code", "lwc_test_code"
    ] = Field(
        description="The collection to query from available options: apex_code, apex_test_code, lwc_html_code, lwc_js_code, lwc_test_code"
    )
    query: str = Field(description="The search query to send to the vector database")


class RequirementAnalysisResult(BaseModel):
    """Structured output for requirement analysis"""

    requirement_summary: str = Field(description="A concise summary of the requirement")
    key_components: List[str] = Field(
        description="List of key components or features needed"
    )
    potential_code_areas: List[str] = Field(
        description="List of Salesforce code areas likely involved"
    )
    information_needs: List[str] = Field(
        description="List of specific information needed to define tasks"
    )
    initial_queries: List[InitialQuerySuggestion] = Field(
        description="Suggested queries for each collection type"
    )


class RetrievalSuggestion(BaseModel):
    """Suggested retrieval action"""

    collection: Literal[
        "apex_code", "apex_test_code", "lwc_html_code", "lwc_js_code", "lwc_test_code"
    ] = Field(
        description="The collection to query from available options: apex_code, apex_test_code, lwc_html_code, lwc_js_code, lwc_test_code"
    )
    query: str = Field(
        description="The search query to send to the vector database - be specific and detailed"
    )
    query_intent: str = Field(
        description="Describe what information this query is looking for to track purpose across iterations"
    )
    filters: Optional[Dict[str, Any]] = Field(
        None, description="Optional filters to apply to the search"
    )
    top_k: int = Field(5, description="Number of results to return (default is 5)")


class ContextSufficiencyLevel(Enum):
    """Graduated context sufficiency levels"""
    INSUFFICIENT = "insufficient"
    SUFFICIENT_FOR_BASIC_TASKS = "sufficient_for_basic_tasks"
    SUFFICIENT_FOR_COMPLETE_TASKS = "sufficient_for_complete_tasks"
    DIMINISHING_RETURNS = "diminishing_returns"


class InformationGapPriority(Enum):
    """Priority levels for missing information"""
    CRITICAL = "critical"  # Blocks core task creation
    IMPORTANT = "important"  # Affects task quality and completeness
    OPTIONAL = "optional"  # Nice-to-have for optimal implementation


class InformationGap(BaseModel):
    """Structured representation of missing information"""
    description: str = Field(description="Description of the missing information")
    priority: InformationGapPriority = Field(description="Priority level of this gap")
    category: str = Field(description="Category of missing information (Apex, LWC, etc.)")
    impact: str = Field(description="How this gap affects implementation")


class RetrievalQualityMetrics(BaseModel):
    """Metrics for assessing retrieval quality"""
    relevance_score: float = Field(description="Average relevance score of retrieved items")
    coverage_score: float = Field(description="How well requirements are covered")
    diversity_score: float = Field(description="Diversity of code patterns retrieved")
    total_items: int = Field(description="Total items retrieved")


class ContextEvaluation(BaseModel):
    """Enhanced evaluation of current context and next steps"""

    sufficiency_level: ContextSufficiencyLevel = Field(
        description="Graduated assessment of context sufficiency"
    )
    information_gaps: List[InformationGap] = Field(
        description="Prioritized list of information gaps"
    )
    next_retrievals: List[RetrievalSuggestion] = Field(
        description="Suggested next retrievals for critical/important gaps only"
    )
    quality_metrics: RetrievalQualityMetrics = Field(
        description="Quality assessment of current retrieved context"
    )
    requirement_coverage: Dict[str, float] = Field(
        description="Coverage score for different requirement aspects"
    )
    reasoning: str = Field(description="Detailed reasoning for the evaluation")
    
    # Backward compatibility
    @property
    def is_sufficient(self) -> bool:
        """Backward compatibility property"""
        return self.sufficiency_level in [
            ContextSufficiencyLevel.SUFFICIENT_FOR_BASIC_TASKS,
            ContextSufficiencyLevel.SUFFICIENT_FOR_COMPLETE_TASKS,
            ContextSufficiencyLevel.DIMINISHING_RETURNS
        ]
    
    @property 
    def missing_information(self) -> List[str]:
        """Backward compatibility property"""
        return [gap.description for gap in self.information_gaps]


class TaskGenerationItem(BaseModel):
    """A task for developers to implement"""

    task_id: int = Field(description="Unique identifier for this task")
    title: str = Field(description="Short descriptive title for the task")
    description: str = Field(
        description="Detailed description of what needs to be done"
    )
    affected_files: List[str] = Field(
        description="List of files that need to be modified"
    )
    implementation_details: str = Field(
        description="Implementation approach and considerations"
    )
    references: List[str] = Field(
        description="References to related documentation or code"
    )
    estimated_complexity: Literal["Low", "Medium", "High"] = Field(
        description="Estimated complexity level"
    )


class TaskGenerationList(BaseModel):
    """List of tasks for developers to implement"""

    tasks: List[TaskGenerationItem] = Field(
        description="List of developer tasks to implement the requirement"
    )


class FinalAnalysisResult(BaseModel):
    """Final analysis output"""

    requirement_summary: str = Field(description="A concise summary of the requirement")
    key_components: List[str] = Field(description="List of key features or components")
    missing_information: List[str] = Field(
        description="Information we still don't have"
    )
    assumptions: List[str] = Field(description="Assumptions made in the analysis")


# Models for optimized RAG-based task generation
class RagTaskOutline(BaseModel):
    """Task outline for RAG-based code assistant"""

    task_id: int = Field(description="Unique identifier for this task")
    title: str = Field(description="Short descriptive title for the task")
    category: Literal[
        "Apex Development",
        "Apex Testing",
        "LWC Development",
        "LWC Testing",
        "Configuration",
        "Integration",
    ] = Field(description="Category of this task")
    route: Literal[
        "apex_generation",
        "apex_test_generation",
        "lwc_generation",
        "lwc_test_generation",
        "apex_modification",
        "lwc_modification",
    ] = Field(description="Assistant route to use for this task")


class RagTaskOutlineList(BaseModel):
    """List of RAG-optimized task outlines"""

    tasks: List[RagTaskOutline] = Field(
        description="List of RAG-optimized task outlines"
    )


class TaskReference(BaseModel):
    """Reference with optional link for task documentation"""
    
    title: str = Field(description="Reference title or description")
    link: Optional[str] = Field(default=None, description="Optional URL for the reference")
    type: Literal["documentation", "code_example", "pattern", "tool"] = Field(
        description="Type of reference"
    )


class RagTaskDetail(BaseModel):
    """Detailed task for RAG-based code assistant"""

    task_id: int = Field(description="Unique identifier for this task")
    title: str = Field(description="Short descriptive title for the task")
    description: str = Field(
        description="Clear, concise explanation of what needs to be developed"
    )
    affected_files: List[str] = Field(description="Specific files to modify or create")
    implementation_details: str = Field(
        description="RAG-optimized details with searchable technical terms"
    )
    references: List[TaskReference] = Field(
        description="Specific patterns, classes, or examples to reference with optional links"
    )
    estimated_complexity: Literal["Low", "Medium", "High"] = Field(
        description="Estimated complexity level"
    )
    rag_search_terms: List[str] = Field(
        description="Specific technical terms to help RAG retrieval"
    )
    rag_prompt: str = Field(description="Ready-to-use prompt for the code assistant")


class MissingInfoTask(BaseModel):
    """Task for gathering missing information"""

    title: str = Field(description="Title for the information gathering task")
    description: str = Field(
        description="Description of what information needs to be gathered"
    )
    approach: str = Field(description="Approach to gathering this information")
    impact: str = Field(description="How this information impacts implementation")


@dataclass
class RetrievedCode:
    """Container for code retrieved from vector database"""

    collection_name: str
    file_path: str
    code_snippet: str
    similarity: float
    metadata: Dict[str, Any]


@dataclass
class DeveloperTask:
    """A specific task for developers to implement"""

    task_id: int
    title: str
    description: str
    affected_files: List[str]
    implementation_details: str
    references: List[Dict[str, Any]]  # Changed to support TaskReference structure
    estimated_complexity: str  # "Low", "Medium", "High"


@dataclass
class RequirementAnalysis:
    """Complete analysis of a requirement"""

    requirement_summary: str
    key_components: List[str]
    retrieved_context: List[RetrievedCode]
    tasks: List[DeveloperTask]
    missing_information: List[str]
    assumptions: List[str]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            "requirement_summary": self.requirement_summary,
            "key_components": self.key_components,
            "retrieved_context": [
                {
                    "collection_name": rc.collection_name,
                    "file_path": rc.file_path,
                    "code_snippet": rc.code_snippet,
                    "similarity": rc.similarity,
                    "metadata": rc.metadata,
                }
                for rc in self.retrieved_context
            ],
            "tasks": [
                {
                    "task_id": task.task_id,
                    "title": task.title,
                    "description": task.description,
                    "affected_files": task.affected_files,
                    "implementation_details": task.implementation_details,
                    "references": task.references,
                    "estimated_complexity": task.estimated_complexity,
                }
                for task in self.tasks
            ],
            "missing_information": self.missing_information,
            "assumptions": self.assumptions,
        }


@dataclass
class RetrievalAction:
    """Action to retrieve more information"""

    collection_name: str
    query: str
    filters: Optional[Dict[str, Any]] = None
    top_k: int = 5
    query_intent: str = ""  # Description of what this query is looking for
    query_iteration: int = 1  # Tracks which iteration created this query


@dataclass
class AgentState:
    """Current state of the ReACT agent with enhanced metrics tracking"""

    requirement_text: str
    supporting_docs: List[str]
    retrieved_context: List[RetrievedCode]
    analysis_steps: List[Dict[str, Any]]
    current_step: int
    missing_information: List[str]
    completed_retrievals: List[RetrievalAction]
    iteration_metrics: List[RetrievalQualityMetrics] = field(default_factory=list)  # Track metrics across iterations
    selected_model: Optional[str] = None  # Selected model for analysis


# ===============================
# LLM Integration
# ===============================


class LLMInterface:
    """Interface for LLM operations with optimized implementations"""

    def __init__(self):
        """Initialize LLM with provider"""
        # Don't cache the LLM instance, access it dynamically
        pass

    @property
    def llm(self):
        """Get the current gen_llm instance dynamically"""
        return llm_provider.gen_llm

    async def analyze_requirement(
        self, requirement: str, supporting_docs: List[str]
    ) -> RequirementAnalysisResult:
        """Extract key information from the requirement with structured output using improved prompts"""
        
        # Log which model is being used
        current_model = llm_provider.get_current_model()
        print(f"🧠 RequirementAnalyzer using model: {current_model}")
        
        # Format collection descriptions for LLM context
        collection_info = "\n".join(
            [
                f"- {collection_type}: {COLLECTION_DESCRIPTIONS[collection_type]}"
                for collection_type in COLLECTION_TYPES
            ]
        )

        # IMPROVED PROMPT - More developer-centric thinking approach
        prompt = f"""
        You are a senior Salesforce developer tasked with analyzing a new requirement. Think like an experienced developer who needs to understand the codebase to implement this feature.
        
        # REQUIREMENT
        {requirement}
        
        # SUPPORTING DOCUMENTATION
        {json.dumps(self._make_json_serializable(supporting_docs), indent=2)}
        
        # AVAILABLE CODE COLLECTIONS
        {collection_info}
        
        # YOUR ANALYSIS PROCESS
        1. First, break down the requirement into technical components and data flows
        2. For each component, think about:
           - What Salesforce features/objects/APIs would be involved?
           - What UI/UX elements need to be created or modified?
           - What data access patterns and permissions are needed?
           - What integration points with existing code need to be identified?
        3. Then, for each technical component, formulate precise queries that would find relevant code
        
        # QUERY FORMULATION STRATEGY
        Formulate your searches like an experienced developer looking for:
        - Similar existing implementations to reuse patterns
        - Interfaces or base classes that need to be extended
        - Permission check implementations
        - UI component structures
        - Data access and manipulation patterns
        
        EXAMPLE THOUGHT PROCESS:
        "This requires exporting data to Excel. I need to:
        1. Find existing Excel export implementations to reuse
        2. Locate opportunity list view controllers to extend
        3. Understand how list view filters are accessed
        4. Find permission check implementations
        5. Look for UI button implementations in list views"
        
        # QUERY EXAMPLES
        - BAD: "Opportunity" (too generic)
        - BAD: "Export" (too vague)
        - GOOD: "ExportToExcel controller implementation"
        - GOOD: "OpportunityListViewController filter access pattern"
        - GOOD: "Lightning list view custom button visibility permission check"
        
        For collection_type, you MUST ONLY use values from this list: {COLLECTION_TYPES}.
        """

        try:
            # Create structured output using Pydantic model
            structured_llm = self.llm.with_structured_output(RequirementAnalysisResult)
            result = await structured_llm.ainvoke(prompt)
            return result
        except Exception as e:
            log_agent_step(
                "RequirementAnalyzer",
                f"Initial analysis structured output failed: {str(e)}",
            )

            # Create a basic fallback analysis with default values
            return RequirementAnalysisResult(
                requirement_summary=f"Analysis of: {requirement[:100]}...",
                key_components=[
                    "Feature implementation",
                    "Data retrieval",
                    "UI component",
                ],
                potential_code_areas=[
                    "Apex classes",
                    "Lightning Web Components",
                    "Permission checks",
                ],
                information_needs=[
                    "Detailed requirements",
                    "Existing code structure",
                    "Permission model",
                ],
                initial_queries=[
                    InitialQuerySuggestion(
                        collection_type="apex_code", query="export data functionality"
                    ),
                    InitialQuerySuggestion(
                        collection_type="lwc_js_code",
                        query="button component implementation",
                    ),
                    InitialQuerySuggestion(
                        collection_type="apex_code",
                        query="permission check implementation",
                    ),
                ],
            )

    async def evaluate_context(
        self,
        requirement: str,
        current_context: List[RetrievedCode],
        analysis_so_far: Dict[str, Any],
        newly_retrieved_count: int = 0,
    ) -> ContextEvaluation:
        """Evaluate if current context is sufficient or more retrieval is needed with structured output"""

        # Log which model is being used
        current_model = llm_provider.get_current_model()
        print(f"🔍 ContextEvaluator using model: {current_model}")

        # Format retrieved code for the prompt
        formatted_context = self._format_retrieved_code(current_context)

        # Format collection descriptions for LLM context
        collection_info = "\n".join(
            [
                f"- {collection_type}: {COLLECTION_DESCRIPTIONS[collection_type]}"
                for collection_type in COLLECTION_TYPES
            ]
        )

        # Ensure analysis_so_far is JSON serializable
        serializable_analysis = self._make_json_serializable(analysis_so_far)

        # Get completed queries and their intents
        completed_retrievals = []
        if "completed_retrievals" in serializable_analysis:
            completed_retrievals = serializable_analysis["completed_retrievals"]

        completed_queries_str = (
            "\n".join(
                [
                    f"- Collection: {r.get('collection', 'unknown')}, Query: \"{r.get('query', 'unknown')}\""
                    for r in completed_retrievals
                ]
            )
            if completed_retrievals
            else "None yet"
        )

        # Extract information needs from the initial analysis if available
        information_needs = []
        if (
            "initial_analysis" in serializable_analysis
            and "information_needs" in serializable_analysis["initial_analysis"]
        ):
            information_needs = serializable_analysis["initial_analysis"][
                "information_needs"
            ]

        information_needs_str = (
            "\n".join([f"- {need}" for need in information_needs])
            if information_needs
            else "None identified"
        )

        # Extract missing information from previous iterations if available
        previous_missing_info = []
        for step in serializable_analysis.get("analysis_steps", []):
            if "result" in step and "missing_information" in step["result"]:
                previous_missing_info = step["result"]["missing_information"]
                break

        previous_missing_info_str = (
            "\n".join([f"- {info}" for info in previous_missing_info])
            if previous_missing_info
            else "None identified"
        )

        # ENHANCED PROMPT - Smart context evaluation with graduated assessment
        prompt = f"""
        You are a senior Salesforce developer evaluating retrieved code to determine implementation readiness.
        
        # REQUIREMENT TO IMPLEMENT
        {requirement}
        
        # INFORMATION ORIGINALLY NEEDED
        {information_needs_str}
        
        # EVOLUTION OF MISSING INFORMATION
        {previous_missing_info_str}
        
        # PREVIOUSLY EXECUTED QUERIES
        {completed_queries_str}
        
        # CONTEXT FROM THIS ITERATION
        {"NEW RETRIEVALS IN THIS ITERATION: " + str(newly_retrieved_count) + " code examples added" if newly_retrieved_count > 0 else "FIRST ITERATION: All context from initial retrievals"}
        
        # RETRIEVED CODE CONTEXT ({len(current_context)} items)
        {formatted_context}
        
        # CONTEXT UPDATE ANALYSIS (CRITICAL)
        Before evaluating sufficiency, you MUST:
        1. **Review newly retrieved code**: Look at the retrieved code context above
        2. **Update missing information**: Remove any items from previous missing_information that were actually found in the retrieved code
        3. **Validate information gaps**: Only include items in missing_information that are truly still missing after reviewing all retrieved code
        4. **Update next retrievals**: Only suggest queries for information that is genuinely not available in the current context
        
        # PROGRESSIVE IMPROVEMENT EXPECTATION
        Each iteration should show PROGRESS by:
        - Reducing the number of missing_information items (remove those that were found)
        - Updating next_retrievals to reflect remaining gaps (not repeat same queries)
        - Building upon previous retrievals rather than restating the same needs
        
        # SMART EVALUATION PROCESS
        Perform a comprehensive assessment using these criteria:
        
        ## 1. REQUIREMENT COVERAGE ANALYSIS
        Break down the requirement into key aspects and assess coverage:
        - **Core Logic**: Do we have patterns for the main business logic?
        - **Data Access**: Are there examples of data retrieval/manipulation patterns?
        - **UI Components**: Do we have UI implementation examples if needed?
        - **Integration**: Are there patterns for system integration if required?
        - **Testing**: Do we have test patterns for validation?
        
        For each aspect, rate coverage as: 0.0 (no coverage) to 1.0 (complete coverage)
        
        ## 2. SUFFICIENCY LEVEL DETERMINATION
        Choose the most appropriate level:
        
        **INSUFFICIENT**: 
        - Critical system interfaces missing
        - No implementation patterns for core functionality  
        - Fundamental approach unclear
        
        **SUFFICIENT_FOR_BASIC_TASKS**:
        - Core patterns available but limited examples
        - Basic implementation approach clear
        - Some important details missing but workable
        
        **SUFFICIENT_FOR_COMPLETE_TASKS**:
        - Comprehensive patterns for all major areas
        - Multiple implementation examples available
        - Clear approach for edge cases
        - NO CRITICAL or IMPORTANT information gaps remain
        - next_retrievals list should be EMPTY
        
        **DIMINISHING_RETURNS**:
        - Already have sufficient patterns
        - Additional retrieval unlikely to add significant value
        - Ready for high-quality task generation
        - next_retrievals list should be EMPTY or contain only OPTIONAL gaps
        
        ## 3. INFORMATION GAP PRIORITIZATION
        For any remaining gaps, categorize by priority:
        
        **CRITICAL**: Would prevent creating core implementation tasks
        **IMPORTANT**: Would reduce task quality or completeness  
        **OPTIONAL**: Nice-to-have but not blocking
        
        ## 4. QUALITY METRICS ASSESSMENT
        Evaluate the quality of retrieved context:
        - **Relevance**: How relevant are the code examples (0.0-1.0)?
        - **Diversity**: Do we have varied implementation patterns?
        - **Coverage**: How well do examples cover the requirement scope?
        
        ## 5. RETRIEVAL EFFECTIVENESS CHECK
        - Are new queries likely to find significantly different information?
        - Have we already covered the main implementation patterns?
        - Would additional retrieval provide diminishing returns?
        
        # AVAILABLE COLLECTIONS FOR ADDITIONAL QUERIES
        {collection_info}
        
        # OUTPUT REQUIREMENTS
        Provide a structured assessment with:
        
        1. **sufficiency_level**: One of the four levels above
        2. **information_gaps**: List of prioritized gaps (if any) with:
           - description: What specific information is missing
           - priority: CRITICAL, IMPORTANT, or OPTIONAL
           - category: Which area (Apex, LWC, Integration, etc.)
           - impact: How this affects implementation
        3. **next_retrievals**: Only for CRITICAL/IMPORTANT gaps (empty if sufficient)
        4. **quality_metrics**: Assessment of current context quality
        5. **requirement_coverage**: Coverage scores for different aspects
        6. **reasoning**: Detailed explanation of your assessment
        
        # QUERY GENERATION RULES (if needed)
        - Only suggest queries for CRITICAL or IMPORTANT gaps
        - Use very specific technical terms
        - Avoid queries similar to previous ones
        - Focus on gaps that retrieval can actually address
        
        For collection values, you MUST ONLY use: {COLLECTION_TYPES}
        
        # CRITICAL RULE FOR SUFFICIENT_FOR_COMPLETE_TASKS:
        # Only mark as SUFFICIENT_FOR_COMPLETE_TASKS if:
        # 1. You have comprehensive implementation patterns for all major requirement aspects
        # 2. NO CRITICAL or IMPORTANT information gaps remain 
        # 3. next_retrievals list is EMPTY (no more critical/important queries needed)
        # 4. Missing information contains only OPTIONAL items or is empty
        
        # SIMPLE RULE: If you have ANY missing_information items OR ANY next_retrievals,
        # you CANNOT mark as "Sufficient Information". The context is NOT sufficient yet.
        
        # If there are still CRITICAL or IMPORTANT gaps with actionable next_retrievals,
        # use INSUFFICIENT or SUFFICIENT_FOR_BASIC_TASKS instead.
        
        Be realistic about what can be achieved with additional retrieval vs. what developers can figure out during implementation.
        """

        # Create structured output using Pydantic model with error handling
        try:
            structured_llm = self.llm.with_structured_output(ContextEvaluation)
            result = await structured_llm.ainvoke(prompt)
            
            # Validation: Ensure SUFFICIENT_FOR_COMPLETE_TASKS is only used when truly sufficient
            if result.sufficiency_level == ContextSufficiencyLevel.SUFFICIENT_FOR_COMPLETE_TASKS:
                critical_or_important_gaps = [
                    gap for gap in result.information_gaps 
                    if gap.priority in [InformationGapPriority.CRITICAL, InformationGapPriority.IMPORTANT]
                ]
                
                # If there are critical/important gaps OR next retrievals, downgrade to basic sufficiency
                if critical_or_important_gaps or result.next_retrievals:
                    log_agent_step(
                        "RequirementAnalyzer", 
                        f"Downgrading from SUFFICIENT_FOR_COMPLETE_TASKS to SUFFICIENT_FOR_BASIC_TASKS due to {len(critical_or_important_gaps)} critical/important gaps and {len(result.next_retrievals)} next retrievals"
                    )
                    result.sufficiency_level = ContextSufficiencyLevel.SUFFICIENT_FOR_BASIC_TASKS
            
            # Enhance the result with computed quality metrics
            computed_metrics = self._compute_retrieval_quality_metrics(current_context, requirement)
            result.quality_metrics = computed_metrics
            
            return result
        except Exception as e:
            log_agent_step(
                "RequirementAnalyzer",
                f"Context evaluation structured output failed: {str(e)}",
            )

            # Fallback to a default evaluation with enhanced structure
            computed_metrics = self._compute_retrieval_quality_metrics(current_context, requirement)
            return ContextEvaluation(
                sufficiency_level=ContextSufficiencyLevel.SUFFICIENT_FOR_BASIC_TASKS,
                information_gaps=[
                    InformationGap(
                        description="Error occurred during context evaluation",
                        priority=InformationGapPriority.IMPORTANT,
                        category="System",
                        impact="May affect task generation quality"
                    )
                ],
                next_retrievals=[],
                quality_metrics=computed_metrics,
                requirement_coverage={"overall": 0.5},
                reasoning=f"Structured output failed with error: {str(e)}. Proceeding with available information using basic sufficiency level.",
            )

    async def generate_tasks(
        self,
        requirement: str,
        retrieved_context: List[RetrievedCode],
        analysis: Dict[str, Any],
    ) -> List[DeveloperTask]:
        """Generate RAG-optimized tasks with chunk-based processing"""
        return await self.generate_tasks_chunked(
            requirement, retrieved_context, analysis
        )

    async def generate_tasks_chunked(
        self,
        requirement: str,
        retrieved_context: List[RetrievedCode],
        analysis: Dict[str, Any],
    ) -> List[DeveloperTask]:
        """Generate RAG-optimized development tasks with chunk processing to avoid token limits"""
        
        # Log which model is being used
        current_model = llm_provider.get_current_model()
        print(f"📋 TaskGenerator using model: {current_model}")
        
        log_agent_step(
            "RequirementAnalyzer", "Starting chunked task generation process..."
        )

        # 1. First, we'll ask for a task planning outline with RAG considerations
        task_planning_prompt = f"""
        You are a senior Salesforce technical lead creating a development task breakdown.
        Each task will be used as a focused prompt for a RAG-based code assistant.
        
        # REQUIREMENT TO IMPLEMENT
        {requirement}
        
        # CODE CONTEXT AVAILABLE
        Collections with code: {list(set([ctx.collection_name for ctx in retrieved_context]))}
        Total code examples: {len(retrieved_context)}
        
        # ANALYSIS INSIGHTS
        {json.dumps(self._make_json_serializable(analysis.get("steps", []) if "steps" in analysis else analysis), indent=2)}
        
        # TASK BREAKDOWN STRATEGY
        Think like a technical lead breaking down a feature into specific, actionable developer tasks.
        Each task should be:
        
        1. **FUNCTIONALLY DISTINCT**: Address different aspects of the implementation
        2. **TECHNICALLY SPECIFIC**: Focus on precise deliverables 
        3. **DEVELOPER-READY**: Can be implemented independently
        4. **RAG-OPTIMIZED**: Can leverage code assistant for implementation
        
        # TASK DIVERSIFICATION PATTERNS
        For a typical Salesforce feature implementation, consider these distinct task types:
        
        **Core Logic Tasks:**
        - Method-level modifications (specific method changes)
        - Business logic implementation (filtering, validation, transformation)
        - Data access layer changes (SOQL, permissions, security)
        
        **User Interface Tasks:**
        - LWC component creation/modification
        - Template and styling updates  
        - Event handling and data binding
        
        **Integration Tasks:**
        - API endpoint modifications
        - External system integration
        - Cross-component communication
        
        **Quality Assurance Tasks:**
        - Unit test creation for specific classes/methods
        - Integration test scenarios
        - Performance and security validation
        
        **Documentation Tasks:**
        - Code documentation and comments
        - Technical specification updates
        - User guide creation
        
        # SPECIFIC REQUIREMENT BREAKDOWN
        For this requirement: "{requirement}"
        
        Identify the key technical areas that need implementation:
        1. What specific methods or classes need modification?
        2. What new components or services need creation?
        3. What data filtering or business logic is required?
        4. What UI changes are needed for user interaction?
        5. What testing scenarios are critical?
        6. What documentation or configuration is needed?
        
        # OUTPUT REQUIREMENTS
        Create 5-8 DISTINCT tasks that cover the complete implementation:
        
        Each task should have:
        - **task_id**: Sequential number (1, 2, 3...)
        - **title**: Specific, actionable title (10-15 words max)
        - **category**: One of "Apex Development", "Apex Testing", "LWC Development", "LWC Testing", "Configuration", "Integration"
        - **route**: Assistant route ("apex_generation", "apex_test_generation", "lwc_generation", "lwc_test_generation", "apex_modification", "lwc_modification")
        
        # TITLE EXAMPLES (SPECIFIC vs GENERIC)
        ✅ GOOD SPECIFIC TITLES:
        - "Modify getProductGroupsAndAssociatedDistributors() method to filter by country and relationship"
        - "Create PlatformBundleFilter helper class for distributor validation logic"  
        - "Update platform selector LWC to display bundles grouped by country"
        - "Implement unit tests for platform filtering business rules"
        - "Add error handling for invalid distributor scenarios"
        
        ❌ BAD GENERIC TITLES:
        - "Implement platform functionality" (too broad)
        - "Update the controller" (not specific enough)
        - "Create LWC component" (what component?)
        - "Add tests" (which tests?)
        - "Handle business logic" (what logic?)
        
        # TASK SCOPE GUIDELINES
        - **Modification tasks**: Target specific methods, classes, or components
        - **Creation tasks**: Define exact deliverables (new class, component, test)
        - **Testing tasks**: Specify what functionality is being tested
        - **UI tasks**: Identify specific user interactions or visual changes
        
        Generate a focused task list that a development team can execute efficiently.
        """

        # Get task outlines
        try:
            structured_llm = self.llm.with_structured_output(RagTaskOutlineList)
            task_outlines = await structured_llm.ainvoke(task_planning_prompt)
            log_agent_step(
                "RequirementAnalyzer",
                f"Generated {len(task_outlines.tasks)} RAG-optimized task outlines",
            )
        except Exception as e:
            log_agent_step(
                "RequirementAnalyzer", f"Error generating RAG task outlines: {str(e)}"
            )
            # Return empty list if we can't even get outlines
            return []

        # 2. Categorize context for efficient usage
        categorized_context = self._categorize_context_for_rag(retrieved_context)

        # 3. Create task processing chunks to run in parallel
        chunks = []
        chunk_size = 3  # Process 3 tasks at a time

        task_outlines_list = list(task_outlines.tasks)
        for i in range(0, len(task_outlines_list), chunk_size):
            chunk = task_outlines_list[i : i + chunk_size]
            chunks.append(chunk)

        # 4. Process chunks sequentially, but tasks within chunks in parallel
        all_tasks = []
        task_id_counter = 1

        for chunk_index, chunk in enumerate(chunks):
            log_agent_step(
                "RequirementAnalyzer",
                f"Processing task chunk {chunk_index+1}/{len(chunks)}",
            )

            # Process tasks in this chunk in parallel
            chunk_tasks = []
            for outline in chunk:
                task_generation = self._generate_single_task(
                    task_id=task_id_counter,
                    outline=outline,
                    requirement=requirement,
                    categorized_context=categorized_context,
                    analysis=analysis,
                )
                chunk_tasks.append(task_generation)
                task_id_counter += 1

            # Wait for all tasks in this chunk to complete
            chunk_results = await asyncio.gather(*chunk_tasks)

            # Filter out None values (failed task generations)
            successful_tasks = [task for task in chunk_results if task is not None]
            all_tasks.extend(successful_tasks)

        # 5. Add missing information tasks in parallel
        missing_info_tasks = await self._add_missing_information_tasks_chunked(
            current_tasks=[],  # Empty list because we'll combine later
            analysis=analysis,
            next_task_id=task_id_counter,
        )

        # Combine regular tasks and missing info tasks
        all_tasks.extend(missing_info_tasks)

        # 6. Final deduplication check with enhanced similarity detection
        unique_tasks = []
        seen_titles = set()
        seen_description_patterns = set()
        
        for task in all_tasks:
            # Normalize title for comparison
            title_key = task.title.lower().strip()
            
            # Extract key action words and nouns from description for pattern matching
            desc_words = set(task.description.lower().split())
            action_words = desc_words.intersection({'create', 'modify', 'update', 'implement', 'add', 'build', 'generate', 'refactor'})
            
            # Create a pattern key based on affected files and action words
            affected_files_key = tuple(sorted([f.lower() for f in task.affected_files]))
            pattern_key = (affected_files_key, tuple(sorted(action_words)))
            
            # Check for exact title duplicates
            if title_key in seen_titles:
                log_agent_step(
                    "RequirementAnalyzer",
                    f"Removed duplicate title: {task.title}",
                )
                continue
            
            # Check for pattern duplicates (same files + same actions)
            if pattern_key in seen_description_patterns and len(task.affected_files) > 0:
                log_agent_step(
                    "RequirementAnalyzer",
                    f"Removed similar task pattern: {task.title} (affects same files with similar actions)",
                )
                continue
            
            # Check for implementation detail similarity (basic check)
            is_too_similar = False
            for existing_task in unique_tasks:
                # Compare implementation details for similarity
                task_details = set(task.implementation_details.lower().split())
                existing_details = set(existing_task.implementation_details.lower().split())
                
                # Calculate overlap percentage
                if len(task_details) > 0 and len(existing_details) > 0:
                    overlap = len(task_details.intersection(existing_details))
                    total_unique = len(task_details.union(existing_details))
                    overlap_percentage = overlap / total_unique if total_unique > 0 else 0
                    
                    # If more than 70% overlap in implementation details, consider duplicate
                    if overlap_percentage > 0.7:
                        log_agent_step(
                            "RequirementAnalyzer",
                            f"Removed task with similar implementation: {task.title} (70%+ overlap with {existing_task.title})",
                        )
                        is_too_similar = True
                        break
            
            if not is_too_similar:
                unique_tasks.append(task)
                seen_titles.add(title_key)
                seen_description_patterns.add(pattern_key)

        log_agent_step(
            "RequirementAnalyzer",
            f"Completed chunked task generation. Generated {len(unique_tasks)} unique tasks (removed {len(all_tasks) - len(unique_tasks)} duplicates).",
        )
        return unique_tasks

    async def _generate_single_task(
        self,
        task_id: int,
        outline: Any,
        requirement: str,
        categorized_context: Dict[str, List[RetrievedCode]],
        analysis: Dict[str, Any],
    ) -> Optional[DeveloperTask]:
        """Generate a single task detail with optimized context selection"""
        try:
            log_agent_step(
                "RequirementAnalyzer",
                f"Generating details for task: {outline.title}",
            )

            # Select context relevant to this task - limit to most relevant items
            relevant_context = self._select_relevant_context_for_route(
                categorized_context, outline.category, outline.route
            )

            # Limit context to avoid token limits - take at most 3 most relevant examples
            if len(relevant_context) > 3:
                relevant_context = relevant_context[:3]

            # Format the selected context more concisely
            formatted_context = self._format_task_specific_context(relevant_context, outline.title)

            # Extract the most relevant missing information for this specific task
            task_relevant_missing_info = self._extract_task_relevant_missing_info(
                analysis, outline.category, outline.route
            )

            # Create task-specific focus based on title and category
            task_focus = self._generate_task_focus(outline.title, outline.category, outline.route)

            # Create a more targeted RAG-optimized task prompt
            rag_task_prompt = f"""
            You are a senior Salesforce developer creating a SPECIFIC task for a RAG-based code assistant.
            
            # TASK FOCUS
            {task_focus}
            
            # TASK OUTLINE
            ID: {task_id}
            Title: {outline.title}
            Category: {outline.category}
            Route: {outline.route}
            
            # SPECIFIC IMPLEMENTATION REQUIREMENTS
            Create a task that focuses ONLY on the specific aspect mentioned in the title. 
            This task should be completely distinct from other tasks addressing different parts of the requirement.
            
            # RELEVANT CODE EXAMPLES (for this specific task type only)
            {formatted_context}
            
            # TASK-SPECIFIC INFORMATION GAPS
            {task_relevant_missing_info}
            
            # STRICT TASK GENERATION RULES
            1. **DESCRIPTION**: Write 2-3 sentences explaining ONLY what this specific task accomplishes
            2. **AFFECTED FILES**: List ONLY the files this specific task will modify (be precise)
            3. **IMPLEMENTATION DETAILS**: Provide step-by-step instructions for THIS task only
            4. **RAG SEARCH TERMS**: Include technical terms specific to this task's implementation
            5. **RAG PROMPT**: Create a focused prompt that a developer can use directly with a code assistant
            
            # TASK DIFFERENTIATION EXAMPLES
            For "Refactor getProductGroupsAndAssociatedDistributors() method":
            - Description: "Modify the existing method to add platform bundle filtering logic based on country and relationship parameters"
            - Files: ["PlatformAndDistributorController.cls"]
            - Focus: Method modification, filtering logic, parameter handling
            
            For "Generate filtering logic for platforms":
            - Description: "Create helper methods to filter platform lists based on business rules and distributor availability"
            - Files: ["PlatformAndDistributorController.cls", "PlatformFilterHelper.cls"]
            - Focus: Business logic separation, helper method creation
            
            For "Update LWC templates to treat platform names as bundles":
            - Description: "Modify Lightning Web Component templates to display platform data as grouped bundles in the user interface"
            - Files: ["platformSelector.html", "platformSelector.js"]
            - Focus: UI component modification, data presentation
            
            # OUTPUT REQUIREMENTS
            Provide a detailed task with:
            - task_id: {task_id}
            - title: "{outline.title}"
            - description: Specific to THIS task only (2-3 sentences max)
            - affected_files: Only files this specific task touches
            - implementation_details: Step-by-step guide for THIS task
            - references: Task-specific references with documentation links
            - estimated_complexity: "Low", "Medium", or "High"
            - rag_search_terms: 5-7 technical terms for this specific implementation
            - rag_prompt: Ready-to-use prompt for code assistant focusing on THIS task's scope
            
            Make this task actionable and distinctly scoped from other tasks.
            """

            # Generate details
            structured_llm = self.llm.with_structured_output(RagTaskDetail)
            task_detail = await structured_llm.ainvoke(rag_task_prompt)

            # Enhance the implementation details with task-specific context
            enhanced_implementation_details = self._enhance_implementation_details(
                task_detail.implementation_details,
                task_detail.rag_search_terms,
                task_detail.rag_prompt,
                outline.title,
                outline.category
            )

            # Create task with enhanced references
            task = DeveloperTask(
                task_id=task_id,
                title=task_detail.title,
                description=task_detail.description,
                affected_files=task_detail.affected_files,
                implementation_details=enhanced_implementation_details,
                references=self._format_task_references_enhanced(task_detail.references, outline.category),
                estimated_complexity=task_detail.estimated_complexity,
            )

            log_agent_step(
                "RequirementAnalyzer",
                f"Successfully generated details for task: {task.title}",
            )

            return task

        except Exception as e:
            log_agent_step(
                "RequirementAnalyzer",
                f"Error generating details for task '{outline.title}': {str(e)}",
            )
            return None

    async def _add_missing_information_tasks_chunked(
        self,
        current_tasks: List[DeveloperTask],
        analysis: Dict[str, Any],
        next_task_id: int,
    ) -> List[DeveloperTask]:
        """Add tasks for addressing missing information with chunked processing"""
        # Extract missing information from analysis
        missing_info = []
        for step in analysis.get("steps", []):
            if "result" in step and "missing_information" in step["result"]:
                missing_info = step["result"]["missing_information"]
                if missing_info:
                    break

        if not missing_info:
            return []

        log_agent_step(
            "RequirementAnalyzer",
            f"Creating tasks for {len(missing_info)} missing information items",
        )

        # Process missing info tasks in chunks to avoid overloading the LLM
        chunk_size = 2
        missing_info_chunks = [
            missing_info[i : i + chunk_size]
            for i in range(0, len(missing_info), chunk_size)
        ]

        all_missing_info_tasks = []
        task_id = next_task_id

        for chunk_index, chunk in enumerate(missing_info_chunks):
            log_agent_step(
                "RequirementAnalyzer",
                f"Processing missing info chunk {chunk_index+1}/{len(missing_info_chunks)}",
            )

            # Process tasks in this chunk in parallel
            chunk_tasks = []
            for info in chunk:
                task_generation = self._generate_missing_info_task(info, task_id)
                chunk_tasks.append(task_generation)
                task_id += 1

            # Wait for all tasks in this chunk to complete
            chunk_results = await asyncio.gather(*chunk_tasks)

            # Filter out None values
            successful_tasks = [task for task in chunk_results if task is not None]
            all_missing_info_tasks.extend(successful_tasks)

        return all_missing_info_tasks

    async def _generate_missing_info_task(
        self, info: str, task_id: int
    ) -> Optional[DeveloperTask]:
        """Generate a single missing information task"""
        try:
            # Create a task for gathering/addressing this missing information
            missing_info_prompt = f"""
            You are a senior Salesforce developer. Create a task to address this missing information:
            
            MISSING INFORMATION:
            {info}
            
            Create a task that:
            1. Clearly explains what information needs to be gathered
            2. Provides guidance on how to approach finding or determining this information
            3. Explains how this information will affect the implementation
            
            The task should work as a prompt for a RAG-based code assistant that can help provide guidance or generate code.
            """

            structured_llm = self.llm.with_structured_output(MissingInfoTask)
            info_task = await structured_llm.ainvoke(missing_info_prompt)

            # Create enhanced references with links for missing information tasks
            enhanced_references = [
                {
                    "title": "Salesforce Developer Guide",
                    "link": "https://developer.salesforce.com/docs/atlas.en-us.apexcode.meta/apexcode/",
                    "type": "documentation"
                },
                {
                    "title": "Lightning Web Components Developer Guide", 
                    "link": "https://developer.salesforce.com/docs/component-library/documentation/en/lwc",
                    "type": "documentation"
                },
                {
                    "title": "Organization Requirements",
                    "type": "pattern"
                }
            ]

            # Create a developer task for this missing information
            task = DeveloperTask(
                task_id=task_id,
                title=f"Information Gathering: {info_task.title}",
                description=info_task.description,
                affected_files=[
                    "Requirements Documentation",
                    "Technical Design Document",
                ],
                implementation_details=f"""
                ## Information Gathering Approach
                {info_task.approach}
                
                ## Implementation Impact
                {info_task.impact}
                
                ## RAG-OPTIMIZED PROMPT:
                I need guidance on how to determine {info_task.title.lower()} for our Salesforce implementation. 
                Specifically: {info_task.description}
                
                Can you provide approaches to determine this information and explain how it will impact 
                our implementation decisions?
                """,
                references=enhanced_references,
                estimated_complexity="Medium",
            )

            log_agent_step(
                "RequirementAnalyzer",
                f"Successfully generated missing info task: {task.title}",
            )

            return task

        except Exception as e:
            log_agent_step(
                "RequirementAnalyzer", f"Error creating missing info task: {str(e)}"
            )
            return None

    def _format_task_references(self, references: List[TaskReference]) -> List[Dict[str, Any]]:
        """Format TaskReference objects into dictionary structure for DeveloperTask"""
        formatted_references = []
        
        for ref in references:
            ref_dict = {
                "title": ref.title,
                "type": ref.type,
            }
            
            # Add link if provided
            if ref.link:
                ref_dict["link"] = ref.link
                
            formatted_references.append(ref_dict)
        
        return formatted_references

    def _format_task_references_enhanced(self, references: List[TaskReference], category: str) -> List[Dict[str, Any]]:
        """Enhanced task reference formatting with category-specific documentation links"""
        formatted_references = []
        
        for ref in references:
            ref_dict = {
                "title": ref.title,
                "type": ref.type,
            }
            
            # Add link if provided, otherwise suggest relevant documentation
            if ref.link:
                ref_dict["link"] = ref.link
            else:
                # Add category-specific documentation links
                if category == "Apex Development" and ref.type == "documentation":
                    ref_dict["link"] = "https://developer.salesforce.com/docs/atlas.en-us.apexcode.meta/apexcode/"
                elif category == "LWC Development" and ref.type == "documentation":
                    ref_dict["link"] = "https://developer.salesforce.com/docs/component-library/documentation/en/lwc"
                elif "Testing" in category and ref.type == "documentation":
                    ref_dict["link"] = "https://developer.salesforce.com/docs/atlas.en-us.apexcode.meta/apexcode/apex_testing.htm"
                
            formatted_references.append(ref_dict)
        
        return formatted_references

    def _format_task_specific_context(self, relevant_context: List[RetrievedCode], task_title: str) -> str:
        """Format retrieved code context specifically for a single task"""
        if not relevant_context:
            return "No directly relevant code examples found for this specific task."
        
        # Extract key terms from task title for context relevance
        task_keywords = set(task_title.lower().split())
        
        formatted_examples = []
        for i, rc in enumerate(relevant_context[:3]):  # Limit to 3 examples max
            # Extract method/class names from code for quick reference
            code_elements = []
            if "class " in rc.code_snippet:
                class_matches = re.findall(r'class\s+(\w+)', rc.code_snippet)
                if class_matches:
                    code_elements.append(f"Class: {class_matches[0]}")
            
            if "public " in rc.code_snippet and "(" in rc.code_snippet:
                method_matches = re.findall(r'public\s+[\w<>]+\s+(\w+)\s*\(', rc.code_snippet)
                if method_matches:
                    code_elements.append(f"Methods: {', '.join(method_matches[:2])}")
            
            element_info = " | ".join(code_elements) if code_elements else "General code pattern"
            
            formatted_examples.append(f"""
**Example {i+1}:** {rc.file_path}
- Elements: {element_info}
- Relevance: {rc.similarity:.2f}
- Code preview: {rc.code_snippet[:200]}...
""")
        
        return f"""
# TASK-SPECIFIC CODE CONTEXT
Found {len(relevant_context)} relevant examples for this task:
{''.join(formatted_examples)}
"""

    def _extract_task_relevant_missing_info(self, analysis: Dict[str, Any], category: str, route: str) -> str:
        """Extract missing information that's specifically relevant to this task"""
        all_missing_info = []
        
        # Get missing information from analysis steps
        for step in analysis.get("steps", []):
            if "result" in step and "missing_information" in step["result"]:
                all_missing_info = step["result"]["missing_information"]
                break
        
        if not all_missing_info:
            return "No specific information gaps identified for this task."
        
        # Filter missing info relevant to the current task category/route
        relevant_missing = []
        
        for info in all_missing_info:
            info_lower = info.lower()
            
            # Check if this missing info is relevant to the current task
            if category == "Apex Development" and any(term in info_lower for term in ["apex", "controller", "class", "method", "logic"]):
                relevant_missing.append(info)
            elif category == "LWC Development" and any(term in info_lower for term in ["lwc", "component", "ui", "template", "javascript"]):
                relevant_missing.append(info)
            elif "Testing" in category and any(term in info_lower for term in ["test", "validation", "coverage"]):
                relevant_missing.append(info)
            elif any(term in info_lower for term in ["implementation", "approach", "pattern"]):
                relevant_missing.append(info)  # Generic implementation gaps
        
        if not relevant_missing:
            return "No specific information gaps for this task type."
        
        return "\n".join([f"- {info}" for info in relevant_missing[:3]])  # Limit to 3 most relevant

    def _generate_task_focus(self, title: str, category: str, route: str) -> str:
        """Generate a specific focus statement for this task"""
        focus_templates = {
            "apex_generation": "Create new Apex code implementing {focus_area}",
            "apex_modification": "Modify existing Apex {focus_area} to enhance functionality", 
            "lwc_generation": "Build new Lightning Web Component for {focus_area}",
            "lwc_modification": "Update existing LWC {focus_area} to meet requirements",
            "apex_test_generation": "Develop comprehensive test coverage for {focus_area}",
            "lwc_test_generation": "Create Jest tests validating {focus_area} functionality"
        }
        
        # Extract focus area from title
        title_lower = title.lower()
        
        if "method" in title_lower:
            focus_area = "method-level functionality"
        elif "filter" in title_lower or "logic" in title_lower:
            focus_area = "business logic and filtering"
        elif "template" in title_lower or "ui" in title_lower:
            focus_area = "user interface components"
        elif "test" in title_lower:
            focus_area = "automated testing"
        elif "documentation" in title_lower:
            focus_area = "code documentation and comments"
        else:
            focus_area = "core functionality"
        
        template = focus_templates.get(route, "Implement {focus_area}")
        return template.format(focus_area=focus_area)

    def _enhance_implementation_details(self, 
                                      implementation_details: str, 
                                      rag_search_terms: List[str], 
                                      rag_prompt: str,
                                      task_title: str,
                                      category: str) -> str:
        """Enhanced implementation details with task-specific formatting"""
        
        # Create task-specific sections
        sections = []
        
        # Add implementation approach
        sections.append(f"## Implementation Approach\n{implementation_details}")
        
        # Add task-specific technical guidance
        if "apex" in category.lower():
            sections.append("""
## Apex Development Guidelines
- Follow Salesforce governor limits and best practices
- Implement proper exception handling and logging
- Use SOQL/DML operations efficiently
- Ensure bulkification for trigger contexts
""")
        elif "lwc" in category.lower():
            sections.append("""
## LWC Development Guidelines  
- Follow Lightning Design System (SLDS) for styling
- Implement proper data binding and event handling
- Use Lightning Data Service when appropriate
- Ensure accessibility compliance
""")
        elif "test" in category.lower():
            sections.append("""
## Testing Guidelines
- Achieve minimum 75% code coverage
- Test both positive and negative scenarios
- Mock external dependencies appropriately
- Include boundary condition testing
""")
        
        # Add RAG optimization section
        sections.append(f"""
---
## RAG Assistant Integration

**Search Terms for Code Examples:**
{', '.join(rag_search_terms)}

**Ready-to-Use Prompt:**
{rag_prompt}

**Usage Instructions:**
1. Use the search terms above to find relevant code examples
2. Copy the RAG prompt to your code assistant 
3. Include specific requirements from your analysis
4. Review generated code for Salesforce best practices
""")
        
        return "\n".join(sections)

    def _format_rag_implementation_details(
        self, implementation_details: str, rag_search_terms: List[str], rag_prompt: str
    ) -> str:
        """Format implementation details to include RAG optimization information"""
        formatted_details = f"""
{implementation_details}

---

RAG SEARCH TERMS:
{', '.join(rag_search_terms)}

---

RAG-OPTIMIZED PROMPT:
{rag_prompt}
"""
        return formatted_details

    def _categorize_context_for_rag(
        self, retrieved_context: List[RetrievedCode]
    ) -> Dict[str, List[RetrievedCode]]:
        """Categorize retrieved code context optimized for RAG assistant routes"""
        categorized = {
            "Apex Development": [],
            "Apex Testing": [],
            "LWC Development": [],
            "LWC Testing": [],
            "Configuration": [],
            "Integration": [],
            "General": [],
        }

        for context in retrieved_context:
            # Categorize based on collection name and file content
            if (
                context.collection_name == "lwc_js_code"
                or context.collection_name == "lwc_html_code"
            ):
                if (
                    "test" in context.file_path.lower()
                    or "jest" in context.file_path.lower()
                ):
                    categorized["LWC Testing"].append(context)
                else:
                    categorized["LWC Development"].append(context)
            elif context.collection_name == "apex_code":
                if "Test" in context.file_path or "test" in context.file_path.lower():
                    categorized["Apex Testing"].append(context)
                elif any(
                    term in context.file_path
                    for term in ["Controller", "Service", "Provider", "Manager"]
                ):
                    categorized["Apex Development"].append(context)
                elif any(
                    term in context.file_path
                    for term in ["Settings", "Config", "Metadata"]
                ):
                    categorized["Configuration"].append(context)
                elif any(
                    term in context.file_path
                    for term in ["Integration", "Callout", "API", "Client"]
                ):
                    categorized["Integration"].append(context)
                else:
                    categorized["Apex Development"].append(context)
            elif context.collection_name == "apex_test_code":
                categorized["Apex Testing"].append(context)
            elif context.collection_name == "lwc_test_code":
                categorized["LWC Testing"].append(context)
            else:
                # Fallback to content-based categorization for edge cases
                code_content = context.code_snippet.lower()
                if "test" in code_content and (
                    "@istest" in code_content or "testmethod" in code_content
                ):
                    categorized["Apex Testing"].append(context)
                elif "test" in code_content and (
                    "jest" in code_content or "describe" in code_content
                ):
                    categorized["LWC Testing"].append(context)
                elif "<template" in code_content or "lwc" in code_content:
                    categorized["LWC Development"].append(context)
                elif (
                    "@AuraEnabled" in context.code_snippet
                    or "public class" in context.code_snippet
                ):
                    categorized["Apex Development"].append(context)
                elif "Custom" in code_content and (
                    "Metadata" in code_content or "Setting" in code_content
                ):
                    categorized["Configuration"].append(context)
                elif (
                    "callout" in code_content
                    or "integration" in code_content
                    or "api" in code_content
                ):
                    categorized["Integration"].append(context)
                else:
                    categorized["General"].append(context)

        return categorized

    def _select_relevant_context_for_route(
        self,
        categorized_context: Dict[str, List[RetrievedCode]],
        category: str,
        route: str,
    ) -> List[RetrievedCode]:
        """Select the most relevant context for a specific assistant route"""
        relevant_context = []

        # Primary category context (most relevant)
        if category in categorized_context:
            relevant_context.extend(categorized_context[category])

        # Add route-specific context
        if route == "apex_generation":
            if "Apex Development" in categorized_context:
                # Add examples of similar Apex classes
                apex_examples = [
                    ctx
                    for ctx in categorized_context["Apex Development"]
                    if ctx not in relevant_context
                ][:2]
                relevant_context.extend(apex_examples)

        elif route == "apex_test_generation":
            if "Apex Testing" in categorized_context:
                # Add examples of test classes
                test_examples = [
                    ctx
                    for ctx in categorized_context["Apex Testing"]
                    if ctx not in relevant_context
                ]
                relevant_context.extend(test_examples)

            # Also add the related implementation classes being tested
            if "Apex Development" in categorized_context:
                impl_examples = categorized_context["Apex Development"]
                relevant_context.extend(impl_examples)

        elif route == "lwc_generation":
            if "LWC Development" in categorized_context:
                # Add examples of similar LWC components
                lwc_examples = [
                    ctx
                    for ctx in categorized_context["LWC Development"]
                    if ctx not in relevant_context
                ][:2]
                relevant_context.extend(lwc_examples)

        elif route == "lwc_test_generation":
            if "LWC Testing" in categorized_context:
                # Add examples of LWC test files
                lwc_test_examples = [
                    ctx
                    for ctx in categorized_context["LWC Testing"]
                    if ctx not in relevant_context
                ][:2]
                relevant_context.extend(lwc_test_examples)

            # Also add the related LWC components being tested
            if "LWC Development" in categorized_context:
                lwc_examples = categorized_context["LWC Development"]
                relevant_context.extend(lwc_examples)

        elif route in ["apex_modification", "lwc_modification"]:
            # For modification routes, prioritize examples of the specific files to be modified
            primary_category = (
                "Apex Development"
                if route == "apex_modification"
                else "LWC Development"
            )
            if primary_category in categorized_context:
                mod_examples = [
                    ctx
                    for ctx in categorized_context[primary_category]
                    if ctx not in relevant_context
                ][:3]
                relevant_context.extend(mod_examples)

        # Add some general context if we don't have enough specific examples
        if len(relevant_context) < 3 and "General" in categorized_context:
            general_examples = [
                ctx
                for ctx in categorized_context["General"]
                if ctx not in relevant_context
            ][:2]
            relevant_context.extend(general_examples)

        return relevant_context

    async def create_final_analysis(
        self,
        requirement: str,
        supporting_docs: List[str],
        retrieved_context: List[RetrievedCode],
        tasks: List[DeveloperTask],
        analysis_steps: List[Dict[str, Any]],
    ) -> RequirementAnalysis:
        """Create the final analysis result with an improved developer-centered approach"""

        # Format tasks for the prompt
        task_dicts = [
            {
                "task_id": task.task_id,
                "title": task.title,
                "description": task.description,
                "affected_files": task.affected_files,
                "implementation_details": task.implementation_details,
                "references": task.references,
                "estimated_complexity": task.estimated_complexity,
            }
            for task in tasks
        ]
        formatted_tasks = json.dumps(self._make_json_serializable(task_dicts), indent=2)

        # Summarize the retrieval journey
        retrieval_summary = []
        for step in analysis_steps:
            if "step" in step and step["step"].startswith("context_evaluation_"):
                if "result" in step and "reasoning" in step["result"]:
                    iteration = step["step"].replace("context_evaluation_", "")
                    retrieval_summary.append(
                        f"Iteration {iteration}: {step['result'].get('reasoning', 'No reasoning provided')}"
                    )

        retrieval_journey = (
            "\n".join(retrieval_summary)
            if retrieval_summary
            else "No detailed evaluation steps recorded."
        )

        # IMPROVED PROMPT - Developer-centered final analysis
        prompt = f"""
        You are a senior Salesforce technical architect creating a final analysis document for a development requirement.
        This document will guide the development team's implementation.
        
        # REQUIREMENT
        {requirement}
        
        # SUPPORTING DOCUMENTATION
        {json.dumps(self._make_json_serializable(supporting_docs), indent=2)}
        
        # RETRIEVAL JOURNEY SUMMARY
        {retrieval_journey}
        
        # DEFINED DEVELOPMENT TASKS
        {formatted_tasks}
        
        # FINAL ANALYSIS PURPOSE
        Create a comprehensive technical analysis that:
        1. Summarizes the requirement from an implementation perspective
        2. Identifies the key technical components and architecture considerations
        3. Highlights any information gaps that still exist and how developers should handle them
        4. States key assumptions that influence the implementation approach
        
        # ARCHITECT THINKING APPROACH
        Think like a technical architect conducting a final review:
        
        ## For the requirement summary:
        - Focus on the technical implementation perspective, not just restating the requirement
        - Highlight architectural patterns and approaches being used
        - Note integration points with existing systems
        
        ## For key components:
        - Identify the main technical building blocks (not just features)
        - Note architectural patterns being applied
        - Highlight reusable components or services
        - Consider performance, scalability, and maintenance factors
        
        ## For missing information:
        - Identify any technical details that couldn't be resolved through code analysis
        - Note potential risks due to information gaps
        - Suggest approaches for developers to handle these gaps
        
        ## For assumptions:
        - Document technical assumptions about the existing codebase
        - Note assumptions about Salesforce platform behavior
        - Include assumptions about implementation constraints
        - Highlight business rule assumptions that affect the technical approach
        
        # OUTPUT STRUCTURE
        Your analysis should include these sections:
        1. requirement_summary: Technical perspective on the requirement (3-5 sentences)
        2. key_components: List of 4-8 technical components, patterns, or architecture elements
        3. missing_information: List of 2-5 information gaps and how to address them
        4. assumptions: List of 3-7 key assumptions made during analysis
        """

        # Create structured output using Pydantic model
        structured_llm = self.llm.with_structured_output(FinalAnalysisResult)
        final_analysis_data = await structured_llm.ainvoke(prompt)

        # Construct the final analysis object
        final_analysis = RequirementAnalysis(
            requirement_summary=final_analysis_data.requirement_summary,
            key_components=final_analysis_data.key_components,
            retrieved_context=retrieved_context,
            tasks=tasks,
            missing_information=final_analysis_data.missing_information,
            assumptions=final_analysis_data.assumptions,
        )

        return final_analysis

    def _format_retrieved_code(self, retrieved_code: List[RetrievedCode]) -> str:
        """Format retrieved code for inclusion in prompts with enhanced structure for context evaluation"""
        if not retrieved_code:
            return "No code context retrieved yet."
        
        # Group by collection for better organization
        by_collection = {}
        for rc in retrieved_code:
            if rc.collection_name not in by_collection:
                by_collection[rc.collection_name] = []
            by_collection[rc.collection_name].append(rc)
        
        formatted_sections = []
        
        for collection, code_items in by_collection.items():
            section = [f"\n## CODE FROM {collection.upper()} COLLECTION"]
            section.append(f"Found {len(code_items)} relevant code examples:")
            
            for i, rc in enumerate(code_items):  # Limit to top 3 per collection
                # Extract key information for evaluation
                code_preview = rc.code_snippet
                
                # Extract meaningful identifiers from the code
                class_names = re.findall(r'class\s+(\w+)', rc.code_snippet, re.IGNORECASE)
                method_names = re.findall(r'(?:public|private|protected)\s+(?:static\s+)?[\w<>]+\s+(\w+)\s*\(', rc.code_snippet)
                lwc_components = re.findall(r'<(lightning-[\w-]+)', rc.code_snippet)
                
                identifiers = []
                if class_names:
                    identifiers.append(f"Classes: {', '.join(set(class_names))}")
                if method_names:
                    identifiers.append(f"Methods: {', '.join(set(method_names))}")
                if lwc_components:
                    identifiers.append(f"LWC Components: {', '.join(set(lwc_components))}")
                
                identifier_info = "; ".join(identifiers) if identifiers else "No specific identifiers found"
                
                section.append(f"""
**Example {i+1}:** {rc.file_path}
- Similarity: {rc.similarity:.2f}
- Key Elements: {identifier_info}
- Code Preview: {code_preview.strip()}
""")
            
            formatted_sections.append("\n".join(section))
        
        # Add summary for evaluation
        total_examples = len(retrieved_code)
        collections_covered = list(by_collection.keys())
        summary = f"""
# RETRIEVED CODE CONTEXT SUMMARY
- Total Examples: {total_examples}
- Collections Covered: {', '.join(collections_covered)}
- Coverage: {'Good variety of code types' if len(collections_covered) > 1 else 'Limited to single code type'}

{chr(10).join(formatted_sections)}
"""
        return summary

    def _make_json_serializable(self, obj, _seen=None, _depth=0):
        """Recursively convert an object to be JSON serializable with circular reference protection"""
        # Initialize seen objects set on first call
        if _seen is None:
            _seen = set()
        
        # Prevent infinite recursion by limiting depth
        if _depth > 50:  # Maximum recursion depth
            return f"<max-depth-exceeded: {type(obj).__name__}>"
        
        # Handle basic JSON-serializable types first (most common case)
        if isinstance(obj, (str, int, float, bool, type(None))):
            return obj
        
        # Prevent circular references for mutable objects
        obj_id = id(obj)
        if obj_id in _seen:
            return f"<circular-reference: {type(obj).__name__}>"
        
        # Add current object to seen set for mutable types
        if isinstance(obj, (dict, list, tuple, set)) or hasattr(obj, "__dict__"):
            _seen.add(obj_id)
        
        try:
            if hasattr(obj, "dict") and callable(getattr(obj, "dict")):
                # If it's a Pydantic model or similar with a dict method
                result = self._make_json_serializable(obj.dict(), _seen, _depth + 1)
            elif hasattr(obj, "model_dump") and callable(getattr(obj, "model_dump")):
                # For newer Pydantic v2 models
                result = self._make_json_serializable(obj.model_dump(), _seen, _depth + 1)
            elif isinstance(obj, types.MappingProxyType):
                # Convert mappingproxy to regular dict
                result = self._make_json_serializable(dict(obj), _seen, _depth + 1)
            elif isinstance(obj, dict):
                # Process each value in the dictionary
                result = {k: self._make_json_serializable(v, _seen, _depth + 1) for k, v in obj.items()}
            elif isinstance(obj, list):
                # Process each item in the list
                result = [self._make_json_serializable(item, _seen, _depth + 1) for item in obj]
            elif isinstance(obj, tuple):
                # Convert tuple to list for JSON serialization
                result = [self._make_json_serializable(item, _seen, _depth + 1) for item in obj]
            elif isinstance(obj, set):
                # Convert set to list for JSON serialization
                result = [self._make_json_serializable(item, _seen, _depth + 1) for item in obj]
            elif hasattr(obj, "__dict__"):
                # For other objects with a __dict__
                result = self._make_json_serializable(obj.__dict__, _seen, _depth + 1)
            else:
                # Try to convert to string for non-serializable types
                try:
                    result = str(obj)
                except Exception:
                    result = f"<non-serializable: {type(obj).__name__}>"
        except RecursionError:
            result = f"<recursion-error: {type(obj).__name__}>"
        except Exception as e:
            result = f"<serialization-error: {type(obj).__name__}: {str(e)}>"
        finally:
            # Remove from seen set when we're done processing this object
            if isinstance(obj, (dict, list, tuple, set)) or hasattr(obj, "__dict__"):
                _seen.discard(obj_id)
        
        return result
    
    def _compute_retrieval_quality_metrics(
        self, 
        retrieved_context: List[RetrievedCode], 
        requirement: str
    ) -> RetrievalQualityMetrics:
        """Compute enhanced quality metrics for retrieved context"""
        if not retrieved_context:
            return RetrievalQualityMetrics(
                relevance_score=0.0,
                coverage_score=0.0,
                diversity_score=0.0,
                total_items=0
            )
        
        # Calculate relevance score based on similarity scores
        relevance_scores = [item.similarity for item in retrieved_context if item.similarity > 0]
        avg_relevance = sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0.5
        
        # Calculate coverage score based on collection diversity
        collections_covered = set(item.collection_name for item in retrieved_context)
        expected_collections = {"apex_code", "apex_test_code", "lwc_html_code", "lwc_js_code", "lwc_test_code"}
        coverage_score = len(collections_covered) / len(expected_collections)
        
        # Calculate diversity score based on unique file paths
        unique_files = set(item.file_path for item in retrieved_context if item.file_path)
        diversity_score = min(len(unique_files) / max(len(retrieved_context), 1), 1.0)
        
        # Apply diminishing returns penalty for excessive context
        if len(retrieved_context) > 20:
            # Penalty factor increases with context size beyond optimal
            penalty_factor = 0.9 ** ((len(retrieved_context) - 20) / 10)
            avg_relevance *= penalty_factor
            coverage_score *= penalty_factor
        
        return RetrievalQualityMetrics(
            relevance_score=round(avg_relevance, 3),
            coverage_score=round(coverage_score, 3),
            diversity_score=round(diversity_score, 3),
            total_items=len(retrieved_context)
        )
    
    def _assess_diminishing_returns(
        self, 
        current_metrics: RetrievalQualityMetrics,
        previous_metrics: Optional[RetrievalQualityMetrics] = None
    ) -> bool:
        """Assess if additional retrievals are showing diminishing returns"""
        if not previous_metrics:
            return False
            
        # Check if improvement is minimal
        relevance_improvement = current_metrics.relevance_score - previous_metrics.relevance_score
        coverage_improvement = current_metrics.coverage_score - previous_metrics.coverage_score
        
        # Define thresholds for diminishing returns
        min_relevance_improvement = 0.05  # 5% improvement threshold
        min_coverage_improvement = 0.1    # 10% improvement threshold
        
        # Check for diminishing returns
        if (relevance_improvement < min_relevance_improvement and 
            coverage_improvement < min_coverage_improvement and
            current_metrics.total_items > 15):  # Only after reasonable amount of context
            return True
            
        # Check for context overload
        if current_metrics.total_items > 30:
            return True
            
        return False

    def _extract_json(self, text: str) -> str:
        """Extract JSON content from LLM response"""
        # Look for JSON between triple backticks
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if match:
            return match.group(1).strip()

        # Look for JSON between curly braces if not found in code blocks
        match = re.search(r"(\{[\s\S]*\})", text)
        if match:
            return match.group(1).strip()

        # Look for JSON between square brackets if returning an array
        match = re.search(r"(\[[\s\S]*\])", text)
        if match:
            return match.group(1).strip()

        # If no matches, return the whole text
        return text


# ===============================
# ReACT Agent Implementation with Optimizations
# ===============================


class OptimizedRetrievalMixin:
    """Mixin class with optimized parallel retrieval methods"""

    async def _perform_parallel_initial_retrievals(
        self, state: AgentState, initial_analysis: RequirementAnalysisResult
    ) -> None:
        """Perform initial retrievals in parallel by collection"""
        log_agent_step(
            "RequirementAnalyzer", "Performing initial retrievals in parallel..."
        )

        # Group queries by collection for more efficient retrieval
        collection_queries: Dict[str, List[Dict[str, Any]]] = {}

        for query_info in initial_analysis.initial_queries:
            collection = query_info.collection_type
            query = query_info.query

            if collection not in collection_queries:
                collection_queries[collection] = []

            collection_queries[collection].append(
                {
                    "query": query,
                    "filters": None,  # Initial queries don't typically have filters
                    "top_k": 5,  # Default value
                    "query_intent": "initial_query",
                    "query_iteration": 0,
                }
            )

        # Process each collection's queries in parallel
        retrieval_tasks = []
        for collection, queries in collection_queries.items():
            task = self._process_collection_queries(state, collection, queries)
            retrieval_tasks.append(task)

        # Wait for all retrieval tasks to complete
        if retrieval_tasks:
            await asyncio.gather(*retrieval_tasks)
        else:
            log_agent_step("RequirementAnalyzer", "No initial retrievals to perform")

    async def _perform_parallel_contextual_retrievals(
        self, state: AgentState, context_evaluation: ContextEvaluation, iteration: int
    ) -> None:
        """Perform additional retrievals in parallel by collection with enhanced deduplication"""
        log_agent_step(
            "RequirementAnalyzer",
            f"Performing contextual retrievals in parallel (Iteration {iteration+1})...",
        )

        if not context_evaluation.next_retrievals:
            log_agent_step("RequirementAnalyzer", "No additional retrievals needed")
            return

        # Advanced query deduplication
        unique_retrievals = self._deduplicate_retrieval_queries(
            context_evaluation.next_retrievals, state.completed_retrievals
        )

        if not unique_retrievals:
            log_agent_step(
                "RequirementAnalyzer", 
                "All suggested retrievals are duplicates or too similar to previous queries"
            )
            return

        # Group retrieval suggestions by collection
        collection_queries: Dict[str, List[Dict[str, Any]]] = {}

        for retrieval in unique_retrievals:
            collection = retrieval.collection
            query = retrieval.query
            query_intent = getattr(retrieval, "query_intent", "")

            # Add to collection group
            if collection not in collection_queries:
                collection_queries[collection] = []

            collection_queries[collection].append(
                {
                    "query": query,
                    "filters": retrieval.filters,
                    "top_k": retrieval.top_k,
                    "query_intent": query_intent,
                    "query_iteration": iteration + 1,
                }
            )

        # Process each collection's queries in parallel
        retrieval_tasks = []
        for collection, queries in collection_queries.items():
            task = self._process_collection_queries(state, collection, queries)
            retrieval_tasks.append(task)

        # Wait for all retrieval tasks to complete
        if retrieval_tasks:
            await asyncio.gather(*retrieval_tasks)
            log_agent_step(
                "RequirementAnalyzer",
                f"Completed {len(unique_retrievals)} enhanced retrievals successfully",
            )
        else:
            log_agent_step(
                "RequirementAnalyzer",
                "No new retrievals to perform after enhanced deduplication",
            )

    async def _process_collection_queries(
        self, state: AgentState, collection: str, queries: List[Dict[str, Any]]
    ) -> None:
        """Process multiple queries for a collection in parallel or batch"""
        try:
            # Skip if no queries
            if not queries:
                return

            # Log what we're about to do
            log_agent_step(
                "RequirementAnalyzer",
                f"Processing {len(queries)} queries for collection {collection}",
            )

            start_time = time.time()

            # Get the retriever for this collection
            retriever = self.retriever_factory.get_retriever(
                collection_name=collection,
                state=state.__dict__,
                filter_config=None,  # Will be applied per query
                top_n=30
            )

            # Create a batch of queries
            batch_queries = []
            for query_info in queries:
                log_agent_step(
                    "RequirementAnalyzer",
                    f"Adding to batch: {collection} - {query_info['query']}",
                )
                batch_queries.append({"query": query_info["query"]})

            # Execute batch retrieval
            results = await retriever.batch_invoke(batch_queries)

            if not results:
                log_agent_step(
                    "RequirementAnalyzer",
                    f"No results returned for collection {collection}",
                )
                return

            # Process results
            for query_info in queries:
                query = query_info["query"]
                if query not in results:
                    continue

                # Process docs for this query
                docs_count = 0
                for doc in results.get(query, []):
                    new_retrieval = RetrievedCode(
                        collection_name=collection,
                        file_path=doc.metadata.get("file_path", ""),
                        code_snippet=doc.page_content,
                        similarity=doc.metadata.get("similarity", 0.0),
                        metadata={
                            k: v
                            for k, v in doc.metadata.items()
                            if k not in ["file_path", "similarity"]
                        },
                    )

                    # Use a lock or other synchronization mechanism if needed
                    state.retrieved_context.append(new_retrieval)
                    docs_count += 1

                # Track completed retrieval
                state.completed_retrievals.append(
                    RetrievalAction(
                        collection_name=collection,
                        query=query,
                        filters=query_info.get("filters"),
                        top_k=query_info.get("top_k", 5),
                        query_intent=query_info.get("query_intent", ""),
                        query_iteration=query_info.get("query_iteration", 0),
                    )
                )

                log_agent_step(
                    "RequirementAnalyzer",
                    f"Retrieved {docs_count} documents for {collection} - {query}",
                )

            elapsed_time = time.time() - start_time
            log_agent_step(
                "RequirementAnalyzer",
                f"Completed {len(queries)} queries for {collection} in {elapsed_time:.2f}s",
            )

        except Exception as e:
            log_agent_step(
                "RequirementAnalyzer",
                f"Error processing queries for collection {collection}: {str(e)}",
            )

    async def _filter_retrieved_context(
        self, state: AgentState, requirement: str
    ) -> None:
        """Filter retrieved context to keep only the most relevant items"""
        if len(state.retrieved_context) <= 30:
            # Don't filter if we have a reasonable amount
            return

        log_agent_step(
            "RequirementAnalyzer",
            f"Filtering {len(state.retrieved_context)} context items for relevance...",
        )

        try:
            # Create a simple relevance prompt
            relevance_prompt = f"""
            Rate how relevant this code snippet is to the requirement on a scale from 0-10.
            
            Requirement: {requirement}
            
            Code Snippet:
            ```
            {{code}}
            ```
            
            Return ONLY a number from 0-10, with 10 being most relevant.
            """

            # Process in batches to avoid overloading the LLM
            batch_size = 10
            all_batches = [
                state.retrieved_context[i : i + batch_size]
                for i in range(0, len(state.retrieved_context), batch_size)
            ]

            # Process each batch
            for batch_index, batch in enumerate(all_batches):
                log_agent_step(
                    "RequirementAnalyzer",
                    f"Filtering batch {batch_index+1}/{len(all_batches)}",
                )

                batch_scores = []

                # Score each snippet
                for i, context in enumerate(batch):
                    try:
                        # Insert the code into the prompt
                        context_prompt = relevance_prompt.replace(
                            "{code}", context.code_snippet[:500]
                        )

                        # Get a relevance score
                        response = await self.llm.llm.ainvoke(context_prompt)

                        # Try to extract just the number
                        score = 0
                        try:
                          # Extract first number from the response
                          import re

                          score_match = re.search(r"\b([0-9]|10)\b", response)
                          if score_match:
                              score = int(score_match.group(1))
                          else:
                              score = 5  # Default to middle if no number found
                        except:
                          score = 5  # Default to middle score on error

                        batch_scores.append((i, score, context))
                    except:
                        # If scoring fails, give a middle score to this item
                        batch_scores.append((i, 5, context))

                # Sort this batch by score
                batch_scores.sort(key=lambda x: x[1], reverse=True)

                # Mark the scores for this batch
                for i, (orig_index, score, context) in enumerate(batch_scores):
                    # Store the score in the context metadata for later use
                    context.metadata["relevance_score"] = score

            # Now sort all contexts by relevance score and keep only the top items
            state.retrieved_context.sort(
                key=lambda x: x.metadata.get("relevance_score", 0), reverse=True
            )

            # Keep only the top 30 most relevant items
            if len(state.retrieved_context) > 30:
                log_agent_step(
                    "RequirementAnalyzer",
                    f"Keeping top 30 most relevant context items out of {len(state.retrieved_context)}",
                )
                state.retrieved_context = state.retrieved_context[:30]

        except Exception as e:
            log_agent_step(
                "RequirementAnalyzer",
                f"Error during context filtering, keeping all: {str(e)}",
            )

    def _deduplicate_retrieval_queries(
        self, 
        new_retrievals: List[RetrievalSuggestion], 
        completed_retrievals: List[RetrievalAction]
    ) -> List[RetrievalSuggestion]:
        """Advanced query deduplication using semantic similarity and pattern matching"""
        unique_retrievals = []
        
        # Create lookup of completed queries for efficient checking
        completed_queries = {
            (r.collection_name, r.query.lower().strip()) for r in completed_retrievals
        }
        
        # Extract normalized queries for similarity comparison
        completed_query_texts = [r.query.lower().strip() for r in completed_retrievals]
        
        for retrieval in new_retrievals:
            normalized_query = retrieval.query.lower().strip()
            collection_query_key = (retrieval.collection, normalized_query)
            
            # Check for exact duplicates
            if collection_query_key in completed_queries:
                continue
                
            # Check for semantic similarity using simple overlap heuristics
            if self._is_query_too_similar(normalized_query, completed_query_texts):
                continue
                
            # Check for pattern-based duplicates (e.g., "show me X" vs "get X")
            if self._is_query_pattern_duplicate(normalized_query, completed_query_texts):
                continue
                
            unique_retrievals.append(retrieval)
            completed_query_texts.append(normalized_query)  # Add to avoid internal duplicates
            
        return unique_retrievals
    
    def _is_query_too_similar(self, query: str, existing_queries: List[str], threshold: float = 0.8) -> bool:
        """Check if query is too similar to existing queries using word overlap"""
        query_words = set(query.split())
        
        for existing_query in existing_queries:
            existing_words = set(existing_query.split())
            
            # Calculate Jaccard similarity (intersection / union)
            if not query_words or not existing_words:
                continue
                
            intersection = len(query_words.intersection(existing_words))
            union = len(query_words.union(existing_words))
            
            if union > 0:
                similarity = intersection / union
                if similarity >= threshold:
                    return True
                    
        return False
    
    def _is_query_pattern_duplicate(self, query: str, existing_queries: List[str]) -> bool:
        """Check for pattern-based duplicates using common query patterns"""
        # Normalize common query patterns
        def normalize_query_pattern(q: str) -> str:
            # Remove common prefixes/suffixes
            patterns_to_remove = [
                r'\b(show me|get|find|search for|look for|retrieve)\b',
                r'\b(code|examples?|samples?|snippets?)\b',
                r'\b(in salesforce|salesforce|apex|lwc)\b'
            ]
            
            normalized = q
            for pattern in patterns_to_remove:
                import re
                normalized = re.sub(pattern, '', normalized, flags=re.IGNORECASE)
            
            # Clean up extra spaces
            normalized = ' '.join(normalized.split())
            return normalized.strip()
        
        normalized_query = normalize_query_pattern(query)
        
        # If normalization results in very short or empty string, it's likely a duplicate pattern
        if len(normalized_query) < 3:
            return True
            
        for existing_query in existing_queries:
            normalized_existing = normalize_query_pattern(existing_query)
            
            # Check if the core intent is the same after normalization
            if normalized_query == normalized_existing:
                return True
                
        return False
        

class RequirementAnalyzerAgent:
    """ReACT (Reasoning and Acting) agent for requirement analysis with performance optimizations"""

    def __init__(self, max_iterations: int = 3, retriever_factory=None):
        """Initialize the agent with its components"""
        self.llm = LLMInterface()
        self.retriever_factory = (
            retriever_factory if retriever_factory else code_retriever_factory
        )
        self.max_iterations = max_iterations

    async def analyze_requirement(
        self, requirement_text: str, supporting_docs: List[str], selected_model: Optional[str] = None
    ) -> RequirementAnalysis:
        """Main entry point to analyze a requirement and generate tasks - Optimized Version"""
        start_time = time.time()

        # Track performance metrics
        performance_metrics = {
            "stage_timings": {},
            "retrieval_counts": {},
            "total_time": 0,
        }

        # Initialize agent state
        state = AgentState(
            requirement_text=requirement_text,
            supporting_docs=supporting_docs,
            retrieved_context=[],
            analysis_steps=[],
            current_step=0,
            missing_information=[],
            completed_retrievals=[],
            iteration_metrics=[],  # Initialize metrics tracking
            selected_model=selected_model,  # Add selected model to state
        )

        # Set the selected model if provided
        original_model = None
        if selected_model:
            original_model = llm_provider.get_current_model()
            llm_provider.set_model(selected_model)
        
        # Step 1: Initial requirement analysis - same as before, no parallelization needed
        stage_start = time.time()
        log_agent_step(
            "RequirementAnalyzer", "Analyzing requirement and supporting documents..."
        )
        initial_analysis = await self.llm.analyze_requirement(
            requirement_text, supporting_docs
        )
        performance_metrics["stage_timings"]["initial_analysis"] = (
            time.time() - stage_start
        )

        # Make analysis result JSON serializable
        json_serializable_result = self.llm._make_json_serializable(initial_analysis)
        state.analysis_steps.append(
            {"step": "initial_analysis", "result": json_serializable_result}
        )

        # Step 2: Initial retrievals based on the analysis - implemented sequentially
        stage_start = time.time()
        log_agent_step("RequirementAnalyzer", "Performing initial retrievals...")

        # Group queries by collection for more efficient retrieval
        collection_queries = {}
        for query_info in initial_analysis.initial_queries:
            collection = query_info.collection_type
            query = query_info.query

            if collection not in collection_queries:
                collection_queries[collection] = []

            collection_queries[collection].append(
                {
                    "query": query,
                    "filters": None,  # Initial queries don't typically have filters
                    "top_k": 5,  # Default value
                    "query_intent": "initial_query",
                    "query_iteration": 0,
                }
            )

        # Process each collection's queries sequentially
        for collection, queries in collection_queries.items():
            for query_info in queries:
                log_agent_step(
                    "RequirementAnalyzer",
                    f"Retrieving from {collection}: {query_info['query']}",
                )

                # Create specialized retriever based on collection
                retriever = self.retriever_factory.get_retriever(
                    collection_name=collection,
                    state=state.__dict__,
                    filter_config=query_info["filters"],
                    top_n=30
                )

                # Execute query and convert results to RetrievedCode objects
                results = await retriever.batch_invoke([{"query": query_info["query"]}])
                if not results:
                    continue

                # Process and store results
                for doc in results.get(query_info["query"], []):
                    retrieval = RetrievedCode(
                        collection_name=collection,
                        file_path=doc.metadata.get("file_path", ""),
                        code_snippet=doc.page_content,
                        similarity=doc.metadata.get("similarity", 0.0),
                        metadata={
                            k: v
                            for k, v in doc.metadata.items()
                            if k not in ["file_path", "similarity"]
                        },
                    )
                    state.retrieved_context.append(retrieval)

                # Track initial retrieval action
                state.completed_retrievals.append(
                    RetrievalAction(
                        collection_name=collection,
                        query=query_info["query"],
                        filters=query_info["filters"],
                        top_k=query_info["top_k"],
                        query_intent=query_info["query_intent"],
                        query_iteration=query_info["query_iteration"],
                    )
                )

        performance_metrics["stage_timings"]["initial_retrievals"] = (
            time.time() - stage_start
        )
        performance_metrics["retrieval_counts"]["initial"] = len(
            state.retrieved_context
        )

        # Step 3-N: Iterative context evaluation and retrieval
        newly_retrieved_in_previous_iteration = 0  # Track for context evaluation
        for iteration in range(self.max_iterations):
            iteration_start = time.time()
            state.current_step = iteration + 3
            
            # Track context before this iteration to calculate new retrievals
            context_before_iteration = len(state.retrieved_context)

            log_agent_step(
                "RequirementAnalyzer",
                f"Evaluating context sufficiency (Iteration {iteration+1})...",
            )

            # Evaluate if we have enough information
            context_eval_start = time.time()
            analysis_with_history = {
                "initial_analysis": self.llm._make_json_serializable(initial_analysis),
                "analysis_steps": state.analysis_steps,
                "missing_information": state.missing_information,
                "completed_retrievals": [
                    {"collection": r.collection_name, "query": r.query}
                    for r in state.completed_retrievals
                ],
            }

            # Enhanced context evaluation with smart stopping criteria
            context_evaluation = await self.llm.evaluate_context(
                requirement=requirement_text,
                current_context=state.retrieved_context,
                analysis_so_far=analysis_with_history,
                newly_retrieved_count=newly_retrieved_in_previous_iteration,
            )
            performance_metrics["stage_timings"][f"context_evaluation_{iteration}"] = (
                time.time() - context_eval_start
            )

            # Store metrics for this iteration for diminishing returns detection
            current_metrics = self.llm._compute_retrieval_quality_metrics(state.retrieved_context, requirement_text)
            state.iteration_metrics.append(current_metrics)
            
            # Check for diminishing returns if we have previous metrics
            previous_metrics = state.iteration_metrics[-2] if len(state.iteration_metrics) > 1 else None
            has_diminishing_returns = self.llm._assess_diminishing_returns(current_metrics, previous_metrics)

            # Make context evaluation JSON serializable
            json_serializable_context = self.llm._make_json_serializable(
                context_evaluation
            )
            state.analysis_steps.append(
                {
                    "step": f"context_evaluation_{iteration}",
                    "result": json_serializable_context,
                }
            )

            # Simple and explicit stopping criteria:
            # 1. Stop only if there are NO missing information items AND NO next retrievals
            # 2. OR if we have completed 3 iterations (regardless of sufficiency level)
            # 3. OR if diminishing returns are detected
            
            has_missing_info = bool(context_evaluation.missing_information)
            has_next_retrievals = bool(context_evaluation.next_retrievals)
            
            # Override LLM's sufficiency assessment if there are still missing items or next retrievals
            if has_missing_info or has_next_retrievals:
                # Force continue if we have missing info or next retrievals, unless max iterations reached
                truly_sufficient = False
                log_agent_step(
                    "RequirementAnalyzer",
                    f"Continuing iteration - Missing info: {len(context_evaluation.missing_information) if has_missing_info else 0}, Next retrievals: {len(context_evaluation.next_retrievals) if has_next_retrievals else 0}",
                )
            else:
                # Only consider sufficient if NO missing info AND NO next retrievals
                truly_sufficient = True
                log_agent_step(
                    "RequirementAnalyzer",
                    "No missing information or next retrievals - context is truly sufficient",
                )
            
            # Stop immediately only if truly sufficient OR diminishing returns
            if truly_sufficient:
                log_agent_step(
                    "RequirementAnalyzer",
                    "Context is complete with no missing information or pending retrievals. Moving to task generation...",
                )
                break
            elif has_diminishing_returns:
                log_agent_step(
                    "RequirementAnalyzer",
                    "Diminishing returns detected in retrieval quality. Moving to task generation...",
                )
                break
            
            # Continue until 3 iterations are completed (0, 1, 2)
            elif iteration >= 2:  # This means we've completed 3 iterations
                log_agent_step(
                    "RequirementAnalyzer",
                    "Completed 3 iterations. Moving to task generation with available context...",
                )
                break
            
            # Log the context evaluation results with enhanced metrics
            log_agent_step(
                "RequirementAnalyzer",
                f"Context evaluation - Level: {context_evaluation.sufficiency_level.value}, "
                f"Quality: {current_metrics.relevance_score:.2f}, "
                f"Coverage: {current_metrics.coverage_score:.2f}, "
                f"Items: {len(state.retrieved_context)} "
                f"({'diminishing returns' if has_diminishing_returns else 'improving'})"
            )

            # Perform additional retrievals
            retrieval_start = time.time()
            log_agent_step(
                "RequirementAnalyzer",
                "Need more information. Performing additional retrievals...",
            )
            
            # Log the evolution of missing information for debugging
            previous_missing = state.missing_information.copy() if state.missing_information else []
            new_missing = context_evaluation.missing_information
            
            log_agent_step(
                "RequirementAnalyzer",
                f"Missing information evolution - Previous: {len(previous_missing)} items, New: {len(new_missing)} items",
            )
            
            # Show what changed in missing information
            if previous_missing and new_missing:
                satisfied_items = [item for item in previous_missing if item not in new_missing]
                new_items = [item for item in new_missing if item not in previous_missing]
                
                if satisfied_items:
                    log_agent_step(
                        "RequirementAnalyzer",
                        f"Information now satisfied: {satisfied_items}",
                    )
                if new_items:
                    log_agent_step(
                        "RequirementAnalyzer", 
                        f"New missing information identified: {new_items}",
                    )
            
            # Check for progress - if missing information is getting MORE specific or reducing, that's good
            missing_info_progress = len(new_missing) <= len(previous_missing)
            substantial_change = len(satisfied_items) > 0 if previous_missing and new_missing else True
            
            log_agent_step(
                "RequirementAnalyzer",
                f"Progress indicators - Missing info reducing: {missing_info_progress}, Substantial change: {substantial_change}",
            )
            
            state.missing_information = context_evaluation.missing_information

            # Deduplicate missing information to prevent tracking the same items
            if state.missing_information:
                unique_missing = []
                seen_missing = set()
                for item in state.missing_information:
                    item_key = item.lower().strip()
                    if item_key not in seen_missing:
                        unique_missing.append(item)
                        seen_missing.add(item_key)
                state.missing_information = unique_missing
                
                if len(unique_missing) < len(context_evaluation.missing_information):
                    log_agent_step(
                        "RequirementAnalyzer",
                        f"Deduplicated missing information: {len(context_evaluation.missing_information)} -> {len(unique_missing)} items",
                    )

            # Process each retrieval suggestion with enhanced duplicate detection
            total_new_retrievals = 0
            executed_queries_this_iteration = set()
            
            for retrieval in context_evaluation.next_retrievals:
                collection = retrieval.collection
                query = retrieval.query
                query_intent = getattr(retrieval, "query_intent", "")
                
                # Create a more comprehensive duplicate check
                query_signature = f"{collection}::{query.lower().strip()}"
                intent_signature = f"{collection}::{query_intent.lower().strip()}" if query_intent else ""

                # Check if this exact query was already executed this iteration
                if query_signature in executed_queries_this_iteration:
                    log_agent_step(
                        "RequirementAnalyzer",
                        f"Skipping duplicate query in same iteration: {collection} - {query}",
                    )
                    continue

                # Check if this is a duplicate query from previous iterations
                duplicate = False
                for previous_retrieval in state.completed_retrievals:
                    prev_query_sig = f"{previous_retrieval.collection_name}::{previous_retrieval.query.lower().strip()}"
                    prev_intent_sig = f"{previous_retrieval.collection_name}::{getattr(previous_retrieval, 'query_intent', '').lower().strip()}" if getattr(previous_retrieval, 'query_intent', '') else ""
                    
                    if (query_signature == prev_query_sig or 
                        (intent_signature and intent_signature == prev_intent_sig) or
                        (query.lower().strip() == previous_retrieval.query.lower().strip() and collection == previous_retrieval.collection_name)):
                        duplicate = True
                        break

                if duplicate:
                    log_agent_step(
                        "RequirementAnalyzer",
                        f"Skipping duplicate retrieval from previous iterations: {collection} - {query}",
                    )
                    continue

                # Mark this query as executed in this iteration
                executed_queries_this_iteration.add(query_signature)

                log_agent_step(
                    "RequirementAnalyzer",
                    f"Executing retrieval {iteration+1}: {collection} - {query}",
                )

                # Get specialized retriever
                retriever = self.retriever_factory.get_retriever(
                    collection_name=collection,
                    state=state.__dict__,
                    filter_config=retrieval.filters,
                    top_n=30
                )

                # Execute retrieval
                results = await retriever.batch_invoke([{"query": query}])
                results_count = 0
                
                if results:
                    # Process and store results
                    for doc in results.get(query, []):
                        new_retrieval = RetrievedCode(
                            collection_name=collection,
                            file_path=doc.metadata.get("file_path", ""),
                            code_snippet=doc.page_content,
                            similarity=doc.metadata.get("similarity", 0.0),
                            metadata={
                                k: v
                                for k, v in doc.metadata.items()
                                if k not in ["file_path", "similarity"]
                            },
                        )
                        state.retrieved_context.append(new_retrieval)
                        results_count += 1
                
                log_agent_step(
                    "RequirementAnalyzer",
                    f"Retrieved {results_count} results for query: {query}",
                )
                total_new_retrievals += results_count

                # Track completed retrieval (even if no results)
                state.completed_retrievals.append(
                    RetrievalAction(
                        collection_name=collection,
                        query=query,
                        filters=retrieval.filters,
                        top_k=retrieval.top_k,
                        query_intent=query_intent,
                        query_iteration=iteration + 1,
                    )
                )

            # Log total new retrievals for this iteration
            log_agent_step(
                "RequirementAnalyzer",
                f"Iteration {iteration+1} completed with {total_new_retrievals} new retrievals",
            )
            
            # Check if we're making progress - improved logic
            # Stop if no new retrievals AND (missing info unchanged OR we have enough context)
            no_progress = (total_new_retrievals == 0 and 
                          (new_missing == previous_missing or 
                           (not missing_info_progress and not substantial_change)))
            
            if no_progress:
                log_agent_step(
                    "RequirementAnalyzer",
                    "No meaningful progress in this iteration. Moving to task generation...",
                )
                break

            performance_metrics["stage_timings"][
                f"contextual_retrievals_{iteration}"
            ] = (time.time() - retrieval_start)
            performance_metrics["retrieval_counts"][f"iteration_{iteration}"] = len(
                state.retrieved_context
            )
            
            # Update newly retrieved count for next iteration's context evaluation
            newly_retrieved_in_previous_iteration = total_new_retrievals

            # Check if we've exceeded max iterations
            if iteration == self.max_iterations - 1:
                log_agent_step(
                    "RequirementAnalyzer",
                    "Maximum iterations reached. Moving to task generation...",
                )

            # Record total iteration time
            performance_metrics["stage_timings"][f"iteration_{iteration}_total"] = (
                time.time() - iteration_start
            )

        # Optional: Filter context if we have too many items - helps with token limits
        if len(state.retrieved_context) > 30:
            filter_start = time.time()
            # Just take the most recent items as a simple approach instead of scoring
            state.retrieved_context = state.retrieved_context[-30:]
            performance_metrics["stage_timings"]["context_filtering"] = (
                time.time() - filter_start
            )
            performance_metrics["retrieval_counts"]["after_filtering"] = len(
                state.retrieved_context
            )

        # Step 4: Generate tasks with chunked approach
        task_start = time.time()
        log_agent_step("RequirementAnalyzer", "Generating development tasks...")
        tasks = await self.llm.generate_tasks_chunked(
            requirement=requirement_text,
            retrieved_context=state.retrieved_context,
            analysis={"steps": state.analysis_steps},
        )
        performance_metrics["stage_timings"]["task_generation"] = (
            time.time() - task_start
        )

        # Step 5: Create final analysis
        final_start = time.time()
        log_agent_step("RequirementAnalyzer", "Creating final analysis...")
        final_analysis = await self.llm.create_final_analysis(
            requirement=requirement_text,
            supporting_docs=supporting_docs,
            retrieved_context=state.retrieved_context,
            tasks=tasks,
            analysis_steps=state.analysis_steps,
        )
        performance_metrics["stage_timings"]["final_analysis"] = (
            time.time() - final_start
        )

        # Calculate total time
        total_time = time.time() - start_time
        performance_metrics["total_time"] = total_time

        log_agent_step(
            "RequirementAnalyzer",
            f"Requirement analysis completed in {total_time:.2f}s. Performance metrics: {performance_metrics}",
        )

        # Restore the original model if it was changed
        if original_model:
            llm_provider.set_model(original_model)

        return final_analysis
