from typing import Dict, List, Optional, Any, Tuple, Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document
from langchain_core.callbacks.manager import adispatch_custom_event
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from src.core.types import AgentState
from src.utils.logging import log_agent_step, log_state_update
from src.core.context_manager import ContextManager
from src.core.llm import LLMProvider
from src.retrievers.factory import CodeRetrieverFactory
from src.core.contexual_chunk_manager import ContextualChunkManager
from src.utils.code_utils import process_document_metadata
import asyncio
import json
import re

llm_provider = LLMProvider()
query_llm = llm_provider.query_llm
eval_llm = llm_provider.gen_llm

# Structured output models for dynamic stage evaluation
class CompletedAspect(BaseModel):
    """Represents an aspect of the original query that has been completed"""
    aspect: str = Field(description="What aspect has been completed")
    coverage_quality: float = Field(description="Quality of coverage 0.0-1.0", ge=0.0, le=1.0)
    stage_that_completed: int = Field(description="Which stage completed this aspect")


class RemainingAspect(BaseModel):
    """Represents an aspect that still needs to be addressed"""
    aspect: str = Field(description="What still needs to be done")
    estimated_effort: float = Field(description="Estimated effort 0.0-1.0", ge=0.0, le=1.0)
    priority: Literal["high", "medium", "low"] = Field(description="Priority level")


class StageProgressEvaluation(BaseModel):
    """Evaluation of current progress after a stage completion"""
    overall_completion_percentage: float = Field(description="Overall progress 0.0-1.0", ge=0.0, le=1.0)
    original_query_satisfaction: float = Field(description="How well original query is satisfied 0.0-1.0", ge=0.0, le=1.0)
    completed_aspects: List[CompletedAspect] = Field(description="Aspects that have been completed")
    remaining_aspects: List[RemainingAspect] = Field(description="Aspects that still need work")
    stage_quality_score: float = Field(description="Quality of the current stage output 0.0-1.0", ge=0.0, le=1.0)
    cumulative_quality_score: float = Field(description="Overall quality across all stages 0.0-1.0", ge=0.0, le=1.0)
    
    
class StageOptimization(BaseModel):
    """Recommendations for optimizing remaining stages"""
    action: Literal["continue", "modify", "skip", "merge", "add"] = Field(description="Recommended action")
    stage_id: int = Field(description="Which stage this applies to")
    modified_query: Optional[str] = Field(description="Modified query if action is modify")
    modified_description: Optional[str] = Field(description="Modified description if action is modify")
    merge_with_stage: Optional[int] = Field(description="Stage to merge with if action is merge")
    reason: str = Field(description="Explanation for the recommendation")
    estimated_time_saved: float = Field(description="Estimated time saved 0.0-1.0", ge=0.0, le=1.0)


class DynamicStageUpdate(BaseModel):
    """Complete dynamic stage evaluation and recommendations"""
    should_update_plan: bool = Field(description="Whether the stage plan should be updated")
    overall_assessment: str = Field(description="Overall assessment of progress")
    stage_optimizations: List[StageOptimization] = Field(description="Specific optimizations for remaining stages")
    estimated_total_time_saved: float = Field(description="Total estimated time saved 0.0-1.0", ge=0.0, le=1.0)
    quality_improvement_potential: float = Field(description="Potential quality improvement 0.0-1.0", ge=0.0, le=1.0)


class StageRedundancyAnalysis(BaseModel):
    """Analysis of redundancy between current results and upcoming stages"""
    redundant_stages: List[int] = Field(description="Stage IDs that are now redundant")
    overlapping_aspects: List[str] = Field(description="Aspects that overlap between stages")
    consolidation_opportunities: List[str] = Field(description="Opportunities to consolidate stages")


# Prompts for dynamic stage evaluation
STAGE_PROGRESS_EVALUATION_PROMPT = """You are an expert Salesforce development supervisor analyzing the progress of a multi-stage task execution. 

Your job is to evaluate how much of the ORIGINAL user query has been satisfied by the cumulative results from all completed stages, and assess what still needs to be done.

## Analysis Framework:

1. **Original Query Analysis**: Understand what the user originally asked for
2. **Cumulative Progress Assessment**: Analyze what has been accomplished across all stages
3. **Remaining Work Identification**: Identify what aspects still need attention
4. **Quality Assessment**: Evaluate the quality of work completed so far

## Key Principles:

- Focus on the ORIGINAL user intent, not just the individual stage goals
- Consider how stages build upon each other
- Identify genuine redundancies vs. complementary work
- Assess both functional completeness and quality
- Consider production readiness

## Evaluation Criteria:

**Completion Percentage**: How much of the original query is functionally complete?
- 0.0-0.3: Basic structure only
- 0.3-0.6: Core functionality present but incomplete
- 0.6-0.8: Most functionality complete, minor gaps
- 0.8-0.95: Nearly complete, minor polish needed
- 0.95-1.0: Fully complete and production ready

**Quality Scoring**:
- Code correctness and best practices
- Error handling and edge cases
- Documentation and maintainability
- Integration and compatibility

Return a structured analysis of the current progress and remaining work."""


STAGE_REDUNDANCY_PROMPT = """You are analyzing potential redundancy between completed work and upcoming planned stages.

## Your Task:
1. Compare what has been accomplished in completed stages
2. Analyze what upcoming stages are planned to do
3. Identify genuine redundancies, overlaps, and consolidation opportunities
4. Distinguish between redundant work and complementary enhancements

## Redundancy Types:
- **Full Redundancy**: Upcoming stage completely covered by previous work
- **Partial Overlap**: Some aspects already handled, others still needed
- **Enhanced Coverage**: Previous work exceeded expectations and covered future stages
- **Complementary Work**: Different aspects of the same feature area

## Consider:
- Quality of existing implementation vs. planned stage scope
- Whether "redundant" work would actually improve quality
- Integration benefits of planned stages
- User's explicit requests vs. implicit assumptions

Return specific analysis of redundant stages and consolidation opportunities."""


DYNAMIC_STAGE_UPDATE_PROMPT = """You are a strategic supervisor making intelligent decisions about optimizing remaining stages based on actual progress.

## Your Decision Framework:

1. **Continue**: Stage is still needed as planned
2. **Modify**: Adjust stage scope based on what's been completed  
3. **Skip**: Stage is now completely unnecessary
4. **Merge**: Combine with another stage for efficiency
5. **Add**: New stage needed based on discovered requirements

## Optimization Principles:
- Maximize efficiency while maintaining quality
- Respect explicit user requirements
- Avoid unnecessary repetition
- Enhance integration between components
- Maintain logical flow and dependencies

## Quality Considerations:
- Would skipping compromise the final result?
- Would modification improve the outcome?
- Would merging create better integration?
- Are there new opportunities for enhancement?

## Time/Effort Estimation:
- How much time would each optimization save?
- What's the risk/benefit ratio of each change?
- Which optimizations provide the highest value?

Return strategic recommendations for optimizing the remaining execution plan."""


# Legacy prompt for compatibility
EVALUATION_PROMPT = """You are an expert Salesforce code reviewer tasked with evaluating and improving code responses. Analyze the response for:

1. Correctness & Completeness
2. Best Practices & Patterns
3. Error Handling & Edge Cases
4. Documentation & Comments
5. Production Readiness

Determine if the response needs improvement. If improvements are needed, specify:
1. What aspects need enhancement
2. What additional information is needed
3. Which collections would contain relevant information

Return a JSON response in this format:
{
    "needs_improvement": true/false,
    "evaluation": {
        "correctness": 0-10,
        "completeness": 0-10,
        "best_practices": 0-10,
        "error_handling": 0-10,
        "documentation": 0-10
    },
    "improvements_needed": [
        {
            "aspect": "what needs improvement",
            "required_info": "what information is needed",
            "collection": "which collection to query",
            "query": "specific search query"
        }
    ],
    "is_production_ready": true/false
}"""


async def evaluate_stage_progress(
    state: AgentState, config: RunnableConfig = None
) -> Command[Literal["stage_processor", "error_handler"]]:
    """
    Evaluate the progress after a stage completion and assess how much of the original query is satisfied.
    This is the core function for dynamic stage evaluation.
    """
    log_agent_step("Stage Progress Evaluator", "Evaluating cumulative progress and remaining work")

    try:
        # Dispatch progress event
        await adispatch_custom_event(
            "agent_progress",
            {
                "chunk": "Evaluating stage progress and optimizing plan...",
                "details": {
                    "description": "Analyzing completed work and optimizing remaining stages",
                    "response": "I'm analyzing what we've accomplished so far and determining how to optimize the remaining steps for maximum efficiency and quality.",
                },
            },
            config=config,
        )

        # Get essential state information
        original_query = state.get("original_query", "")
        current_stage_index = state.get("current_stage_index", 0)
        stages = state.get("supervisor_stages", [])
        stage_results = state.get("stage_results", [])
        
        if not original_query or not stages:
            return Command(
                update={
                    "error_state": {
                        "message": "Missing essential state for stage evaluation",
                        "location": "evaluate_stage_progress"
                    }
                },
                goto="error_handler"
            )

        # Build comprehensive progress context
        progress_context = _build_progress_context(
            original_query, current_stage_index, stages, stage_results
        )

        # Evaluate current progress
        messages = [
            SystemMessage(content=STAGE_PROGRESS_EVALUATION_PROMPT),
            HumanMessage(content=progress_context)
        ]

        structured_llm = eval_llm.with_structured_output(StageProgressEvaluation)
        progress_eval = await structured_llm.ainvoke(messages, config=config)

        log_agent_step(
            "Progress Evaluation", 
            f"Overall completion: {progress_eval.overall_completion_percentage:.1%}, "
            f"Query satisfaction: {progress_eval.original_query_satisfaction:.1%}"
        )

        # Store evaluation results
        evaluation_data = {
            "stage_id": current_stage_index + 1,
            "evaluation": progress_eval.model_dump(),
            "timestamp": asyncio.get_event_loop().time()
        }

        # Update state with evaluation
        stage_evaluations = state.get("stage_evaluations", [])
        stage_evaluations.append(evaluation_data)

        # Dispatch detailed progress update
        await adispatch_custom_event(
            "agent_progress",
            {
                "chunk": f"Stage evaluation complete - {progress_eval.overall_completion_percentage:.1%} of original query satisfied",
                "details": {
                    "description": f"Progress analysis after stage {current_stage_index + 1}",
                    "response": f"📊 **Progress Analysis Complete**\n\n"
                              f"✅ **Overall Completion**: {progress_eval.overall_completion_percentage:.1%}\n"
                              f"🎯 **Original Query Satisfaction**: {progress_eval.original_query_satisfaction:.1%}\n"
                              f"⭐ **Stage Quality Score**: {progress_eval.stage_quality_score:.1%}\n"
                              f"📈 **Cumulative Quality**: {progress_eval.cumulative_quality_score:.1%}\n\n"
                              f"**Completed Aspects**: {len(progress_eval.completed_aspects)}\n"
                              f"**Remaining Work**: {len(progress_eval.remaining_aspects)} items\n\n"
                              f"Now analyzing if remaining stages can be optimized...",
                    "taskId": state.get("supervisor_task_id"),
                    "stageId": current_stage_index + 1,
                    "taskType": "stage_evaluation",
                    "taskStatus": "in_progress",
                    "progressMetrics": {
                        "overallCompletion": progress_eval.overall_completion_percentage,
                        "querySatisfaction": progress_eval.original_query_satisfaction,
                        "stageQuality": progress_eval.stage_quality_score,
                        "cumulativeQuality": progress_eval.cumulative_quality_score,
                        "completedAspects": len(progress_eval.completed_aspects),
                        "remainingAspects": len(progress_eval.remaining_aspects)
                    }
                },
            },
            config=config,
        )

        return Command(
            update={
                "stage_evaluations": stage_evaluations,
                "current_progress_evaluation": progress_eval.model_dump(),
                "cumulative_progress": progress_eval.overall_completion_percentage
            },
            goto="stage_processor"
        )

    except Exception as e:
        log_agent_step("Stage Progress Evaluator", f"Error in progress evaluation: {str(e)}")
        return Command(
            update={
                "error_state": {
                    "message": f"Error in stage progress evaluation: {str(e)}",
                    "location": "evaluate_stage_progress"
                }
            },
            goto="error_handler"
        )


async def analyze_stage_redundancy(
    state: AgentState, config: RunnableConfig = None
) -> Dict:
    """
    Analyze redundancy between completed work and upcoming stages.
    Returns analysis data for use by the dynamic stage update function.
    """
    log_agent_step("Redundancy Analyzer", "Analyzing stage redundancy and optimization opportunities")

    try:
        # Get state information
        stages = state.get("supervisor_stages", [])
        stage_results = state.get("stage_results", [])
        current_stage_index = state.get("current_stage_index", 0)
        
        # Build redundancy analysis context
        redundancy_context = _build_redundancy_context(stages, stage_results, current_stage_index)

        # Analyze redundancy
        messages = [
            SystemMessage(content=STAGE_REDUNDANCY_PROMPT),
            HumanMessage(content=redundancy_context)
        ]

        structured_llm = eval_llm.with_structured_output(StageRedundancyAnalysis)
        redundancy_analysis = await structured_llm.ainvoke(messages, config=config)

        log_agent_step(
            "Redundancy Analysis",
            f"Found {len(redundancy_analysis.redundant_stages)} redundant stages, "
            f"{len(redundancy_analysis.consolidation_opportunities)} consolidation opportunities"
        )

        return redundancy_analysis.model_dump()

    except Exception as e:
        log_agent_step("Redundancy Analyzer", f"Error in redundancy analysis: {str(e)}")
        return {
            "redundant_stages": [],
            "overlapping_aspects": [],
            "consolidation_opportunities": []
        }


async def generate_dynamic_stage_update(
    state: AgentState, config: RunnableConfig = None
) -> Dict:
    """
    Generate intelligent recommendations for optimizing remaining stages based on progress evaluation.
    """
    log_agent_step("Dynamic Stage Optimizer", "Generating intelligent stage optimizations")

    try:
        # Dispatch optimization analysis event
        await adispatch_custom_event(
            "agent_progress",
            {
                "chunk": "Analyzing optimization opportunities...",
                "details": {
                    "description": "Determining if remaining stages can be optimized",
                    "response": "Analyzing completed work to identify opportunities for optimizing, merging, or skipping remaining stages while maintaining quality.",
                },
            },
            config=config,
        )

        # Get evaluation and redundancy data
        progress_eval = state.get("current_progress_evaluation", {})
        redundancy_analysis = await analyze_stage_redundancy(state, config)
        
        # Build optimization context
        optimization_context = _build_optimization_context(
            state, progress_eval, redundancy_analysis
        )

        # Generate optimization recommendations
        messages = [
            SystemMessage(content=DYNAMIC_STAGE_UPDATE_PROMPT),
            HumanMessage(content=optimization_context)
        ]

        structured_llm = eval_llm.with_structured_output(DynamicStageUpdate)
        stage_update = await structured_llm.ainvoke(messages, config=config)

        log_agent_step(
            "Stage Optimization",
            f"Should update plan: {stage_update.should_update_plan}, "
            f"Optimizations: {len(stage_update.stage_optimizations)}, "
            f"Estimated time saved: {stage_update.estimated_total_time_saved:.1%}"
        )

        # Dispatch optimization results
        if stage_update.should_update_plan:
            optimization_summary = []
            for opt in stage_update.stage_optimizations:
                optimization_summary.append(f"• **Stage {opt.stage_id}**: {opt.action} - {opt.reason}")
            
            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": f"Plan optimization identified - {stage_update.estimated_total_time_saved:.1%} time savings possible",
                    "details": {
                        "description": "Intelligent stage optimization recommendations",
                        "response": f"🚀 **Optimization Analysis Complete**\n\n"
                                  f"**Should Update Plan**: {'Yes' if stage_update.should_update_plan else 'No'}\n"
                                  f"**Estimated Time Saved**: {stage_update.estimated_total_time_saved:.1%}\n"
                                  f"**Quality Improvement Potential**: {stage_update.quality_improvement_potential:.1%}\n\n"
                                  f"**Optimizations**:\n" + "\n".join(optimization_summary) + "\n\n"
                                  f"**Assessment**: {stage_update.overall_assessment}",
                        "taskId": state.get("supervisor_task_id"),
                        "taskType": "optimization_analysis",
                        "taskStatus": "complete",
                        "optimizationData": {
                            "shouldUpdate": stage_update.should_update_plan,
                            "timeSaved": stage_update.estimated_total_time_saved,
                            "qualityImprovement": stage_update.quality_improvement_potential,
                            "optimizationCount": len(stage_update.stage_optimizations)
                        }
                    },
                },
                config=config,
            )
        else:
            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "No optimization needed - continuing with original plan",
                    "details": {
                        "description": "Stage optimization analysis complete",
                        "response": f"📋 **Optimization Analysis Complete**\n\n"
                                  f"Analysis shows the original plan is optimal. Continuing with remaining stages as planned.\n\n"
                                  f"**Assessment**: {stage_update.overall_assessment}",
                        "taskId": state.get("supervisor_task_id"),
                        "taskType": "optimization_analysis", 
                        "taskStatus": "complete"
                    },
                },
                config=config,
            )

        return stage_update.model_dump()

    except Exception as e:
        log_agent_step("Dynamic Stage Optimizer", f"Error in optimization generation: {str(e)}")
        return {
            "should_update_plan": False,
            "overall_assessment": f"Error in optimization analysis: {str(e)}",
            "stage_optimizations": [],
            "estimated_total_time_saved": 0.0,
            "quality_improvement_potential": 0.0
        }


def _build_progress_context(original_query: str, current_stage_index: int, stages: List[Dict], stage_results: List[Dict]) -> str:
    """Build comprehensive context for progress evaluation"""
    
    # Format completed stages and their results
    completed_work = []
    for i, result in enumerate(stage_results):
        stage_info = stages[i] if i < len(stages) else {}
        stage_desc = stage_info.get("stage_description", f"Stage {i + 1}")
        stage_response = result.get("stage_response", "No response")
        
        # Normalize stage response
        if isinstance(stage_response, list):
            response_text = "\n".join(
                item.content if hasattr(item, "content") else str(item)
                for item in stage_response
            )
        else:
            response_text = str(stage_response)
        
        completed_work.append(f"""
**Stage {i + 1}: {stage_desc}**
Query: {result.get('stage_query', 'Unknown')}
Result: {response_text[:500]}{'...' if len(response_text) > 500 else ''}
""")
    
    # Format remaining planned stages
    remaining_stages = []
    for i in range(current_stage_index + 1, len(stages)):
        stage = stages[i]
        remaining_stages.append(f"""
**Planned Stage {i + 1}: {stage.get('stage_description', f'Stage {i + 1}')}**
Query: {stage.get('stage_query', 'Unknown')}
""")
    
    return f"""
## PROGRESS EVALUATION REQUEST

**Original User Query:**
{original_query}

**Current Progress:** {current_stage_index + 1}/{len(stages)} stages completed

**COMPLETED WORK:**
{''.join(completed_work)}

**REMAINING PLANNED STAGES:**
{''.join(remaining_stages) if remaining_stages else 'No remaining stages planned'}

## EVALUATION TASK:
Analyze the cumulative results from all completed stages and assess:

1. How much of the ORIGINAL user query has been functionally satisfied?
2. What aspects of the original request have been completed and to what quality?
3. What aspects still genuinely need to be addressed?
4. How well do the completed stages work together as a cohesive solution?

Focus on the user's original intent, not just individual stage completion.
"""


def _build_redundancy_context(stages: List[Dict], stage_results: List[Dict], current_stage_index: int) -> str:
    """Build context for redundancy analysis"""
    
    # Get completed work summary
    completed_summary = []
    for i, result in enumerate(stage_results):
        stage_response = result.get("stage_response", "")
        if isinstance(stage_response, list):
            response_text = "\n".join(
                item.content if hasattr(item, "content") else str(item)
                for item in stage_response
            )
        else:
            response_text = str(stage_response)
        
        completed_summary.append(f"""
Stage {i + 1} Output Summary:
{response_text[:300]}{'...' if len(response_text) > 300 else ''}
""")
    
    # Get upcoming stages
    upcoming_stages = []
    for i in range(current_stage_index + 1, len(stages)):
        stage = stages[i]
        upcoming_stages.append(f"""
Stage {i + 1}: {stage.get('stage_description', f'Stage {i + 1}')}
Planned Query: {stage.get('stage_query', 'Unknown')}
""")
    
    return f"""
## REDUNDANCY ANALYSIS REQUEST

**COMPLETED WORK SUMMARY:**
{''.join(completed_summary)}

**UPCOMING PLANNED STAGES:**
{''.join(upcoming_stages) if upcoming_stages else 'No upcoming stages'}

## ANALYSIS TASK:
Compare the completed work against the upcoming planned stages to identify:

1. **Full Redundancy**: Which upcoming stages are completely covered by completed work?
2. **Partial Overlap**: Which upcoming stages have some aspects already handled?
3. **Enhanced Coverage**: Where did completed work exceed expectations and cover future planned work?
4. **Consolidation Opportunities**: Which upcoming stages could be merged for better efficiency?

Consider both functional coverage and quality. Sometimes "redundant" work might actually improve quality or integration.
"""


def _build_optimization_context(state: AgentState, progress_eval: Dict, redundancy_analysis: Dict) -> str:
    """Build context for dynamic stage optimization"""
    
    stages = state.get("supervisor_stages", [])
    current_stage_index = state.get("current_stage_index", 0)
    original_query = state.get("original_query", "")
    
    # Get upcoming stages
    upcoming_stages = []
    for i in range(current_stage_index + 1, len(stages)):
        stage = stages[i]
        upcoming_stages.append(f"""
Stage {i + 1}: {stage.get('stage_description', f'Stage {i + 1}')}
Query: {stage.get('stage_query', 'Unknown')}
Dependencies: {'Yes' if stage.get('requires_previous_stage_output', False) else 'No'}
""")
    
    # Format progress evaluation summary
    progress_summary = f"""
Overall Completion: {progress_eval.get('overall_completion_percentage', 0):.1%}
Query Satisfaction: {progress_eval.get('original_query_satisfaction', 0):.1%}
Stage Quality: {progress_eval.get('stage_quality_score', 0):.1%}
Cumulative Quality: {progress_eval.get('cumulative_quality_score', 0):.1%}
"""
    
    # Format redundancy findings
    redundancy_summary = f"""
Redundant Stages: {redundancy_analysis.get('redundant_stages', [])}
Overlapping Aspects: {redundancy_analysis.get('overlapping_aspects', [])}
Consolidation Opportunities: {redundancy_analysis.get('consolidation_opportunities', [])}
"""
    
    return f"""
## DYNAMIC STAGE OPTIMIZATION REQUEST

**Original User Query:**
{original_query}

**Current Progress Summary:**
{progress_summary}

**Redundancy Analysis:**
{redundancy_summary}

**UPCOMING PLANNED STAGES:**
{''.join(upcoming_stages) if upcoming_stages else 'No upcoming stages'}

## OPTIMIZATION TASK:
Based on the progress evaluation and redundancy analysis, provide strategic recommendations for each upcoming stage:

**For each upcoming stage, decide:**
1. **Continue**: Execute as planned (if still needed and valuable)
2. **Modify**: Adjust scope/query based on completed work  
3. **Skip**: No longer necessary due to previous work
4. **Merge**: Combine with another stage for efficiency
5. **Add**: New stage needed based on discoveries

**Consider:**
- User's explicit requirements vs. redundant work
- Quality impact of each optimization
- Integration benefits and dependencies
- Time/effort savings vs. risk

**Prioritize:**
- Maintaining high quality output
- Respecting user's original intent
- Maximizing efficiency without shortcuts
- Ensuring cohesive final result
"""


async def evaluate_response(state: AgentState) -> Dict:
    log_agent_step("Response Evaluator", "Starting response evaluation")

    try:
        # Get response and query
        response = state.get("final_response", "")
        original_query = state["query"] or state.get("original_query")
        response_type = _determine_response_type(state)

        # Log initial evaluation state
        log_state_update(
            "Evaluation Start",
            {
                "response_type": response_type,
                "response_length": len(response),
                "query": original_query,
            },
        )

        # Build evaluation context
        eval_context = f"""Query: {original_query}

Response Type: {response_type}

Generated Response:
{response}

Evaluate if this response is complete, correct, and production-ready."""

        # Get evaluation from LLM
        messages = [
            SystemMessage(content=EVALUATION_PROMPT),
            HumanMessage(content=eval_context),
        ]

        eval_response = await eval_llm.ainvoke(messages)
        log_state_update("LLM Evaluation", {"raw_response": eval_response.content})

        try:
            eval_result = _parse_evaluation(eval_response.content)
            log_state_update("Parsed Evaluation", eval_result)

            if not eval_result["needs_improvement"]:
                log_agent_step("Evaluation Result", "Response meets quality standards")
                return {
                    "final_response": response,
                    "current_agent": "end",
                    "evaluation_metrics": eval_result["evaluation"],
                }

            # Get additional context for improvements
            improved_response = await _enhance_response(state, eval_result, response)
            return _determine_next_step(state, improved_response, eval_result)

        except Exception as e:
            log_agent_step("Evaluation Parser", f"Error parsing evaluation: {str(e)}")
            return {"final_response": response, "current_agent": "end"}

    except Exception as e:
        log_agent_step("Response Evaluator", f"Error in evaluation: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {"message": str(e), "location": "evaluate_response"},
        }


async def _enhance_response(
    state: AgentState, eval_result: Dict, current_response: str
) -> str:
    """Enhance response with additional context from recommended collections."""
    try:
        factory = CodeRetrieverFactory()
        context_manager = ContextManager(
            avg_chars_per_token=4, max_parallel_chunks=5, max_cache_size=1000
        )
        chunk_manager = ContextualChunkManager()

        # Log enhancement start
        log_agent_step(
            "Response Enhancement",
            f"Starting enhancement with {len(eval_result['improvements_needed'])} improvements needed",
        )

        # Get additional context in parallel
        async def get_additional_context(improvement: Dict) -> Tuple[str, str]:
            try:
                collection = improvement["collection"]
                query = improvement["query"]
                aspect = improvement["aspect"]

                log_agent_step(
                    "Context Retrieval",
                    f"Retrieving context for {aspect} from {collection}",
                )

                # Handle LWC collections specially
                if collection.startswith("lwc_"):
                    retriever = factory.get_retriever([collection], state=state)
                    chunks = retriever.invoke(query)
                    if isinstance(chunks, dict):
                        all_chunks = []
                        for chunk_type, type_chunks in chunks.items():
                            if isinstance(type_chunks, list):
                                all_chunks.extend(type_chunks)
                else:
                    retriever = factory.get_retriever(collection, state=state)
                    chunks = retriever.invoke(query)

                if chunks:
                    # Deduplicate and process chunks
                    unique_chunks = [
                        chunk
                        for chunk in chunks
                        if not chunk_manager.is_duplicate(chunk)
                    ]
                    processed_chunks = process_document_metadata(unique_chunks)
                    combined_content = "\n".join(
                        chunk.page_content for chunk in processed_chunks
                    )
                    processed_content = await context_manager.process_large_context(
                        combined_content
                    )
                    log_agent_step(
                        "Context Retrieved",
                        f"Got {len(processed_chunks)} chunks for {aspect}",
                    )
                    return aspect, processed_content

                log_agent_step("Context Retrieval", f"No chunks found for {aspect}")
                return aspect, ""

            except Exception as e:
                log_agent_step(
                    "Context Retrieval",
                    f"Error retrieving context for {aspect}: {str(e)}",
                )
                return aspect, ""

        # Gather all additional context in parallel
        context_tasks = [
            get_additional_context(improvement)
            for improvement in eval_result["improvements_needed"]
        ]

        additional_contexts = await asyncio.gather(*context_tasks)

        # Build enhancement prompt
        context_sections = []
        for aspect, context in additional_contexts:
            if context:
                context_sections.append(f"Additional Context for {aspect}:\n{context}")

        if not context_sections:
            log_agent_step("Enhancement", "No additional context retrieved")
            return current_response

        enhancement_prompt = f"""Enhance this response using the additional context:

Original Response:
{current_response}

Required Improvements:
{[imp["aspect"] for imp in eval_result["improvements_needed"]]}

{chr(10).join(context_sections)}

Generate an improved version that addresses all identified issues while maintaining consistency with the original response."""

        # Get enhanced response
        messages = [HumanMessage(content=enhancement_prompt)]
        enhanced_response = await eval_llm.ainvoke(messages)

        log_agent_step(
            "Enhancement Complete",
            f"Response enhanced with {len(context_sections)} context sections",
        )

        return enhanced_response.content

    except Exception as e:
        log_agent_step("Response Enhancement", f"Error enhancing response: {str(e)}")
        return current_response


def _determine_response_type(state: AgentState) -> str:
    """Determine the type of response for targeted evaluation."""
    analysis = state.get("analysis", {})

    if analysis.get("is_test_class"):
        return "apex_test" if not analysis.get("is_lwc") else "lwc_test"
    elif analysis.get("is_lwc"):
        return "lwc"
    else:
        return "apex"


def _determine_next_step(
    state: AgentState, improved_response: str, eval_result: Dict
) -> Dict:
    """Determine the next step based on evaluation results."""
    # Log metrics
    log_state_update(
        "Evaluation Metrics",
        {
            "scores": eval_result["evaluation"],
            "is_production_ready": eval_result["is_production_ready"],
        },
    )

    if eval_result["is_production_ready"]:
        log_agent_step("Next Step", "Response is production ready")
        return {
            "final_response": improved_response,
            "current_agent": "end",
            "evaluation_metrics": eval_result["evaluation"],
        }

    # Count evaluation cycles
    eval_cycles = state.get("evaluation_cycles", 0) + 1
    if eval_cycles >= 3:  # Limit evaluation cycles
        log_agent_step("Next Step", "Maximum evaluation cycles reached")
        return {
            "final_response": improved_response,
            "current_agent": "end",
            "evaluation_metrics": eval_result["evaluation"],
        }

    log_agent_step("Next Step", f"Starting evaluation cycle {eval_cycles}")
    return {
        "final_response": improved_response,
        "current_agent": "evaluator",
        "evaluation_metrics": eval_result["evaluation"],
        "previous_evaluation": eval_result,
        "evaluation_cycles": eval_cycles,
    }


def _parse_evaluation(evaluation: str) -> Dict:
    """Parse LLM evaluation response with fallback values."""
    try:
        # Extract JSON from response
        json_match = re.search(r"\{.*\}", evaluation, re.DOTALL)
        if not json_match:
            log_agent_step("Evaluation Parser", "No JSON found in response")
            return _get_default_evaluation()

        result = json.loads(json_match.group())

        # Validate required fields
        if not all(
            k in result
            for k in ["needs_improvement", "evaluation", "is_production_ready"]
        ):
            log_agent_step("Evaluation Parser", "Missing required fields in evaluation")
            return _get_default_evaluation()

        log_agent_step("Evaluation Parser", "Successfully parsed evaluation")
        return result

    except Exception as e:
        log_agent_step("Evaluation Parser", f"Error parsing evaluation: {str(e)}")
        return _get_default_evaluation()


def _get_default_evaluation() -> Dict:
    """Provide default evaluation structure."""
    return {
        "needs_improvement": False,
        "evaluation": {
            "correctness": 8,
            "completeness": 8,
            "best_practices": 8,
            "error_handling": 8,
            "documentation": 8,
        },
        "improvements_needed": [],
        "is_production_ready": True,
    }
