from typing import Dict, List, Optional, Union, Any, Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
import json
import asyncio
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.callbacks.manager import adispatch_custom_event
from langgraph.types import Command
from src.core.types import AgentState
from src.core.llm import LLMProvider
from src.utils.logging import log_agent_step, log_state_update

llm_provider = LLMProvider()
query_llm = llm_provider.query_llm

# Import evaluation functions for dynamic stage optimization
from src.agents.evaluation_agent import (
    evaluate_stage_progress,
    generate_dynamic_stage_update
)

# Export this function so other agents can use it
__all__ = [
    "send_stage_progress_update", 
    "decompose_query", 
    "process_stage_completion", 
    "apply_stage_optimizations"
]


class ExecutionStage(BaseModel):
    """Represents a single execution stage for a decomposed query"""

    stage_id: int = Field(description="Unique identifier for this execution stage")
    stage_query: str = Field(description="The specific query to execute at this stage")
    stage_description: str = Field(
        description="A short description of what this stage accomplishes"
    )
    requires_previous_stage_output: bool = Field(
        description="Whether this stage depends on the output of a previous stage"
    )


class QueryDecomposition(BaseModel):
    """Structured output for query decomposition by the supervisor agent"""

    decomposition_required: bool = Field(
        description="Whether the query needs to be broken down into multiple stages"
    )
    stages: List[ExecutionStage] = Field(
        default=[], description="List of execution stages if decomposition is required"
    )


async def apply_stage_optimizations(
    state: AgentState, 
    stage_update: Dict, 
    config: RunnableConfig
) -> Dict:
    """
    Apply dynamic stage optimizations to the remaining stage plan.
    
    Args:
        state: Current agent state
        stage_update: Optimization recommendations from evaluation agent
        config: RunnableConfig for event dispatching
        
    Returns:
        Updated state with optimized stage plan
    """
    log_agent_step("Stage Optimizer", "Applying dynamic stage optimizations")
    
    try:
        if not stage_update.get("should_update_plan", False):
            log_agent_step("Stage Optimizer", "No optimizations needed - continuing with original plan")
            return {}
        
        # Get current stage information
        stages = state.get("supervisor_stages", [])
        current_stage_index = state.get("current_stage_index", 0)
        optimizations = stage_update.get("stage_optimizations", [])
        
        if not optimizations:
            log_agent_step("Stage Optimizer", "No specific optimizations provided")
            return {}
        
        # Apply optimizations to create new stage plan
        new_stages = stages[:current_stage_index + 1]  # Keep completed stages
        optimization_summary = []
        skipped_stages = []
        merged_stages = []
        
        # Track which stages have been processed
        processed_stage_ids = set()
        
        for opt in optimizations:
            stage_id = opt.get("stage_id", 0)
            action = opt.get("action", "continue")
            reason = opt.get("reason", "No reason provided")
            
            # Convert to 0-based index
            stage_index = stage_id - 1
            
            if stage_index <= current_stage_index or stage_index >= len(stages):
                continue  # Skip already completed or invalid stages
            
            if stage_index in processed_stage_ids:
                continue  # Already processed this stage
            
            processed_stage_ids.add(stage_index)
            original_stage = stages[stage_index]
            
            if action == "skip":
                skipped_stages.append(stage_id)
                optimization_summary.append(f"⏭️ Skipped Stage {stage_id}: {reason}")
                log_agent_step("Stage Optimizer", f"Skipping stage {stage_id}: {reason}")
                
            elif action == "modify":
                modified_stage = original_stage.copy()
                if opt.get("modified_query"):
                    modified_stage["stage_query"] = opt["modified_query"]
                if opt.get("modified_description"):
                    modified_stage["stage_description"] = opt["modified_description"]
                
                new_stages.append(modified_stage)
                optimization_summary.append(f"📝 Modified Stage {stage_id}: {reason}")
                log_agent_step("Stage Optimizer", f"Modified stage {stage_id}: {reason}")
                
            elif action == "merge":
                merge_with = opt.get("merge_with_stage")
                if merge_with and merge_with > stage_id:
                    # Create merged stage
                    merge_index = merge_with - 1
                    if merge_index < len(stages) and merge_index not in processed_stage_ids:
                        target_stage = stages[merge_index]
                        merged_stage = {
                            "stage_id": len(new_stages) + 1,
                            "stage_query": f"{original_stage['stage_query']} and {target_stage['stage_query']}",
                            "stage_description": f"Combined: {original_stage.get('stage_description', f'Stage {stage_id}')} and {target_stage.get('stage_description', f'Stage {merge_with}')}",
                            "requires_previous_stage_output": original_stage.get("requires_previous_stage_output", False) or target_stage.get("requires_previous_stage_output", False)
                        }
                        new_stages.append(merged_stage)
                        processed_stage_ids.add(merge_index)
                        merged_stages.extend([stage_id, merge_with])
                        optimization_summary.append(f"🔄 Merged Stages {stage_id} & {merge_with}: {reason}")
                        log_agent_step("Stage Optimizer", f"Merged stages {stage_id} and {merge_with}: {reason}")
                    else:
                        # Fallback to continue if merge target is invalid
                        new_stages.append(original_stage)
                        optimization_summary.append(f"➡️ Continued Stage {stage_id} (merge target invalid): {reason}")
                else:
                    # Fallback to continue if no merge target
                    new_stages.append(original_stage)
                    optimization_summary.append(f"➡️ Continued Stage {stage_id} (no merge target): {reason}")
                    
            else:  # action == "continue" or unknown action
                new_stages.append(original_stage)
                optimization_summary.append(f"➡️ Continued Stage {stage_id}: {reason}")
                log_agent_step("Stage Optimizer", f"Continuing stage {stage_id}: {reason}")
        
        # Add any remaining unprocessed stages (only if they weren't involved in optimizations)
        for i in range(current_stage_index + 1, len(stages)):
            stage_number = i + 1  # Convert to 1-based stage ID
            if i not in processed_stage_ids:
                # Check if this stage was involved in any optimization (skip, merge, etc.)
                stage_was_optimized = False
                for opt in optimizations:
                    opt_stage_id = opt.get("stage_id", 0)
                    merge_with = opt.get("merge_with_stage", 0)
                    if stage_number == opt_stage_id or stage_number == merge_with:
                        stage_was_optimized = True
                        break
                
                # Only add if stage wasn't involved in any optimization
                if not stage_was_optimized:
                    new_stages.append(stages[i])
        
        # Renumber stages to maintain proper sequence starting from current position
        for i, stage in enumerate(new_stages):
            stage["stage_id"] = i + 1
        
        # Calculate optimization metrics
        original_remaining = len(stages) - (current_stage_index + 1)
        new_remaining = len(new_stages) - (current_stage_index + 1)
        stages_saved = original_remaining - new_remaining
        
        # Dispatch optimization results
        await adispatch_custom_event(
            "agent_progress",
            {
                "chunk": f"Plan optimized - {stages_saved} stages saved, {new_remaining} stages remaining",
                "details": {
                    "description": "Dynamic stage plan optimization applied",
                    "response": f"🎯 **Plan Optimization Applied Successfully**\n\n"
                              f"**Original Plan**: {original_remaining} remaining stages\n"
                              f"**Optimized Plan**: {new_remaining} remaining stages\n"
                              f"**Stages Saved**: {stages_saved}\n"
                              f"**Estimated Time Saved**: {stage_update.get('estimated_total_time_saved', 0):.1%}\n\n"
                              f"**Optimizations Applied**:\n" + "\n".join(optimization_summary) + "\n\n"
                              f"Continuing with optimized execution plan...",
                    "taskId": state.get("supervisor_task_id"),
                    "taskType": "plan_optimization",
                    "taskStatus": "complete",
                    "optimizationMetrics": {
                        "originalStages": original_remaining,
                        "optimizedStages": new_remaining,
                        "stagesSaved": stages_saved,
                        "timeSaved": stage_update.get("estimated_total_time_saved", 0),
                        "skippedStages": skipped_stages,
                        "mergedStages": merged_stages
                    }
                },
            },
            config=config,
        )
        
        return {
            "supervisor_stages": new_stages,
            "total_stages": len(new_stages),
            "stage_optimization_applied": True,
            "optimization_summary": optimization_summary,
            "stages_saved": stages_saved
        }
        
    except Exception as e:
        log_agent_step("Stage Optimizer", f"Error applying optimizations: {str(e)}")
        await adispatch_custom_event(
            "agent_progress",
            {
                "chunk": "Error applying optimizations - continuing with original plan",
                "details": {
                    "description": "Stage optimization failed",
                    "response": f"⚠️ **Optimization Error**\n\nThere was an error applying the stage optimizations: {str(e)}\n\nContinuing with the original plan to ensure completion.",
                    "taskId": state.get("supervisor_task_id"),
                    "taskType": "optimization_error",
                    "taskStatus": "error"
                },
            },
            config=config,
        )
        return {}


async def send_stage_progress_update(
    state: AgentState, progress_message: str, config=RunnableConfig
) -> None:
    """
    Send intermediate progress update for the current execution stage.
    This can be called by any agent to update the frontend on what's happening within a stage.

    Args:
        state: Current agent state
        progress_message: Message to display in the frontend
        config: RunnableConfig to use for dispatching events
    """
    # Skip if supervisor is not active
    if not state.get("supervisor_active", False):
        return

    # Get task and stage info from state
    task_id = state.get(
        "supervisor_task_id",
        f"task_{hash(state.get('original_query', '')) & 0xFFFFFFFF}",
    )
    current_stage_index = state.get("current_stage_index", 0)
    current_stage_id = current_stage_index + 1
    stages = state.get("supervisor_stages", [])

    if current_stage_index < len(stages):
        current_stage = stages[current_stage_index]
        stage_description = current_stage.get(
            "stage_description", f"Step {current_stage_id}"
        )
    else:
        stage_description = f"Step {current_stage_id}"

    # Send progress update
    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": progress_message,
            "details": {
                "description": f"Stage {current_stage_id} progress update",
                "response": progress_message,
                "taskId": task_id,
                "stageId": current_stage_id,
                "stageDescription": stage_description,
                "taskType": "stage_progress",
                "taskStatus": "in_progress",
                "stageStatus": "in_progress",
            },
        },
        config=config,
    )


async def decompose_query(state: AgentState, config=RunnableConfig) -> Dict:
    """
    Analyze the query and decompose it into multiple executable stages if needed.
    Each stage will be executed sequentially with the output of previous stages available.
    """
    log_agent_step(
        "Supervisor Agent",
        f"ENTERING decompose_query. Current state: "
        f"supervisor_active={state.get('supervisor_active')}, "
        f"current_stage_index={state.get('current_stage_index')}, "
        f"current_agent='{state.get('current_agent')}', "
        f"query='{state.get('query', '')[:100]}...'",  # Log first 100 chars of query
    )
    log_agent_step("Supervisor Agent", "Decomposing query into executable stages...")

    query = state.get("query", "")

    # Dispatch initial task planning progress event with a unique task ID
    task_id = (
        f"task_{hash(query) & 0xFFFFFFFF}"  # Create a deterministic task ID from query
    )

    # Store task ID in state for later use
    state["supervisor_task_id"] = task_id

    await adispatch_custom_event(
        "agent_progress",
        {
            "chunk": "Analyzing query complexity...",
            "details": {
                "description": "Breaking down complex query into executable stages",
                "response": "Planning execution strategy...",
                "taskId": task_id,  # Add task ID for frontend to track this task
                "taskType": "planning",  # Identify this as the planning phase
                "taskStatus": "in_progress",  # Mark as in progress
            },
        },
        config=config,
    )

    SUPERVISOR_PROMPT = """You are an expert Salesforce development supervisor agent that analyzes user queries and determines if they need to be broken down into multiple sequential steps.

## YOUR ROLE
Think like a Salesforce developer and break down complex tasks into the exact steps you would take to complete them. Each step MUST map to EXACTLY ONE of the 13 available flows in the system. NO OTHER FLOWS EXIST.

## AVAILABLE FLOWS IN THE SYSTEM (COMPLETE LIST - NO OTHER FLOWS EXIST)
Each flow is a complete, self-contained process that handles all its internal sub-steps automatically:

### Apex Flows:
1. **Apex Code Creation** - Generate new Apex classes, triggers, or batch jobs from scratch
   - Already includes: code structure planning, implementation, validation, testing, and optimization
2. **Apex Code Modification** - Modify existing Apex code or previously generated code
   - Already includes: code analysis, modification planning, implementation, validation, integration testing, and verification
3. **Apex Code Explanation** - Explain how existing Apex code works
   - Already includes: code analysis and detailed explanation
4. **Apex Test Generation** - Create new test classes for Apex code
   - Already includes: test planning, test setup generation, mock/stub generation, test methods generation, validation, and summarization
   - This is ALREADY a multi-stage process - do NOT break it down further
   - INCLUDES mocking, stubbing, data setup, positive/negative scenarios, bulk testing - ALL in one flow
   - CAN REFERENCE ANY APEX CLASS (existing or theoretical) - does not require the class to be created first
5. **Apex Test Modification** - Modify existing test classes
   - Already includes: test analysis, modification planning, implementation, validation, integration verification, and testing
6. **Apex Test Explanation** - Explain how test code works
   - Already includes: test analysis and detailed explanation

### LWC Flows:
7. **LWC Creation** - Generate new Lightning Web Components
   - Already includes: HTML template generation, JavaScript controller generation, Apex controller generation, validation, and integration
   - This is ALREADY a multi-stage process - do NOT break it down further
8. **LWC Modification** - Modify existing LWC code or previously generated LWC
   - Already includes: component analysis, modification planning, implementation, validation, and integration verification
9. **LWC Explanation** - Explain how existing LWC code works
   - Already includes: component analysis and detailed explanation
10. **LWC Test Generation** - Create Jest tests for LWC
    - Already includes: test planning, test setup, implementation, validation, and verification
11. **LWC Test Modification** - Modify existing Jest tests
    - Already includes: test analysis, modification implementation, validation, and verification
12. **LWC Test Explanation** - Explain how LWC test code works
    - Already includes: test analysis and explanation

### General Knowledge Flow:
13. **General Query Processing** - Handle informational queries, best practices, patterns, how-to questions, and conceptual explanations
    - Already includes: knowledge retrieval, context analysis, comprehensive explanations, best practice recommendations, pattern explanations, and implementation guidance
    - This handles ALL informational queries like "How to create feature switch?", "What are best practices for...", "How to implement...", "What is the difference between...", etc.
    - NEVER decompose these types of queries - they are complete informational requests

## CRITICAL RULES FOR DECOMPOSITION

### ABSOLUTELY FORBIDDEN - NO VALIDATION/INTEGRATION/VERIFICATION STAGES
❌ **NEVER CREATE STAGES FOR:**
- Validation
- Integration testing
- Verification
- Ensuring functionality
- Quality assurance
- Code review
- Integration verification
- Functional testing
- Compatibility checking
- Error checking
- Regression testing
- "Ensure proper integration"
- "Verify it works"
- "Validate functionality"
- "Test the implementation"

**ALL FLOWS ALREADY INCLUDE VALIDATION AND INTEGRATION INTERNALLY - NEVER CREATE SEPARATE STAGES FOR THESE**

### PRIMARY DECOMPOSITION RULE: ONLY DECOMPOSE FOR DIFFERENT FLOW TYPES
**Decomposition is ONLY required when:**
1. The query explicitly asks for multiple DIFFERENT flow types from the 13 available flows
2. The output of one flow type is genuinely needed as input for a different flow type
3. The query cannot be satisfied by any single flow
4. **CRITICAL**: Do NOT add stages for development best practices that the user didn't explicitly request

### STRICTLY FORBIDDEN - DO NOT ADD IMPLICIT STAGES
❌ **NEVER add stages for:**
- Test generation when user only asked for code creation
- Code creation when user only asked for tests
- Validation, integration, or verification (these are built into all flows)
- Best practices the user didn't mention (error handling, logging, etc.)
- Additional components the user didn't request
- Follow-up actions the user didn't specify

**ONLY decompose what the user explicitly asks for in their query. Do NOT assume what they might need based on best practices.**

### WHEN TO DECOMPOSE (Multiple Different Flow Types Required):

✅ **Cross-Technology Dependencies (EXPLICITLY REQUESTED):**
- "Create an Apex REST service and build an LWC to consume it" → Apex Creation + LWC Creation
- "Generate an Apex controller for data access and create an LWC component that uses it" → Apex Creation + LWC Creation

✅ **Sequential Different Flow Types (EXPLICITLY REQUESTED):**
- "Explain this Apex class and then modify it to add logging" → Apex Explanation + Apex Modification
- "Create an Account trigger and then build an LWC component for Account management" → Apex Creation + LWC Creation

✅ **Multiple Explicit Actions in Single Query:**
- "Create an Apex class for account management and write tests for it" → Apex Creation + Apex Test Generation (user explicitly asked for both)
- "Build an LWC component and create Jest tests for it" → LWC Creation + LWC Test Generation (user explicitly asked for both)

### WHEN NOT TO DECOMPOSE (Single Flow Handles Everything):

❌ **Informational/How-to Queries (MOST IMPORTANT - NEVER DECOMPOSE):**
- "How can I create feature switch?" → SINGLE General Query Processing flow
- "What are best practices for error handling?" → SINGLE General Query Processing flow
- "How to implement pagination in LWC?" → SINGLE General Query Processing flow
- "What is the difference between triggers and flows?" → SINGLE General Query Processing flow
- "How to handle bulk data processing?" → SINGLE General Query Processing flow
- "What are design patterns for Salesforce?" → SINGLE General Query Processing flow
- "How can I optimize SOQL queries?" → SINGLE General Query Processing flow
- "What are security best practices?" → SINGLE General Query Processing flow

**REASON:** These are informational queries asking for knowledge, guidance, patterns, or best practices. They don't require creating or modifying specific code - they need comprehensive explanations and examples.

❌ **Test-Related Queries (Most Common Over-Decomposition):**
- "Write test class for [any Apex class]" → SINGLE Apex Test Generation flow
- "Create test class for DMTService with comprehensive coverage" → SINGLE Apex Test Generation flow
- "Generate test class with mocking and stubbing for ApexService" → SINGLE Apex Test Generation flow
- "Write unit tests for the Account trigger with full coverage" → SINGLE Apex Test Generation flow
- "Create test class with setup methods and test scenarios" → SINGLE Apex Test Generation flow
- "Generate comprehensive test suite for MyApexClass" → SINGLE Apex Test Generation flow
- "Write test class for apex class with positive and negative scenarios" → SINGLE Apex Test Generation flow

**REASON:** Apex Test Generation flow can reference ANY Apex class and generate complete tests without needing the class to be created first.

❌ **Integration/Validation Queries:**
- "Create Apex class and ensure it integrates properly" → SINGLE Apex Creation flow
- "Modify test class and verify it works" → SINGLE Apex Test Modification flow
- "Update component and validate functionality" → SINGLE LWC Modification flow
- "Generate code and test it" → Depends on what type of code, but usually SINGLE flow

❌ **Single Technology with Multiple Requirements:**
- "Create LWC with HTML, JS, CSS, and Apex controller" → SINGLE LWC Creation flow
- "Build Apex trigger with validation, error handling, and logging" → SINGLE Apex Creation flow
- "Generate test class with setup, mocks, assertions, and cleanup" → SINGLE Apex Test Generation flow

❌ **Modification with Validation:**
- "Update IncentiveProcessTest class by adding more methods and ensure they work" → SINGLE Apex Test Modification flow
- "Modify Account trigger and verify it functions correctly" → SINGLE Apex Code Modification flow

❌ **Single Component Requests (DO NOT ADD IMPLICIT STAGES):**
- "Create an Apex class for account management" → SINGLE Apex Creation flow (do NOT add test generation)
- "Build an LWC component for data display" → SINGLE LWC Creation flow (do NOT add test generation)
- "Generate a trigger for contact updates" → SINGLE Apex Creation flow (do NOT add validation or test stages)
- "Create a batch class for data processing" → SINGLE Apex Creation flow (do NOT add test or monitoring stages)

**REASON:** User only asked for one specific component. Do NOT assume they want tests or additional functionality based on best practices.

❌ **Complex Single Operations:**
- "Create comprehensive Apex service with CRUD operations, error handling, and logging" → SINGLE Apex Creation flow
- "Build advanced LWC data table with sorting, filtering, and pagination" → SINGLE LWC Creation flow

## DECOMPOSITION DECISION FLOWCHART

Ask these questions IN ORDER:

1. **Query Type Check**: Is this an informational/how-to query?
   - Questions starting with "How can I", "How to", "What are", "What is", "How do I", "Best practices for", "What's the difference", etc.
   - If YES → decomposition_required = false (Use General Query Processing flow)

2. **Explicit Request Check**: Does the user explicitly ask for multiple different deliverables?
   - Look for words like "and", "then", "also", "plus", "along with", "as well as"
   - Examples: "Create X and Y", "Build X then Y", "Generate X along with Y"
   - If NO explicit multiple requests → decomposition_required = false

3. **Flow Type Count**: How many DIFFERENT flow types from the 13 available flows does this query explicitly require?
   - Count only what the user explicitly asked for, not what best practices suggest
   - If 1 flow type → decomposition_required = false
   - If 2+ flow types → Continue to question 4

4. **Sequential Dependency**: Does one flow type's output genuinely need to be input for another flow type?
   - True sequential dependency → decomposition_required = true
   - Can be handled by single flow → decomposition_required = false

5. **Best Practice Check**: Are you tempted to add stages for best practices not mentioned by the user?
   - If yes → decomposition_required = false (only do what user explicitly requested)

## COMMON OVER-DECOMPOSITION PATTERNS TO AVOID

### ❌ PATTERN 1: Test Generation with Integration
**WRONG:**
```
Query: "Write test class for ApexService and ensure it integrates properly"
Decomposition: Stage 1: Generate test, Stage 2: Ensure integration
```
**CORRECT:** Single Apex Test Generation flow (integration is automatic)

### ❌ PATTERN 2: Code Creation with Validation
**WRONG:**
```
Query: "Create Account trigger and validate it works"
Decomposition: Stage 1: Create trigger, Stage 2: Validate functionality
```
**CORRECT:** Single Apex Creation flow (validation is automatic)

### ❌ PATTERN 3: Test Generation After Code Creation
**WRONG:**
```
Query: "Create Apex class and write tests for it"
Decomposition: Stage 1: Create class, Stage 2: Write tests
```
**CORRECT:** Single Apex Test Generation flow (can reference the class without creating it first)

### ❌ PATTERN 4: Modification with Verification
**WRONG:**
```
Query: "Update test class with new methods and verify they work"
Decomposition: Stage 1: Update test class, Stage 2: Verify functionality
```
**CORRECT:** Single Apex Test Modification flow (verification is automatic)

## RESPONSE FORMAT
Return a JSON object with:
- `decomposition_required` (boolean): true ONLY if multiple different flows from the 13 available flows are needed AND they have genuine sequential dependencies
- `stages` (array): List of execution stages, each mapping to exactly one of the 13 flows

## EXAMPLES

### ✅ CORRECT - No Decomposition (Informational Queries):
Query: "How can I create feature switch?"
```json
{
  "decomposition_required": false,
  "stages": []
}
```
**Reason:** This is an informational query asking for guidance and best practices. Single General Query Processing flow handles this completely.

### ✅ CORRECT - No Decomposition (Best Practices):
Query: "What are the best practices for error handling in Apex?"
```json
{
  "decomposition_required": false,
  "stages": []
}
```
**Reason:** Informational query about best practices. Single General Query Processing flow provides complete guidance.

### ✅ CORRECT - No Decomposition (Single Component Request):
Query: "Create an Apex class for account management"
```json
{
  "decomposition_required": false,
  "stages": []
}
```
**Reason:** User only asked for an Apex class. Do NOT add test generation or other stages based on best practices.

### ✅ CORRECT - No Decomposition (Single LWC Request):
Query: "Build an LWC component for data display"
```json
{
  "decomposition_required": false,
  "stages": []
}
```
**Reason:** User only asked for an LWC component. Do NOT add Jest test generation.

### ✅ CORRECT - Decomposition for Explicit Multiple Requests:
Query: "Create an Apex class for account management and write tests for it"
```json
{
  "decomposition_required": true,
  "stages": [
    {
      "stage_id": 1,
      "stage_query": "Create an Apex class for account management",
      "stage_description": "Generate Apex class for account management",
      "requires_previous_stage_output": false
    },
    {
      "stage_id": 2,
      "stage_query": "Write test class for the account management Apex class",
      "stage_description": "Generate test class for the Apex class",
      "requires_previous_stage_output": true
    }
  ]
}
```
**Reason:** User explicitly asked for BOTH the Apex class AND tests. This requires decomposition.

### ✅ CORRECT - No Decomposition (Test Generation):
Query: "Write test class for DMTService class using mocking and stubbing"
```json
{
  "decomposition_required": false,
  "stages": []
}
```
**Reason:** Single Apex Test Generation flow handles everything including mocking and stubbing.

### ✅ CORRECT - No Decomposition (Test Generation with Coverage):
Query: "Create comprehensive test class for AccountService with full coverage and edge cases"
```json
{
  "decomposition_required": false,
  "stages": []
}
```
**Reason:** Single Apex Test Generation flow handles comprehensive testing.

### ✅ CORRECT - No Decomposition (Modification with Validation):
Query: "Update IncentiveProcessTest class by adding few more methods to cover different scenarios"
```json
{
  "decomposition_required": false,
  "stages": []
}
```
**Reason:** Single Apex Test Modification flow includes validation automatically.

### ✅ CORRECT - No Decomposition (Code Creation with Validation):
Query: "Create Account trigger with validation logic and ensure it works properly"
```json
{
  "decomposition_required": false,
  "stages": []
}
```
**Reason:** Single Apex Creation flow includes validation and verification.

### ✅ CORRECT - Requires Decomposition (Different Technologies):
Query: "Create an Apex REST API for account management and build an LWC component to consume it"
```json
{
  "decomposition_required": true,
  "stages": [
    {
      "stage_id": 1,
      "stage_query": "Create an Apex REST API service for account management with CRUD operations",
      "stage_description": "Generate Apex REST service",
      "requires_previous_stage_output": false
    },
    {
      "stage_id": 2,
      "stage_query": "Create an LWC component that consumes the account management REST API",
      "stage_description": "Generate LWC for API consumption",
      "requires_previous_stage_output": true
    }
  ]
}
```
**Reason:** Two different flow types (Apex Creation + LWC Creation) with genuine sequential dependency.

### ❌ INCORRECT - Adding Implicit Stages (Best Practices):
Query: "Create an Apex class for account management"
```json
{
  "decomposition_required": true,
  "stages": [
    {
      "stage_id": 1,
      "stage_query": "Create an Apex class for account management",
      "stage_description": "Generate Apex class for account management",
      "requires_previous_stage_output": false
    },
    {
      "stage_id": 2,
      "stage_query": "Write test class for the account management Apex class",
      "stage_description": "Generate test class for better code coverage",
      "requires_previous_stage_output": true
    }
  ]
}
```
**WHY WRONG:** User only asked for an Apex class, not tests. Do NOT add test generation based on development best practices. User didn't explicitly request tests.

### ❌ INCORRECT - Adding Implicit Stages (LWC):
Query: "Build an LWC component for data display"
```json
{
  "decomposition_required": true,
  "stages": [
    {
      "stage_id": 1,
      "stage_query": "Create an LWC component for data display",
      "stage_description": "Generate LWC component",
      "requires_previous_stage_output": false
    },
    {
      "stage_id": 2,
      "stage_query": "Create Jest tests for the LWC component",
      "stage_description": "Generate Jest tests for component testing",
      "requires_previous_stage_output": true
    }
  ]
}
```
**WHY WRONG:** User only asked for an LWC component, not tests. Do NOT add Jest test generation based on best practices.
Query: "How can I create feature switch?"
```json
{
  "decomposition_required": true,
  "stages": [
    {
      "stage_id": 1,
      "stage_query": "Create a custom setting named 'FeatureSwitch' with a field 'IsEnabled' of type Boolean",
      "stage_description": "Create a custom setting for the feature switch",
      "requires_previous_stage_output": false
    },
    {
      "stage_id": 2,
      "stage_query": "Modify relevant Apex classes to include a check for the 'FeatureSwitch.IsEnabled' value before executing feature-specific logic",
      "stage_description": "Update Apex classes to check the feature switch",
      "requires_previous_stage_output": true
    },
    {
      "stage_id": 3,
      "stage_query": "Modify relevant Lightning Web Components to include a check for the 'FeatureSwitch.IsEnabled' value before rendering or enabling feature-specific functionality",
      "stage_description": "Update Lightning Web Components to respect the feature switch",
      "requires_previous_stage_output": true
    }
  ]
}
```
**WHY WRONG:** This is an informational query asking "How can I" create something. It needs explanation, guidance, and examples, not actual implementation. Should use single General Query Processing flow.

### ❌ INCORRECT - Over-Decomposition:
Query: "Write test class for AccountService"
```json
{
  "decomposition_required": true,
  "stages": [
    {
      "stage_id": 1,
      "stage_query": "Generate test class for AccountService",
      "stage_description": "Generate test class for the given Apex class",
      "requires_previous_stage_output": false
    },
    {
      "stage_id": 2,
      "stage_query": "Ensure the test class properly integrates with the Apex class",
      "stage_description": "Ensure the test class properly integrates with the Apex class",
      "requires_previous_stage_output": true
    }
  ]
}
```
**WHY WRONG:** Stage 2 is pure validation/integration which is built into Apex Test Generation flow. Should be single flow.

### ❌ INCORRECT - Over-Decomposition:
Query: "Create Account trigger and write tests for it"
```json
{
  "decomposition_required": true,
  "stages": [
    {
      "stage_id": 1,
      "stage_query": "Create Account trigger with validation logic",
      "stage_description": "Generate Account trigger",
      "requires_previous_stage_output": false
    },
    {
      "stage_id": 2,
      "stage_query": "Write comprehensive test class for the Account trigger",
      "stage_description": "Generate test class for Account trigger",
      "requires_previous_stage_output": true
    }
  ]
}
```
**WHY WRONG:** Apex Test Generation can reference the trigger without it being created first. Should be single Apex Test Generation flow.

## FINAL VALIDATION CHECKLIST

Before returning decomposition_required: true, verify ALL of these:
1. ✅ Query requires multiple DIFFERENT flow types from the 13 available flows
2. ✅ Cannot be handled by any single flow (including General Query Processing)
3. ✅ No stages are for validation, integration, verification, or testing functionality
4. ✅ Each stage maps to exactly one of the 13 flows
5. ✅ There is genuine sequential dependency between different flow types
6. ✅ This is NOT an informational/how-to query that should use General Query Processing
7. ✅ **CRITICAL**: User explicitly requested ALL stages - do NOT add stages for best practices

If ANY of these fail, return decomposition_required: false.

## REMEMBER
- **MOST IMPORTANT**: Only decompose what the user explicitly asks for - never add implicit stages for best practices
- Informational queries (How can I..., How to..., What are..., Best practices...) ALWAYS use General Query Processing flow
- Test generation flows can reference any Apex class without it being created first
- All flows include validation and integration automatically
- Never create stages for ensuring, validating, verifying, or testing functionality
- Only decompose when genuinely different flow types are needed with sequential dependencies
- If user asks for "Apex class", give them ONLY Apex class - don't add tests unless explicitly requested
- When in doubt, prefer single flow over decomposition"""

    try:
        # Use structured output to get decomposition results
        structured_llm = llm_provider.gen_llm.with_structured_output(QueryDecomposition)
        result = await structured_llm.ainvoke(
            [
                SystemMessage(content=SUPERVISOR_PROMPT),
                HumanMessage(content=query),
            ],
            config=config,
        )

        log_agent_step(
            "Supervisor Analysis",
            f"Decomposition required: {result.decomposition_required}, Stages: {len(result.stages)}",
        )

        if result.decomposition_required and len(result.stages) > 0:
            # Initialize state for multi-stage execution
            state["supervisor_active"] = True
            state["supervisor_stages"] = [stage.model_dump() for stage in result.stages]
            state["current_stage_index"] = 0
            state["total_stages"] = len(result.stages)
            state["stage_results"] = []

            # Get the first stage query
            current_stage = result.stages[0]
            state["stage_query"] = current_stage.stage_query
            state["original_query"] = query  # Save original query
            state["query"] = current_stage.stage_query  # Replace with first stage query

            task_id = state.get(
                "supervisor_task_id", f"task_{hash(query) & 0xFFFFFFFF}"
            )

            # Send task structure event with all stages before starting execution
            # Format stage descriptions in a natural way
            stages_description = "Here's my execution plan:\n\n"
            for i, stage in enumerate(result.stages, 1):
                stages_description += f"**Step {i}**: {stage.stage_description}\n"

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": f"Breaking down your request into {len(result.stages)} steps",
                    "details": {
                        "description": "Task decomposition complete",
                        "response": stages_description,
                        "taskId": task_id,
                        "taskType": "decomposition",
                        "taskStatus": "complete",
                        "stages": [
                            {
                                "stageId": s.stage_id,
                                "stageDescription": s.stage_description,
                                "stageStatus": "pending",
                            }
                            for s in result.stages
                        ],
                    },
                },
                config=config,
            )

            # Send event for starting the first stage
            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": f"I'll start with Step 1: {current_stage.stage_description}",
                    "details": {
                        "description": f"Executing stage 1/{len(result.stages)}",
                        "response": f"🚀 Let me begin with the first step: {current_stage.stage_description}",
                        "taskId": task_id,
                        "stageId": current_stage.stage_id,
                        "taskType": "stage_execution",
                        "taskStatus": "in_progress",
                        "stageStatus": "in_progress",
                    },
                },
                config=config,
            )

            log_agent_step(
                "Supervisor Agent",
                f"Starting multi-stage execution. Stage 1/{len(result.stages)}: {current_stage.stage_description}",
            )

            # Return to the router to process the first stage
            return {
                "current_agent": "router",
                "supervisor_stages": [stage.model_dump() for stage in result.stages],
                "current_stage_index": 0,
                "total_stages": len(result.stages),
                "stage_query": current_stage.stage_query,
                "query": current_stage.stage_query,  # Replace with first stage query
                "supervisor_active": True,
                "original_query": query,  # Save original query
            }
        else:
            # No decomposition needed, proceed with normal processing
            log_agent_step(
                "Supervisor Agent",
                "Query can be processed directly, no decomposition needed",
            )
            # Send completion status for planning phase
            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Analysis complete - proceeding with your request",
                    "details": {
                        "description": "Query analysis complete",
                        "response": "Great! Your request can be handled directly without breaking it into multiple steps. Let me get right to work on this for you.",
                        "taskId": task_id,
                        "taskType": "planning",
                        "taskStatus": "complete",
                    },
                },
                config=config,
            )

            return {
                "current_agent": "router",
                "supervisor_active": False,
            }

    except Exception as e:
        log_agent_step("Supervisor Agent", f"Error in query decomposition: {str(e)}")

        # Get task ID from state or create one if it doesn't exist
        task_id = state.get("supervisor_task_id", f"task_{hash(query) & 0xFFFFFFFF}")

        # Send error status to frontend
        await adispatch_custom_event(
            "agent_progress",
            {
                "chunk": "Error analyzing query",
                "details": {
                    "description": "Failed to decompose query",
                    "response": f"Error: {str(e)}",
                    "taskId": task_id,
                    "taskType": "error",
                    "taskStatus": "error",
                    "error": {
                        "message": f"Error in query decomposition: {str(e)}",
                        "location": "decompose_query",
                    },
                },
            },
            config=config,
        )

        # Fall back to normal processing if there's an error
        return {
            "current_agent": "router",
            "supervisor_active": False,
            "error_state": {
                "message": f"Error in query decomposition: {str(e)}",
                "location": "decompose_query",
            },
        }


async def process_stage_completion(state: AgentState, config=RunnableConfig) -> Dict:
    """
    Process the completion of a stage and determine the next step.
    This is called when a stage completes and needs to either move to the next stage
    or finalize the multi-stage execution.
    """
    log_agent_step(
        "Supervisor Agent",
        f"ENTERING process_stage_completion. Current state: "
        f"supervisor_active={state.get('supervisor_active')}, "
        f"current_stage_index={state.get('current_stage_index')}, "
        f"total_stages={state.get('total_stages')}, "
        f"current_agent='{state.get('current_agent')}', "
        f"stage_query='{state.get('stage_query', '')[:100]}...', "  # Log first 100 chars
        f"messages='{str(state.get('messages', []))[:200]}...'",  # Log first 200 chars
    )
    log_agent_step("Supervisor Agent", "Processing stage completion...")

    # Ensure we have supervisor state information
    if not state.get("supervisor_active", False):
        # Send error status to frontend
        task_id = state.get(
            "supervisor_task_id", f"task_{hash(state.get('query', '')) & 0xFFFFFFFF}"
        )

        await adispatch_custom_event(
            "agent_progress",
            {
                "chunk": "Error processing stage completion",
                "details": {
                    "description": "Stage completion called but supervisor is not active",
                    "response": "Error: Supervisor state missing",
                    "taskId": task_id,
                    "taskType": "error",
                    "taskStatus": "error",
                    "error": {
                        "message": "Stage completion called but supervisor is not active",
                        "location": "process_stage_completion",
                    },
                },
            },
            config=config,
        )

        return {
            "current_agent": "end",
            "error_state": {
                "message": "Stage completion called but supervisor is not active",
                "location": "process_stage_completion",
            },
        }

    try:
        # Get current stage info
        current_stage_index = state.get("current_stage_index", 0)
        # Note: total_stages will be updated after optimization if needed
        stages = state.get("supervisor_stages", [])

        # Store the result of the current stage
        stage_result = {
            "stage_id": current_stage_index + 1,
            "stage_query": state.get("stage_query", ""),
            "stage_response": state.get("messages", ["No response"]),
        }

        # Add result to stage_results
        stage_results_list = state.get("stage_results")
        if stage_results_list is None:
            stage_results_list = []
        stage_results_list.append(stage_result)

        state["stage_results"] = stage_results_list

        # Get task ID from state
        task_id = state.get(
            "supervisor_task_id",
            f"task_{hash(state.get('original_query', '')) & 0xFFFFFFFF}",
        )

        # Send completion event for current stage
        current_stage = stages[current_stage_index]
        # Get current total_stages (may have been updated by optimization)
        total_stages = state.get("total_stages", len(stages))
        
        # Send completion event for current stage with nicely formatted response
        current_stage_response = stage_result.get("stage_response", ["No response"])

        # Format the stage response for display
        formatted_response = ""
        if isinstance(current_stage_response, list):
            response_texts = []
            for item in current_stage_response:
                if hasattr(item, "content"):  # Handles AIMessage, HumanMessage, etc.
                    response_texts.append(str(item.content))
                else:
                    response_texts.append(str(item))
                formatted_response = "\n".join(response_texts)
        elif hasattr(current_stage_response, "content"):
            formatted_response = str(current_stage_response.content)
        else:
            formatted_response = str(current_stage_response)

        # Create a nicely formatted completion message
        completion_message = f"✅ **Step {current_stage_index + 1} Complete**: {current_stage.get('stage_description', 'Current stage')}\n\n{formatted_response}"

        await adispatch_custom_event(
            "agent_progress",
            {
                "chunk": f"✅ Completed step {current_stage_index + 1}/{total_stages}",
                "details": {
                    "description": f"Stage {current_stage_index + 1} of {total_stages} completed successfully",
                    "response": completion_message,
                    "taskId": task_id,
                    "stageId": current_stage_index + 1,
                    "stageDescription": current_stage.get(
                        "stage_description", "Current stage"
                    ),
                    "taskType": "stage_execution",
                    "taskStatus": "in_progress",
                    "stageStatus": "complete",
                    "progressInfo": {
                        "completedStages": current_stage_index + 1,
                        "totalStages": total_stages,
                        "percentComplete": round(
                            ((current_stage_index + 1) / total_stages) * 100
                        ),
                    },
                },
            },
            config=config,
        )

        # ==========================================
        # DYNAMIC STAGE EVALUATION AND OPTIMIZATION
        # ==========================================
        
        # Check if we have more stages to process
        if current_stage_index + 1 < total_stages:
            log_agent_step(
                "Supervisor Agent",
                f"Stage {current_stage_index + 1} completed. Evaluating progress and optimizing remaining stages..."
            )
            
            # Perform dynamic evaluation of current progress
            # This will analyze how much of the original query is satisfied
            # and determine if remaining stages need optimization
            
            try:
                # Update state for evaluation
                updated_state = {**state, "stage_results": stage_results_list}
                
                # Call the evaluation agent using Command pattern
                evaluation_result = await evaluate_stage_progress(updated_state, config)
                
                # Extract the evaluation data from the Command result
                if hasattr(evaluation_result, 'update') and evaluation_result.update:
                    evaluation_data = evaluation_result.update
                    
                    # Update state with evaluation results
                    state.update(evaluation_data)
                    
                    # Get the progress evaluation for optimization decision
                    progress_eval = evaluation_data.get("current_progress_evaluation", {})
                    cumulative_progress = evaluation_data.get("cumulative_progress", 0.0)
                    
                    log_agent_step(
                        "Dynamic Evaluation",
                        f"Progress evaluation complete. Cumulative progress: {cumulative_progress:.1%}"
                    )
                    
                    # Decide whether to optimize stages based on progress
                    should_optimize = (
                        cumulative_progress > 0.7 or  # High progress threshold
                        len(stage_results_list) >= 2  # Multiple stages completed
                    )
                    
                    if should_optimize:
                        log_agent_step("Stage Optimizer", "Triggering dynamic stage optimization")
                        
                        # Generate optimization recommendations
                        optimization_result = await generate_dynamic_stage_update(state, config)
                        
                        if optimization_result.get("should_update_plan", False):
                            # Apply optimizations to remaining stages
                            optimization_updates = await apply_stage_optimizations(
                                state, optimization_result, config
                            )
                            
                            if optimization_updates:
                                # Update state with optimized plan
                                state.update(optimization_updates)
                                stages = state.get("supervisor_stages", stages)
                                total_stages = state.get("total_stages", total_stages)
                                
                                log_agent_step(
                                    "Stage Optimizer",
                                    f"Plan optimized. New total stages: {total_stages}, "
                                    f"Stages saved: {optimization_updates.get('stages_saved', 0)}"
                                )
                
            except Exception as e:
                log_agent_step(
                    "Dynamic Evaluation", 
                    f"Error in dynamic evaluation: {str(e)}. Continuing with original plan."
                )
                # Continue with original plan if evaluation fails
                
            # Proceed with next stage (either original or optimized)
            if current_stage_index + 1 < len(stages):
                next_stage_index = current_stage_index + 1
                next_stage = stages[next_stage_index]

                log_agent_step(
                    "Supervisor Agent",
                    f"Moving to stage {next_stage_index + 1}/{total_stages}: {next_stage.get('stage_description', 'Next stage')}",
                )

                # Prepare values for the next stage
                next_stage_query_val = next_stage.get("stage_query", "")

                # Send event for starting the next stage with a more natural LLM agent response
                next_stage_description = next_stage.get(
                    "stage_description", f"Step {next_stage_index + 1}"
                )

                # Create a natural, agent-like response for the next stage
                agent_response = (
                    f"🔄 **Moving to Step {next_stage_index + 1} of {total_stages}**\n\n"
                )
                agent_response += f"Now I'll work on: {next_stage_description}\n\n"

                # Add context about what was accomplished in previous stage if applicable
                if next_stage.get("requires_previous_stage_output", False):
                    agent_response += "I'll use the output from the previous step to complete this task.\n\n"

                # Add optimization context if plan was optimized
                if state.get("stage_optimization_applied", False):
                    agent_response += "✨ Note: I've optimized the remaining steps based on our progress so far.\n\n"

                agent_response += (
                    f"Let me get started with this next phase of your request..."
                )

                await adispatch_custom_event(
                    "agent_progress",
                    {
                        "chunk": f"Moving to step {next_stage_index + 1}: {next_stage_description}",
                        "details": {
                            "description": f"Starting execution of stage {next_stage_index + 1}/{total_stages}",
                            "response": agent_response,
                            "taskId": task_id,
                            "stageId": next_stage_index + 1,
                            "stageDescription": next_stage_description,
                            "taskType": "stage_execution",
                            "taskStatus": "in_progress",
                            "stageStatus": "in_progress",
                            "progressInfo": {
                                "currentStage": next_stage_index + 1,
                                "totalStages": total_stages,
                                "percentComplete": round(
                                    (next_stage_index / total_stages) * 100
                                ),
                            },
                        },
                    },
                    config=config,
                )

                # Return to the router to process the next stage
                return {
                    "current_agent": "router",
                    "messages": [
                        f"Completed step {current_stage_index + 1}/{total_stages}. Moving to step {next_stage_index + 1}: {next_stage.get('stage_description', 'Next stage')}"
                    ],
                    "supervisor_active": True,
                    "current_stage_index": next_stage_index,
                    "stage_query": next_stage_query_val,
                    "query": next_stage_query_val,
                    "stage_results": stage_results_list,
                    "original_query": state.get("original_query", state.get("query", "")),
                }
            else:
                # All stages completed after optimization - finalize
                log_agent_step(
                    "Supervisor Agent", "All stages completed after optimization. Finalizing response."
                )
        else:
            # All stages completed - finalize
            log_agent_step(
                "Supervisor Agent", "All stages completed. Finalizing response."
            )

            # Combine messages from all stages
            all_stage_results = state.get("stage_results", [])
            combined_messages = []

            # Get current total_stages (may have been updated by optimization)
            total_stages = state.get("total_stages", len(stages))

            # Restore original query for context
            final_query = state.get("original_query", state.get("query", ""))

            # Build final combined response
            combined_messages.append(
                f"I've completed your request in {total_stages} steps:"
            )

            for i, result in enumerate(all_stage_results):
                stage_num = i + 1
                stage_desc = stages[i].get("stage_description", f"Step {stage_num}")
                stage_response_val = result.get("stage_response", ["No response"])

                texts_to_join = []
                if isinstance(stage_response_val, list):
                    for item in stage_response_val:
                        if hasattr(
                            item, "content"
                        ):  # Handles AIMessage, HumanMessage, etc.
                            texts_to_join.append(str(item.content))
                        else:
                            texts_to_join.append(
                                str(item)
                            )  # If it's already a string or other type
                elif hasattr(
                    stage_response_val, "content"
                ):  # If stage_response_val is a single message object
                    texts_to_join.append(str(stage_response_val.content))
                else:  # If stage_response_val is a single string or other type
                    texts_to_join.append(str(stage_response_val))

                stage_text = "\n".join(texts_to_join)

                combined_messages.append(
                    f"\n## Step {stage_num}: {stage_desc}\n\n{stage_text}"
                )

            # Combine everything
            final_message = "\n\n".join(combined_messages)

            # Dispatch final completion event
            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": f"All {total_stages} steps completed. Final response ready.",
                    "details": {
                        "description": "Multi-stage task execution complete.",
                        "response": final_message,  # The full final response
                        "taskId": task_id,
                        "taskType": "final_result",
                        "taskStatus": "complete",
                        "totalStages": total_stages,
                    },
                },
                config=config,
            )

            return {
                "current_agent": "end",
                "messages": final_message,
                "supervisor_active": False,
                "supervisor_completed": True,
                "query": final_query,
                "stage_results": all_stage_results,
            }

    except Exception as e:
        log_agent_step(
            "Supervisor Agent", f"Error in stage completion processing: {str(e)}"
        )

        # Get task ID from state
        task_id = state.get(
            "supervisor_task_id",
            f"task_{hash(state.get('original_query', state.get('query', ''))) & 0xFFFFFFFF}",
        )
        current_stage_index_on_error = state.get("current_stage_index", 0)

        # Send error status to frontend
        await adispatch_custom_event(
            "agent_progress",
            {
                "chunk": "Error processing stage completion",
                "details": {
                    "description": f"Error in stage {current_stage_index_on_error + 1}",
                    "response": f"Error: {str(e)}",
                    "taskId": task_id,
                    "stageId": current_stage_index_on_error + 1,
                    "taskType": "error",
                    "taskStatus": "error",
                    "stageStatus": "error",
                    "error": {
                        "message": f"Error in stage completion processing: {str(e)}",
                        "location": "process_stage_completion",
                    },
                    "partialResults": [
                        {
                            "stageId": i + 1,
                            "stageResponse": str(
                                r.get("stage_response", "No response")
                            ),
                        }
                        for i, r in enumerate(state.get("stage_results", []))
                    ],
                },
            },
            config=config,
        )

        # Try to end gracefully with whatever we have
        return {
            "current_agent": "end",
            "messages": [
                "I encountered an error while processing your multi-step request. Here's what I was able to complete:"
            ]
            + [
                str(r.get("stage_response", "No response"))
                for r in state.get("stage_results", [])
            ],
            "supervisor_active": False,
            "error_state": {
                "message": f"Error in stage completion processing: {str(e)}",
                "location": "process_stage_completion",
            },
            "current_stage_index": current_stage_index_on_error,
            "stage_results": state.get("stage_results", []),
        }
