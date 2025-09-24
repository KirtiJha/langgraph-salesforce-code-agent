from typing import Annotated, Any, Dict, List, Optional, TypedDict, Union
from langchain_core.messages import BaseMessage
from langchain_core.documents import Document
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.checkpoint.memory import MemorySaver


# Define cache-specific types for better type safety
class CacheStats(TypedDict):
    """Statistics for cache performance monitoring"""

    hits: int
    misses: int


class ChunkCache(TypedDict):
    """Type for the chunk cache structure"""

    data: Dict[str, Union[List[Document], Dict[str, List[Document]]]]
    last_accessed: Dict[str, float]


class AgentState(TypedDict):
    """Enhanced state management for async operations"""

    messages: Annotated[List[AnyMessage], add_messages]
    query: str  # Current query (can be enhanced by follow-up handler)
    original_query: Optional[str]  # Original query before enhancement
    analysis: Optional[Dict]
    chat_analysis: Optional[Dict]
    retrieved_chunks: Optional[Union[List[Document], Dict[str, List[Document]]]]
    current_agent: str
    is_reset: bool
    final_response: Optional[str]
    context_queries: Optional[List[Dict]]
    context_chunks: Optional[List[Document]]
    lwc_code: Optional[Dict[str, str]]
    generated_lwc_test_code: Optional[str]
    jest_test_chunks: Optional[Dict[str, List[Document]]]
    jest_test_context: Optional[Dict[str, List[Document]]]
    generated_apex_code: Optional[str]
    generated_apex_test_code: Optional[str]
    test_context_chunks: Optional[List[Document]]
    apex_code_for_test: Optional[str]
    processing_metrics: Optional[Dict[str, Any]]
    async_status: Optional[Dict[str, Any]]
    error_state: Optional[Dict[str, Any]]
    query_type: Optional[str]
    collection_results: Optional[Dict[str, List[Document]]]
    search_metadata: Optional[Dict[str, Any]]
    is_followup: bool
    step_chunks: Optional[Dict]  # Chunks for each step in the process

    # Supervisor-related fields
    supervisor_active: Optional[bool]  # Whether supervisor mode is active
    supervisor_stages: Optional[List[Dict]]  # List of execution stages
    current_stage_index: Optional[int]  # Index of current execution stage
    total_stages: Optional[int]  # Total number of execution stages
    stage_results: Optional[List[Dict]]  # Results from each execution stage
    stage_query: Optional[str]  # Query for the current stage
    supervisor_completed: Optional[bool]  # Whether supervisor has completed all stages
    supervisor_task_id: Optional[str]  # Unique task ID for this supervisor session
    
    # Dynamic stage evaluation fields
    stage_evaluations: Optional[List[Dict]]  # Evaluation after each stage
    current_progress_evaluation: Optional[Dict]  # Latest progress evaluation
    cumulative_progress: Optional[float]  # Overall progress 0.0-1.0
    original_stage_plan: Optional[List[Dict]]  # Backup of original plan
    stage_optimization_applied: Optional[bool]  # Whether optimization was applied
    optimization_summary: Optional[List[str]]  # Summary of optimizations applied
    stages_saved: Optional[int]  # Number of stages saved through optimization
    followup_component_name: Optional[str]
    previous_analysis: Optional[Dict]

    # New cache-related fields
    chunk_cache: Optional[ChunkCache]  # Stores cached chunks with their metadata
    cache_stats: Optional[CacheStats]  # Tracks cache performance
    is_fallback_attempt: bool  # Flag to prevent infinite error loops
    original_error: Optional[Dict[str, str]]  # Original error details for fallback
    continuation_context: Optional[str]  # Context for continuation requests
    continuation_type: Optional[str]  # Type of continuation request

    modified_html: Optional[str]
    modified_js: Optional[str]
    modified_apex: Optional[str]

    generated_html: Optional[str]
    generated_js: Optional[str]
    generated_apex: Optional[str]

    query_steps: Optional[List[str]]
    is_modification: bool
    mocking_needs: Optional[List[str]]
    primary_chunks: Optional[List[Dict]]
    related_chunks: Optional[List[Dict]]
    context: Optional[List[str]]
    test_implementation_plan: Optional[Any]
    total_method_batches: Optional[int]
    current_batch_index: Optional[int]
    generated_setup: Optional[Any]
    generated_stubs: Optional[Any]
    generated_methods: Optional[Any]
    generated_test_code: Optional[str]
    code_analysis: Optional[Dict]
    setup_metrics: Optional[Dict]
    stub_metrics: Optional[Dict]
    test_method_metrics: Optional[Dict]
    validation_results: Optional[Dict]
    component_structure: Optional[Dict]
    partial_test_code: Optional[str]
    continuation_count: Optional[int]
    validation_result: Optional[Dict]
    original_analysis: Optional[Dict]
    query_context: Optional[Dict]
    response: Optional[str]
    test_request_type: Optional[str]
    methods_to_test: Optional[List[str]]
    explicitly_needs_mocking: Optional[Any]
    needs_stubbing: Optional[Any]
    code_structure: Optional[Dict]  # Analyzed structure of the Apex code
    test_approach: Optional[Dict]  # Determined approach for test generation
    test_plan: Optional[str]  # Generated test plan with scenarios
    test_method_batches: Optional[List[List[str]]]  # Batches of methods to test
    formatted_contexts: Optional[
        Dict[str, str]
    ]  # Organized contexts for different stages
    organized_chunks: Optional[Dict[str, List[Document]]]  # Chunks organized by purpose
    implementation_guide: Optional[str]  # Generated implementation guide
    error_handler_count: Optional[int]  # Count of error handler invocations
