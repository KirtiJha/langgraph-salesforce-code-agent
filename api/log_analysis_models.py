# api/log_analysis_models.py
from typing import Dict, Optional, List, Any, Literal, Union
from pydantic import BaseModel, Field
from datetime import datetime


class AttachedDocument(BaseModel):
    """Model for documents attached by user"""
    filename: str
    content: str
    file_type: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class LogAnalysisRequest(BaseModel):
    """Model for log analysis requests"""
    
    query: str = Field(description="User's question or context about the log")
    log_message: str = Field(description="The error log message to analyze")
    attached_documents: Optional[List[AttachedDocument]] = Field(
        default=None, 
        description="Additional files like code, classes, or LWC components provided by user"
    )
    
    # Required Salesforce connection (reusing existing pattern)
    sf_connection_id: str = Field(
        description="Salesforce org connection ID for metadata access"
    )
    
    # Optional GitHub integration
    github_token: Optional[str] = Field(
        default=None, 
        description="GitHub token for repository access"
    )
    github_org: Optional[str] = Field(
        default=None, 
        description="GitHub organization name"
    )
    github_repo: Optional[str] = Field(
        default=None, 
        description="GitHub repository name"
    )
    
    # Processing options
    selected_model: Optional[str] = Field(
        default=None, 
        description="LLM model to use for analysis"
    )
    user_info: Optional[Dict[str, str]] = None
    messages: Optional[List[Dict[str, str]]] = Field(
        default=None, 
        description="Chat history for multi-turn conversations"
    )


class ErrorDetails(BaseModel):
    """Structured error details extracted from log"""
    
    error_type: str = Field(description="Type of error (e.g., ValidationException, DmlException)")
    error_message: str = Field(description="Main error message")
    error_code: Optional[str] = Field(default=None, description="Error code if available")
    stack_trace: List[str] = Field(default_factory=list, description="Stack trace lines")
    
    # File and location information
    affected_files: List[str] = Field(default_factory=list, description="Files mentioned in error")
    class_names: List[str] = Field(default_factory=list, description="Classes involved in error")
    method_names: List[str] = Field(default_factory=list, description="Methods mentioned in error")
    line_numbers: List[int] = Field(default_factory=list, description="Line numbers from stack trace")
    
    # Salesforce specific
    sobject_types: List[str] = Field(default_factory=list, description="Salesforce objects mentioned")
    field_names: List[str] = Field(default_factory=list, description="Field names in error")
    apex_classes: List[str] = Field(default_factory=list, description="Apex classes in stack trace")
    lwc_components: List[str] = Field(default_factory=list, description="LWC components mentioned")
    
    # Categorization
    severity: Literal["low", "medium", "high", "critical"] = Field(default="medium")
    category: Literal["apex", "lwc", "integration", "validation", "permission", "other"] = Field(default="other")


class AnalysisContext(BaseModel):
    """Context needed for comprehensive analysis"""
    
    # What to retrieve from vector database
    collections_to_search: List[str] = Field(default_factory=list)
    search_filters: Dict[str, str] = Field(default_factory=dict)
    
    # What to fetch from Salesforce org
    sobjects_to_describe: List[str] = Field(default_factory=list)
    metadata_types: List[str] = Field(default_factory=list)
    
    # What to get from GitHub
    files_to_fetch: List[str] = Field(default_factory=list)
    search_patterns: List[str] = Field(default_factory=list)
    
    # Additional context
    requires_code_context: bool = Field(default=False)
    requires_metadata_context: bool = Field(default=False)
    requires_similar_patterns: bool = Field(default=False)


class CodeContext(BaseModel):
    """Code context retrieved from various sources"""
    
    github_files: Dict[str, str] = Field(default_factory=dict)
    vector_chunks: List[Dict[str, Any]] = Field(default_factory=list)
    attached_code: List[Dict[str, str]] = Field(default_factory=list)


class SalesforceContext(BaseModel):
    """Salesforce org context"""
    
    object_metadata: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    field_metadata: Dict[str, List[Dict[str, Any]]] = Field(default_factory=dict)
    validation_rules: List[Dict[str, Any]] = Field(default_factory=list)
    workflow_rules: List[Dict[str, Any]] = Field(default_factory=list)
    permission_sets: List[Dict[str, Any]] = Field(default_factory=list)


class RootCauseAnalysis(BaseModel):
    """Root cause analysis results"""
    
    primary_cause: str = Field(description="Primary root cause of the error")
    contributing_factors: List[str] = Field(default_factory=list)
    technical_explanation: str = Field(description="Technical explanation of why error occurred")
    impact_assessment: str = Field(description="Assessment of error impact")
    
    # Confidence scoring
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Confidence in analysis (0-1)")
    evidence_quality: Literal["high", "medium", "low"] = Field(default="medium")


class FixRecommendation(BaseModel):
    """Individual fix recommendation"""
    
    title: str = Field(description="Short title for the fix")
    description: str = Field(description="Detailed description of the fix")
    code_changes: Optional[str] = Field(default=None, description="Code changes needed")
    file_path: Optional[str] = Field(default=None, description="File that needs changes")
    
    priority: Literal["high", "medium", "low"] = Field(default="medium")
    effort_estimate: Literal["quick", "moderate", "substantial"] = Field(default="moderate")
    risk_level: Literal["low", "medium", "high"] = Field(default="low")
    
    # Additional context
    prerequisites: List[str] = Field(default_factory=list)
    testing_notes: Optional[str] = Field(default=None)
    references: List[str] = Field(default_factory=list)


class PreventionStrategy(BaseModel):
    """Strategies to prevent similar errors"""
    
    best_practices: List[str] = Field(default_factory=list)
    code_patterns: List[str] = Field(default_factory=list)
    validation_strategies: List[str] = Field(default_factory=list)
    monitoring_recommendations: List[str] = Field(default_factory=list)


class LogAnalysisResult(BaseModel):
    """Complete log analysis result"""
    
    # Core analysis
    error_details: ErrorDetails
    root_cause: RootCauseAnalysis
    fix_recommendations: List[FixRecommendation]
    prevention_strategies: PreventionStrategy
    
    # Context used
    context_summary: str = Field(description="Summary of context used in analysis")
    sources_consulted: List[str] = Field(default_factory=list)
    
    # Metadata
    analysis_timestamp: datetime = Field(default_factory=datetime.now)
    processing_time_seconds: float = Field(default=0.0)


class SlackFormattedResponse(BaseModel):
    """Response formatted for Slack presentation"""
    
    summary: str = Field(description="Brief summary of the error and solution")
    
    error_section: str = Field(description="Formatted error details section")
    cause_section: str = Field(description="Root cause explanation section")
    solution_section: str = Field(description="Solution steps section")
    prevention_section: str = Field(description="Prevention strategies section")
    
    # Additional sections
    code_snippets: Optional[str] = Field(default=None, description="Relevant code snippets")
    additional_resources: List[str] = Field(default_factory=list)
    
    # Formatting metadata
    urgency_level: Literal["low", "medium", "high", "critical"] = Field(default="medium")
    estimated_fix_time: str = Field(default="Unknown")


class LogAnalysisResponse(BaseModel):
    """API response for log analysis"""
    
    success: bool = Field(default=True)
    analysis: Optional[LogAnalysisResult] = None
    slack_formatted: Optional[SlackFormattedResponse] = None
    
    # Processing metadata
    tools_used: List[str] = Field(default_factory=list)
    processing_metrics: Optional[Dict[str, Any]] = None
    
    # Error handling
    error: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    
    # Chat continuation
    messages: Optional[List[Dict[str, str]]] = None


class LogAnalysisProgress(BaseModel):
    """Progress update for streaming responses"""
    
    step: str = Field(description="Current processing step")
    description: str = Field(description="Description of current action")
    progress_percentage: float = Field(default=0.0, ge=0.0, le=100.0)
    
    # Optional details
    current_action: Optional[str] = None
    items_processed: Optional[int] = None
    total_items: Optional[int] = None
    
    # Timestamps
    timestamp: datetime = Field(default_factory=datetime.now)
    elapsed_seconds: Optional[float] = None


class LogAnalysisStreamChunk(BaseModel):
    """Individual chunk for streaming response"""
    
    type: Literal["progress", "result", "error", "heartbeat"] = Field(description="Type of chunk")
    content: str = Field(description="Content of the chunk")
    done: bool = Field(default=False, description="Whether processing is complete")
    
    # Optional data
    progress: Optional[LogAnalysisProgress] = None
    partial_analysis: Optional[Dict[str, Any]] = None
    
    # Metadata
    timestamp: datetime = Field(default_factory=datetime.now)


# Reset request for log analysis chat
class LogAnalysisResetRequest(BaseModel):
    """Model for resetting log analysis chat history"""
    
    username: str
    session_id: str


class LogAnalysisErrorResponse(BaseModel):
    """Error response for log analysis API"""
    
    success: bool = Field(default=False)
    error: str = Field(description="Error message")
    error_code: Optional[str] = Field(default=None, description="Error code")
    details: Optional[Dict[str, Any]] = Field(default=None, description="Additional error details")
    
    # Partial results if available
    partial_analysis: Optional[Dict[str, Any]] = Field(default=None)
    
    # Recovery suggestions
    suggestions: List[str] = Field(default_factory=list)
    
    timestamp: datetime = Field(default_factory=datetime.now)


# Additional models for internal use
class CodeRetrievalResult(BaseModel):
    """Result from code retrieval operations"""
    
    vector_results: Dict[str, List[Dict[str, Any]]] = Field(default_factory=dict)
    github_files: Dict[str, str] = Field(default_factory=dict)
    attached_files: List[Dict[str, str]] = Field(default_factory=list)
    
    retrieval_metadata: Dict[str, Any] = Field(default_factory=dict)


class ContextNeeds(BaseModel):
    """Analysis of what context is needed"""
    
    code_context_needed: bool = Field(default=False)
    salesforce_metadata_needed: bool = Field(default=False)
    github_access_needed: bool = Field(default=False)
    
    specific_files: List[str] = Field(default_factory=list)
    specific_objects: List[str] = Field(default_factory=list)
    search_patterns: List[str] = Field(default_factory=list)


class ErrorAnalysis(BaseModel):
    """Comprehensive error analysis"""
    
    error_classification: str
    root_cause: str
    impact_level: str
    technical_details: Dict[str, Any] = Field(default_factory=dict)
    
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
