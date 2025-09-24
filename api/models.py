# api/models.py
from typing import Dict, Optional, List, Any
from pydantic import BaseModel


class QueryRequest(BaseModel):
    """Model for incoming query requests"""

    class Config:
        extra = "allow"  # Allow additional fields from frontend

    query: str
    user_info: Optional[Dict[str, str]] = None
    selectedModel: Optional[str] = None  # Add selectedModel field
    selected_model: Optional[str] = None  # Support both naming conventions
    
    # Additional fields that might come from frontend
    userId: Optional[str] = None
    chatId: Optional[str] = None
    agentMode: Optional[Dict[str, Any]] = None
    
    # GitHub integration fields
    github_token: Optional[str] = None
    org_name: Optional[str] = None
    repo_name: Optional[str] = None
    orgName: Optional[str] = None  # Frontend sends orgName
    repository: Optional[str] = None  # Frontend sends repository
    
    # Salesforce integration fields (same as Log Analysis)
    sf_connection_id: Optional[str] = None
    use_salesforce: Optional[bool] = False


class ProcessingMetrics(BaseModel):
    """Model for processing metrics"""

    cache_hits: int
    cache_misses: int
    parallel_operations: int
    average_processing_time: float
    execution_time: float  # Time taken in seconds
    start_time: str  # Start timestamp
    end_time: str  # End timestamp


class QueryResponse(BaseModel):
    """Model for query responses"""

    response: str
    metrics: Optional[ProcessingMetrics] = None
    error: Optional[str] = None


class ErrorResponse(BaseModel):
    """Model for error responses"""

    message: str
    location: Optional[str] = None
    details: Optional[Dict] = None


class StreamResponse(BaseModel):
    """Model for streaming responses"""

    content: str
    done: bool
    metrics: Optional[ProcessingMetrics] = None


class ResetChatRequest(BaseModel):
    username: str
    session_id: str


class NewChatRequest(BaseModel):
    username: str
    session_id: str


class GitHubTokenRequest(BaseModel):
    """Model for storing GitHub token in session"""

    github_token: str


class GitHubQueryRequest(BaseModel):
    """Model for GitHub query requests"""

    class Config:
        extra = "allow"  # Allow additional fields from frontend

    query: str
    orgName: Optional[str] = None  # Frontend sends orgName
    org_name: Optional[str] = None  # Keep for backward compatibility
    repository: Optional[str] = None  # Frontend sends repository
    repo_name: Optional[str] = None  # Keep for backward compatibility
    user_info: Optional[Dict[str, str]] = None
    github_token: Optional[str] = None  # Session-based GitHub token
    messages: Optional[List[Dict[str, str]]] = (
        None  # Chat history for multi-turn conversations (role/content structure)
    )
    contextTypes: Optional[List[str]] = None  # Additional field from frontend
    selectedModel: Optional[str] = None  # Selected model for analysis (camelCase)
    selected_model: Optional[str] = None  # Selected model for analysis (snake_case)


class GitHubQueryResponse(BaseModel):
    """Model for GitHub query responses"""

    answer: str
    tools_used: List[str]
    raw_data: Optional[Dict[str, Any]] = None
    metrics: Optional[ProcessingMetrics] = None
    error: Optional[str] = None
    messages: Optional[List[Dict[str, str]]] = None  # Updated chat history


class GitHubResetChatRequest(BaseModel):
    """Model for resetting GitHub chat history"""

    username: str
    session_id: str
    org_name: str
    repo_name: str
    github_token: Optional[str] = None
