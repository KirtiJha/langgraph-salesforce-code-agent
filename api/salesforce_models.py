# api/salesforce_models.py
from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Literal, Any, Union
from datetime import datetime

class SalesforceAuthModel(BaseModel):
    """Salesforce authentication model supporting multiple auth types"""
    
    auth_type: Literal["username_password", "oauth2", "jwt", "session_id"] = Field(
        description="Type of authentication to use"
    )
    
    # Username/Password auth
    username: Optional[str] = Field(None, description="Salesforce username")
    password: Optional[str] = Field(None, description="Salesforce password") 
    security_token: Optional[str] = Field(None, description="Salesforce security token")
    
    # OAuth2 auth
    client_id: Optional[str] = Field(None, description="OAuth2 client ID")
    client_secret: Optional[str] = Field(None, description="OAuth2 client secret")
    redirect_uri: Optional[str] = Field(None, description="OAuth2 redirect URI")
    authorization_code: Optional[str] = Field(None, description="OAuth2 authorization code")
    refresh_token: Optional[str] = Field(None, description="OAuth2 refresh token")
    
    # JWT auth
    private_key: Optional[str] = Field(None, description="JWT private key")
    audience: Optional[str] = Field(None, description="JWT audience")
    
    # Session ID auth
    session_id: Optional[str] = Field(None, description="Salesforce session ID")
    instance: Optional[str] = Field(None, description="Salesforce instance URL")
    
    # Common settings
    domain: Optional[str] = Field("login", description="Salesforce domain (login, test, custom)")
    version: Optional[str] = Field("59.0", description="Salesforce API version")
    sandbox: Optional[bool] = Field(False, description="Whether this is a sandbox org")
    
    # Connection settings
    timeout: Optional[int] = Field(30, description="Connection timeout in seconds")
    
    class Config:
        json_schema_extra = {
            "example": {
                "auth_type": "username_password",
                "username": "user@example.com",
                "password": "password123",
                "security_token": "token123",
                "domain": "login",
                "sandbox": False
            }
        }

class SalesforceConnectionResponse(BaseModel):
    """Response model for Salesforce connection"""
    
    success: bool = Field(description="Whether connection was successful")
    connection_id: str = Field(description="Unique connection identifier")
    org_info: Optional[Dict[str, Any]] = Field(None, description="Organization information")
    user_info: Optional[Dict[str, Any]] = Field(None, description="User information")
    instance_url: Optional[str] = Field(None, description="Salesforce instance URL")
    version: Optional[str] = Field(None, description="API version used")
    timestamp: str = Field(description="Connection timestamp")
    error: Optional[str] = Field(None, description="Error message if connection failed")

class SalesforceObjectRequest(BaseModel):
    """Request model for getting Salesforce objects"""
    
    connection_id: str = Field(description="Salesforce connection ID")
    object_type: Optional[Literal["all", "standard", "custom"]] = Field(
        "all", description="Type of objects to retrieve"
    )
    include_fields: Optional[bool] = Field(
        False, description="Whether to include field information"
    )
    include_relationships: Optional[bool] = Field(
        False, description="Whether to include relationship information"
    )

class SalesforceObjectResponse(BaseModel):
    """Response model for Salesforce objects"""
    
    success: bool = Field(description="Whether request was successful")
    objects: List[Dict[str, Any]] = Field(description="List of Salesforce objects")
    total_count: int = Field(description="Total number of objects")
    filtered_count: int = Field(description="Number of objects after filtering")
    timestamp: str = Field(description="Response timestamp")
    error: Optional[str] = Field(None, description="Error message if request failed")

class SalesforceObjectDetailRequest(BaseModel):
    """Request model for getting detailed object information"""
    
    connection_id: str = Field(description="Salesforce connection ID")
    object_name: str = Field(description="Name of the Salesforce object")
    include_fields: Optional[bool] = Field(True, description="Include field information")
    include_relationships: Optional[bool] = Field(True, description="Include relationship information")
    include_record_types: Optional[bool] = Field(False, description="Include record type information")
    include_validation_rules: Optional[bool] = Field(False, description="Include validation rules")

class SalesforceObjectDetailResponse(BaseModel):
    """Response model for detailed object information"""
    
    success: bool = Field(description="Whether request was successful")
    object_name: str = Field(description="Name of the object")
    object_info: Dict[str, Any] = Field(description="Detailed object information")
    fields: Optional[List[Dict[str, Any]]] = Field(None, description="Object fields")
    relationships: Optional[List[Dict[str, Any]]] = Field(None, description="Object relationships")
    record_types: Optional[List[Dict[str, Any]]] = Field(None, description="Record types")
    validation_rules: Optional[List[Dict[str, Any]]] = Field(None, description="Validation rules")
    timestamp: str = Field(description="Response timestamp")
    error: Optional[str] = Field(None, description="Error message if request failed")

class SOQLGenerationRequest(BaseModel):
    """Request model for SOQL query generation"""

    connection_id: str = Field(description="Salesforce connection ID")
    natural_language_query: str = Field(description="Natural language query to convert to SOQL")
    thread_id: Optional[str] = Field(None, description="Thread ID for conversation continuity")
    conversation_history: Optional[List[Dict[str, str]]] = Field(
        None, description="Previous conversation history"
    )
    preferences: Optional[Dict[str, Any]] = Field(
        None, description="User preferences for SOQL generation"
    )

    selectedModel: Optional[str] = Field(
        None, description="Selected AI model for SOQL generation"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "connection_id": "sf_conn_123",
                "natural_language_query": "Find all accounts with opportunities created this month",
                "thread_id": "thread_456",
                "conversation_history": [
                    {"role": "user", "content": "What objects are available?"},
                    {
                        "role": "assistant",
                        "content": "Available objects include Account, Contact, Opportunity...",
                    },
                ],
                "selectedModel": "gpt-4o",
            }
        }


class SOQLGenerationResponse(BaseModel):
    """Response model for SOQL query generation"""
    
    success: bool = Field(description="Whether SOQL generation was successful")
    soql_query: Optional[str] = Field(None, description="Generated SOQL query")
    explanation: Optional[str] = Field(None, description="Explanation of the query")
    components: Optional[Dict[str, Any]] = Field(None, description="Breakdown of SOQL components")
    analysis: Optional[Dict[str, Any]] = Field(None, description="Query analysis details")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Processing metadata")
    optimization: Optional[Dict[str, Any]] = Field(None, description="Query optimization details")
    thread_id: Optional[str] = Field(None, description="Thread ID for conversation continuity")
    timestamp: str = Field(description="Response timestamp")
    error: Optional[str] = Field(None, description="Error message if generation failed")

class SOQLValidationRequest(BaseModel):
    """Request model for SOQL query validation"""
    
    connection_id: str = Field(description="Salesforce connection ID")
    soql_query: str = Field(description="SOQL query to validate")
    execute_query: Optional[bool] = Field(False, description="Whether to execute the query for testing")
    limit_results: Optional[int] = Field(5, description="Limit for test execution results")

class SOQLValidationResponse(BaseModel):
    """Response model for SOQL query validation"""
    
    success: bool = Field(description="Whether validation was successful")
    is_valid: bool = Field(description="Whether the SOQL query is valid")
    syntax_errors: Optional[List[str]] = Field(None, description="Syntax errors found")
    warnings: Optional[List[str]] = Field(None, description="Warnings about the query")
    suggestions: Optional[List[str]] = Field(None, description="Optimization suggestions")
    execution_result: Optional[Dict[str, Any]] = Field(None, description="Test execution results")
    timestamp: str = Field(description="Validation timestamp")
    error: Optional[str] = Field(None, description="Error message if validation failed")

class SalesforceMetadataExportRequest(BaseModel):
    """Request model for exporting Salesforce metadata"""
    
    connection_id: str = Field(description="Salesforce connection ID")
    export_type: Literal["objects", "fields", "relationships", "all"] = Field(
        description="Type of metadata to export"
    )
    object_names: Optional[List[str]] = Field(
        None, description="Specific objects to export (if not provided, exports all)"
    )
    format: Literal["json", "csv", "xlsx"] = Field("json", description="Export format")
    include_system_fields: Optional[bool] = Field(False, description="Include system fields")

class SalesforceMetadataExportResponse(BaseModel):
    """Response model for metadata export"""
    
    success: bool = Field(description="Whether export was successful")
    export_url: Optional[str] = Field(None, description="URL to download the exported file")
    export_data: Optional[Dict[str, Any]] = Field(None, description="Exported data (for small exports)")
    file_size: Optional[int] = Field(None, description="Size of exported file in bytes")
    record_count: Optional[int] = Field(None, description="Number of records exported")
    timestamp: str = Field(description="Export timestamp")
    error: Optional[str] = Field(None, description="Error message if export failed")

class SalesforceQueryHistoryRequest(BaseModel):
    """Request model for getting query history"""
    
    connection_id: str = Field(description="Salesforce connection ID")
    thread_id: Optional[str] = Field(None, description="Thread ID to filter history")
    limit: Optional[int] = Field(50, description="Maximum number of history items to return")
    offset: Optional[int] = Field(0, description="Offset for pagination")

class SalesforceQueryHistoryResponse(BaseModel):
    """Response model for query history"""
    
    success: bool = Field(description="Whether request was successful")
    history: List[Dict[str, Any]] = Field(description="Query history items")
    total_count: int = Field(description="Total number of history items")
    has_more: bool = Field(description="Whether there are more items available")
    timestamp: str = Field(description="Response timestamp")
    error: Optional[str] = Field(None, description="Error message if request failed")

class SalesforceResetChatRequest(BaseModel):
    """Request model for resetting chat state"""
    
    connection_id: str = Field(description="Salesforce connection ID")
    thread_id: str = Field(description="Thread ID to reset")

class SalesforceResetChatResponse(BaseModel):
    """Response model for chat reset"""
    
    success: bool = Field(description="Whether reset was successful")
    connection_id: str = Field(description="Salesforce connection ID")
    thread_id: str = Field(description="Thread ID that was reset")
    reset_time: str = Field(description="Reset timestamp")
    message: str = Field(description="Reset confirmation message")
    error: Optional[str] = Field(None, description="Error message if reset failed")

class SalesforceConnectionStatus(BaseModel):
    """Model for connection status information"""
    
    connection_id: str = Field(description="Salesforce connection ID")
    is_active: bool = Field(description="Whether connection is active")
    last_activity: Optional[str] = Field(None, description="Last activity timestamp")
    org_info: Optional[Dict[str, Any]] = Field(None, description="Organization information")
    user_info: Optional[Dict[str, Any]] = Field(None, description="User information")
    session_expires: Optional[str] = Field(None, description="Session expiration time")
    api_calls_used: Optional[int] = Field(None, description="API calls used in current period")
    api_calls_limit: Optional[int] = Field(None, description="API calls limit")

class SalesforceErrorResponse(BaseModel):
    """Standard error response model for Salesforce operations"""
    
    success: bool = Field(False, description="Always false for error responses")
    error_code: str = Field(description="Error code")
    error_message: str = Field(description="Detailed error message")
    error_details: Optional[Dict[str, Any]] = Field(None, description="Additional error details")
    timestamp: str = Field(description="Error timestamp")
    request_id: Optional[str] = Field(None, description="Request ID for debugging")

# Streaming response models
class SOQLStreamChunk(BaseModel):
    """Model for streaming SOQL generation chunks"""
    
    type: Literal["progress", "result", "error", "done"] = Field(description="Type of chunk")
    step: Optional[str] = Field(None, description="Current processing step")
    message: Optional[str] = Field(None, description="Progress message")
    data: Optional[Dict[str, Any]] = Field(None, description="Chunk data")
    timestamp: str = Field(description="Chunk timestamp")

class SalesforceMetadataStreamChunk(BaseModel):
    """Model for streaming metadata exploration chunks"""
    
    type: Literal["object", "field", "relationship", "progress", "done", "error"] = Field(
        description="Type of metadata chunk"
    )
    object_name: Optional[str] = Field(None, description="Object name being processed")
    data: Optional[Dict[str, Any]] = Field(None, description="Metadata chunk data")
    progress: Optional[Dict[str, Any]] = Field(None, description="Progress information")
    timestamp: str = Field(description="Chunk timestamp")
