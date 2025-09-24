"""
API Implementation for Requirement Analyzer
==========================================
This module defines the FastAPI endpoints for requirement analysis
with streaming support.
"""

from fastapi import APIRouter, HTTPException, Request
from starlette.responses import StreamingResponse, JSONResponse
import json
import time
import logging
from datetime import datetime
import uuid
from typing import List, Dict, Any, Optional

from api.models import (
    ErrorResponse,
    ProcessingMetrics,
)
from src.utils.logging import log_agent_step
from src.core.requirement_analyser import (
    RequirementAnalyzerAgent,
)
from api.streaming import StreamingRequirementAnalyzer, stream_analysis_handler

# Configure logger
logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/api/requirement-analyzer", tags=["Requirement Analyzer"])

# Initialize the requirement analyzer
analyzer = None


# Pydantic models for request validation
from pydantic import BaseModel, Field


class SupportingDocument(BaseModel):
    """Model for supporting document"""

    content: str = Field(..., description="Content of the supporting document")
    name: Optional[str] = Field(None, description="Name of the supporting document")


class RequirementAnalysisRequest(BaseModel):
    """Model for requirement analysis requests"""

    requirement: str = Field(..., description="The requirement text to analyze")
    supporting_docs: List[SupportingDocument] = Field(
        default=[], description="List of supporting documents"
    )
    user_info: Optional[Dict[str, str]] = Field(
        None, description="User information including name and session_id"
    )
    selected_model: Optional[str] = Field(
        None, description="Selected model for analysis"
    )


class AnalysisTask(BaseModel):
    """Model for analysis tasks"""

    task_id: int = Field(..., description="Unique identifier for this task")
    title: str = Field(..., description="Short descriptive title for the task")
    description: str = Field(..., description="Description of what needs to be done")
    affected_files: List[str] = Field(
        ..., description="List of files that need to be modified"
    )
    implementation_details: str = Field(
        ..., description="Implementation details including RAG-optimized prompt"
    )
    references: List[str] = Field(
        ..., description="References to related documentation or code"
    )
    estimated_complexity: str = Field(
        ..., description="Estimated complexity level (Low, Medium, High)"
    )


class AnalysisResult(BaseModel):
    """Model for analysis results"""

    requirement_summary: str = Field(
        ..., description="A concise summary of the requirement"
    )
    key_components: List[str] = Field(
        ..., description="List of key features or components"
    )
    tasks: List[AnalysisTask] = Field(..., description="List of developer tasks")
    missing_information: List[str] = Field(
        ..., description="Information we still don't have"
    )
    assumptions: List[str] = Field(..., description="Assumptions made in the analysis")


class RequirementAnalysisResponse(BaseModel):
    """Model for requirement analysis responses"""

    analysis: AnalysisResult = Field(
        ..., description="The comprehensive analysis result"
    )
    metrics: Optional[ProcessingMetrics] = Field(None, description="Processing metrics")


async def initialize_analyzer():
    """Initialize the requirement analyzer"""
    global analyzer
    if analyzer is None:
        analyzer = RequirementAnalyzerAgent(max_iterations=3)
        logger.info("Enhanced requirement analyzer initialized with optimizations")
    return analyzer


@router.post("/analyze", response_model=RequirementAnalysisResponse)
async def analyze_requirement(request: RequirementAnalysisRequest):
    """Analyze a requirement and generate tasks"""
    start_time = time.time()
    start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

    try:
        logger.info(
            f"Requirement Analysis Started:"
            f"\n\tRequirement: {request.requirement[:100]}..."
            f"\n\tSelected Model: {request.selected_model}"
            f"\n\tStart Time: {start_datetime}"
        )

        # Ensure analyzer is initialized
        await initialize_analyzer()

        # Validate user info
        if request.user_info:
            user_name = request.user_info.get("name")
            session_id = request.user_info.get("session_id")

            if not user_name or not session_id:
                logger.warning("Missing user_name or session_id in request")

        # Extract supporting documents
        supporting_docs = [doc.content for doc in request.supporting_docs]

        # Run the analysis with selected model
        analysis = await analyzer.analyze_requirement(
            requirement_text=request.requirement, 
            supporting_docs=supporting_docs,
            selected_model=request.selected_model  # Pass the selected model
        )

        # Convert to response format
        tasks = [
            AnalysisTask(
                task_id=task.task_id,
                title=task.title,
                description=task.description,
                affected_files=task.affected_files,
                implementation_details=task.implementation_details,
                references=task.references,
                estimated_complexity=task.estimated_complexity,
            )
            for task in analysis.tasks
        ]

        result = AnalysisResult(
            requirement_summary=analysis.requirement_summary,
            key_components=analysis.key_components,
            tasks=tasks,
            missing_information=analysis.missing_information,
            assumptions=analysis.assumptions,
        )

        # Calculate metrics
        end_time = time.time()
        end_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
        execution_time = end_time - start_time

        metrics = ProcessingMetrics(
            cache_hits=0,
            cache_misses=0,
            parallel_operations=0,
            average_processing_time=0,
            execution_time=execution_time,
            start_time=start_datetime,
            end_time=end_datetime,
        )

        logger.info(
            f"Requirement Analysis Completed:"
            f"\n\tExecution Time: {execution_time:.3f} seconds"
            f"\n\tTasks Generated: {len(tasks)}"
        )

        return RequirementAnalysisResponse(
            analysis=result,
            metrics=metrics,
        )

    except Exception as e:
        logger.error(f"Requirement Analysis Error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(message=str(e), location="analyze_requirement").dict(),
        )


@router.post("/analyze/stream")
async def stream_requirement_analysis(request: Request):
    """Stream a requirement analysis with progress updates"""
    try:
        # Parse the request body
        body = await request.json()
        analysis_request = RequirementAnalysisRequest(**body)

        # Log the request
        logger.info(
            f"Streaming Requirement Analysis Started:"
            f"\n\tRequirement: {analysis_request.requirement[:100]}..."
            f"\n\tSelected Model: {analysis_request.selected_model}"
        )

        # Ensure analyzer is initialized
        await initialize_analyzer()

        # Extract supporting documents
        supporting_docs = [doc.content for doc in analysis_request.supporting_docs]

        # Use the streaming handler to process the request
        response = await stream_analysis_handler(
            request=request,
            analyzer=analyzer,
            requirement_text=analysis_request.requirement,
            supporting_docs=supporting_docs,
            selected_model=analysis_request.selected_model,  # Pass the selected model
        )

        # Add CORS headers directly to ensure they're properly set
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS, GET"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Content-Type"] = "text/event-stream"
        response.headers["Cache-Control"] = "no-cache, no-transform"
        response.headers["Connection"] = "keep-alive"
        response.headers["X-Accel-Buffering"] = "no"

        logger.info(
            "Streaming response set up successfully with headers: "
            + str(response.headers)
        )
        return response

    except Exception as e:
        logger.error(f"Streaming Analysis Error: {str(e)}")
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                message=str(e), location="stream_requirement_analysis"
            ).dict(),
        )


@router.options("/analyze/stream")
async def options_stream_requirement_analysis():
    """Handle OPTIONS requests for CORS preflight"""
    return JSONResponse(
        content={"message": "OK"},
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "POST, GET, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type",
            "Access-Control-Max-Age": "86400",  # 24 hours
        },
    )


# Function to integrate the router with main FastAPI app
def setup_requirement_analyzer_routes(app):
    """Set up requirement analyzer routes in the main FastAPI app"""
    app.include_router(router)
