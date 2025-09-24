from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse, RedirectResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.sessions import SessionMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from authlib.integrations.starlette_client import OAuth, OAuthError
from fastapi.responses import StreamingResponse, JSONResponse
from typing import Dict, Any, Optional
import httpx
import os
import logging
import subprocess
import requests
import re
from dotenv import load_dotenv
import uvicorn
import json
import uuid
from datetime import datetime
from motor.motor_asyncio import AsyncIOMotorClient
from api.models import (
    QueryRequest,
    QueryResponse,
    ErrorResponse,
    ProcessingMetrics,
    ResetChatRequest,
    NewChatRequest,
    GitHubQueryRequest,
    GitHubQueryResponse,
    GitHubTokenRequest,
    GitHubResetChatRequest,
)
from api.salesforce_models import (
    SalesforceAuthModel,
    SalesforceConnectionResponse,
    SalesforceObjectRequest,
    SalesforceObjectResponse,
    SalesforceObjectDetailRequest,
    SalesforceObjectDetailResponse,
    SOQLGenerationRequest,
    SOQLGenerationResponse,
    SOQLValidationRequest,
    SOQLValidationResponse,
    SalesforceMetadataExportRequest,
    SalesforceMetadataExportResponse,
    SalesforceQueryHistoryRequest,
    SalesforceQueryHistoryResponse,
    SalesforceResetChatRequest,
    SalesforceResetChatResponse,
    SalesforceConnectionStatus,
    SalesforceErrorResponse,
    SOQLStreamChunk,
    SalesforceMetadataStreamChunk,
)
from api.log_analysis_models import (
    LogAnalysisRequest,
    LogAnalysisResponse,
    LogAnalysisErrorResponse,
    LogAnalysisStreamChunk,
    LogAnalysisResetRequest,
)
from src.core.assistant import SalesforceRAGAssistant
from api.salesforce_tools import SalesforceTools
from api.salesforce_soql_agent import create_salesforce_soql_agent
from api.log_analysis_agent import create_log_analysis_agent
from api.requirement_analyser import (
    setup_requirement_analyzer_routes,
    initialize_analyzer,
)
from api.github_agent_simple import create_github_agent
from api.github_agent_langgraph import GitHubAgentLangGraph
from src.utils.logging import log_agent_step
import time
from datetime import datetime
import json
import uuid

# Load environment variables
load_dotenv()

# Configure logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set logging level for the heartbeat module to see all detailed messages
logging.getLogger("api.simple_heartbeat").setLevel(logging.DEBUG)


class ThreadStateMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if not hasattr(request.app.state, "thread_map"):
            request.app.state.thread_map = {}

        # Get user info from request if available
        try:
            body = await request.json()
            user_info = body.get("user_info", {})
            user_name = user_info.get("name")
            session_id = user_info.get("session_id")

            if user_name and session_id:
                thread_id = f"{user_name}_{session_id}"
                # Store in app state
                request.app.state.thread_map[thread_id] = True
        except:
            pass

        response = await call_next(request)
        return response


# FastAPI application instance
app = FastAPI(title="Salesforce RAG API")

app.add_middleware(ThreadStateMiddleware)

# MongoDB client setup
mongodb_client = None
mongodb_db = None

async def get_mongodb_client():
    """Get MongoDB client and database"""
    global mongodb_client, mongodb_db
    if mongodb_client is None:
        mongodb_uri = os.getenv("MONGODB_URI")
        if mongodb_uri:
            try:
                # Handle certificate path for MongoDB Atlas with custom certificates
                if "cert/" in mongodb_uri:
                    # Get the absolute path to the project root
                    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    cert_dir = os.path.join(project_root, "cert")
                    
                    # Replace relative cert paths with absolute paths in the URI
                    import re
                    # Handle both ./cert/ and cert/ patterns
                    mongodb_uri = re.sub(
                        r'(\./)?(cert/[^&]+\.pem)', 
                        lambda m: os.path.join(cert_dir, m.group(2).replace('cert/', '')), 
                        mongodb_uri
                    )
                    logger.info(f"Updated MongoDB URI with absolute cert path")
                
                mongodb_client = AsyncIOMotorClient(mongodb_uri)
                db_name = os.getenv("MONGODB_DB_NAME", "isc-code-connect")
                mongodb_db = mongodb_client[db_name]
                
                # Test the connection
                await mongodb_client.admin.command('ping')
                logger.info(f"Successfully connected to MongoDB database: {db_name}")
                
            except Exception as e:
                logger.error(f"Failed to connect to MongoDB: {str(e)}")
                mongodb_client = None
                mongodb_db = None
                
        else:
            logger.warning("MONGODB_URI not set, MongoDB features disabled")
    return mongodb_db

async def get_stored_connection_details(connection_id: str, user_id: str = None) -> Optional[Dict]:
    """Retrieve stored connection details from MongoDB"""
    try:
        db = await get_mongodb_client()
        if db is None:
            logger.warning("MongoDB not available for connection lookup")
            return None
        
        # Query for the connection
        query = {"connectionId": connection_id}
        if user_id:
            query["userId"] = user_id
            
        connection_doc = await db.salesforce_connections.find_one(query)
        
        if connection_doc:
            logger.info(f"Found stored connection details for {connection_id}")
            return {
                "connection_id": connection_doc.get("connectionId"),
                "user_id": connection_doc.get("userId"),
                "name": connection_doc.get("name"),
                "auth_type": connection_doc.get("authType"),
                "instance_url": connection_doc.get("instanceUrl"),
                "org_id": connection_doc.get("orgId"),
                "org_name": connection_doc.get("orgName"),
                "version": connection_doc.get("version"),
                "org_info": connection_doc.get("orgInfo", {}),
                "user_info": connection_doc.get("userInfo", {}),
                "is_active": connection_doc.get("isActive", False),
                "last_used": connection_doc.get("lastUsed"),
                "created_at": connection_doc.get("createdAt"),
                "updated_at": connection_doc.get("updatedAt")
            }
        else:
            logger.info(f"No stored connection found for {connection_id}")
            return None
            
    except Exception as e:
        logger.error(f"Error retrieving connection details from MongoDB: {str(e)}")
        return None

async def auto_reconnect_from_stored_details(connection_id: str, user_id: str = None) -> bool:
    """Attempt to auto-reconnect using stored connection details from MongoDB"""
    try:
        # Get stored connection details
        stored_details = await get_stored_connection_details(connection_id, user_id)
        if not stored_details:
            logger.info(f"No stored details found for connection {connection_id}")
            return False
        
        logger.info(f"Attempting auto-reconnection for {stored_details.get('org_name', 'Unknown Org')} ({connection_id})")
        
        # For now, we can only auto-reconnect if the frontend provides fresh auth
        # We cannot store passwords/tokens for security reasons
        # But we can prepare the connection metadata for faster reconnection
        
        # Store connection metadata for helpful error messages
        save_connection_metadata({
            connection_id: {
                "org_info": stored_details.get("org_info", {}),
                "auth_data": {
                    "auth_type": stored_details.get("auth_type"),
                    "instance_url": stored_details.get("instance_url"),
                    "org_name": stored_details.get("org_name")
                },
                "last_used": stored_details.get("last_used"),
                "user_id": stored_details.get("user_id")
            }
        })
        
        logger.info(f"Stored metadata for connection {connection_id} for better error handling")
        return False  # Cannot auto-reconnect without fresh credentials
        
    except Exception as e:
        logger.error(f"Error in auto-reconnection attempt: {str(e)}")
        return False

# Load credentials from environment variables
CLIENT_ID = os.getenv("OIDC_CLIENT_ID")
CLIENT_SECRET = os.getenv("OIDC_CLIENT_SECRET")
REDIRECT_URI = os.getenv("OIDC_REDIRECT_URI")
BLUE_GROUP = os.getenv("BLUE_GROUP")
AUTHORIZATION_BASE_URL = os.getenv("AUTHORIZATION_BASE_URL")
TOKEN_URL = os.getenv("TOKEN_URL")
USERINFO_URL = os.getenv("USERINFO_URL")
GITHUB_TOKEN = os.getenv("GITHUB_ACCESS_TOKEN")
GIT_ORG = os.getenv("GIT_ORG")
PRIVILEGED_USERS = os.getenv("PV_USERS", "").split(",")
ALLOWED_ORIGINS = ["http://localhost:3000", "https://preprod.login.w3.ibm.com"]

# Add session middleware
app.add_middleware(
    SessionMiddleware,
    secret_key=os.getenv("SESSION_SECRET_KEY", "secret"),
    https_only=True,
)


# Function to get frontend URL
def get_frontend_url():
    """Get the primary frontend URL for redirects"""
    # Check for production environment
    frontend_url = os.environ.get("FRONTEND_URL")
    if frontend_url:
        return frontend_url
    
    try:
        # Try to read from .env file first
        with open(".env", "r") as f:
            for line in f:
                if line.startswith("FRONTEND_PORT="):
                    port = line.split("=")[1].strip()
                    if port:  # Only return if port is not empty
                        return f"http://localhost:{port}"
                    logger.warning("Empty FRONTEND_PORT in .env file")
                    break
    except Exception as e:
        logger.warning(f"Error reading .env file: {e}")

    # Fallback to environment variable or default
    frontend_port = os.environ.get("FRONTEND_PORT", "3000")
    logger.info(f"Using frontend port: {frontend_port}")
    return f"http://localhost:{frontend_port}"


def get_allowed_origins():
    """Get allowed origins for CORS based on environment"""
    origins = []
    
    # Add localhost for development
    try:
        # Try to read from .env file first
        with open(".env", "r") as f:
            for line in f:
                if line.startswith("FRONTEND_PORT="):
                    port = line.split("=")[1].strip()
                    if port:  # Only return if port is not empty
                        origins.append(f"http://localhost:{port}")
                    break
            else:
                # No FRONTEND_PORT found in .env file
                frontend_port = os.environ.get("FRONTEND_PORT", "3000")
                origins.append(f"http://localhost:{frontend_port}")
    except Exception as e:
        logger.warning(f"Error reading .env file: {e}")
        frontend_port = os.environ.get("FRONTEND_PORT", "3000")
        origins.append(f"http://localhost:{frontend_port}")
    
    # Add production/staging origins
    production_origins = [
        "https://agent.isc-code-connect.dal.dev.cirrus.ibm.com",
        "https://mvp2-test.isc-code-connect.dal.dev.cirrus.ibm.com",
        "https://isc-code-connect.dal.dev.cirrus.ibm.com",
    ]
    
    # Get additional origins from environment variable
    additional_origins = os.environ.get("ALLOWED_ORIGINS", "")
    if additional_origins:
        origins.extend([origin.strip() for origin in additional_origins.split(",") if origin.strip()])
    
    origins.extend(production_origins)
    
    logger.info(f"Allowed CORS origins: {origins}")
    return origins


# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Type"],
)

# Initialize OAuth
oauth = OAuth()
oauth.register(
    name="sso",
    client_id=CLIENT_ID,
    client_secret=CLIENT_SECRET,
    authorize_url=AUTHORIZATION_BASE_URL,
    client_kwargs={"scope": "openid profile email"},
)

# Initialize Salesforce RAG Assistant and GitHub Agent
assistant = None
github_agent = None

# Global dictionaries for per-connection agents (like Log Analysis)
log_analysis_agents = {}


@app.on_event("startup")
async def startup_event():
    global assistant, react_assistant
    assistant = await SalesforceRAGAssistant().initialize()
    # Set up requirement analyzer routes
    setup_requirement_analyzer_routes(app)

    # Initialize the requirement analyzer
    await initialize_analyzer()

    # Log successful initialization
    logger.info("Requirement analyzer routes and service initialized")


@app.on_event("shutdown")
async def shutdown_event():
    if assistant:
        await assistant.cleanup()


# GitHub Membership Check
def git_membership_check(token, org, username):
    try:
        command = [
            "curl",
            "-L",
            "-H",
            "Accept: application/vnd.github+json",
            "-H",
            f"Authorization: Bearer {token}",
            "-H",
            "X-GitHub-Api-Version: 2022-11-28",
            f"https://api.github.ibm.com/orgs/{org}/members/{username}",
        ]

        # Run the curl command to check GitHub membership
        result = subprocess.run(command, capture_output=True, text=True)

        # Check if the user is authorized or in the privileged list
        if result.returncode == 0 or username in PRIVILEGED_USERS:
            return True
        else:
            logger.error(f"GitHub authorization failed: {result.stderr}")
            return False
    except Exception as e:
        logger.error(f"Error during GitHub membership check: {str(e)}")
        return False


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    try:
        if assistant is None:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unavailable",
                    "message": "Assistant not initialized",
                },
            )

        # Get current model information
        from src.core.llm import LLMProvider

        llm_provider = LLMProvider()
        current_model = llm_provider.get_current_model()

        return {
            "status": "healthy",
            "message": "API is running",
            "assistant_status": "initialized",
            "frontend_url": get_frontend_url(),
            "heartbeat_enabled": True,
            "heartbeat_type": "simple_comments",
            "heartbeat_interval": "30 seconds",
            "timeout_protection": "enabled",
            "cirrus_compatible": True,
            "model_support": {
                "dynamic_model_selection": True,
                "current_model": current_model,
                "model_source": "frontend_request_or_env_default",
            },
        }
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return JSONResponse(
            status_code=500, content={"status": "error", "message": str(e)}
        )


@app.get("/api/stream/test")
async def test_stream_heartbeat(
    duration: int = 240,  # Test duration in seconds
    interval: float = 45.0,  # Interval between messages in seconds
    heartbeat_interval: float = 30.0,  # Heartbeat interval in seconds
):
    """
    Test endpoint to verify simple heartbeat mechanism (no frontend changes needed)

    Parameters:
    - duration: Total test duration in seconds (default: 240s = 4 minutes)
    - interval: Time between data messages in seconds (default: 45s)
    - heartbeat_interval: Heartbeat interval in seconds (default: 30s)
    """
    from api.simple_heartbeat import stream_with_simple_heartbeat
    import asyncio
    import json

    logger.info(
        f"Starting heartbeat test with parameters: duration={duration}s, message_interval={interval}s, heartbeat_interval={heartbeat_interval}s"
    )

    async def generate():
        try:
            # Simulate a slow process that takes longer than the Cirrus timeout (120s)
            async def slow_process():
                # Send initial message
                logger.info("Heartbeat test: Sending initial message")
                yield {
                    "content": f"Starting heartbeat test (duration: {duration}s, message interval: {interval}s, heartbeat: {heartbeat_interval}s)...",
                    "type": "progress",
                    "done": False,
                }

                # Calculate how many messages to send based on duration and interval
                steps = max(1, int(duration / interval))

                # Simulate long gaps between yields (this would normally timeout)
                for i in range(steps):
                    logger.info(
                        f"Heartbeat test: Sleeping for {interval}s (step {i+1}/{steps})"
                    )
                    await asyncio.sleep(
                        interval
                    )  # This would timeout without heartbeat

                    time_elapsed = (i + 1) * interval
                    time_remaining = max(0, duration - time_elapsed)

                    logger.info(
                        f"Heartbeat test: Sending progress message {i+1}/{steps}"
                    )
                    yield {
                        "content": f"Step {i+1}/{steps} completed. Time elapsed: {time_elapsed}s. Remaining: {time_remaining}s",
                        "type": "progress",
                        "done": False,
                    }

                logger.info("Heartbeat test: Sending completion message")
                yield {
                    "content": f"Test completed! Ran for {duration}s with {steps} messages and no timeout occurred.",
                    "type": "completion",
                    "done": True,
                }
                logger.info("Heartbeat test: Test process completed successfully")

            # Stream with heartbeat protection (sends SSE comments based on heartbeat_interval)
            logger.info(
                f"Heartbeat test: Starting stream_with_simple_heartbeat (interval: {heartbeat_interval}s)"
            )
            async for sse_message in stream_with_simple_heartbeat(
                slow_process(), heartbeat_interval=heartbeat_interval
            ):
                yield sse_message

        except Exception as e:
            logger.error(f"Heartbeat test error: {str(e)}")
            error_msg = {
                "content": f"Test error: {str(e)}",
                "type": "error",
                "done": True,
            }
            yield f"data: {json.dumps(error_msg)}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            # Simple heartbeat - no special frontend handling needed
            "X-Heartbeat-Enabled": "simple",
            "X-Heartbeat-Interval": str(heartbeat_interval),
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Test-Type": "simple-heartbeat",
        },
    )


# Login route to start OAuth flow
@app.get("/login")
async def login(request: Request):
    redirect_uri = REDIRECT_URI
    return await oauth.sso.authorize_redirect(request, redirect_uri)


# OAuth2 Callback to process token and fetch user info
@app.get("/redirect")
async def callback(request: Request):
    # Extract the authorization code from the query parameters
    authorization_code = request.query_params.get("code")
    if not authorization_code:
        raise HTTPException(status_code=400, detail="Authorization code is missing")

    # OAuth2 token and user info endpoints
    token_url = TOKEN_URL  # Replace with your token endpoint
    user_info_url = USERINFO_URL  # Replace with your user info endpoint
    redirect_uri = REDIRECT_URI  # Ensure it matches your initial request

    # Prepare the data for token exchange
    data = {
        "grant_type": "authorization_code",
        "code": authorization_code,
        "redirect_uri": redirect_uri,
        "client_id": CLIENT_ID,  # Replace with your client ID
        "client_secret": CLIENT_SECRET,  # Replace with your client secret
    }

    try:
        # Exchange the authorization code for an access token
        async with httpx.AsyncClient() as client:
            token_response = await client.post(token_url, data=data)
            token_response.raise_for_status()
            token_data = token_response.json()

        # Extract access token
        access_token = token_data.get("access_token")
        if not access_token:
            raise HTTPException(
                status_code=400,
                detail="Failed to retrieve access token from token response",
            )

        # Fetch user information using the access token
        headers = {"Authorization": f"Bearer {access_token}"}
        async with httpx.AsyncClient() as client:
            user_info_response = await client.get(user_info_url, headers=headers)
            user_info_response.raise_for_status()
            user_info = user_info_response.json()
        # Extract user's Git username
        git_user_name = user_info["email"].split("@")[0]

        request.session["user_name"] = user_info["name"]

        # Check for group membership and Git organization membership
        if BLUE_GROUP in user_info.get("blueGroups", []) and git_membership_check(
            GITHUB_TOKEN, GIT_ORG, git_user_name
        ):
            return RedirectResponse(url=get_frontend_url() + "/home")
        else:
            return JSONResponse(
                {"error": "Unauthorized user. Contact Administrator."}, status_code=403
            )

    except httpx.HTTPError as e:
        raise HTTPException(
            status_code=500,
            detail=f"HTTP error during token exchange or user info fetch: {e}",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")


@app.post("/api/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """Process a query request"""
    start_time = time.time()
    start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

    try:
        logger.info(
            f"Query Processing Started:"
            f"\n\tQuery: {request.query}"
            f"\n\tStart Time: {start_datetime}"
        )

        if assistant is None:
            raise HTTPException(
                status_code=503,
                detail=ErrorResponse(
                    message="Assistant not initialized", location="process_query"
                ).dict(),
            )

        # Extract user_name and session_id from request
        user_name = None
        session_id = None
        if request.user_info:
            user_name = request.user_info.get("name")
            session_id = request.user_info.get(
                "session_id"
            )  # Get session_id from request

        # If no user_name or session_id, generate temporary ones
        # if not user_name:
        #     user_name = f"temp_user_{uuid.uuid4().hex[:8]}"
        # if not session_id:
        #     session_id = str(uuid.uuid4())

        if not user_name or not session_id:
            raise HTTPException(status_code=401, detail="User not authenticated")

        # Get the selected model from request (handle both field naming conventions)
        selected_model = request.selectedModel or request.selected_model
        if selected_model:
            logger.info(f"Using selected model: {selected_model}")
        else:
            logger.info("No model selected, using default from settings")

        thread_id = assistant.get_thread_id(user_name, session_id)

        # Verify thread in app state
        if (
            not hasattr(app.state, "thread_map")
            or thread_id not in app.state.thread_map
        ):
            app.state.thread_map = getattr(app.state, "thread_map", {})
            app.state.thread_map[thread_id] = True

        response = await assistant.run(request.query, thread_id, selected_model)
        metrics = assistant.context_manager.get_metrics()

        end_time = time.time()
        end_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
        execution_time = end_time - start_time

        logger.info(
            f"Query Processing Completed:"
            f"\n\tUser: {user_name}"
            f"\n\tQuery: {request.query}"
            f"\n\tStart Time: {start_datetime}"
            f"\n\tEnd Time: {end_datetime}"
            f"\n\tExecution Time: {execution_time:.3f} seconds"
        )

        # Add execution time and timestamps to the metrics
        metrics["execution_time"] = execution_time
        metrics["start_time"] = start_datetime
        metrics["end_time"] = end_datetime

        return QueryResponse(response=response, metrics=ProcessingMetrics(**metrics))

    except Exception as e:
        end_time = time.time()
        end_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
        execution_time = end_time - start_time

        logger.error(
            f"Query Processing Failed:"
            f"\n\tQuery: {request.query}"
            f"\n\tStart Time: {start_datetime}"
            f"\n\tEnd Time: {end_datetime}"
            f"\n\tExecution Time: {execution_time:.3f} seconds"
            f"\n\tError: {str(e)}"
        )

        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(message=str(e), location="process_query").dict(),
        )


@app.post("/api/chat/reset")
async def reset_chat(request: ResetChatRequest):
    """Reset the chat state and generate new thread ID"""
    try:
        log_agent_step("API", "Resetting chat state")

        if assistant is None:
            raise HTTPException(
                status_code=503,
                detail=ErrorResponse(
                    message="Assistant not initialized", location="reset_chat"
                ).dict(),
            )

        session_id = request.session_id  # Add this to your ResetChatRequest model
        thread_id = f"{request.username}_{session_id}"

        # Clear from app state
        if hasattr(app.state, "thread_map"):
            app.state.thread_map.pop(thread_id, None)

        result = await assistant.reset_chat(request.username)

        if result["status"] == "success":
            logger.info(f"Chat state reset successfully for user: {request.username}")
            return JSONResponse(content=result)
        else:
            logger.error(f"Failed to reset chat: {result.get('message')}")
            raise HTTPException(
                status_code=500,
                detail=ErrorResponse(
                    message=result.get("message", "Failed to reset chat"),
                    location="reset_chat",
                ).dict(),
            )

    except Exception as e:
        logger.error(f"Reset chat error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(message=str(e), location="reset_chat").dict(),
        )


@app.post("/api/chat/new")
async def new_chat(request: NewChatRequest):
    """Start a new chat session"""
    try:
        log_agent_step("API", "Starting new chat session")

        if assistant is None:
            raise HTTPException(
                status_code=503,
                detail=ErrorResponse(
                    message="Assistant not initialized", location="new_chat"
                ).dict(),
            )

        # Create thread_id from username and session_id
        thread_id = f"{request.username}_{request.session_id}"

        # Pass the thread_id to the assistant's new_chat method
        result = await assistant.new_chat(thread_id)

        if result["status"] == "success":
            logger.info("New chat session started successfully")
            return JSONResponse(content=result)
        else:
            logger.error(f"Failed to start new chat: {result.get('message')}")
            raise HTTPException(
                status_code=500,
                detail=ErrorResponse(
                    message=result.get("message", "Failed to start new chat"),
                    location="new_chat",
                ).dict(),
            )

    except Exception as e:
        logger.error(f"New chat error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(message=str(e), location="new_chat").dict(),
        )


@app.post("/api/query/stream")
async def stream_query(request: QueryRequest):
    """Stream a query response with simple heartbeat protection (no frontend changes needed)"""
    start_time = time.time()
    start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

    try:
        logger.info(
            f"Query Processing Started:"
            f"\n\tQuery: {request.query}"
            f"\n\tStart Time: {start_datetime}"
        )

        if assistant is None:
            raise HTTPException(
                status_code=503,
                detail=ErrorResponse(
                    message="Assistant not initialized", location="process_query"
                ).dict(),
            )

        # Extract user_name and session_id from request
        user_name = None
        session_id = None
        if request.user_info:
            user_name = request.user_info.get("name")
            session_id = request.user_info.get("session_id")

        if not user_name or not session_id:
            raise HTTPException(status_code=401, detail="User not authenticated")

        # Get the selected model from request (handle both field naming conventions)
        selected_model = request.selectedModel or request.selected_model
        if selected_model:
            logger.info(f"Using selected model: {selected_model}")
        else:
            logger.info("No model selected, using default from settings")

        thread_id = assistant.get_thread_id(user_name, session_id)

        # Verify thread in app state
        if (
            not hasattr(app.state, "thread_map")
            or thread_id not in app.state.thread_map
        ):
            app.state.thread_map = getattr(app.state, "thread_map", {})
            app.state.thread_map[thread_id] = True

        # Use simple heartbeat streaming (no frontend changes needed)
        from api.simple_heartbeat import stream_with_simple_heartbeat

        async def generate():
            try:
                # Stream with simple heartbeat protection - sends SSE comments every 30 seconds
                async for sse_message in stream_with_simple_heartbeat(
                    assistant.stream_response(request.query, thread_id, selected_model),
                    heartbeat_interval=30.0,  # Safe margin for 120s timeout
                ):
                    yield sse_message

            except Exception as e:
                logger.error(f"Error during streaming: {str(e)}")
                import json

                error_msg = {"content": f"Error: {str(e)}", "done": True}
                yield f"data: {json.dumps(error_msg)}\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                # Simple heartbeat - no special frontend handling needed
                "X-Heartbeat-Enabled": "simple",
            },
        )

    except Exception as e:
        logger.error(f"Streaming query processing error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(message=str(e), location="stream_query").dict(),
        )


@app.get("/api/github/health")
async def github_health_check(request: Request, github_token: str = None):
    """Health check for GitHub integration - supports session-based tokens"""
    try:
        # Try to get GitHub token from multiple sources
        token_to_use = None

        # 1. Check if token is provided as query parameter
        if github_token:
            token_to_use = github_token
        # 2. Check if token is stored in session
        elif "github_token" in request.session:
            token_to_use = request.session["github_token"]
        # 3. Fall back to environment token (for backward compatibility)
        elif GITHUB_TOKEN:
            token_to_use = GITHUB_TOKEN

        if not token_to_use:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unavailable",
                    "message": "GitHub token not available. Please authenticate with GitHub SSO.",
                    "github_integration": "disabled",
                    "requires_auth": True,
                },
            )

        # Check if we can make a basic GitHub API call
        from api.github_tools import GitHubTools

        github_tools = GitHubTools(token=token_to_use)

        # Test with a simple API call (user info check)
        # Using /user endpoint for broader GitHub Enterprise compatibility
        # as /rate_limit is not supported by all GitHub Enterprise versions
        import requests

        test_url = f"{github_tools.base_url}/user"
        response = requests.get(test_url, headers=github_tools.headers, timeout=10)

        if response.status_code == 200:
            user_data = response.json()
            return {
                "status": "healthy",
                "message": "GitHub integration is working",
                "github_api": "connected",
                "api_base_url": github_tools.base_url,
                "authentication": (
                    "session-based" if token_to_use != GITHUB_TOKEN else "static"
                ),
                "user_info": {
                    "login": user_data.get("login"),
                    "name": user_data.get("name"),
                    "company": user_data.get("company"),
                    "type": user_data.get("type"),
                },
            }
        else:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unhealthy",
                    "message": f"GitHub API not accessible: {response.status_code}",
                    "github_integration": "error",
                    "details": response.text,
                },
            )

    except requests.exceptions.Timeout:
        logger.error("GitHub health check timed out")
        return JSONResponse(
            status_code=503,
            content={
                "status": "timeout",
                "message": "GitHub API request timed out",
                "github_integration": "error",
            },
        )
    except Exception as e:
        logger.error(f"GitHub health check failed: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "message": f"GitHub health check error: {str(e)}",
                "github_integration": "error",
            },
        )


@app.post("/api/github/query", response_model=GitHubQueryResponse)
async def query_github(request: GitHubQueryRequest, http_request: Request):
    """Query GitHub repositories with AI-powered analysis"""
    start_time = time.time()
    start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

    try:
        # Handle both field naming conventions (frontend vs backend)
        org_name = request.org_name or request.orgName
        repo_name = request.repo_name or request.repository
        selected_model = request.selectedModel or request.selected_model

        if not org_name or not repo_name:
            raise HTTPException(
                status_code=400, detail="Missing organization name or repository name"
            )

        logger.info(
            f"GitHub Query Processing Started:"
            f"\n\tQuery: {request.query}"
            f"\n\tRepository: {org_name}/{repo_name}"
            f"\n\tSelected Model: {selected_model}"
            f"\n\tStart Time: {start_datetime}"
        )

        # Validate user authentication
        user_name = None
        session_id = None
        if request.user_info:
            user_name = request.user_info.get("name")
            session_id = request.user_info.get("session_id")

        if not user_name or not session_id:
            raise HTTPException(status_code=401, detail="User not authenticated")

        # Extract GitHub username from user info (if available)
        git_user_name = None
        if request.user_info.get("email"):
            git_user_name = request.user_info["email"].split("@")[0]

        # Get GitHub token from multiple sources (session-based approach)
        github_token = None

        # 1. Check if token is provided in the request
        if request.github_token:
            github_token = request.github_token
        # 2. Check if token is stored in session
        elif "github_token" in http_request.session:
            github_token = http_request.session["github_token"]
        # 3. Fall back to environment token (for backward compatibility)
        elif GITHUB_TOKEN:
            github_token = GITHUB_TOKEN

        if not github_token:
            raise HTTPException(
                status_code=401,
                detail="GitHub token not available. Please authenticate with GitHub SSO.",
            )

        # Validate organization access (optional - you can customize this)
        if GIT_ORG and org_name != GIT_ORG:
            logger.warning(
                f"User {user_name} trying to access org {org_name}, expected {GIT_ORG}"
            )
            # You can choose to allow or restrict based on your requirements
            # For now, we'll allow but log the warning

        # Create GitHub agent for the specific repository
        github_agent = GitHubAgentLangGraph(
            org_name=org_name,
            repo_name=repo_name,
            github_token=github_token,
        )

        # Set the selected model if provided
        if selected_model:
            from src.core.llm import LLMProvider
            llm_provider = LLMProvider()
            llm_provider.set_model(selected_model)
            logger.info(f"✅ GitHub agent using selected model: {selected_model}")
        else:
            logger.info("ℹ️  GitHub agent using default model from settings")

        # Manage conversation history in session
        session_key = (
            f"github_chat_history_{user_name}_{session_id}_{org_name}_{repo_name}"
        )

        # Get existing conversation history from session or request
        conversation_history = request.messages or http_request.session.get(
            session_key, []
        )

        # Create thread ID for memory persistence
        thread_id = f"{user_name}_{session_id}_{org_name}_{repo_name}"

        # Process the query with LangGraph workflow and memory, passing conversation history
        result = await github_agent.query(
            request.query, thread_id, conversation_history
        )

        # Update conversation history with the new exchange
        conversation_history.append({"role": "user", "content": request.query})
        conversation_history.append({"role": "assistant", "content": result["answer"]})

        # Keep only the last 10 exchanges (20 messages) to prevent session from growing too large
        if len(conversation_history) > 20:
            conversation_history = conversation_history[-20:]

        # Store updated conversation history in session
        http_request.session[session_key] = conversation_history

        # Calculate metrics
        end_time = time.time()
        end_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
        execution_time = end_time - start_time

        # Create processing metrics
        metrics = ProcessingMetrics(
            cache_hits=0,  # GitHub API doesn't use our cache
            cache_misses=1,
            parallel_operations=1,
            average_processing_time=execution_time,
            execution_time=execution_time,
            start_time=start_datetime,
            end_time=end_datetime,
        )

        logger.info(
            f"GitHub Query Processing Completed:"
            f"\n\tUser: {user_name}"
            f"\n\tRepository: {request.org_name}/{request.repo_name}"
            f"\n\tQuery: {request.query}"
            f"\n\tTools Used: {result.get('tools_used', [])}"
            f"\n\tExecution Time: {execution_time:.3f} seconds"
        )

        return GitHubQueryResponse(
            answer=result["answer"],
            tools_used=result.get("tools_used", []),
            raw_data=result.get("raw_data"),
            metrics=metrics,
            messages=conversation_history,
        )

    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        end_time = time.time()
        end_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
        execution_time = end_time - start_time

        logger.error(
            f"GitHub Query Processing Failed:"
            f"\n\tRepository: {request.org_name}/{request.repo_name}"
            f"\n\tQuery: {request.query}"
            f"\n\tStart Time: {start_datetime}"
            f"\n\tEnd Time: {end_datetime}"
            f"\n\tExecution Time: {execution_time:.3f} seconds"
            f"\n\tError: {str(e)}"
        )

        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                message=f"GitHub query processing failed: {str(e)}",
                location="query_github",
            ).dict(),
        )


@app.get("/api/github/repository/{org_name}/{repo_name}/summary")
async def get_repository_summary(
    org_name: str, repo_name: str, request: Request, github_token: str = None
):
    """Get a quick summary of a GitHub repository"""
    try:
        # Check if user is authenticated (basic check)
        user_session = getattr(request, "session", {})
        if not user_session.get("user_name"):
            raise HTTPException(status_code=401, detail="User not authenticated")

        # Get GitHub token from multiple sources (session-based approach)
        token_to_use = None

        # 1. Check if token is provided as query parameter
        if github_token:
            token_to_use = github_token
        # 2. Check if token is stored in session
        elif "github_token" in request.session:
            token_to_use = request.session["github_token"]
        # 3. Fall back to environment token (for backward compatibility)
        elif GITHUB_TOKEN:
            token_to_use = GITHUB_TOKEN

        if not token_to_use:
            raise HTTPException(
                status_code=401,
                detail="GitHub token not available. Please authenticate with GitHub SSO.",
            )

        # Create GitHub agent
        github_agent = GitHubAgentLangGraph(
            org_name=org_name, repo_name=repo_name, github_token=token_to_use
        )

        # Get repository summary
        summary = github_agent.get_repository_summary()

        return {
            "org_name": org_name,
            "repo_name": repo_name,
            "summary": summary,
            "timestamp": datetime.now().isoformat(),
            "authentication": (
                "session-based" if token_to_use != GITHUB_TOKEN else "static"
            ),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting repository summary: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Failed to get repository summary: {str(e)}"
        )


@app.post("/api/github/store-token")
async def store_github_token(request: Request, token_request: GitHubTokenRequest):
    """Store GitHub token in user session for session-based authentication"""
    try:
        github_token = token_request.github_token
        if not github_token:
            raise HTTPException(status_code=400, detail="GitHub token is required")

        # Validate the token by making a simple API call
        from api.github_tools import GitHubTools

        github_tools = GitHubTools(token=github_token)

        import requests

        test_url = f"{github_tools.base_url}/user"
        response = requests.get(test_url, headers=github_tools.headers, timeout=5)

        if response.status_code != 200:
            raise HTTPException(
                status_code=401, detail=f"Invalid GitHub token: {response.status_code}"
            )

        # Store token in session
        request.session["github_token"] = github_token
        user_data = response.json()

        return {
            "status": "success",
            "message": "GitHub token stored successfully",
            "user": {
                "login": user_data.get("login"),
                "name": user_data.get("name"),
                "email": user_data.get("email"),
            },
        }

    except requests.exceptions.Timeout:
        raise HTTPException(status_code=408, detail="GitHub API timeout")
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=502, detail=f"GitHub API error: {str(e)}")
    except Exception as e:
        logger.error(f"Error storing GitHub token: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.delete("/api/github/remove-token")
async def remove_github_token(request: Request):
    """Remove GitHub token from user session"""
    try:
        if "github_token" in request.session:
            del request.session["github_token"]
            return {"status": "success", "message": "GitHub token removed"}
        else:
            return {"status": "info", "message": "No GitHub token found in session"}
    except Exception as e:
        logger.error(f"Error removing GitHub token: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/api/github/reset-chat")
async def reset_github_chat(request: Request, body: GitHubResetChatRequest):
    """Reset GitHub conversation history and LangGraph state for a specific repository"""
    try:
        log_agent_step(
            "API", f"Resetting GitHub chat state for {body.org_name}/{body.repo_name}"
        )

        # Clear the session-based conversation history
        session_key = f"github_chat_history_{body.username}_{body.session_id}_{body.org_name}_{body.repo_name}"
        if session_key in request.session:
            del request.session[session_key]

        # Create thread_id for LangGraph state management
        thread_id = (
            f"{body.username}_{body.session_id}_{body.org_name}_{body.repo_name}"
        )

        # Clear from app state thread map if exists
        if hasattr(app.state, "thread_map"):
            app.state.thread_map.pop(thread_id, None)

        # Get GitHub token for the user
        github_token = None
        token_key = f"github_token_{body.username}"
        if token_key in request.session:
            github_token = request.session[token_key]

        # Create GitHub agent and reset its state
        try:
            github_agent = GitHubAgentLangGraph(
                org_name=body.org_name,
                repo_name=body.repo_name,
                github_token=github_token,
            )

            # Reset the LangGraph state
            reset_result = await github_agent.reset_chat(thread_id)

            if reset_result["status"] == "success":
                logger.info(
                    f"GitHub LangGraph state reset successfully: {reset_result['message']}"
                )
                return {
                    "message": reset_result["message"],
                    "thread_id": thread_id,
                    "reset_time": reset_result["reset_time"],
                }
            else:
                logger.error(
                    f"Failed to reset GitHub LangGraph state: {reset_result['message']}"
                )
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to reset GitHub LangGraph state: {reset_result['message']}",
                )
        except Exception as agent_error:
            logger.error(f"Error creating/resetting GitHub agent: {str(agent_error)}")
            # Still clear session even if agent reset fails
            logger.info(
                f"Session cleared for {body.username} in {body.org_name}/{body.repo_name}"
            )
            return {
                "message": f"GitHub chat history reset for {body.org_name}/{body.repo_name} (session only)",
                "warning": f"LangGraph state reset failed: {str(agent_error)}",
            }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error resetting GitHub chat: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Failed to reset GitHub chat: {str(e)}"
        )


@app.post("/api/github/query/stream")
async def stream_github_query(request: GitHubQueryRequest, http_request: Request):
    """Stream a GitHub query response using LangGraph agent"""
    start_time = time.time()
    start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

    try:
        # Handle both field naming conventions (frontend vs backend)
        org_name = request.org_name or request.orgName
        repo_name = request.repo_name or request.repository
        selected_model = request.selectedModel or request.selected_model

        if not org_name or not repo_name:
            raise HTTPException(
                status_code=400, detail="Missing organization name or repository name"
            )

        logger.info(
            f"GitHub Stream Query Processing Started:"
            f"\n\tQuery: {request.query}"
            f"\n\tOrg: {org_name}"
            f"\n\tRepo: {repo_name}"
            f"\n\tSelected Model: {selected_model}"
            f"\n\tStart Time: {start_datetime}"
        )

        # Validate user authentication
        user_name = None
        session_id = None
        if request.user_info:
            user_name = request.user_info.get("name")
            session_id = request.user_info.get("session_id")

        if not user_name or not session_id:
            raise HTTPException(status_code=401, detail="User not authenticated")

        # Extract GitHub username from user info (if available)
        git_user_name = None
        if request.user_info.get("email"):
            git_user_name = request.user_info["email"].split("@")[0]

        # Get GitHub token from multiple sources (session-based approach)
        github_token = None

        # 1. Check if token is provided in the request
        if request.github_token:
            github_token = request.github_token
        # 2. Check if token is stored in session
        elif "github_token" in http_request.session:
            github_token = http_request.session["github_token"]
        # 3. Fall back to environment token (for backward compatibility)
        elif GITHUB_TOKEN:
            github_token = GITHUB_TOKEN

        if not github_token:
            raise HTTPException(
                status_code=401,
                detail="GitHub token not available. Please authenticate with GitHub SSO.",
            )

        # Validate organization access (optional - you can customize this)
        if GIT_ORG and org_name != GIT_ORG:
            logger.warning(
                f"User {user_name} trying to access org {org_name}, expected {GIT_ORG}"
            )
            # You can choose to allow or restrict based on your requirements
            # For now, we'll allow but log the warning
        
        # Create GitHub agent for the specific repository
        github_agent = GitHubAgentLangGraph(
            org_name=org_name,
            repo_name=repo_name,
            github_token=github_token,
        )

        # Set the selected model if provided
        if selected_model:
            from src.core.llm import LLMProvider
            llm_provider = LLMProvider()
            llm_provider.set_model(selected_model)
            logger.info(f"✅ GitHub agent using selected model: {selected_model}")
        else:
            logger.info("ℹ️  GitHub agent using default model from settings")

        # Manage conversation history in session
        session_key = (
            f"github_chat_history_{user_name}_{session_id}_{org_name}_{repo_name}"
        )

        # Get existing conversation history from session or request
        conversation_history = request.messages or http_request.session.get(
            session_key, []
        )

        # Create thread ID for memory persistence
        thread_id = f"{user_name}_{session_id}_{org_name}_{repo_name}"

        async def generate():
            try:
                async for chunk in github_agent.stream_query(
                    request.query, thread_id, conversation_history
                ):
                    # Handle different types of streaming events
                    if chunk.get("type") == "progress":
                        # Send progress events with special event type
                        progress_data = {
                            "content": chunk.get("content", ""),
                            "type": "progress",
                            "done": False,
                            "details": chunk.get("details", {}),
                        }
                        yield f"event: progress\ndata: {json.dumps(progress_data)}\n\n"
                    elif chunk.get("type") == "error":
                        # Send error events
                        yield f"event: error\ndata: {json.dumps(chunk)}\n\n"
                        break
                    else:
                        # Send regular content events
                        yield f"data: {json.dumps(chunk)}\n\n"

                    if chunk.get("done", False):
                        execution_time = time.time() - start_time
                        logger.info(
                            f"GitHub stream completed in {execution_time:.2f} seconds"
                        )
                        break

            except Exception as e:
                logger.error(f"Error during GitHub streaming: {str(e)}")
                error_msg = {
                    "content": f"Error: {str(e)}",
                    "type": "error",
                    "done": True,
                }
                yield f"data: {json.dumps(error_msg)}\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "POST, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type",
            },
        )

    except Exception as e:
        logger.error(f"GitHub streaming query processing error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(message=str(e), location="stream_github_query").dict(),
        )


@app.get("/api/models")
async def get_available_models():
    """Get list of available LLM models"""
    try:
        from src.core.llm import LLMProvider

        llm_provider = LLMProvider()

        # Get available models from WatsonX
        available_models = llm_provider.list_available_models()
        current_model = llm_provider.get_current_model()

        # Common IBM models that are typically available
        common_models = [
            "ibm/granite-3-2-8b-instruct",
            "ibm/granite-3-8b-instruct",
            "ibm/granite-3.3-8b-instruct",
            "ibm/granite-3.3-2b-instruct",
            "meta-llama/llama-3-70b-instruct",
            "meta-llama/llama-3-8b-instruct",
            "mistralai/mixtral-8x7b-instruct-v01",
        ]

        return {
            "status": "success",
            "current_model": current_model,
            "available_models": (
                available_models.get("resources", [])
                if hasattr(available_models, "get")
                else common_models
            ),
            "common_models": common_models,
            "message": "Use 'selectedModel' field in query requests to specify model",
        }

    except Exception as e:
        logger.error(f"Error getting available models: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "message": f"Error retrieving models: {str(e)}",
                "current_model": None,
                "available_models": [],
            },
        )


async def stream_response_generator(query: str, start_time: float):
    """Generate streaming response"""
    try:
        async for chunk in assistant.stream_response(query):
            # Format as SSE data
            if chunk["done"]:
                execution_time = time.time() - start_time
                logger.info(f"Stream completed in {execution_time:.2f} seconds")
            # Ensure proper SSE format and immediate flushing
            yield f"data: {json.dumps(chunk)}\n\n"
    except Exception as e:
        error_response = {"content": f"Error: {str(e)}", "done": True}
        yield f"data: {json.dumps(error_response)}\n\n"

# ================================
# SALESFORCE API ENDPOINTS
# ================================

# Global storage for Salesforce connections
salesforce_connections = {}
salesforce_agents = {}

def get_salesforce_connections() -> dict:
    """Get the current salesforce connections dict - for use by agents"""
    return salesforce_connections

# File to persist connection data
CONNECTIONS_FILE = "salesforce_connections.json"

def save_connection_metadata(connection_id: str, auth_data: Dict, connection_info: Dict):
    """Save connection metadata to persistent storage (without sensitive data)"""
    try:
        # Load existing connections
        connections_metadata = {}
        if os.path.exists(CONNECTIONS_FILE):
            with open(CONNECTIONS_FILE, 'r') as f:
                connections_metadata = json.load(f)
        
        # Add new connection metadata (NO sensitive data)
        safe_auth_data = {
            "auth_type": auth_data.get("auth_type"),
            "username": auth_data.get("username"),
            "domain": auth_data.get("domain", "login"),
            "sandbox": auth_data.get("sandbox", False),
            "instance_url": connection_info.get("instance_url")
            # Deliberately NOT storing password, tokens, or secrets
        }
        
        connections_metadata[connection_id] = {
            "auth_data": safe_auth_data,
            "org_info": connection_info.get("org_info", {}),
            "created_at": datetime.now().isoformat(),
            "last_used": datetime.now().isoformat()
        }
        
        # Save to file
        with open(CONNECTIONS_FILE, 'w') as f:
            json.dump(connections_metadata, f, indent=2)
            
    except Exception as e:
        logger.error(f"Error saving connection metadata: {e}")

def load_connection_metadata() -> Dict:
    """Load connection metadata from persistent storage"""
    try:
        if os.path.exists(CONNECTIONS_FILE):
            with open(CONNECTIONS_FILE, 'r') as f:
                return json.load(f)
    except Exception as e:
        logger.error(f"Error loading connection metadata: {e}")
    return {}

async def try_session_recovery(connection_id: str) -> bool:
    """Try to recover connection using existing session/tokens if available"""
    try:
        # For now, return False since we don't store sensitive data
        # In the future, this could try to use refresh tokens or session cookies
        logger.info(f"Session recovery not implemented for connection: {connection_id}")
        return False
        
    except Exception as e:
        logger.error(f"Error in session recovery: {e}")
        return False

@app.get("/api/salesforce/debug/connections")
async def debug_connections():
    """Debug endpoint to check available connections"""
    return {
        "connections": list(salesforce_connections.keys()),
        "connection_details": {
            conn_id: {
                "last_activity": conn_data.get("last_activity"),
                "has_sf_tools": "sf_tools" in conn_data
            }
            for conn_id, conn_data in salesforce_connections.items()
        }
    }

async def auto_reconnect_salesforce(connection_id: str, auth_data: Dict) -> bool:
    """Attempt to auto-reconnect to Salesforce using stored auth data"""
    try:
        logger.info(f"Attempting auto-reconnection for connection: {connection_id}")
        
        # Create new Salesforce tools instance
        sf_tools = SalesforceTools()
        
        # Reconnect using stored auth data
        connection_result = await sf_tools.connect_with_auth(auth_data)
        
        if connection_result["success"]:
            # Restore the connection
            salesforce_connections[connection_id] = {
                "sf_tools": sf_tools,
                "connection_info": connection_result,
                "auth_data": auth_data,
                "created_at": datetime.now().isoformat(),
                "last_activity": datetime.now().isoformat(),
                "auto_reconnected": True
            }
            
            logger.info(f"Auto-reconnection successful for connection: {connection_id}")
            return True
        else:
            logger.error(f"Auto-reconnection failed for connection {connection_id}: {connection_result.get('error')}")
            return False
            
    except Exception as e:
        logger.error(f"Auto-reconnection error for connection {connection_id}: {str(e)}")
        return False

@app.get("/api/salesforce/connections/health")
async def check_connections_health():
    """Check if any active connections exist"""
    active_connections = len(salesforce_connections)
    return {
        "has_active_connections": active_connections > 0,
        "active_connection_count": active_connections,
        "connection_ids": list(salesforce_connections.keys()),
        "message": "No active connections found. Please reconnect to Salesforce." if active_connections == 0 else f"{active_connections} active connection(s) found."
    }

@app.options("/api/salesforce/connect")
async def salesforce_connect_options():
    """Handle preflight requests for Salesforce connect endpoint"""
    return JSONResponse(
        status_code=200,
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "POST, OPTIONS",
            "Access-Control-Allow-Headers": "*",
            "Access-Control-Max-Age": "3600",
        },
        content={}
    )

@app.post("/api/salesforce/connect", response_model=SalesforceConnectionResponse)
async def connect_salesforce(auth_data: SalesforceAuthModel):
    """Establish connection to Salesforce org"""
    try:
        logger.info(f"Connecting to Salesforce with auth type: {auth_data.auth_type}")
        
        # Create Salesforce tools instance
        sf_tools = SalesforceTools()
        
        # Connect using the provided authentication
        connection_result = await sf_tools.connect_with_auth(auth_data.dict())
        
        if connection_result["success"]:
            connection_id = str(uuid.uuid4())
            
            # Store the connection with auth data for auto-reconnection
            salesforce_connections[connection_id] = {
                "sf_tools": sf_tools,
                "connection_info": connection_result,
                "auth_data": auth_data.dict(),  # Store auth data for reconnection
                "created_at": datetime.now().isoformat(),
                "last_activity": datetime.now().isoformat()
            }
            
            # Save connection metadata for persistence (without sensitive data)
            save_connection_metadata(connection_id, auth_data.dict(), connection_result)
            
            logger.info(f"Salesforce connection established: {connection_id}")
            
            return SalesforceConnectionResponse(
                success=True,
                connection_id=connection_id,
                org_info=connection_result.get("org_info"),
                user_info=connection_result.get("user_info"),
                instance_url=connection_result.get("instance_url"),
                version=connection_result.get("version"),
                timestamp=datetime.now().isoformat()
            )
        else:
            return SalesforceConnectionResponse(
                success=False,
                connection_id="",
                timestamp=datetime.now().isoformat(),
                error=connection_result.get("error", "Failed to connect to Salesforce")
            )
            
    except Exception as e:
        logger.error(f"Error connecting to Salesforce: {str(e)}")
        return SalesforceConnectionResponse(
            success=False,
            connection_id="",
            timestamp=datetime.now().isoformat(),
            error=str(e)
        )

@app.post("/api/salesforce/{connection_id}/reconnect", response_model=SalesforceConnectionResponse)
async def reconnect_salesforce_with_same_id(connection_id: str, auth_data: SalesforceAuthModel):
    """Reconnect to Salesforce using the same connection ID with MongoDB integration"""
    try:
        logger.info(f"Attempting to reconnect with connection ID: {connection_id}")
        
        # Get stored connection details to verify this is a valid reconnection
        stored_details = await get_stored_connection_details(connection_id)
        
        if stored_details:
            logger.info(f"Found stored connection for {stored_details.get('org_name')} - proceeding with reconnection")
        
        # Create Salesforce tools instance
        sf_tools = SalesforceTools()
        
        # Force the connection to use the existing connection_id
        sf_tools.connection_id = connection_id
        
        # Connect using the provided authentication
        connection_result = await sf_tools.connect_with_auth(auth_data.dict())
        
        if connection_result["success"]:
            # Verify org if we have stored details
            if stored_details:
                new_org_id = connection_result.get("org_info", {}).get("Id")
                stored_org_id = stored_details.get("org_id")
                
                if stored_org_id and new_org_id != stored_org_id:
                    logger.warning(f"Org ID mismatch - stored: {stored_org_id}, new: {new_org_id}")
                    return SalesforceConnectionResponse(
                        success=False,
                        connection_id=connection_id,
                        timestamp=datetime.now().isoformat(),
                        error=f"You're connecting to a different Salesforce org. Expected {stored_details.get('org_name')}, but got a different organization."
                    )
            
            # Restore the connection with the same ID
            salesforce_connections[connection_id] = {
                "sf_tools": sf_tools,
                "connection_info": connection_result,
                "auth_data": auth_data.dict(),
                "created_at": datetime.now().isoformat(),
                "last_activity": datetime.now().isoformat(),
                "reconnected": True
            }
            
            # Update MongoDB with the reconnection
            db = await get_mongodb_client()
            if db is not None:
                await db.salesforce_connections.update_one(
                    {"connectionId": connection_id},
                    {
                        "$set": {
                            "isActive": True,
                            "lastUsed": datetime.now().isoformat(),
                            "updatedAt": datetime.now().isoformat(),
                            "orgInfo": connection_result.get("org_info", {}),
                            "userInfo": connection_result.get("user_info", {})
                        }
                    }
                )
                logger.info(f"Updated MongoDB connection status for {connection_id}")
            
            logger.info(f"Successfully reconnected Salesforce connection: {connection_id}")
            
            return SalesforceConnectionResponse(
                success=True,
                connection_id=connection_id,
                org_info=connection_result.get("org_info"),
                user_info=connection_result.get("user_info"),
                instance_url=connection_result.get("instance_url"),
                version=connection_result.get("version"),
                timestamp=datetime.now().isoformat()
            )
        else:
            return SalesforceConnectionResponse(
                success=False,
                connection_id=connection_id,
                timestamp=datetime.now().isoformat(),
                error=connection_result.get("error", "Failed to reconnect to Salesforce")
            )
            
    except Exception as e:
        logger.error(f"Error reconnecting to Salesforce: {str(e)}")
        return SalesforceConnectionResponse(
            success=False,
            connection_id=connection_id,
            timestamp=datetime.now().isoformat(),
            error=str(e)
        )

@app.get("/api/salesforce/{connection_id}/status", response_model=SalesforceConnectionStatus)
async def get_connection_status(connection_id: str):
    """Get Salesforce connection status with auto-reconnection using MongoDB"""
    try:
        # First check if connection exists in memory
        if connection_id not in salesforce_connections:
            logger.info(f"Connection {connection_id} not found in memory, checking MongoDB...")
            
            # Try to get connection details from MongoDB
            stored_details = await get_stored_connection_details(connection_id)
            
            if stored_details:
                org_name = stored_details.get("org_name", "Unknown Org")
                last_used = stored_details.get("last_used", "Unknown")
                instance_url = stored_details.get("instance_url", "")
                auth_type = stored_details.get("auth_type", "")
                
                logger.info(f"Found stored connection for {org_name}, but cannot auto-reconnect without fresh credentials")
                
                # Provide helpful reconnection information
                raise HTTPException(
                    status_code=404, 
                    detail={
                        "error": "Connection expired",
                        "message": f"Your connection to {org_name} has expired. Please reconnect to continue.",
                        "action": "reconnect_required",
                        "connection_id": connection_id,
                        "reconnect_info": {
                            "org_name": org_name,
                            "instance_url": instance_url,
                            "auth_type": auth_type,
                            "last_used": last_used
                        },
                        "org_info": stored_details.get("org_info", {}),
                        "user_info": stored_details.get("user_info", {})
                    }
                )
            else:
                logger.warning(f"Connection {connection_id} not found in MongoDB either")
                raise HTTPException(
                    status_code=404, 
                    detail={
                        "error": "Connection not found",
                        "message": "This connection ID is not recognized. Please establish a new connection.",
                        "action": "new_connection_required",
                        "connection_id": connection_id
                    }
                )
        
        connection = salesforce_connections[connection_id]
        sf_tools = connection["sf_tools"]
        
        # Check connection health
        health_check = await sf_tools.health_check()
        
        # Get org limits
        limits_info = await sf_tools.get_org_limits()
        
        return SalesforceConnectionStatus(
            connection_id=connection_id,
            is_active=health_check.get("is_active", False),
            last_activity=connection.get("last_activity"),
            org_info=connection["connection_info"].get("org_info"),
            user_info=connection["connection_info"].get("user_info"),
            session_expires=health_check.get("session_expires"),
            api_calls_used=limits_info.get("DailyApiRequests", {}).get("Remaining"),
            api_calls_limit=limits_info.get("DailyApiRequests", {}).get("Max")
        )
        
    except HTTPException:
        # Re-raise HTTPExceptions (like 404) without modification
        raise
    except Exception as e:
        logger.error(f"Error getting connection status: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/salesforce/{connection_id}/objects", response_model=SalesforceObjectResponse)
async def get_salesforce_objects(
    connection_id: str,
    object_type: str = "all",
    include_fields: bool = False,
    include_relationships: bool = False
):
    """Get Salesforce objects metadata"""
    try:
        if connection_id not in salesforce_connections:
            raise HTTPException(status_code=404, detail="Connection not found")
        
        sf_tools = salesforce_connections[connection_id]["sf_tools"]
        
        # Update last activity
        salesforce_connections[connection_id]["last_activity"] = datetime.now().isoformat()
        
        # Get objects based on type
        if object_type == "standard":
            objects = await sf_tools.get_standard_objects()
        elif object_type == "custom":
            objects = await sf_tools.get_custom_objects()
        else:
            objects = await sf_tools.get_all_objects()
        
        # Enhance with additional metadata if requested
        if include_fields or include_relationships:
            enhanced_objects = []
            for obj in objects[:20]:  # Limit for performance
                enhanced_obj = obj.copy()
                
                if include_fields:
                    try:
                        fields = await sf_tools.get_object_fields(obj["name"])
                        enhanced_obj["fields"] = fields[:10]  # Limit fields
                    except:
                        enhanced_obj["fields"] = []
                
                if include_relationships:
                    try:
                        relationships = await sf_tools.get_relationships(obj["name"])
                        enhanced_obj["relationships"] = relationships
                    except:
                        enhanced_obj["relationships"] = []
                
                enhanced_objects.append(enhanced_obj)
            
            objects = enhanced_objects
        
        return SalesforceObjectResponse(
            success=True,
            objects=objects,
            total_count=len(objects),
            filtered_count=len(objects),
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Error getting Salesforce objects: {str(e)}")
        return SalesforceObjectResponse(
            success=False,
            objects=[],
            total_count=0,
            filtered_count=0,
            timestamp=datetime.now().isoformat(),
            error=str(e)
        )

@app.get("/api/salesforce/{connection_id}/objects/{object_name}", response_model=SalesforceObjectDetailResponse)
async def get_object_details(
    connection_id: str,
    object_name: str,
    include_fields: bool = True,
    include_relationships: bool = True,
    include_record_types: bool = False,
    include_validation_rules: bool = False
):
    """Get detailed information about a specific Salesforce object"""
    try:
        if connection_id not in salesforce_connections:
            raise HTTPException(status_code=404, detail="Connection not found")
        
        sf_tools = salesforce_connections[connection_id]["sf_tools"]
        
        # Update last activity
        salesforce_connections[connection_id]["last_activity"] = datetime.now().isoformat()
        
        # Get object describe
        object_info = await sf_tools.get_object_describe(object_name)
        
        response_data = {
            "success": True,
            "object_name": object_name,
            "object_info": object_info,
            "timestamp": datetime.now().isoformat()
        }
        
        # Get fields if requested
        if include_fields:
            try:
                fields = await sf_tools.get_object_fields(object_name)
                response_data["fields"] = fields
            except Exception as e:
                logger.warning(f"Error getting fields for {object_name}: {str(e)}")
                response_data["fields"] = []
        
        # Get relationships if requested
        if include_relationships:
            try:
                relationships = await sf_tools.get_relationships(object_name)
                # Flatten the relationships into a single list for the response model
                flattened_relationships = []
                if isinstance(relationships, dict):
                    # Add parent relationships with type identifier
                    for rel in relationships.get("parent_relationships", []):
                        rel["relationship_category"] = "parent"
                        flattened_relationships.append(rel)
                    # Add child relationships with type identifier  
                    for rel in relationships.get("child_relationships", []):
                        rel["relationship_category"] = "child"
                        flattened_relationships.append(rel)
                    response_data["relationships"] = flattened_relationships
                else:
                    response_data["relationships"] = relationships
            except Exception as e:
                logger.warning(f"Error getting relationships for {object_name}: {str(e)}")
                response_data["relationships"] = []
        
        # Get record types if requested
        if include_record_types:
            try:
                record_types = await sf_tools.get_record_types(object_name)
                response_data["record_types"] = record_types
            except Exception as e:
                logger.warning(f"Error getting record types for {object_name}: {str(e)}")
                response_data["record_types"] = []
        
        # Get validation rules if requested
        if include_validation_rules:
            try:
                validation_rules = await sf_tools.get_validation_rules(object_name)
                response_data["validation_rules"] = validation_rules
            except Exception as e:
                logger.warning(f"Error getting validation rules for {object_name}: {str(e)}")
                response_data["validation_rules"] = []
        
        return SalesforceObjectDetailResponse(**response_data)
        
    except Exception as e:
        logger.error(f"Error getting object details for {object_name}: {str(e)}")
        return SalesforceObjectDetailResponse(
            success=False,
            object_name=object_name,
            object_info={},
            timestamp=datetime.now().isoformat(),
            error=str(e)
        )

@app.post("/api/salesforce/soql/generate", response_model=SOQLGenerationResponse)
async def generate_soql(request: SOQLGenerationRequest):
    """Generate SOQL query from natural language"""
    try:
        connection_id = request.connection_id

        if connection_id not in salesforce_connections:
            raise HTTPException(status_code=404, detail="Connection not found")

        # Extract selected model
        selected_model = request.selectedModel
        if selected_model:
            logger.info(f"Using selected model for SOQL: {selected_model}")

        # Update last activity
        salesforce_connections[connection_id]["last_activity"] = datetime.now().isoformat()

        # Get or create SOQL agent for this connection
        if connection_id not in salesforce_agents:
            # Pass the SalesforceTools instance directly to avoid module import issues
            sf_tools = salesforce_connections[connection_id]["sf_tools"]
            salesforce_agents[connection_id] = create_salesforce_soql_agent(connection_id, sf_tools)

        soql_agent = salesforce_agents[connection_id]

        # Set model if specified
        if selected_model:
            try:
                soql_agent.set_model(selected_model)
                logger.info(f"✅ SOQL agent using selected model: {selected_model}")
            except Exception as e:
                logger.warning(f"Failed to set model {selected_model}: {e}")

        # Generate thread ID if not provided
        thread_id = request.thread_id or f"soql_{str(uuid.uuid4())}"

        # Generate SOQL query
        result = await soql_agent.generate_soql(
            natural_language_query=request.natural_language_query,
            thread_id=thread_id,
            conversation_history=request.conversation_history
        )

        if result["status"] == "success":
            response_data = result["result"]
            return SOQLGenerationResponse(
                success=response_data.get("success", True),
                soql_query=response_data.get("soql_query"),
                explanation=response_data.get("explanation"),
                components=response_data.get("components"),
                analysis=response_data.get("analysis"),
                metadata=response_data.get("metadata"),
                optimization=response_data.get("optimization"),
                thread_id=thread_id,
                timestamp=datetime.now().isoformat()
            )
        else:
            return SOQLGenerationResponse(
                success=False,
                thread_id=thread_id,
                timestamp=datetime.now().isoformat(),
                error=result.get("error", "Failed to generate SOQL query")
            )

    except Exception as e:
        logger.error(f"Error generating SOQL: {str(e)}")
        return SOQLGenerationResponse(
            success=False,
            thread_id=request.thread_id or "unknown",
            timestamp=datetime.now().isoformat(),
            error=str(e)
        )

@app.post("/api/salesforce/soql/generate/stream")
async def generate_soql_stream(request: SOQLGenerationRequest):
    """Generate SOQL query with streaming updates"""
    try:
        connection_id = request.connection_id

        if connection_id not in salesforce_connections:
            raise HTTPException(status_code=404, detail="Connection not found")

        # Extract selected model
        selected_model = request.selectedModel
        if selected_model:
            logger.info(f"Using selected model for SOQL: {selected_model}")

        # Update last activity
        salesforce_connections[connection_id]["last_activity"] = datetime.now().isoformat()

        # Get or create SOQL agent for this connection
        if connection_id not in salesforce_agents:
            # Pass the SalesforceTools instance directly to avoid module import issues
            sf_tools = salesforce_connections[connection_id]["sf_tools"]
            salesforce_agents[connection_id] = create_salesforce_soql_agent(connection_id, sf_tools)

        soql_agent = salesforce_agents[connection_id]

        # Set model if specified
        if selected_model:
            try:
                soql_agent.set_model(selected_model)
                logger.info(f"✅ SOQL agent using selected model: {selected_model}")
            except Exception as e:
                logger.warning(f"Failed to set model {selected_model}: {e}")

        # Generate thread ID if not provided
        thread_id = request.thread_id or f"soql_{str(uuid.uuid4())}"

        async def soql_stream_generator():
            try:
                async for chunk in soql_agent.generate_soql_stream(
                    natural_language_query=request.natural_language_query,
                    thread_id=thread_id,
                    conversation_history=request.conversation_history
                ):
                    # Format chunk for streaming
                    stream_chunk = SOQLStreamChunk(
                        type="progress",
                        data=chunk,
                        timestamp=datetime.now().isoformat()
                    )
                    yield f"data: {json.dumps(stream_chunk.dict())}\n\n"

                # Send completion chunk
                completion_chunk = SOQLStreamChunk(
                    type="done",
                    message="SOQL generation completed",
                    timestamp=datetime.now().isoformat()
                )
                yield f"data: {json.dumps(completion_chunk.dict())}\n\n"

            except Exception as e:
                error_chunk = SOQLStreamChunk(
                    type="error",
                    message=str(e),
                    timestamp=datetime.now().isoformat()
                )
                yield f"data: {json.dumps(error_chunk.dict())}\n\n"

        return StreamingResponse(
            soql_stream_generator(),
            media_type="text/plain",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "Content-Type": "text/plain; charset=utf-8"
            }
        )

    except Exception as e:
        logger.error(f"Error in SOQL streaming: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/salesforce/soql/validate", response_model=SOQLValidationResponse)
async def validate_soql(request: SOQLValidationRequest):
    """Validate SOQL query"""
    try:
        connection_id = request.connection_id
        
        if connection_id not in salesforce_connections:
            raise HTTPException(status_code=404, detail="Connection not found")
        
        sf_tools = salesforce_connections[connection_id]["sf_tools"]
        
        # Update last activity
        salesforce_connections[connection_id]["last_activity"] = datetime.now().isoformat()
        
        # Validate the SOQL query
        validation_result = await sf_tools.validate_soql(request.soql_query)
        
        response_data = {
            "success": True,
            "is_valid": validation_result.get("is_valid", False),
            "timestamp": datetime.now().isoformat()
        }
        
        if "syntax_errors" in validation_result:
            response_data["syntax_errors"] = validation_result["syntax_errors"]
        
        if "warnings" in validation_result:
            response_data["warnings"] = validation_result["warnings"]
        
        if "suggestions" in validation_result:
            response_data["suggestions"] = validation_result["suggestions"]
        
        # Execute query for testing if requested and valid
        if request.execute_query and validation_result.get("is_valid", False):
            try:
                # Add LIMIT to the query for testing if not present
                test_query = request.soql_query
                if "LIMIT" not in test_query.upper():
                    test_query += f" LIMIT {request.limit_results}"
                
                execution_result = await sf_tools.execute_soql(test_query)
                response_data["execution_result"] = {
                    "success": True,
                    "record_count": len(execution_result.get("records", [])),
                    "records": execution_result.get("records", [])[:request.limit_results]
                }
            except Exception as e:
                response_data["execution_result"] = {
                    "success": False,
                    "error": str(e)
                }
        
        return SOQLValidationResponse(**response_data)
        
    except Exception as e:
        logger.error(f"Error validating SOQL: {str(e)}")
        return SOQLValidationResponse(
            success=False,
            is_valid=False,
            timestamp=datetime.now().isoformat(),
            error=str(e)
        )

@app.post("/api/salesforce/{connection_id}/metadata/export", response_model=SalesforceMetadataExportResponse)
async def export_metadata(connection_id: str, request: SalesforceMetadataExportRequest):
    """Export Salesforce metadata"""
    try:
        if connection_id not in salesforce_connections:
            raise HTTPException(status_code=404, detail="Connection not found")
        
        sf_tools = salesforce_connections[connection_id]["sf_tools"]
        
        # Update last activity
        salesforce_connections[connection_id]["last_activity"] = datetime.now().isoformat()
        
        # Export metadata based on type
        export_result = await sf_tools.export_metadata(
            export_type=request.export_type,
            object_names=request.object_names,
            format=request.format,
            include_system_fields=request.include_system_fields
        )
        
        return SalesforceMetadataExportResponse(
            success=export_result.get("success", True),
            export_data=export_result.get("data"),
            record_count=export_result.get("record_count", 0),
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Error exporting metadata: {str(e)}")
        return SalesforceMetadataExportResponse(
            success=False,
            timestamp=datetime.now().isoformat(),
            error=str(e)
        )

@app.post("/api/salesforce/reset-chat", response_model=SalesforceResetChatResponse)
async def reset_salesforce_chat(request: SalesforceResetChatRequest):
    """Reset Salesforce chat state"""
    try:
        connection_id = request.connection_id
        
        if connection_id not in salesforce_connections:
            raise HTTPException(status_code=404, detail="Connection not found")
        
        # Reset agent if exists
        if connection_id in salesforce_agents:
            agent = salesforce_agents[connection_id]
            reset_result = await agent.reset_chat(request.thread_id)
            
            return SalesforceResetChatResponse(
                success=reset_result.get("status") == "success",
                connection_id=connection_id,
                thread_id=request.thread_id,
                reset_time=reset_result.get("reset_time", datetime.now().isoformat()),
                message=reset_result.get("message", "Chat state reset successfully"),
                error=reset_result.get("message") if reset_result.get("status") == "error" else None
            )
        else:
            return SalesforceResetChatResponse(
                success=True,
                connection_id=connection_id,
                thread_id=request.thread_id,
                reset_time=datetime.now().isoformat(),
                message="No active chat session to reset"
            )
        
    except Exception as e:
        logger.error(f"Error resetting Salesforce chat: {str(e)}")
        return SalesforceResetChatResponse(
            success=False,
            connection_id=request.connection_id,
            thread_id=request.thread_id,
            reset_time=datetime.now().isoformat(),
            message="Failed to reset chat state",
            error=str(e)
        )

@app.delete("/api/salesforce/{connection_id}")
async def disconnect_salesforce(connection_id: str):
    """Disconnect from Salesforce and clean up resources"""
    try:
        if connection_id not in salesforce_connections:
            raise HTTPException(status_code=404, detail="Connection not found")
        
        # Clean up connection and agent
        del salesforce_connections[connection_id]
        
        if connection_id in salesforce_agents:
            del salesforce_agents[connection_id]
        
        logger.info(f"Salesforce connection {connection_id} disconnected")
        
        return {
            "success": True,
            "message": "Salesforce connection disconnected successfully",
            "connection_id": connection_id,
            "timestamp": datetime.now().isoformat()
        }
        
    except HTTPException:
        # Re-raise HTTPExceptions (like 404) without modification
        raise
    except Exception as e:
        logger.error(f"Error disconnecting Salesforce: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ================================
# END SALESFORCE API ENDPOINTS
# ================================

# ================================
# LOG ANALYSIS API ENDPOINTS
# ================================

# Storage for log analysis agents per connection
log_analysis_agents = {}

# ReACT agents are already declared at the top of the file

@app.post("/api/logs/analyze", response_model=LogAnalysisResponse)
async def analyze_log(request: LogAnalysisRequest, http_request: Request):
    """Analyze a log message and provide comprehensive error analysis and solutions"""
    try:
        # Validate Salesforce connection
        if request.sf_connection_id not in salesforce_connections:
            raise HTTPException(
                status_code=404, 
                detail=f"Salesforce connection {request.sf_connection_id} not found. Please connect to Salesforce first."
            )
        
        # Extract GitHub token using the established pattern
        github_token = None
        if hasattr(request, 'github_token') and request.github_token:
            github_token = request.github_token
            logger.info("GitHub token found in request")
        elif "github_token" in http_request.session:
            github_token = http_request.session["github_token"]
            logger.info("GitHub token found in session")
        else:
            github_token = GITHUB_TOKEN
            logger.info(f"GitHub token from environment: {'found' if github_token else 'not found'}")
        
        logger.info(f"Final GitHub token status: {'enabled' if github_token else 'disabled'}")
        
        # Get or create log analysis agent with GitHub token
        agent_key = f"{request.sf_connection_id}_{github_token is not None}"
        if agent_key not in log_analysis_agents:
            sf_tools = salesforce_connections[request.sf_connection_id]["sf_tools"]
            log_analysis_agents[agent_key] = create_log_analysis_agent(
                sf_connection_id=request.sf_connection_id,
                sf_tools=sf_tools,
                github_token=github_token
            )
            logger.info(f"Created log analysis agent for connection: {request.sf_connection_id}, GitHub: {'enabled' if github_token else 'disabled'}")
        
        agent = log_analysis_agents[agent_key]
        
        # Generate thread ID
        thread_id = f"log_analysis_{uuid.uuid4().hex[:8]}"
        
        # Perform analysis
        start_time = time.time()
        result = await agent.analyze_log(request, thread_id)
        processing_time = time.time() - start_time
        
        # Convert to response format
        if result.get("success", False):
            return LogAnalysisResponse(
                success=True,
                analysis=result.get("analysis_summary"),
                slack_formatted=result.get("slack_formatted"),
                tools_used=result.get("processing_metadata", {}).get("tools_used", []),
                processing_metrics={
                    "processing_time": processing_time,
                    "thread_id": thread_id,
                    "confidence_score": result.get("analysis_summary", {}).get("confidence_score", 0.0),
                    "context_sources": result.get("processing_metadata", {}).get("context_sources", {})
                },
                messages=request.messages or []
            )
        else:
            error_detail = result.get("error", {})
            return LogAnalysisErrorResponse(
                success=False,
                error=error_detail.get("message", "Analysis failed"),
                error_code=error_detail.get("node", "unknown"),
                details=error_detail,
                partial_analysis=result.get("partial_results"),
                suggestions=[
                    "Ensure the log message contains sufficient error details",
                    "Verify Salesforce connection permissions",
                    "Provide additional context files if available",
                    "Check if the error log format is supported"
                ]
            )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in log analysis: {str(e)}")
        return LogAnalysisErrorResponse(
            success=False,
            error=str(e),
            error_code="analysis_error",
            suggestions=[
                "Check if the Salesforce connection is active",
                "Verify the log message format",
                "Try again with simplified input"
            ]
        )

@app.post("/api/logs/analyze/stream")
async def stream_log_analysis(request: LogAnalysisRequest, http_request: Request):
    """Stream log analysis with real-time progress updates"""
    try:
        # Validate Salesforce connection
        if request.sf_connection_id not in salesforce_connections:
            raise HTTPException(
                status_code=404, 
                detail=f"Salesforce connection {request.sf_connection_id} not found"
            )
        
        # Extract GitHub token using the established pattern
        github_token = None
        if hasattr(request, 'github_token') and request.github_token:
            github_token = request.github_token
            logger.info("GitHub token found in request")
        elif "github_token" in http_request.session:
            github_token = http_request.session["github_token"]
            logger.info("GitHub token found in session")
        else:
            github_token = GITHUB_TOKEN
            logger.info(f"GitHub token from environment: {'found' if github_token else 'not found'}")
        
        logger.info(f"Final GitHub token status: {'enabled' if github_token else 'disabled'}")
        
        # Get or create log analysis agent with GitHub token
        agent_key = f"{request.sf_connection_id}_{github_token is not None}"
        if agent_key not in log_analysis_agents:
            sf_tools = salesforce_connections[request.sf_connection_id]["sf_tools"]
            log_analysis_agents[agent_key] = create_log_analysis_agent(
                sf_connection_id=request.sf_connection_id,
                sf_tools=sf_tools,
                github_token=github_token
            )
            logger.info(f"Created log analysis agent for connection: {request.sf_connection_id}, GitHub: {'enabled' if github_token else 'disabled'}")
        
        agent = log_analysis_agents[agent_key]
        
        # Generate thread ID
        thread_id = f"log_analysis_stream_{uuid.uuid4().hex[:8]}"
        
        async def generate():
            try:
                async for chunk in agent.stream_analyze_log(request, thread_id):
                    # Format as SSE
                    chunk_data = {
                        "type": chunk["type"],
                        "content": chunk["content"],
                        "done": chunk["done"]
                    }
                    
                    # Add additional data based on chunk type
                    if chunk["type"] == "progress" and "details" in chunk:
                        chunk_data["details"] = chunk["details"]
                    elif chunk["type"] == "result" and "response" in chunk:
                        chunk_data["response"] = chunk["response"]
                    
                    yield f"data: {json.dumps(chunk_data)}\n\n"
                    
            except Exception as e:
                error_chunk = {
                    "type": "error",
                    "content": f"Streaming error: {str(e)}",
                    "done": True
                }
                yield f"data: {json.dumps(error_chunk)}\n\n"
        
        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "POST, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type",
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error setting up log analysis stream: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/logs/reset-chat", response_model=dict)
async def reset_log_analysis_chat(request: LogAnalysisResetRequest):
    """Reset log analysis chat history"""
    try:
        # Find agent by session/connection
        agent_found = False
        reset_count = 0
        
        # Reset all agents for the user (if multiple connections)
        for agent_key, agent in log_analysis_agents.items():
            try:
                # Reset the agent's memory for this session
                if hasattr(agent, 'memory') and agent.memory:
                    # Clear memory for this session
                    agent.memory.clear()
                    reset_count += 1
                    agent_found = True
                    logger.info(f"Reset log analysis agent memory for {agent_key}")
            except Exception as e:
                logger.warning(f"Error resetting agent {agent_key}: {str(e)}")
        
        if agent_found:
            return {
                "success": True,
                "message": f"Reset {reset_count} log analysis sessions",
                "session_id": request.session_id,
                "username": request.username,
                "reset_time": datetime.now().isoformat()
            }
        else:
            return {
                "success": True,
                "message": "No active log analysis sessions found to reset",
                "session_id": request.session_id,
                "username": request.username,
                "reset_time": datetime.now().isoformat()
            }
        
    except Exception as e:
        logger.error(f"Error resetting log analysis chat: {str(e)}")
        return {
            "success": False,
            "error": str(e),
            "session_id": request.session_id,
            "username": request.username
        }

@app.get("/api/logs/connections/{sf_connection_id}/status")
async def get_log_analysis_status(sf_connection_id: str):
    """Get the status of log analysis agent for a specific Salesforce connection"""
    try:
        # Check if Salesforce connection exists
        if sf_connection_id not in salesforce_connections:
            return {
                "success": False,
                "error": "Salesforce connection not found",
                "agent_available": False
            }
        
        # Check if log analysis agent exists
        agent_available = sf_connection_id in log_analysis_agents
        
        status_info = {
            "success": True,
            "sf_connection_id": sf_connection_id,
            "agent_available": agent_available,
            "salesforce_connected": True,
            "capabilities": [
                "error_log_parsing",
                "context_analysis", 
                "code_retrieval",
                "salesforce_metadata_access",
                "solution_generation",
                "slack_formatting"
            ]
        }
        
        if agent_available:
            agent = log_analysis_agents[sf_connection_id]
            status_info["agent_info"] = {
                "has_github_tools": agent.github_tools is not None,
                "has_retriever_factory": agent.retriever_factory is not None,
                "sf_connection_active": agent.sf_tools is not None
            }
        
        return status_info
        
    except Exception as e:
        logger.error(f"Error getting log analysis status: {str(e)}")
        return {
            "success": False,
            "error": str(e),
            "agent_available": False
        }

# ================================
# END LOG ANALYSIS API ENDPOINTS
# ================================


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
