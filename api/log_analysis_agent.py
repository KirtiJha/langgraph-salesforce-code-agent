# api/log_analysis_agent.py
import os
import json
import re
import logging
import time
from typing import Dict, List, Optional, Annotated, Any, TypedDict, Literal
from datetime import datetime
import asyncio

from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.callbacks.manager import adispatch_custom_event
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from api.salesforce_tools import SalesforceTools
from api.github_tools import GitHubTools
from src.core.llm import LLMProvider
from src.retrievers.factory import CodeRetrieverFactory
from api.log_analysis_models import (
    LogAnalysisRequest,
    LogAnalysisResponse,
    LogAnalysisErrorResponse
)

logger = logging.getLogger(__name__)


# Pydantic models for structured output used by LLM
class LogParsingResult(BaseModel):
    """Structured result from log parsing"""
    error_type: str = Field(description="Type of error (e.g., 'Apex', 'LWC', 'Flow', 'System')")
    error_category: str = Field(description="Category like 'DML', 'SOQL', 'Validation', 'JavaScript', etc.")
    error_message: str = Field(description="Clean error message")
    stack_trace_analysis: List[str] = Field(description="Analyzed stack trace components")
    affected_files: List[str] = Field(description="File paths extracted from the log")
    class_names: List[str] = Field(description="Class or component names involved")
    method_names: List[str] = Field(description="Method names from stack trace")
    line_numbers: List[int] = Field(description="Line numbers where errors occurred")
    objects_involved: List[str] = Field(description="Salesforce objects mentioned in the error")
    fields_involved: List[str] = Field(description="Fields mentioned in the error")
    severity: Literal["Critical", "High", "Medium", "Low"] = Field(description="Error severity level")


class ContextAnalysisResult(BaseModel):
    """Analysis of what context is needed"""
    collections_to_search: List[str] = Field(description="Vector database collections to search")
    search_filters: Dict[str, str] = Field(description="Filters for vector search (class name, component name)")
    github_files_needed: List[str] = Field(description="Specific GitHub files to retrieve")
    salesforce_metadata_needed: List[str] = Field(description="Salesforce objects/fields to fetch metadata for")
    pattern_search_queries: List[str] = Field(description="Queries for finding similar error patterns")
    priority: Literal["high", "medium", "low"] = Field(description="Priority of context retrieval")


class ErrorAnalysisResult(BaseModel):
    """Comprehensive error analysis"""
    root_cause: str = Field(description="Identified root cause of the error")
    contributing_factors: List[str] = Field(description="Additional factors that led to the error")
    impact_assessment: str = Field(description="Assessment of the error's impact")
    code_issues: List[str] = Field(description="Specific code issues identified")
    configuration_issues: List[str] = Field(description="Configuration or setup issues")
    data_issues: List[str] = Field(description="Data-related issues")
    permissions_issues: List[str] = Field(description="Permission or security issues")


class SolutionGenerationResult(BaseModel):
    """Generated solution recommendations"""
    immediate_fixes: List[str] = Field(description="Immediate steps to fix the error")
    code_changes: List[str] = Field(description="Specific code changes needed")
    configuration_changes: List[str] = Field(description="Configuration updates needed")
    testing_recommendations: List[str] = Field(description="How to test the fix")
    prevention_measures: List[str] = Field(description="How to prevent similar errors")
    additional_resources: List[str] = Field(description="Links or documentation references")


# LangGraph State
class LogAnalysisAgentState(TypedDict):
    """State for the Log Analysis Agent"""
    
    # Core state
    messages: Annotated[List[AnyMessage], add_messages]
    query: str
    log_message: str
    sf_connection_id: str
    
    # Input data
    attached_documents: Optional[List[Dict[str, Any]]]
    github_info: Optional[Dict[str, str]]
    
    # Analysis results
    log_parsing_result: Optional[Dict[str, Any]]
    context_analysis: Optional[Dict[str, Any]]
    retrieved_code: Optional[Dict[str, Any]]
    salesforce_context: Optional[Dict[str, Any]]
    error_analysis: Optional[Dict[str, Any]]
    solution_recommendations: Optional[Dict[str, Any]]
    
    # Tool execution tracking
    tools_used: List[str]
    tool_results: Dict[str, Any]
    
    # Context and routing
    current_agent: str
    next_agent: Optional[str]
    
    # Streaming and progress
    progress_messages: List[Dict[str, Any]]
    
    # Error handling
    error_state: Optional[Dict[str, Any]]
    retry_count: int
    
    # Final output
    final_response: Optional[Dict[str, Any]]
    processing_metrics: Dict[str, Any]


class LogAnalysisAgent:
    """Advanced Log Analysis Agent using LangGraph with ReAct pattern for Salesforce error analysis"""
    
    def __init__(self, sf_connection_id: str, sf_tools: Optional['SalesforceTools'] = None, github_token: Optional[str] = None):
        self.sf_connection_id = sf_connection_id
        self.sf_tools = sf_tools
        self.github_token = github_token  # Store GitHub token for code retrieval
        self.llm_provider = LLMProvider()
        self.retriever_factory = CodeRetrieverFactory()
        
        # Initialize GitHub tools if needed
        self.github_tools = None
        
        # Initialize the graph
        self.graph = None
        self.memory = MemorySaver()
        self._initialize_graph()
    
    async def _ensure_sf_tools_initialized(self, salesforce_connections: dict = None):
        """Ensure SalesforceTools is initialized from existing connection"""
        if not self.sf_tools:
            if not salesforce_connections:
                # Import the function to get connections
                try:
                    from api.main import get_salesforce_connections
                    salesforce_connections = get_salesforce_connections()
                except ImportError as e:
                    logger.error(f"Could not import get_salesforce_connections: {str(e)}")
                    raise ValueError("Salesforce connections not available")
            
            logger.info(f"Looking for connection {self.sf_connection_id} in {list(salesforce_connections.keys())}")
            
            if self.sf_connection_id in salesforce_connections:
                self.sf_tools = salesforce_connections[self.sf_connection_id]["sf_tools"]
                logger.info(f"Successfully initialized SalesforceTools from existing connection: {self.sf_connection_id}")
            else:
                logger.error(f"Salesforce connection not found: {self.sf_connection_id}")
                raise ValueError(f"Salesforce connection not found: {self.sf_connection_id}")
        return self.sf_tools
    
    def _initialize_github_tools(self, github_token: str, org: str, repo: str):
        """Initialize GitHub tools if needed"""
        if github_token and org and repo:
            self.github_tools = GitHubTools(github_token)
            logger.info(f"GitHub tools initialized for {org}/{repo}")
    
    async def _search_org_for_files(self, github_token: str, org: str, filenames: List[str]) -> Dict[str, Dict[str, str]]:
        """Search for files across specific IBMSC repositories using GitHub search API."""
        target_repos = [
            "global-schema",
            "PRM", 
            "Sales",
            "global-core",
            "Sirion-Schema"
        ]
        
        found_files = {}
        
        for filename in filenames:
            if filename in found_files:
                continue  # Already found this file
                
            logger.info(f"Searching for file: {filename}")
            
            # Extract just the filename without path for search
            basename = filename.split('/')[-1]  # e.g., "ContractSigningTrailUpdateJob.cls"
            filename_without_ext = basename.rsplit('.', 1)[0]  # e.g., "ContractSigningTrailUpdateJob"
            
            # Search across target repositories until found
            for repo in target_repos:
                try:
                    # Create a temporary GitHub tools instance for this repo
                    temp_github = GitHubTools(github_token)
                    
                    # Try multiple search strategies
                    search_strategies = [
                        f"filename:{basename}",  # Exact filename match
                        f"{filename_without_ext} extension:cls",  # Class name with .cls extension
                        f"{filename_without_ext} path:classes",  # Class name in classes folder
                        f"{filename_without_ext} path:lwc",  # For LWC components
                    ]
                    
                    file_found = False
                    for search_query in search_strategies:
                        if file_found:
                            break
                            
                        logger.debug(f"Trying search: {search_query} in {repo}")
                        search_results = temp_github.search_code(search_query, org, repo, limit=5)
                        
                        # Parse search results
                        search_data = json.loads(search_results)
                        
                        if search_data.get("results") and len(search_data["results"]) > 0:
                            # Found the file, get its content
                            best_match = search_data["results"][0]  # Take the best match
                            file_path = best_match["path"]
                            
                            logger.info(f"Found {basename} at path: {file_path} in {org}/{repo} using strategy: {search_query}")
                            
                            # Get the actual file content
                            file_content = temp_github.get_file_content(org, repo, file_path)
                            if file_content:
                                found_files[filename] = {
                                    "content": file_content,
                                    "repository": f"{org}/{repo}",
                                    "path": file_path,
                                    "search_score": best_match.get("score", 0),
                                    "search_strategy": search_query
                                }
                                logger.info(f"Successfully retrieved content for {basename}")
                                file_found = True
                                break  # Found with this strategy, no need to try others
                            else:
                                logger.warning(f"Found {basename} but couldn't retrieve content from {file_path}")
                    
                    if file_found:
                        break  # Found in this repo, move to next file
                    
                except Exception as e:
                    logger.warning(f"Error searching for {basename} in {repo}: {str(e)}")
                    continue
            
            if filename not in found_files:
                logger.warning(f"File {basename} not found in any target repository")
        
        logger.info(f"Found {len(found_files)} files out of {len(filenames)} searched")
        return found_files
    
    async def _find_dependent_files(self, github_token: str, org: str, primary_files: Dict[str, Dict[str, str]], 
                                   error_context: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
        """Find dependent/related files based on primary files and error context."""
        dependent_files = {}
        
        for file_path, file_info in primary_files.items():
            file_content = file_info.get("content", "")
            repo_name = file_info.get("repository", "").split("/")[-1]
            
            if not file_content:
                continue
                
            # Extract dependencies based on file type and content
            dependencies = []
            
            # Apex class dependencies
            if file_path.endswith('.cls'):
                dependencies.extend(self._extract_apex_dependencies(file_content, error_context))
            
            # LWC dependencies
            elif file_path.endswith('.js'):
                dependencies.extend(self._extract_lwc_dependencies(file_content, error_context))
            
            # Search for dependencies (limit to avoid too many calls)
            for dep_file in dependencies[:3]:  # Max 3 dependencies per file
                if dep_file not in dependent_files and dep_file not in primary_files:
                    try:
                        # Search in the same repo first, then others if needed
                        temp_github = GitHubTools(github_token)
                        dep_content = temp_github.get_file_content(org, repo_name, dep_file)
                        
                        if dep_content:
                            dependent_files[dep_file] = {
                                "content": dep_content,
                                "repository": f"{org}/{repo_name}",
                                "path": dep_file,
                                "dependency_of": file_path
                            }
                            logger.info(f"Found dependency {dep_file} for {file_path}")
                        
                    except Exception as e:
                        logger.debug(f"Dependency {dep_file} not found: {str(e)}")
        
        return dependent_files
    
    def _extract_apex_dependencies(self, apex_content: str, error_context: Dict[str, Any]) -> List[str]:
        """Extract Apex class dependencies from content."""
        dependencies = []
        
        # Look for class references in error context
        error_classes = error_context.get("class_names", [])
        method_names = error_context.get("method_names", [])
        
        # Extract imports and class references
        import re
        
        # Find class instantiations and static calls
        class_patterns = [
            r'new\s+([A-Z][a-zA-Z0-9_]*)\s*\(',  # new ClassName()
            r'([A-Z][a-zA-Z0-9_]*)\.[a-zA-Z][a-zA-Z0-9_]*\s*\(',  # ClassName.method()
            r'Database\.([A-Z][a-zA-Z0-9_]*)',  # Database.ClassName
        ]
        
        for pattern in class_patterns:
            matches = re.findall(pattern, apex_content)
            for match in matches:
                class_name = match if isinstance(match, str) else match[0]
                if class_name and class_name not in ['String', 'Integer', 'Boolean', 'List', 'Set', 'Map']:
                    # Try common file patterns
                    dependencies.extend([
                        f"force-app/main/default/classes/{class_name}.cls",
                        f"src/classes/{class_name}.cls",
                        f"classes/{class_name}.cls"
                    ])
        
        # Add error-mentioned classes
        for class_name in error_classes:
            if class_name:
                dependencies.extend([
                    f"force-app/main/default/classes/{class_name}.cls",
                    f"src/classes/{class_name}.cls"
                ])
        
        return list(set(dependencies))  # Remove duplicates
    
    def _extract_lwc_dependencies(self, lwc_content: str, error_context: Dict[str, Any]) -> List[str]:
        """Extract LWC component dependencies from content."""
        dependencies = []
        
        # Extract import statements
        import re
        
        # Find import statements
        import_patterns = [
            r"import\s+.*?\s+from\s+['\"]c/([a-zA-Z][a-zA-Z0-9_]*)['\"]",  # import from c/componentName
            r"import\s+.*?\s+from\s+['\"]lightning/([a-zA-Z][a-zA-Z0-9_]*)['\"]",  # lightning components
        ]
        
        for pattern in import_patterns:
            matches = re.findall(pattern, lwc_content)
            for match in matches:
                if match and not match.startswith('platform'):  # Skip platform components
                    # Add LWC component files
                    dependencies.extend([
                        f"force-app/main/default/lwc/{match}/{match}.js",
                        f"force-app/main/default/lwc/{match}/{match}.html",
                        f"src/lwc/{match}/{match}.js"
                    ])
        
        # Look for Apex class calls
        apex_patterns = [
            r"@wire\(([A-Z][a-zA-Z0-9_]*)",  # @wire(ApexMethod
            r"([A-Z][a-zA-Z0-9_]*)\.",  # ApexClass.method
        ]
        
        for pattern in apex_patterns:
            matches = re.findall(pattern, lwc_content)
            for match in matches:
                if match and len(match) > 2:
                    dependencies.extend([
                        f"force-app/main/default/classes/{match}.cls",
                        f"src/classes/{match}.cls"
                    ])
        
        return list(set(dependencies))
    
    async def _intelligent_github_search(self, github_info: Dict[str, str], 
                                        error_parsing: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
        """Intelligent GitHub file search with dependency resolution."""
        # Safe access to github_info
        github_token = github_info.get("token") if github_info else None
        org = github_info.get("org", "IBMSC") if github_info else "IBMSC"
        
        if not github_token or not error_parsing:
            logger.debug("Missing GitHub token or error parsing data")
            return {}
        
        # Build primary file list from error context with null checks
        primary_files = []
        
        # From affected files in error
        affected_files = error_parsing.get("affected_files") or []
        for file_path in affected_files:
            if file_path and isinstance(file_path, str):
                clean_path = file_path.strip().replace('\\', '/').split(':')[0].split('(')[0]
                if clean_path:  # Ensure not empty after cleaning
                    primary_files.append(clean_path)
        
        # From class names
        class_names = error_parsing.get("class_names") or []
        for class_name in class_names:
            if class_name and isinstance(class_name, str):
                class_name = class_name.strip()
                if class_name:  # Ensure not empty
                    primary_files.extend([
                        f"force-app/main/default/classes/{class_name}.cls",
                        f"src/classes/{class_name}.cls",
                        f"classes/{class_name}.cls"
                    ])
        
        # From LWC components (detect from error type or class names)
        error_type = error_parsing.get("error_type", "").lower()
        error_category = error_parsing.get("error_category", "").lower()
        
        if "lwc" in error_type or "javascript" in error_category:
            for class_name in class_names:
                if class_name and isinstance(class_name, str):
                    component_name = class_name.replace("Component", "").replace("Controller", "").strip()
                    if component_name:
                        primary_files.extend([
                            f"force-app/main/default/lwc/{component_name}/{component_name}.js",
                            f"force-app/main/default/lwc/{component_name}/{component_name}.html",
                            f"src/lwc/{component_name}/{component_name}.js"
                        ])
        
        # Remove duplicates and empty strings, then limit
        primary_files = [f for f in list(set(primary_files)) if f and f.strip()][:8]  # Max 8 primary files
        
        if not primary_files:
            logger.info("No files to search for based on error parsing")
            return {}
        
        logger.info(f"Searching for {len(primary_files)} primary files across IBMSC repositories")
        
        try:
            # Search for primary files
            found_files = await self._search_org_for_files(github_token, org, primary_files)
            
            # Search for dependencies if we found primary files
            if found_files and isinstance(found_files, dict):
                logger.info(f"Found {len(found_files)} primary files, searching for dependencies...")
                dependent_files = await self._find_dependent_files(
                    github_token, org, found_files, error_parsing
                )
                
                # Merge dependencies with primary files if dependent_files is valid
                if dependent_files and isinstance(dependent_files, dict):
                    found_files.update(dependent_files)
                
                logger.info(f"Total files retrieved: {len(found_files)} (including dependencies)")
            else:
                logger.info("No primary files found in repositories")
            
            return found_files or {}
            
        except Exception as e:
            logger.error(f"Error in intelligent GitHub search: {str(e)}")
            return {}
    
    def _initialize_graph(self):
        """Initialize the LangGraph workflow for log analysis"""
        try:
            # Create the workflow
            workflow = StateGraph(LogAnalysisAgentState)
            
            # Add nodes
            workflow.add_node("log_parser", self._log_parser_node)
            workflow.add_node("context_analyzer", self._context_analyzer_node)
            workflow.add_node("code_retriever", self._code_retriever_node)
            workflow.add_node("salesforce_metadata_fetcher", self._salesforce_metadata_fetcher_node)
            workflow.add_node("error_analyzer", self._error_analyzer_node)
            workflow.add_node("solution_generator", self._solution_generator_node)
            workflow.add_node("response_formatter", self._response_formatter_node)
            workflow.add_node("error_handler", self._error_handler_node)
            
            # Add conditional edges for routing
            workflow.add_conditional_edges(
                START,
                self._route_initial,
                {
                    "log_parser": "log_parser",
                    "error_handler": "error_handler"
                }
            )
            
            workflow.add_conditional_edges(
                "log_parser",
                self._route_after_parsing,
                {
                    "context_analyzer": "context_analyzer",
                    "error_handler": "error_handler"
                }
            )
            
            workflow.add_conditional_edges(
                "context_analyzer",
                self._route_after_context_analysis,
                {
                    "code_retriever": "code_retriever",
                    "salesforce_metadata_fetcher": "salesforce_metadata_fetcher",
                    "error_analyzer": "error_analyzer",  # Skip retrieval if not needed
                    "error_handler": "error_handler"
                }
            )
            
            workflow.add_conditional_edges(
                "code_retriever",
                self._route_after_code_retrieval,
                {
                    "salesforce_metadata_fetcher": "salesforce_metadata_fetcher",
                    "error_analyzer": "error_analyzer",
                    "error_handler": "error_handler"
                }
            )
            
            workflow.add_conditional_edges(
                "salesforce_metadata_fetcher",
                self._route_after_metadata_fetch,
                {
                    "error_analyzer": "error_analyzer",
                    "error_handler": "error_handler"
                }
            )
            
            workflow.add_conditional_edges(
                "error_analyzer",
                self._route_after_error_analysis,
                {
                    "solution_generator": "solution_generator",
                    "code_retriever": "code_retriever",  # Get more context if needed
                    "error_handler": "error_handler"
                }
            )
            
            workflow.add_edge("solution_generator", "response_formatter")
            workflow.add_edge("response_formatter", END)
            workflow.add_edge("error_handler", END)
            
            # Compile the graph with memory
            self.graph = workflow.compile(checkpointer=self.memory)
            
            logger.info(f"Log Analysis Agent initialized for connection: {self.sf_connection_id}")
            
        except Exception as e:
            logger.error(f"Error initializing Log Analysis Agent: {str(e)}")
            raise
    
    # Routing functions
    def _route_initial(self, state: LogAnalysisAgentState) -> str:
        """Route initial request"""
        if not state.get("log_message") or not state.get("query"):
            return "error_handler"
        return "log_parser"
    
    def _route_after_parsing(self, state: LogAnalysisAgentState) -> str:
        """Route after log parsing"""
        if state.get("error_state"):
            return "error_handler"
        if not state.get("log_parsing_result"):
            return "error_handler"
        return "context_analyzer"
    
    def _route_after_context_analysis(self, state: LogAnalysisAgentState) -> str:
        """Route after context analysis"""
        if state.get("error_state"):
            return "error_handler"
        
        context_analysis = state.get("context_analysis", {})
        
        # Determine what retrieval is needed
        needs_code = bool(context_analysis.get("collections_to_search") or 
                         context_analysis.get("github_files_needed"))
        needs_metadata = bool(context_analysis.get("salesforce_metadata_needed"))
        
        if needs_code:
            return "code_retriever"
        elif needs_metadata:
            return "salesforce_metadata_fetcher"
        else:
            return "error_analyzer"
    
    def _route_after_code_retrieval(self, state: LogAnalysisAgentState) -> str:
        """Route after code retrieval"""
        if state.get("error_state"):
            return "error_handler"
        
        context_analysis = state.get("context_analysis", {})
        needs_metadata = bool(context_analysis.get("salesforce_metadata_needed"))
        
        if needs_metadata:
            return "salesforce_metadata_fetcher"
        else:
            return "error_analyzer"
    
    def _route_after_metadata_fetch(self, state: LogAnalysisAgentState) -> str:
        """Route after metadata fetch"""
        if state.get("error_state"):
            return "error_handler"
        return "error_analyzer"
    
    def _route_after_error_analysis(self, state: LogAnalysisAgentState) -> str:
        """Route after error analysis"""
        if state.get("error_state"):
            return "error_handler"
        
        # Check if we need more context
        error_analysis = state.get("error_analysis", {})
        confidence = error_analysis.get("confidence_score", 1.0)
        retry_count = state.get("retry_count", 0)
        
        # Prevent infinite loops by limiting retries
        if retry_count >= 2:  # Max 2 retries for additional context
            return "solution_generator"
        
        if confidence < 0.7:  # Low confidence, get more context
            # Increment retry count to prevent infinite loops
            return "code_retriever"
        else:
            return "solution_generator"
    
    # Node implementations
    async def _log_parser_node(self, state: LogAnalysisAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Parse and analyze the log message to extract key information"""
        try:
            log_message = state["log_message"]
            query = state["query"]
            
            await adispatch_custom_event(
                "progress_update",
                {"step": "log_parsing", "message": "Parsing log message and extracting error details..."},
                config=config
            )
            
            # Create parsing prompt
            parsing_prompt = f"""
            Analyze this Salesforce error log and extract key information:
            
            Log Message:
            {log_message}
            
            User Context/Query:
            {query}
            
            Extract and analyze:
            1. Error type and category
            2. Affected files, classes, and methods
            3. Line numbers and stack trace components
            4. Salesforce objects and fields involved
            5. Severity assessment
            
            Focus on identifying the root technical issue and what code/configuration is involved.
            """
            
            messages = [
                SystemMessage(content="You are an expert at analyzing Salesforce error logs and extracting technical details."),
                HumanMessage(content=parsing_prompt)
            ]
            
            # Get structured parsing result
            structured_llm = self.llm_provider.llm.with_structured_output(LogParsingResult)
            parsing_result = await structured_llm.ainvoke(messages)
            parsing_data = parsing_result.dict()
            
            return {
                "log_parsing_result": parsing_data,
                "current_agent": "log_parser",
                "tools_used": state["tools_used"] + ["log_parser"],
                "tool_results": {
                    **state["tool_results"],
                    "log_parsing": parsing_data
                },
                "progress_messages": state["progress_messages"] + [
                    {
                        "step": "log_parsing",
                        "message": f"Extracted {parsing_data['error_type']} error affecting {len(parsing_data['affected_files'])} files",
                        "timestamp": datetime.now().isoformat()
                    }
                ]
            }
            
        except Exception as e:
            logger.error(f"Error in log parser: {str(e)}")
            return {
                "error_state": {
                    "node": "log_parser",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "error_handler"
            }
    
    async def _context_analyzer_node(self, state: LogAnalysisAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Analyze what additional context is needed for comprehensive error analysis"""
        try:
            log_parsing_result = state["log_parsing_result"]
            attached_docs = state.get("attached_documents", [])
            
            await adispatch_custom_event(
                "progress_update",
                {"step": "context_analysis", "message": "Analyzing what additional context is needed..."},
                config=config
            )
            
            # Build context for analysis
            attached_info = ""
            if attached_docs:
                attached_info = f"\nAttached Documents: {[doc['filename'] for doc in attached_docs]}"
            
            analysis_prompt = f"""
            Based on this error analysis, determine what additional context is needed:
            
            Error Details:
            {json.dumps(log_parsing_result, indent=2)}
            
            {attached_info}
            
            Determine:
            1. Which vector database collections to search (apex_code, lwc_js_code, lwc_html_code, apex_test_code, lwc_test_code)
            2. Search filters (class names, component names) if available
            3. Specific GitHub files to retrieve - be aggressive in suggesting files based on:
               - Class names mentioned (try force-app/main/default/classes/ClassName.cls, src/classes/ClassName.cls)
               - Component names (try force-app/main/default/lwc/componentName/componentName.js)
               - Any file paths mentioned in stack traces
               - Related configuration files if it's a deployment/setup error
            4. Salesforce objects to fetch metadata for - suggest both exact names and similar objects:
               - Standard objects: Account, Contact, Lead, Opportunity, Case, etc.
               - Custom objects: any object ending with __c
               - Use partial matching and common synonyms
            5. Pattern search queries for similar errors
            
            Consider:
            - Error type and affected components
            - Available attached documents
            - What's needed for comprehensive analysis
            - Be proactive in suggesting files even with partial information
            """
            
            messages = [
                SystemMessage(content="You are an expert at determining what context is needed for Salesforce error analysis."),
                HumanMessage(content=analysis_prompt)
            ]
            
            # Get structured context analysis
            structured_llm = self.llm_provider.llm.with_structured_output(ContextAnalysisResult)
            context_analysis = await structured_llm.ainvoke(messages)
            context_data = context_analysis.dict()
            
            return {
                "context_analysis": context_data,
                "current_agent": "context_analyzer",
                "tools_used": state["tools_used"] + ["context_analyzer"],
                "tool_results": {
                    **state["tool_results"],
                    "context_analysis": context_data
                },
                "progress_messages": state["progress_messages"] + [
                    {
                        "step": "context_analysis",
                        "message": f"Identified need for {len(context_data['collections_to_search'])} collections and {len(context_data['salesforce_metadata_needed'])} metadata objects",
                        "timestamp": datetime.now().isoformat()
                    }
                ]
            }
            
        except Exception as e:
            logger.error(f"Error in context analyzer: {str(e)}")
            return {
                "error_state": {
                    "node": "context_analyzer",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "error_handler"
            }
    
    async def _code_retriever_node(self, state: LogAnalysisAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Retrieve relevant code from vector database and GitHub"""
        try:
            # Safe access to state variables with null checks
            context_analysis = state.get("context_analysis") or {}
            log_parsing = state.get("log_parsing_result") or {}
            attached_docs = state.get("attached_documents") or []
            github_info = state.get("github_info") or {}
            
            await adispatch_custom_event(
                "progress_update",
                {"step": "code_retrieval", "message": "Retrieving relevant code and patterns..."},
                config=config
            )
            
            retrieved_code = {
                "vector_search_results": {},
                "github_files": {},
                "attached_documents": attached_docs,
                "pattern_matches": []
            }
            
            # Vector database search with null checks
            collections_to_search = context_analysis.get("collections_to_search") or []
            search_filters = context_analysis.get("search_filters") or {}
            pattern_queries = context_analysis.get("pattern_search_queries") or []
            
            # Limit collections to prevent excessive processing
            collections_to_search = collections_to_search  # Max 3 collections
            
            for collection in collections_to_search:
                try:
                    # Build search queries based on error details
                    search_queries = []
                    
                    # Add class/method specific queries with null checks
                    class_names = log_parsing.get("class_names") or []
                    error_category = log_parsing.get("error_category") or "error"
                    
                    for class_name in class_names:  # Max 2 classes
                        if class_name:  # Ensure class_name is not empty
                            search_queries.append(f"{class_name} {error_category}")
                    
                    # Add error-specific pattern queries
                    search_queries.extend(pattern_queries)  # Limit to 1 pattern query
                    
                    if search_queries:
                        try:
                            retriever = self.retriever_factory.get_retriever(
                                collection_name=collection,
                                filter_config=search_filters if search_filters else None,
                                top_n=20  # Reduced from 3 to 2
                            )
                            
                            collection_results = []
                            for query in search_queries:  # Limit to 1 query per collection
                                try:
                                    results = retriever.invoke(query)
                                    if results:  # Ensure results is not None
                                        collection_results.extend(results)
                                except Exception as e:
                                    logger.warning(f"Error searching {collection} with query '{query}': {str(e)}")
                            
                            retrieved_code["vector_search_results"][collection] = collection_results
                            
                        except Exception as e:
                            logger.warning(f"Error initializing retriever for {collection}: {str(e)}")
                        
                except Exception as e:
                    logger.warning(f"Error retrieving from collection {collection}: {str(e)}")
            
            # GitHub file retrieval with organization-wide search
            github_files = context_analysis.get("github_files_needed") or []
            
            # Enhanced GitHub file detection using intelligent search
            if github_info.get("token") and github_info.get("org"):
                try:
                    # Use intelligent GitHub search across IBMSC repositories
                    logger.info("Starting intelligent GitHub search across IBMSC repositories...")
                    github_files_found = await self._intelligent_github_search(github_info, log_parsing)
                    
                    # Ensure github_files_found is not None
                    if github_files_found and isinstance(github_files_found, dict):
                        # Add to retrieved code
                        for file_path, file_info in github_files_found.items():
                            if file_info and isinstance(file_info, dict):
                                retrieved_code["github_files"][file_path] = file_info.get("content", "")
                                repository = file_info.get("repository", "unknown")
                                logger.info(f"Retrieved {file_path} from {repository}")
                                
                                # Log if it's a dependency
                                if "dependency_of" in file_info:
                                    logger.info(f"  └─ Dependency of {file_info['dependency_of']}")
                        
                        if github_files_found:
                            logger.info(f"Successfully retrieved {len(github_files_found)} files from GitHub")
                        else:
                            logger.info("No relevant files found in IBMSC repositories")
                    else:
                        logger.info("No GitHub files returned from search")
                        
                except Exception as e:
                    logger.warning(f"Error with intelligent GitHub search: {str(e)}")
            else:
                missing_fields = []
                if not github_info.get("token"):
                    missing_fields.append("token")
                if not github_info.get("org"):
                    missing_fields.append("org")
                logger.debug(f"GitHub integration not available - missing: {', '.join(missing_fields)}")
            
            return {
                "retrieved_code": retrieved_code,
                "current_agent": "code_retriever",
                "tools_used": state.get("tools_used", []) + ["code_retriever"],
                "tool_results": {
                    **state.get("tool_results", {}),
                    "code_retrieval": retrieved_code
                },
                "progress_messages": state.get("progress_messages", []) + [
                    {
                        "step": "code_retrieval",
                        "message": f"Retrieved code from {len(retrieved_code['vector_search_results'])} collections and {len(retrieved_code['github_files'])} GitHub files",
                        "timestamp": datetime.now().isoformat()
                    }
                ]
            }
            
        except Exception as e:
            logger.error(f"Error in code retriever: {str(e)}")
            return {
                "error_state": {
                    "node": "code_retriever",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "error_handler"
            }
    
    async def _salesforce_metadata_fetcher_node(self, state: LogAnalysisAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Fetch relevant Salesforce metadata using existing tools"""
        try:
            context_analysis = state["context_analysis"]
            log_parsing = state["log_parsing_result"]
            
            await adispatch_custom_event(
                "progress_update",
                {"step": "metadata_fetch", "message": "Fetching Salesforce metadata..."},
                config=config
            )
            
            # Ensure Salesforce tools are initialized
            await self._ensure_sf_tools_initialized()
            
            salesforce_context = {
                "objects_metadata": {},
                "field_permissions": {},
                "user_permissions": {},
                "org_limits": {},
                "validation_rules": {},
                "available_objects": []
            }
            
            # First, get all available objects to validate against
            try:
                all_objects = await self.sf_tools.get_all_objects(include_custom=True, include_standard=True)
                object_names_map = {obj["name"].lower(): obj["name"] for obj in all_objects}
                object_labels_map = {obj["label"].lower(): obj["name"] for obj in all_objects}
                salesforce_context["available_objects"] = [obj["name"] for obj in all_objects[:50]]  # Store first 50 for reference
                logger.info(f"Found {len(all_objects)} available Salesforce objects")
            except Exception as e:
                logger.error(f"Error fetching available objects: {str(e)}")
                object_names_map = {}
                object_labels_map = {}
            
            # Get metadata for objects involved in the error
            objects_to_fetch = set()
            objects_to_fetch.update(log_parsing.get("objects_involved", []))
            objects_to_fetch.update(context_analysis.get("salesforce_metadata_needed", []))
            
            # Resolve and validate object names using fuzzy matching
            valid_objects = []
            for obj_name in objects_to_fetch:
                if not obj_name or not isinstance(obj_name, str):
                    continue
                    
                # Clean object name
                clean_name = obj_name.strip()
                resolved_name = None
                
                # Try exact match first
                if clean_name.lower() in object_names_map:
                    resolved_name = object_names_map[clean_name.lower()]
                # Try label match
                elif clean_name.lower() in object_labels_map:
                    resolved_name = object_labels_map[clean_name.lower()]
                # Try fuzzy matching for common objects
                else:
                    # Handle common variations and partial matches
                    fuzzy_matches = {
                        "account": "Account",
                        "contact": "Contact", 
                        "lead": "Lead",
                        "opportunity": "Opportunity",
                        "case": "Case",
                        "contract": "Contract",
                        "user": "User",
                        "profile": "Profile",
                        "role": "UserRole",
                        "permission": "PermissionSet",
                        "group": "Group"
                    }
                    
                    clean_lower = clean_name.lower()
                    for key, value in fuzzy_matches.items():
                        if key in clean_lower and value.lower() in object_names_map:
                            resolved_name = object_names_map[value.lower()]
                            break
                    
                    # If still not found, try partial matches in available objects
                    if not resolved_name:
                        for available_name in object_names_map.values():
                            if clean_lower in available_name.lower() or available_name.lower() in clean_lower:
                                resolved_name = available_name
                                break
                
                if resolved_name:
                    valid_objects.append(resolved_name)
                    logger.info(f"Resolved '{obj_name}' to '{resolved_name}'")
                else:
                    logger.warning(f"Could not resolve object name: '{obj_name}'")
            
            # Fetch metadata for valid objects
            for obj_name in valid_objects:
                try:
                    # Get object metadata using existing SF tools
                    obj_metadata = await self.sf_tools.get_object_describe(obj_name)
                    salesforce_context["objects_metadata"][obj_name] = obj_metadata
                    
                    # Get field information for fields mentioned in error
                    fields_involved = log_parsing.get("fields_involved", [])
                    if fields_involved:
                        field_details = {}
                        for field_name in fields_involved:
                            try:
                                # Extract field details from object metadata
                                for field in obj_metadata.get("fields", []):
                                    if field["name"].lower() == field_name.lower():
                                        field_details[field_name] = field
                                        break
                            except Exception as e:
                                logger.warning(f"Error getting field details for {field_name}: {str(e)}")
                        
                        if field_details:
                            salesforce_context["field_permissions"][obj_name] = field_details
                    
                except Exception as e:
                    logger.warning(f"Error fetching metadata for object {obj_name}: {str(e)}")
            
            # Get org limits if it's a system/limit related error
            if "limit" in log_parsing.get("error_message", "").lower():
                try:
                    org_limits = await self.sf_tools.get_org_limits()
                    salesforce_context["org_limits"] = org_limits
                except Exception as e:
                    logger.warning(f"Error fetching org limits: {str(e)}")
            
            return {
                "salesforce_context": salesforce_context,
                "current_agent": "salesforce_metadata_fetcher",
                "tools_used": state["tools_used"] + ["salesforce_metadata_fetcher"],
                "tool_results": {
                    **state["tool_results"],
                    "salesforce_metadata": salesforce_context
                },
                "progress_messages": state["progress_messages"] + [
                    {
                        "step": "metadata_fetch",
                        "message": f"Fetched metadata for {len(salesforce_context['objects_metadata'])} objects from {len(valid_objects)} resolved objects",
                        "timestamp": datetime.now().isoformat()
                    }
                ]
            }
            
        except Exception as e:
            logger.error(f"Error in Salesforce metadata fetcher: {str(e)}")
            return {
                "error_state": {
                    "node": "salesforce_metadata_fetcher",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "error_handler"
            }
    
    async def _error_analyzer_node(self, state: LogAnalysisAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Analyze the error with all available context"""
        try:
            log_parsing = state["log_parsing_result"]
            retrieved_code = state.get("retrieved_code", {})
            salesforce_context = state.get("salesforce_context", {})
            query = state["query"]
            
            await adispatch_custom_event(
                "progress_update",
                {"step": "error_analysis", "message": "Analyzing error with full context..."},
                config=config
            )
            
            # Build comprehensive analysis context
            analysis_context = f"""
            User Query: {query}
            
            Error Details:
            {json.dumps(log_parsing, indent=2)}
            
            Retrieved Code Context:
            Vector Search Results: {len(retrieved_code.get('vector_search_results', {}))} collections searched
            GitHub Files: {len(retrieved_code.get('github_files', {}))} files retrieved
            Attached Documents: {len(retrieved_code.get('attached_documents', []))} files provided
            
            Salesforce Context:
            Objects Metadata: {list(salesforce_context.get('objects_metadata', {}).keys())}
            Field Permissions: {list(salesforce_context.get('field_permissions', {}).keys())}
            Org Limits Available: {'Yes' if salesforce_context.get('org_limits') else 'No'}
            
            Code Snippets from Vector Search:
            """
            
            # Add relevant code snippets
            for collection, results in retrieved_code.get("vector_search_results", {}).items():
                if results:
                    analysis_context += f"\n{collection.upper()} Examples:\n"
                    for i, doc in enumerate(results[:2]):  # Limit to 2 examples per collection
                        analysis_context += f"Example {i+1}:\n{doc.page_content[:500]}...\n"
            
            # Add attached document context
            for doc in retrieved_code.get("attached_documents", []):
                analysis_context += f"\nAttached {doc['filename']}:\n{doc['content'][:1000]}...\n"
            
            analysis_prompt = f"""
            Perform a comprehensive analysis of this Salesforce error:
            
            {analysis_context}
            
            Analyze:
            1. Root cause identification
            2. Contributing factors
            3. Impact assessment
            4. Specific code/configuration issues
            5. Data or permission issues
            
            Be specific about what's wrong and why it's happening.
            Consider the provided code context and Salesforce metadata.
            """
            
            messages = [
                SystemMessage(content="You are an expert Salesforce architect analyzing complex errors with full context."),
                HumanMessage(content=analysis_prompt)
            ]
            
            # Get structured error analysis
            structured_llm = self.llm_provider.llm.with_structured_output(ErrorAnalysisResult)
            error_analysis = await structured_llm.ainvoke(messages)
            analysis_data = error_analysis.dict()
            
            # Add confidence score based on available context
            context_score = 0.5  # Base confidence
            if retrieved_code.get("vector_search_results"):
                context_score += 0.2
            if salesforce_context.get("objects_metadata"):
                context_score += 0.2
            if retrieved_code.get("attached_documents"):
                context_score += 0.1
            
            # Ensure we always have reasonable confidence to avoid infinite loops
            analysis_data["confidence_score"] = max(context_score, 0.7)
            analysis_data["context_completeness"] = {
                "code_context": bool(retrieved_code.get("vector_search_results")),
                "salesforce_metadata": bool(salesforce_context.get("objects_metadata")),
                "user_provided_files": bool(retrieved_code.get("attached_documents"))
            }
            
            return {
                "error_analysis": analysis_data,
                "current_agent": "error_analyzer",
                "retry_count": state.get("retry_count", 0) + 1,
                "tools_used": state["tools_used"] + ["error_analyzer"],
                "tool_results": {
                    **state["tool_results"],
                    "error_analysis": analysis_data
                },
                "progress_messages": state["progress_messages"] + [
                    {
                        "step": "error_analysis",
                        "message": f"Completed error analysis with {analysis_data['confidence_score']:.1%} confidence",
                        "timestamp": datetime.now().isoformat()
                    }
                ]
            }
            
        except Exception as e:
            logger.error(f"Error in error analyzer: {str(e)}")
            return {
                "error_state": {
                    "node": "error_analyzer",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "error_handler"
            }
    
    async def _solution_generator_node(self, state: LogAnalysisAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Generate comprehensive solution recommendations"""
        try:
            error_analysis = state["error_analysis"]
            log_parsing = state["log_parsing_result"]
            retrieved_code = state.get("retrieved_code", {})
            query = state["query"]
            
            await adispatch_custom_event(
                "progress_update",
                {"step": "solution_generation", "message": "Generating solution recommendations..."},
                config=config
            )
            
            solution_prompt = f"""
            Based on this comprehensive error analysis, generate actionable solution recommendations:
            
            User Query: {query}
            
            Error Analysis:
            {json.dumps(error_analysis, indent=2)}
            
            Original Error:
            {json.dumps(log_parsing, indent=2)}
            
            Generate:
            1. Immediate steps to fix the error
            2. Specific code changes needed (with examples)
            3. Configuration changes required
            4. Testing recommendations
            5. Prevention measures for the future
            6. Additional resources and documentation
            
            Make recommendations specific and actionable. Include code examples where relevant.
            Consider the error type, affected components, and root cause identified.
            """
            
            messages = [
                SystemMessage(content="You are an expert Salesforce solution architect providing specific, actionable fix recommendations."),
                HumanMessage(content=solution_prompt)
            ]
            
            # Get structured solution recommendations
            structured_llm = self.llm_provider.llm.with_structured_output(SolutionGenerationResult)
            solution_result = await structured_llm.ainvoke(messages)
            solution_data = solution_result.dict()
            
            # Add relevant code examples from retrieved context
            code_examples = []
            for collection, results in retrieved_code.get("vector_search_results", {}).items():
                for doc in results[:1]:  # One example per collection
                    code_examples.append({
                        "source": collection,
                        "example": doc.page_content[:800],
                        "metadata": doc.metadata
                    })
            
            solution_data["code_examples"] = code_examples
            
            return {
                "solution_recommendations": solution_data,
                "current_agent": "solution_generator",
                "tools_used": state["tools_used"] + ["solution_generator"],
                "tool_results": {
                    **state["tool_results"],
                    "solution_generation": solution_data
                },
                "progress_messages": state["progress_messages"] + [
                    {
                        "step": "solution_generation",
                        "message": f"Generated {len(solution_data['immediate_fixes'])} immediate fixes and {len(solution_data['code_changes'])} code changes",
                        "timestamp": datetime.now().isoformat()
                    }
                ]
            }
            
        except Exception as e:
            logger.error(f"Error in solution generator: {str(e)}")
            return {
                "error_state": {
                    "node": "solution_generator",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "error_handler"
            }
    
    async def _response_formatter_node(self, state: LogAnalysisAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Format the final response for Slack and other consumers"""
        try:
            log_parsing = state["log_parsing_result"]
            error_analysis = state["error_analysis"]
            solution_recommendations = state["solution_recommendations"]
            
            await adispatch_custom_event(
                "progress_update",
                {"step": "response_formatting", "message": "Formatting final response..."},
                config=config
            )
            
            # Create Slack-formatted response
            slack_summary = f"""
🚨 **{log_parsing['error_type']} Error Analysis**

**Error:** {log_parsing['error_message'][:200]}{'...' if len(log_parsing['error_message']) > 200 else ''}

**Root Cause:** {error_analysis['root_cause']}

**Impact:** {error_analysis['impact_assessment']}
"""
            
            # Format immediate fixes
            fixes_text = "\n".join([f"• {fix}" for fix in solution_recommendations['immediate_fixes'][:5]])
            
            # Format code changes
            code_changes_text = "\n".join([f"• {change}" for change in solution_recommendations['code_changes'][:3]])
            
            # Build comprehensive response
            final_response = {
                "success": True,
                "analysis_summary": {
                    "error_type": log_parsing['error_type'],
                    "severity": log_parsing['severity'],
                    "affected_components": {
                        "files": log_parsing['affected_files'],
                        "classes": log_parsing['class_names'],
                        "objects": log_parsing['objects_involved']
                    },
                    "root_cause": error_analysis['root_cause'],
                    "confidence_score": error_analysis.get('confidence_score', 0.8)
                },
                "error_details": {
                    "category": log_parsing['error_category'],
                    "message": log_parsing['error_message'],
                    "stack_trace": log_parsing['stack_trace_analysis'],
                    "line_numbers": log_parsing['line_numbers']
                },
                "solution": {
                    "immediate_fixes": solution_recommendations['immediate_fixes'],
                    "code_changes": solution_recommendations['code_changes'],
                    "configuration_changes": solution_recommendations['configuration_changes'],
                    "testing_steps": solution_recommendations['testing_recommendations'],
                    "prevention_measures": solution_recommendations['prevention_measures']
                },
                "code_examples": solution_recommendations.get('code_examples', []),
                "slack_formatted": {
                    "summary": slack_summary,
                    "immediate_fixes": fixes_text,
                    "code_changes": code_changes_text,
                    "full_analysis_available": True
                },
                "additional_resources": solution_recommendations.get('additional_resources', []),
                "processing_metadata": {
                    "tools_used": state['tools_used'],
                    "processing_time": len(state['progress_messages']),
                    "context_sources": {
                        "vector_search": bool(state.get('retrieved_code', {}).get('vector_search_results')),
                        "salesforce_metadata": bool(state.get('salesforce_context', {}).get('objects_metadata')),
                        "attached_documents": bool(state.get('retrieved_code', {}).get('attached_documents'))
                    }
                }
            }
            
            return {
                "final_response": final_response,
                "current_agent": "response_formatter",
                "processing_metrics": {
                    "total_steps": len(state["progress_messages"]),
                    "tools_used": len(state["tools_used"]),
                    "completion_time": datetime.now().isoformat(),
                    "confidence_score": error_analysis.get('confidence_score', 0.8)
                }
            }
            
        except Exception as e:
            logger.error(f"Error in response formatter: {str(e)}")
            return {
                "error_state": {
                    "node": "response_formatter",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "error_handler"
            }
    
    async def _error_handler_node(self, state: LogAnalysisAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Handle errors and provide recovery options"""
        try:
            error_state = state.get("error_state", {})
            retry_count = state.get("retry_count", 0)
            
            error_response = {
                "success": False,
                "error": {
                    "message": error_state.get("error", "Unknown error occurred"),
                    "node": error_state.get("node", "unknown"),
                    "timestamp": error_state.get("timestamp", datetime.now().isoformat()),
                    "retry_count": retry_count
                },
                "partial_results": {
                    "log_parsing": state.get("log_parsing_result"),
                    "context_analysis": state.get("context_analysis"),
                    "retrieved_code": bool(state.get("retrieved_code")),
                    "salesforce_context": bool(state.get("salesforce_context"))
                },
                "recommendations": [
                    "Check log message format and ensure it contains sufficient error details",
                    "Verify Salesforce connection is active and has necessary permissions",
                    "Ensure attached documents contain relevant code context",
                    "Try again with more specific error log or additional context"
                ]
            }
            
            return {
                "final_response": error_response,
                "current_agent": "error_handler"
            }
            
        except Exception as e:
            logger.error(f"Error in error handler: {str(e)}")
            return {
                "final_response": {
                    "success": False,
                    "error": {
                        "message": f"Critical error in error handler: {str(e)}",
                        "node": "error_handler",
                        "timestamp": datetime.now().isoformat()
                    }
                },
                "current_agent": "error_handler"
            }
    
    async def analyze_log(self, request: LogAnalysisRequest, thread_id: str = None) -> Dict[str, Any]:
        """Main method to analyze a log with the full agent workflow"""
        start_time = time.time()
        max_execution_time = 300  # 5 minutes max execution time
        
        try:
            # Set the selected model if provided
            if request.selected_model:
                self.llm_provider.set_model(request.selected_model)
                logger.info(f"LLM model set to: {request.selected_model}")
            
            # Prepare GitHub info - prioritize request token, fallback to instance token
            github_info = None
            github_token = request.github_token if hasattr(request, 'github_token') and request.github_token else self.github_token
            
            if github_token:
                # For log analysis, we default to searching IBMSC org across multiple repos
                github_org = "IBMSC"
                github_repo = None  # Will search across multiple repos
                
                # If specific org/repo provided in request, use those
                if hasattr(request, 'github_org') and request.github_org:
                    github_org = request.github_org
                if hasattr(request, 'github_repo') and request.github_repo:
                    github_repo = request.github_repo
                
                github_info = {
                    "token": github_token,
                    "org": github_org,
                    "repo": github_repo
                }
                logger.info(f"GitHub integration enabled for org: {github_org}, repo: {github_repo or 'multiple'}")
            
            # Create initial state
            initial_state = LogAnalysisAgentState(
                messages=[],
                query=request.query,
                log_message=request.log_message,
                sf_connection_id=request.sf_connection_id,
                attached_documents=[doc.dict() for doc in (request.attached_documents or [])],
                github_info=github_info,
                log_parsing_result=None,
                context_analysis=None,
                retrieved_code=None,
                salesforce_context=None,
                error_analysis=None,
                solution_recommendations=None,
                tools_used=[],
                tool_results={},
                current_agent="start",
                next_agent=None,
                progress_messages=[],
                error_state=None,
                retry_count=0,
                final_response=None,
                processing_metrics={}
            )
            
            # Configure thread if provided
            config = {"configurable": {"thread_id": thread_id}} if thread_id else {}
            
            # Run the workflow with timeout
            try:
                result = await asyncio.wait_for(
                    self.graph.ainvoke(initial_state, config=config),
                    timeout=max_execution_time
                )
            except asyncio.TimeoutError:
                logger.warning(f"Log analysis timed out after {max_execution_time} seconds")
                return {
                    "success": False,
                    "error": {
                        "message": f"Analysis timed out after {max_execution_time} seconds",
                        "timestamp": datetime.now().isoformat(),
                        "node": "workflow_timeout"
                    }
                }
            
            execution_time = time.time() - start_time
            logger.info(f"Log analysis completed in {execution_time:.2f} seconds")
            
            return result.get("final_response", {
                "success": False,
                "error": {"message": "No response generated"}
            })
            
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"Error in log analysis workflow after {execution_time:.2f}s: {str(e)}")
            return {
                "success": False,
                "error": {
                    "message": str(e),
                    "timestamp": datetime.now().isoformat(),
                    "node": "workflow",
                    "execution_time": execution_time
                }
            }
    
    async def stream_analyze_log(self, request: LogAnalysisRequest, thread_id: str = None):
        """Stream the log analysis with progress updates"""
        try:
            # Set the selected model if provided
            if request.selected_model:
                self.llm_provider.set_model(request.selected_model)
                logger.info(f"LLM model set to: {request.selected_model}")
            
            # Prepare GitHub info - prioritize request token, fallback to instance token
            github_info = None
            github_token = request.github_token if hasattr(request, 'github_token') and request.github_token else self.github_token
            
            if github_token:
                # For log analysis, we default to searching IBMSC org across multiple repos
                github_org = "IBMSC"
                github_repo = None  # Will search across multiple repos
                
                # If specific org/repo provided in request, use those
                if hasattr(request, 'github_org') and request.github_org:
                    github_org = request.github_org
                if hasattr(request, 'github_repo') and request.github_repo:
                    github_repo = request.github_repo
                
                github_info = {
                    "token": github_token,
                    "org": github_org,
                    "repo": github_repo
                }
                logger.info(f"GitHub integration enabled for org: {github_org}, repo: {github_repo or 'multiple'}")
            
            # Create initial state
            initial_state = LogAnalysisAgentState(
                messages=[],
                query=request.query,
                log_message=request.log_message,
                sf_connection_id=request.sf_connection_id,
                attached_documents=[doc.dict() for doc in (request.attached_documents or [])],
                github_info=github_info,
                log_parsing_result=None,
                context_analysis=None,
                retrieved_code=None,
                salesforce_context=None,
                error_analysis=None,
                solution_recommendations=None,
                tools_used=[],
                tool_results={},
                current_agent="start",
                next_agent=None,
                progress_messages=[],
                error_state=None,
                retry_count=0,
                final_response=None,
                processing_metrics={}
            )
            
            # Configure thread if provided
            config = {"configurable": {"thread_id": thread_id}} if thread_id else {}
            
            # Stream the workflow
            final_state = None
            async for event in self.graph.astream_events(initial_state, version="v2", config=config):
                if event["event"] == "on_custom_event" and event["name"] == "progress_update":
                    data = event["data"]
                    yield {
                        "type": "progress",
                        "content": data["message"],
                        "done": False,
                        "details": {
                            "step": data["step"],
                            "timestamp": datetime.now().isoformat()
                        }
                    }
                elif event["event"] == "on_chain_end" and "final_response" in event.get("data", {}).get("output", {}):
                    final_state = event["data"]["output"]
            
            # Send final response
            final_response = final_state.get("final_response") if final_state else {
                "success": False,
                "error": {"message": "Workflow completed without final response"}
            }
            
            yield {
                "type": "result",
                "content": "Log analysis complete",
                "done": True,
                "response": final_response
            }
            
        except Exception as e:
            logger.error(f"Error in streaming log analysis: {str(e)}")
            yield {
                "type": "error",
                "content": f"Error in log analysis: {str(e)}",
                "done": True
            }


def create_log_analysis_agent(sf_connection_id: str, sf_tools: Optional['SalesforceTools'] = None, github_token: Optional[str] = None) -> LogAnalysisAgent:
    """Factory function to create a log analysis agent"""
    return LogAnalysisAgent(sf_connection_id=sf_connection_id, sf_tools=sf_tools, github_token=github_token)
