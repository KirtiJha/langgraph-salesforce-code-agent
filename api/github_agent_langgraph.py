# api/github_agent_langgraph.py
import os
import json
import re
import logging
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

from api.github_tools import GitHubTools
from src.core.llm import LLMProvider

logger = logging.getLogger(__name__)

class GitHubAgentState(TypedDict):
    """State for the GitHub Agent with comprehensive tracking"""

    # Core state
    messages: Annotated[List[AnyMessage], add_messages]
    query: str
    org_name: str
    repo_name: str
    github_token: Optional[str]

    # Chat history from request payload
    conversation_history: Optional[List[Dict[str, str]]]

    # Query analysis
    query_analysis: Optional[Dict[str, Any]]
    decomposed_steps: Optional[List[Dict[str, Any]]]
    current_step_index: Optional[int]
    step_results: Optional[Dict[int, Dict[str, Any]]]

    # Tool execution tracking
    tools_used: List[str]
    tool_results: Dict[str, Any]

    # Context and routing
    current_agent: str
    next_agent: Optional[str]
    context: Optional[Dict[str, Any]]

    # Streaming and progress
    progress_messages: List[Dict[str, Any]]

    # Error handling
    error_state: Optional[Dict[str, Any]]
    retry_count: int

    # Final output
    final_response: Optional[str]
    processing_metrics: Dict[str, Any]


class QueryAnalysis(BaseModel):
    """Structured analysis of GitHub queries"""

    query_type: Literal[
        "repository_info",
        "code_search",
        "commit_analysis",
        "issue_analysis",
        "pr_analysis",
        "file_content",
        "contributor_analysis",
        "pr_pattern_analysis",
        "commit_pattern_analysis",
        "repository_health",
        "developer_insights",
        "pr_detailed_analysis",
        "cross_pr_impact",
        "historical_context",
        "code_quality_trends",
        "deployment_risk_assessment",
        "multi_step",
        "chat",
    ]
    complexity: Literal["simple", "moderate", "complex"]
    requires_decomposition: bool
    primary_intent: str
    entities: Dict[str, List[str]]  # file_paths, commit_shas, issue_numbers, etc.
    tools_needed: List[str]
    context_dependencies: List[str]  # dependencies between steps


class StepAnalysis(BaseModel):
    """Analysis for individual query steps"""

    step_id: int
    description: str
    tool_name: str
    parameters: Dict[str, Any]
    dependencies: List[int]  # step IDs this depends on
    expected_output_type: str


class GitHubAgentLangGraph:
    """Advanced GitHub Agent using LangGraph with sophisticated query decomposition and streaming"""

    def __init__(
        self, org_name: str, repo_name: str, github_token: Optional[str] = None
    ):
        self.org_name = org_name
        self.repo_name = repo_name
        self.github_token = github_token
        self.github_tools = GitHubTools(token=github_token)
        self.llm_provider = LLMProvider()

        # Initialize the graph
        self.graph = None
        self.memory = MemorySaver()
        self._initialize_graph()

    def _initialize_graph(self):
        """Initialize the LangGraph workflow"""
        try:
            # Create the workflow
            workflow = StateGraph(GitHubAgentState)

            # Add nodes
            workflow.add_node("query_analyzer", self._query_analyzer_node)
            workflow.add_node("step_decomposer", self._step_decomposer_node)
            workflow.add_node("step_executor", self._step_executor_node)
            workflow.add_node("context_aggregator", self._context_aggregator_node)
            workflow.add_node("response_generator", self._response_generator_node)
            workflow.add_node("error_handler", self._error_handler_node)
            workflow.add_node("chat_handler", self._chat_handler_node)

            # Add tool execution nodes
            workflow.add_node("repo_info_executor", self._repo_info_executor_node)
            workflow.add_node("code_search_executor", self._code_search_executor_node)
            workflow.add_node("commit_executor", self._commit_executor_node)
            workflow.add_node("issue_executor", self._issue_executor_node)
            workflow.add_node("pr_executor", self._pr_executor_node)
            workflow.add_node("file_content_executor", self._file_content_executor_node)
            workflow.add_node("contributor_executor", self._contributor_executor_node)
            workflow.add_node("pr_files_executor", self._pr_files_executor_node)
            workflow.add_node(
                "commit_compare_executor", self._commit_compare_executor_node
            )
            workflow.add_node(
                "commit_full_patch_executor", self._commit_full_patch_executor_node
            )
            # Add new repository insights executor nodes
            workflow.add_node("pr_pattern_executor", self._pr_pattern_executor_node)
            workflow.add_node("commit_pattern_executor", self._commit_pattern_executor_node)
            workflow.add_node("repository_health_executor", self._repository_health_executor_node)
            workflow.add_node("developer_insights_executor", self._developer_insights_executor_node)
            workflow.add_node("pr_detailed_executor", self._pr_detailed_executor_node)
            
            # Add advanced analytics executor nodes
            workflow.add_node("cross_pr_impact_executor", self._cross_pr_impact_executor_node)
            workflow.add_node("historical_context_executor", self._historical_context_executor_node)
            workflow.add_node("code_quality_trends_executor", self._code_quality_trends_executor_node)
            workflow.add_node("deployment_risk_executor", self._deployment_risk_executor_node)

            # Set entry point
            workflow.set_entry_point("query_analyzer")

            # Add conditional edges from query_analyzer
            workflow.add_conditional_edges(
                "query_analyzer",
                self._route_from_analyzer,
                {
                    "chat_handler": "chat_handler",
                    "step_decomposer": "step_decomposer",
                    "direct_execution": "step_executor",
                    "error_handler": "error_handler",
                },
            )

            # Add edges from step_decomposer
            workflow.add_edge("step_decomposer", "step_executor")

            # Add conditional edges from step_executor
            workflow.add_conditional_edges(
                "step_executor",
                self._route_from_executor,
                {
                    "repo_info_executor": "repo_info_executor",
                    "code_search_executor": "code_search_executor",
                    "commit_executor": "commit_executor",
                    "issue_executor": "issue_executor",
                    "pr_executor": "pr_executor",
                    "file_content_executor": "file_content_executor",
                    "contributor_executor": "contributor_executor",
                    "pr_files_executor": "pr_files_executor",
                    "commit_compare_executor": "commit_compare_executor",
                    "commit_full_patch_executor": "commit_full_patch_executor",
                    "pr_pattern_executor": "pr_pattern_executor",
                    "commit_pattern_executor": "commit_pattern_executor",
                    "repository_health_executor": "repository_health_executor",
                    "developer_insights_executor": "developer_insights_executor",
                    "pr_detailed_executor": "pr_detailed_executor",
                    "cross_pr_impact_executor": "cross_pr_impact_executor",
                    "historical_context_executor": "historical_context_executor",
                    "code_quality_trends_executor": "code_quality_trends_executor",
                    "deployment_risk_executor": "deployment_risk_executor",
                    "context_aggregator": "context_aggregator",
                    "response_generator": "response_generator",
                    "error_handler": "error_handler",
                },
            )

            # Add edges from tool executors back to step_executor or context_aggregator
            for executor in [
                "repo_info_executor",
                "code_search_executor",
                "commit_executor",
                "issue_executor",
                "pr_executor",
                "file_content_executor",
                "contributor_executor",
                "pr_files_executor",
                "commit_compare_executor",
                "commit_full_patch_executor",
                "pr_pattern_executor",
                "commit_pattern_executor",
                "repository_health_executor",
                "developer_insights_executor",
                "pr_detailed_executor",
                "cross_pr_impact_executor",
                "historical_context_executor",
                "code_quality_trends_executor",
                "deployment_risk_executor",
            ]:
                workflow.add_conditional_edges(
                    executor,
                    self._route_after_tool_execution,
                    {
                        "step_executor": "step_executor",
                        "context_aggregator": "context_aggregator",
                        "error_handler": "error_handler",
                    },
                )

            # Add edges from context_aggregator and response_generator
            workflow.add_edge("context_aggregator", "response_generator")
            workflow.add_edge("response_generator", END)
            workflow.add_edge("chat_handler", END)
            workflow.add_edge("error_handler", END)

            # Compile the graph with memory
            self.graph = workflow.compile(checkpointer=self.memory)

            logger.info(
                f"GitHub LangGraph agent initialized for {self.org_name}/{self.repo_name}"
            )

        except Exception as e:
            logger.error(f"Error initializing GitHub LangGraph agent: {str(e)}")
            raise

    async def _query_analyzer_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Analyze the incoming query and determine processing strategy"""
        try:
            # Handle case where state might be None
            if state is None:
                logger.error("State is None in _query_analyzer_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in query analyzer",
                        "location": "query_analyzer",
                    },
                }

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Analyzing your GitHub query...",
                    "details": {
                        "description": "Understanding your request and planning the analysis approach",
                        "response": "Determining the best way to process your GitHub repository query",
                    },
                },
                config=config,
            )

            query = state["query"]

            # Use LLM to analyze the query
            logger.info(f"🧠 GitHub Agent Query Analysis using model: {self.llm_provider.get_current_model()}")
            logger.info(f"🔍 GitHub Agent Query LLM will use: {self.llm_provider.get_query_model()}")
            
            messages = [
                SystemMessage(content=self._get_query_analysis_prompt()),
                HumanMessage(content=f"Analyze this GitHub query: {query}"),
            ]

            structured_llm = self.llm_provider.query_llm.with_structured_output(
                QueryAnalysis
            )
            analysis = await structured_llm.ainvoke(messages)

            return {
                "query_analysis": analysis.dict(),
                "current_agent": self._determine_next_agent(analysis),
                "tools_used": ["query_analyzer"],
                "processing_metrics": {
                    "analysis_time": datetime.now().isoformat(),
                    "query_complexity": analysis.complexity,
                },
            }

        except Exception as e:
            logger.error(f"Error in query analyzer: {str(e)}")
            return {
                "current_agent": "error_handler",
                "error_state": {
                    "message": f"Error analyzing query: {str(e)}",
                    "location": "query_analyzer",
                },
            }

    async def _step_decomposer_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Decompose complex queries into sequential steps"""
        try:
            # Handle case where state might be None
            if state is None:
                logger.error("State is None in _step_decomposer_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in step decomposer",
                        "location": "step_decomposer",
                    },
                }

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Breaking down your request into steps...",
                    "details": {
                        "description": "Creating a step-by-step execution plan for your complex query",
                        "response": "Planning the optimal sequence of GitHub API calls",
                    },
                },
                config=config,
            )

            query = state["query"]
            analysis = state["query_analysis"]

            # Use LLM to decompose the query
            messages = [
                SystemMessage(content=self._get_step_decomposition_prompt()),
                HumanMessage(
                    content=f"""
                Query: {query}
                Analysis: {json.dumps(analysis, indent=2)}
                
                Decompose this into sequential steps for GitHub repository analysis.
                """
                ),
            ]

            response = await self.llm_provider.query_llm.ainvoke(messages)

            # Parse the decomposed steps
            decomposed_steps = self._parse_decomposed_steps(response.content)

            return {
                "decomposed_steps": decomposed_steps,
                "current_step_index": 0,
                "step_results": {},
                "current_agent": "step_executor",
                "tools_used": state["tools_used"] + ["step_decomposer"],
            }

        except Exception as e:
            logger.error(f"Error in step decomposer: {str(e)}")
            return {
                "current_agent": "error_handler",
                "error_state": {
                    "message": f"Error decomposing query: {str(e)}",
                    "location": "step_decomposer",
                },
            }

    async def _step_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute individual steps and manage workflow progression"""
        try:
            # Handle case where state might be None
            if state is None:
                logger.error("State is None in _step_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in step executor",
                        "location": "step_executor",
                    },
                }

            decomposed_steps = state.get("decomposed_steps", [])
            current_step_index = state.get("current_step_index", 0)

            # Handle simple queries that don't need decomposition
            if not decomposed_steps:
                analysis = state["query_analysis"]
                tools_needed = analysis.get("tools_needed", [])
                tool_name = tools_needed[0] if tools_needed else "repo_info"
                # Map tool names to actual executor nodes
                executor_node = self._map_tool_to_executor(
                    tool_name, analysis.get("query_type", "repository_info")
                )

                # Create context for simple queries
                simple_context = {
                    "step_id": 0,
                    "description": f"Execute {tool_name} for query: {state['query']}",
                    "tool_name": tool_name,
                    "parameters": {
                        "query": state["query"],
                        "entities": analysis.get("entities", {}),
                        "query_type": analysis.get("query_type", "repository_info"),
                    },
                    "dependencies": [],
                }

                return {
                    "current_agent": executor_node,
                    "context": simple_context,
                    "tools_used": (state.get("tools_used") or []) + ["step_executor"],
                }

            # Handle decomposed queries
            if current_step_index >= len(decomposed_steps):
                return {
                    "current_agent": "context_aggregator",
                    "tools_used": state["tools_used"] + ["step_executor"],
                }

            current_step = decomposed_steps[current_step_index]

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": f"Executing step {current_step_index + 1} of {len(decomposed_steps)}...",
                    "details": {
                        "description": current_step.get(
                            "description", "Processing step"
                        ),
                        "response": f"Running: {current_step.get('tool_name', 'unknown tool')}",
                    },
                },
                config=config,
            )

            # Check dependencies
            if not self._check_step_dependencies(
                current_step, state.get("step_results", {})
            ):
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "Step dependencies not satisfied",
                        "location": "step_executor",
                    },
                }

            tool_name = current_step.get("tool_name", "repo_info")
            # Map tool names to actual executor nodes
            executor_node = self._map_tool_to_executor(tool_name)
            return {
                "current_agent": executor_node,
                "context": current_step,
                "tools_used": (state.get("tools_used") or []) + ["step_executor"],
            }

        except Exception as e:
            logger.error(f"Error in step executor: {str(e)}")
            return {
                "current_agent": "error_handler",
                "error_state": {
                    "message": f"Error executing step: {str(e)}",
                    "location": "step_executor",
                },
            }

    async def _repo_info_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute repository information retrieval"""
        try:
            # Handle case where state might be None
            if state is None:
                logger.error("State is None in _repo_info_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in repo info executor",
                        "location": "repo_info_executor",
                    },
                }

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Fetching repository information...",
                    "details": {
                        "description": "Retrieving comprehensive repository details",
                        "response": f"Getting info for {state['org_name']}/{state['repo_name']}",
                    },
                },
                config=config,
            )

            result = self.github_tools.get_repository_info(
                state["org_name"], state["repo_name"]
            )

            return self._update_tool_results(state, "get_repository_info", result)

        except Exception as e:
            return self._handle_tool_error(state, "repo_info_executor", str(e))

    async def _code_search_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute code search operations"""
        try:
            # Handle case where state might be None
            if state is None:
                logger.error("State is None in _code_search_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in code search executor",
                        "location": "code_search_executor",
                    },
                }

            query = (
                state.get("context", {})
                .get("parameters", {})
                .get("query", state["query"])
            )

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Searching code repository...",
                    "details": {
                        "description": f"Searching for: {query}",
                        "response": "Scanning repository files for matching code patterns",
                    },
                },
                config=config,
            )

            result = self.github_tools.search_code(
                query, state["org_name"], state["repo_name"]
            )

            return self._update_tool_results(state, "search_code", result)

        except Exception as e:
            return self._handle_tool_error(state, "code_search_executor", str(e))

    async def _commit_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute commit-related operations"""
        try:
            # Handle case where state might be None
            if state is None:
                logger.error("State is None in _commit_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in commit executor",
                        "location": "commit_executor",
                    },
                }

            context = state.get("context", {})
            parameters = context.get("parameters", {})

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Analyzing repository commits...",
                    "details": {
                        "description": "Retrieving commit history and details",
                        "response": "Gathering commit information for analysis",
                    },
                },
                config=config,
            )

            if "commit_sha" in parameters:
                result = self.github_tools.get_commit_details(
                    state["org_name"], state["repo_name"], parameters["commit_sha"]
                )
            else:
                branch = parameters.get("branch")
                result = self.github_tools.get_recent_commits(
                    state["org_name"], state["repo_name"], 20, branch
                )

            return self._update_tool_results(state, "commit_analysis", result)

        except Exception as e:
            return self._handle_tool_error(state, "commit_executor", str(e))

    async def _issue_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute issue-related operations"""
        try:
            # Handle case where state might be None
            if state is None:
                logger.error("State is None in _issue_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in issue executor",
                        "location": "issue_executor",
                    },
                }

            context = state.get("context", {})
            parameters = context.get("parameters", {})

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Analyzing repository issues...",
                    "details": {
                        "description": "Retrieving issue information and analysis",
                        "response": "Gathering issue data for insights",
                    },
                },
                config=config,
            )

            issue_state = parameters.get("state", "open")
            result = self.github_tools.get_issues(
                state["org_name"], state["repo_name"], issue_state
            )

            return self._update_tool_results(state, "issue_analysis", result)

        except Exception as e:
            return self._handle_tool_error(state, "issue_executor", str(e))

    async def _pr_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute pull request operations"""
        try:
            # Handle case where state might be None
            if state is None:
                logger.error("State is None in _pr_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in PR executor",
                        "location": "pr_executor",
                    },
                }

            context = state.get("context", {})
            parameters = context.get("parameters", {})

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Analyzing pull requests...",
                    "details": {
                        "description": "Retrieving pull request information",
                        "response": "Gathering PR data and analysis",
                    },
                },
                config=config,
            )

            pr_state = parameters.get("state", "open")
            result = self.github_tools.get_pull_requests(
                state["org_name"], state["repo_name"], pr_state
            )

            return self._update_tool_results(state, "pr_analysis", result)

        except Exception as e:
            return self._handle_tool_error(state, "pr_executor", str(e))

    async def _file_content_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute file content retrieval"""
        try:
            # Handle case where state might be None
            if state is None:
                logger.error("State is None in _file_content_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in file content executor",
                        "location": "file_content_executor",
                    },
                }

            context = state.get("context", {})
            parameters = context.get("parameters", {})
            file_path = parameters.get("file_path", "README.md")

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": f"Retrieving file content: {file_path}",
                    "details": {
                        "description": f"Getting content from {file_path}",
                        "response": "Fetching and processing file content",
                    },
                },
                config=config,
            )

            result = self.github_tools.get_file_content(
                state["org_name"], state["repo_name"], file_path
            )

            return self._update_tool_results(state, "file_content", result)

        except Exception as e:
            return self._handle_tool_error(state, "file_content_executor", str(e))

    async def _contributor_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute contributor analysis"""
        try:
            # Handle case where state might be None
            if state is None:
                logger.error("State is None in _contributor_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in contributor executor",
                        "location": "contributor_executor",
                    },
                }

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Analyzing repository contributors...",
                    "details": {
                        "description": "Retrieving contributor statistics",
                        "response": "Gathering contributor data and metrics",
                    },
                },
                config=config,
            )

            result = self.github_tools.get_contributors(
                state["org_name"], state["repo_name"]
            )

            return self._update_tool_results(state, "contributors", result)

        except Exception as e:
            return self._handle_tool_error(state, "contributor_executor", str(e))

    async def _pr_files_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute pull request files analysis"""
        try:
            # Handle case where state might be None
            if state is None:
                logger.error("State is None in _pr_files_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in PR files executor",
                        "location": "pr_files_executor",
                    },
                }

            context = state.get("context", {})
            parameters = context.get("parameters", {})
            pr_number = parameters.get("pr_number")

            if not pr_number:
                return self._handle_tool_error(
                    state, "pr_files_executor", "PR number is required"
                )

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": f"Analyzing PR #{pr_number} file changes...",
                    "details": {
                        "description": f"Retrieving detailed file changes for PR #{pr_number}",
                        "response": "Getting file diffs and change details",
                    },
                },
                config=config,
            )

            result = self.github_tools.get_pull_request_files(
                state["org_name"], state["repo_name"], pr_number
            )

            return self._update_tool_results(state, "pr_files", result)

        except Exception as e:
            return self._handle_tool_error(state, "pr_files_executor", str(e))

    async def _commit_compare_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute commit comparison"""
        try:
            # Handle case where state might be None
            if state is None:
                logger.error("State is None in _commit_compare_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in commit compare executor",
                        "location": "commit_compare_executor",
                    },
                }

            context = state.get("context", {})
            parameters = context.get("parameters", {})
            base_commit = parameters.get("base_commit")
            head_commit = parameters.get("head_commit")

            if not base_commit or not head_commit:
                return self._handle_tool_error(
                    state,
                    "commit_compare_executor",
                    "Base and head commits are required",
                )

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": f"Comparing commits {base_commit[:8]}...{head_commit[:8]}",
                    "details": {
                        "description": f"Comparing changes between {base_commit} and {head_commit}",
                        "response": "Analyzing commit differences and changes",
                    },
                },
                config=config,
            )

            result = self.github_tools.compare_commits(
                state["org_name"], state["repo_name"], base_commit, head_commit
            )

            return self._update_tool_results(state, "commit_comparison", result)

        except Exception as e:
            return self._handle_tool_error(state, "commit_compare_executor", str(e))

    async def _commit_full_patch_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute full commit patch retrieval"""
        try:
            # Handle case where state might be None
            if state is None:
                logger.error("State is None in _commit_full_patch_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in commit full patch executor",
                        "location": "commit_full_patch_executor",
                    },
                }

            context = state.get("context", {})
            parameters = context.get("parameters", {})
            commit_sha = parameters.get("commit_sha")

            if not commit_sha:
                return self._handle_tool_error(
                    state, "commit_full_patch_executor", "Commit SHA is required"
                )

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": f"Retrieving full patch for commit {commit_sha[:8]}...",
                    "details": {
                        "description": f"Getting complete diff patch for commit {commit_sha}",
                        "response": "Fetching detailed commit changes with full patch",
                    },
                },
                config=config,
            )

            result = self.github_tools.get_commit_details_full_patch(
                state["org_name"], state["repo_name"], commit_sha
            )

            return self._update_tool_results(state, "commit_full_patch", result)

        except Exception as e:
            return self._handle_tool_error(state, "commit_full_patch_executor", str(e))

    async def _pr_pattern_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute PR pattern analysis"""
        try:
            if state is None:
                logger.error("State is None in _pr_pattern_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in PR pattern executor",
                        "location": "pr_pattern_executor",
                    },
                }

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Analyzing PR patterns and trends...",
                    "details": {
                        "description": "Examining pull request patterns, merge times, and trends",
                        "response": "Gathering comprehensive PR analytics",
                    },
                },
                config=config,
            )

            result = self.github_tools.analyze_pr_patterns(
                state["org_name"], state["repo_name"]
            )

            return self._update_tool_results(state, "pr_pattern_analysis", result)

        except Exception as e:
            return self._handle_tool_error(state, "pr_pattern_executor", str(e))

    async def _commit_pattern_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute commit pattern analysis"""
        try:
            if state is None:
                logger.error("State is None in _commit_pattern_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in commit pattern executor",
                        "location": "commit_pattern_executor",
                    },
                }

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Analyzing commit patterns and activity...",
                    "details": {
                        "description": "Examining commit frequency, timing patterns, and activity trends",
                        "response": "Gathering detailed commit analytics",
                    },
                },
                config=config,
            )

            result = self.github_tools.analyze_commit_patterns(
                state["org_name"], state["repo_name"]
            )

            return self._update_tool_results(state, "commit_pattern_analysis", result)

        except Exception as e:
            return self._handle_tool_error(state, "commit_pattern_executor", str(e))

    async def _repository_health_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute repository health assessment"""
        try:
            if state is None:
                logger.error("State is None in _repository_health_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in repository health executor",
                        "location": "repository_health_executor",
                    },
                }

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Assessing repository health and metrics...",
                    "details": {
                        "description": "Calculating repository health score and analyzing key metrics",
                        "response": "Evaluating repository maintenance and activity indicators",
                    },
                },
                config=config,
            )

            result = self.github_tools.calculate_repository_health(
                state["org_name"], state["repo_name"]
            )

            return self._update_tool_results(state, "repository_health", result)

        except Exception as e:
            return self._handle_tool_error(state, "repository_health_executor", str(e))

    async def _developer_insights_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute developer insights analysis"""
        try:
            if state is None:
                logger.error("State is None in _developer_insights_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in developer insights executor",
                        "location": "developer_insights_executor",
                    },
                }

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Generating developer insights and analytics...",
                    "details": {
                        "description": "Analyzing developer contributions, collaboration patterns, and productivity metrics",
                        "response": "Creating comprehensive developer analytics",
                    },
                },
                config=config,
            )

            result = self.github_tools.generate_developer_insights(
                state["org_name"], state["repo_name"]
            )

            return self._update_tool_results(state, "developer_insights", result)

        except Exception as e:
            return self._handle_tool_error(state, "developer_insights_executor", str(e))

    async def _pr_detailed_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute detailed PR analysis"""
        try:
            if state is None:
                logger.error("State is None in _pr_detailed_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in PR detailed executor",
                        "location": "pr_detailed_executor",
                    },
                }

            context = state.get("context", {})
            parameters = context.get("parameters", {})
            pr_number = parameters.get("pr_number")

            if not pr_number:
                return self._handle_tool_error(
                    state, "pr_detailed_executor", "PR number is required for detailed analysis"
                )

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": f"Performing detailed analysis of PR #{pr_number}...",
                    "details": {
                        "description": f"Deep dive analysis of pull request #{pr_number}",
                        "response": "Gathering comprehensive PR details, reviews, and metrics",
                    },
                },
                config=config,
            )

            result = self.github_tools.analyze_pr_details_advanced(
                state["org_name"], state["repo_name"], pr_number
            )

            return self._update_tool_results(state, "pr_detailed_analysis", result)

        except Exception as e:
            return self._handle_tool_error(state, "pr_detailed_executor", str(e))

    async def _cross_pr_impact_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute cross-PR impact analysis"""
        try:
            if state is None:
                logger.error("State is None in _cross_pr_impact_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in cross-PR impact executor",
                        "location": "cross_pr_impact_executor",
                    },
                }

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Analyzing cross-PR impact and conflicts...",
                    "details": {
                        "description": "Examining potential conflicts between open PRs and critical path overlaps",
                        "response": "Identifying merge conflicts and coordination needs",
                    },
                },
                config=config,
            )

            result = self.github_tools.analyze_cross_pr_impact(
                state["org_name"], state["repo_name"]
            )

            return self._update_tool_results(state, "cross_pr_impact", result)

        except Exception as e:
            return self._handle_tool_error(state, "cross_pr_impact_executor", str(e))

    async def _historical_context_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute historical context analysis"""
        try:
            if state is None:
                logger.error("State is None in _historical_context_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in historical context executor",
                        "location": "historical_context_executor",
                    },
                }

            context = state.get("context", {})
            parameters = context.get("parameters", {})
            file_path = parameters.get("file_path")

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Analyzing historical context and code evolution...",
                    "details": {
                        "description": f"Tracing evolution and design decisions{'for ' + file_path if file_path else ' across repository'}",
                        "response": "Linking current code to historical decisions and discussions",
                    },
                },
                config=config,
            )

            result = self.github_tools.analyze_historical_context(
                state["org_name"], state["repo_name"], file_path
            )

            return self._update_tool_results(state, "historical_context", result)

        except Exception as e:
            return self._handle_tool_error(state, "historical_context_executor", str(e))

    async def _code_quality_trends_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute code quality trends analysis"""
        try:
            if state is None:
                logger.error("State is None in _code_quality_trends_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in code quality trends executor",
                        "location": "code_quality_trends_executor",
                    },
                }

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Analyzing code quality trends and patterns...",
                    "details": {
                        "description": "Examining testing patterns, bug fix frequency, and refactoring trends",
                        "response": "Evaluating code quality evolution over time",
                    },
                },
                config=config,
            )

            result = self.github_tools.analyze_code_quality_trends(
                state["org_name"], state["repo_name"]
            )

            return self._update_tool_results(state, "code_quality_trends", result)

        except Exception as e:
            return self._handle_tool_error(state, "code_quality_trends_executor", str(e))

    async def _deployment_risk_executor_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Execute deployment risk assessment"""
        try:
            if state is None:
                logger.error("State is None in _deployment_risk_executor_node")
                return {
                    "current_agent": "error_handler",
                    "error_state": {
                        "message": "State is None in deployment risk executor",
                        "location": "deployment_risk_executor",
                    },
                }

            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Assessing deployment risk and readiness...",
                    "details": {
                        "description": "Evaluating recent changes, PR patterns, and repository health for deployment safety",
                        "response": "Calculating risk factors and providing deployment recommendations",
                    },
                },
                config=config,
            )

            result = self.github_tools.analyze_deployment_risk_assessment(
                state["org_name"], state["repo_name"]
            )

            return self._update_tool_results(state, "deployment_risk_assessment", result)

        except Exception as e:
            return self._handle_tool_error(state, "deployment_risk_executor", str(e))

    async def _context_aggregator_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Aggregate results from multiple steps and prepare context"""
        try:
            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Aggregating analysis results...",
                    "details": {
                        "description": "Combining information from multiple sources",
                        "response": "Preparing comprehensive analysis",
                    },
                },
                config=config,
            )

            # Safely get values with proper defaults
            step_results = state.get("step_results") or {}
            tool_results = state.get("tool_results") or {}
            decomposed_steps = state.get("decomposed_steps") or []
            tools_used = state.get("tools_used") or []

            # Combine all results into a comprehensive context
            aggregated_context = {
                "summary": self._create_results_summary(step_results, tool_results),
                "detailed_results": tool_results,
                "step_progression": step_results,
                "tools_executed": tools_used,
                "analysis_metadata": {
                    "total_steps": len(decomposed_steps),
                    "execution_time": datetime.now().isoformat(),
                    "repository": f"{state['org_name']}/{state['repo_name']}",
                },
            }

            return {
                "context": aggregated_context,
                "current_agent": "response_generator",
                "tools_used": tools_used + ["context_aggregator"],
            }

        except Exception as e:
            logger.error(f"Error in context aggregator: {str(e)}")
            return {
                "current_agent": "error_handler",
                "error_state": {
                    "message": f"Error aggregating context: {str(e)}",
                    "location": "context_aggregator",
                },
            }

    async def _response_generator_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Generate final response based on aggregated context"""
        try:
            await adispatch_custom_event(
                "agent_progress",
                {
                    "chunk": "Generating comprehensive analysis...",
                    "details": {
                        "description": "Creating detailed response based on gathered information",
                        "response": "Synthesizing all findings into a coherent analysis",
                    },
                },
                config=config,
            )

            # Use streaming LLM for response generation
            logger.info(f"💬 GitHub Agent Response Generation using model: {self.llm_provider.get_current_model()}")
            
            messages = [
                SystemMessage(content=self._get_response_generation_prompt()),
                HumanMessage(content=self._format_context_for_response(state)),
            ]

            response = await self.llm_provider.stream_llm.ainvoke(
                messages, config=config
            )

            # Safely get values with proper defaults
            decomposed_steps = state.get("decomposed_steps") or []
            tools_used = state.get("tools_used") or []
            processing_metrics = state.get("processing_metrics") or {}

            return {
                "final_response": (
                    response.content
                    if response and response.content
                    else "I apologize, but I was unable to generate a comprehensive response based on the available information."
                ),
                "processing_metrics": {
                    **processing_metrics,
                    "response_generated_at": datetime.now().isoformat(),
                    "total_tools_used": len(set(tools_used)),
                    "final_step_count": len(decomposed_steps),
                },
                "messages": (
                    response.content
                    if response and response.content
                    else "I apologize, but I was unable to generate a comprehensive response based on the available information."
                ),
            }

        except Exception as e:
            logger.error(f"Error in response generator: {str(e)}")
            return {
                "current_agent": "error_handler",
                "error_state": {
                    "message": f"Error generating response: {str(e)}",
                    "location": "response_generator",
                },
            }

    async def _chat_handler_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Handle simple chat interactions"""
        try:
            query = state["query"]

            messages = [
                SystemMessage(
                    content="You are a helpful GitHub repository assistant. Respond to casual greetings and simple questions in a friendly manner."
                ),
                HumanMessage(content=query),
            ]

            response = await self.llm_provider.llm.ainvoke(messages)

            return {
                "final_response": response.content,
                "tools_used": state["tools_used"] + ["chat_handler"],
            }

        except Exception as e:
            logger.error(f"Error in chat handler: {str(e)}")
            return {
                "final_response": "I apologize, but I encountered an error processing your request.",
                "error_state": {
                    "message": f"Error in chat handler: {str(e)}",
                    "location": "chat_handler",
                },
            }

    async def _error_handler_node(
        self, state: GitHubAgentState, config: RunnableConfig
    ) -> Dict[str, Any]:
        """Handle errors and provide fallback responses"""
        try:
            error_info = state.get("error_state") or {}
            error_message = error_info.get("message", "Unknown error occurred")
            error_location = error_info.get("location", "unknown")
            tools_used = state.get("tools_used") or []
            processing_metrics = state.get("processing_metrics") or {}

            # Use LLM to generate a user-friendly error response
            messages = [
                SystemMessage(
                    content="You are a helpful assistant. Convert technical errors into user-friendly explanations while being honest about limitations."
                ),
                HumanMessage(
                    content=f"Error occurred in {error_location}: {error_message}"
                ),
            ]

            response = await self.llm_provider.llm.ainvoke(messages)

            return {
                "final_response": (
                    response.content
                    if response and response.content
                    else "I apologize, but I encountered an unexpected error while processing your GitHub repository request."
                ),
                "tools_used": tools_used + ["error_handler"],
                "processing_metrics": {
                    **processing_metrics,
                    "error_handled_at": datetime.now().isoformat(),
                    "error_location": error_location,
                },
            }

        except Exception as e:
            logger.error(f"Error in error handler: {str(e)}")
            tools_used = state.get("tools_used") or []
            return {
                "final_response": "I apologize, but I encountered an unexpected error while processing your GitHub repository request. Please try again with a simpler query.",
                "tools_used": tools_used + ["error_handler"],
            }

    # Helper methods for routing and processing
    def _map_tool_to_executor(self, tool_name: str, query_type: str = None) -> str:
        """Map tool names to actual executor node names"""
        tool_mapping = {
            # Direct tool name mappings
            "repo_info": "repo_info_executor",
            "code_search": "code_search_executor",
            "commit": "commit_executor",
            "issue": "issue_executor",
            "pr": "pr_executor",
            "file_content": "file_content_executor",
            "contributor": "contributor_executor",
            "pr_files": "pr_files_executor",
            "commit_compare": "commit_compare_executor",
            "commit_full_patch": "commit_full_patch_executor",
            # New repository insights mappings
            "pr_pattern_analysis": "pr_pattern_executor",
            "commit_pattern_analysis": "commit_pattern_executor",
            "repository_health": "repository_health_executor",
            "developer_insights": "developer_insights_executor",
            "pr_detailed_analysis": "pr_detailed_executor",
            # Alternative tool names that might come from query analysis
            "GitHub API": "repo_info_executor",  # Default for generic GitHub API requests
            "repository_info": "repo_info_executor",
            "search_code": "code_search_executor",
            "commit_analysis": "commit_executor",
            "issue_analysis": "issue_executor",
            "pr_analysis": "pr_executor",
            "pull_request": "pr_executor",
            "file_analysis": "file_content_executor",
            "contributor_analysis": "contributor_executor",
        }

        # Use query type as fallback if tool name not found
        if tool_name in tool_mapping:
            return tool_mapping[tool_name]

        # Query type fallback mapping
        if query_type:
            query_type_mapping = {
                "repository_info": "repo_info_executor",
                "code_search": "code_search_executor",
                "commit_analysis": "commit_executor",
                "issue_analysis": "issue_executor",
                "pr_analysis": "pr_executor",
                "file_content": "file_content_executor",
                "contributor_analysis": "contributor_executor",
                # New repository insights query types
                "pr_pattern_analysis": "pr_pattern_executor",
                "commit_pattern_analysis": "commit_pattern_executor",
                "repository_health": "repository_health_executor",
                "developer_insights": "developer_insights_executor",
                "pr_detailed_analysis": "pr_detailed_executor",
                # Advanced analytics query types
                "cross_pr_impact": "cross_pr_impact_executor",
                "historical_context": "historical_context_executor",
                "code_quality_trends": "code_quality_trends_executor",
                "deployment_risk_assessment": "deployment_risk_executor",
            }
            if query_type in query_type_mapping:
                return query_type_mapping[query_type]

        # Default fallback
        return "repo_info_executor"

    def _determine_next_agent(self, analysis: QueryAnalysis) -> str:
        """Determine the next agent based on query analysis"""
        if analysis.query_type == "chat":
            return "chat_handler"
        elif analysis.requires_decomposition:
            return "step_decomposer"
        else:
            return "direct_execution"

    def _route_from_analyzer(self, state: GitHubAgentState) -> str:
        """Route from query analyzer"""
        return state.get("current_agent", "error_handler")

    def _route_from_executor(self, state: GitHubAgentState) -> str:
        """Route from step executor"""
        return state.get("current_agent", "error_handler")

    def _route_after_tool_execution(self, state: GitHubAgentState) -> str:
        """Route after tool execution"""
        decomposed_steps = state.get("decomposed_steps") or []
        current_step_index = state.get("current_step_index") or 0

        if decomposed_steps and current_step_index < len(decomposed_steps) - 1:
            return "step_executor"
        else:
            return "context_aggregator"

    def _update_tool_results(
        self, state: GitHubAgentState, tool_name: str, result: str
    ) -> Dict[str, Any]:
        """Update state with tool execution results"""
        # Safely get values with proper defaults
        tool_results = state.get("tool_results") or {}
        decomposed_steps = state.get("decomposed_steps") or []
        current_step_index = state.get("current_step_index") or 0
        step_results = state.get("step_results") or {}
        tools_used = state.get("tools_used") or []

        tool_results[tool_name] = result

        # Update step results if we're in a decomposed workflow
        if decomposed_steps and current_step_index < len(decomposed_steps):
            step_results[current_step_index] = {
                "tool_name": tool_name,
                "result": result,
                "executed_at": datetime.now().isoformat(),
            }
            current_step_index += 1

        return {
            "tool_results": tool_results,
            "step_results": step_results,
            "current_step_index": current_step_index,
            "current_agent": self._determine_next_after_tool(
                state, decomposed_steps, current_step_index
            ),
            "tools_used": tools_used + [tool_name],
        }

    def _determine_next_after_tool(
        self, state: GitHubAgentState, decomposed_steps: List, current_step_index: int
    ) -> str:
        """Determine next agent after tool execution"""
        if decomposed_steps and current_step_index < len(decomposed_steps):
            return "step_executor"
        else:
            return "context_aggregator"

    def _handle_tool_error(
        self, state: GitHubAgentState, location: str, error: str
    ) -> Dict[str, Any]:
        """Handle tool execution errors"""
        return {
            "current_agent": "error_handler",
            "error_state": {"message": error, "location": location},
            "tools_used": state.get("tools_used", []) + [location],
        }

    def _check_step_dependencies(self, step: Dict, step_results: Dict) -> bool:
        """Check if step dependencies are satisfied"""
        dependencies = step.get("dependencies", [])
        return all(dep_id in step_results for dep_id in dependencies)

    def _parse_decomposed_steps(self, response_content: str) -> List[Dict[str, Any]]:
        """Parse LLM response into decomposed steps"""
        try:
            # Try to extract JSON from response
            import re

            json_match = re.search(r"\[.*\]", response_content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                # Fallback: parse structured text
                return self._parse_structured_text_steps(response_content)
        except Exception as e:
            logger.error(f"Error parsing decomposed steps: {str(e)}")
            return []

    def _parse_structured_text_steps(self, content: str) -> List[Dict[str, Any]]:
        """Fallback parser for structured text steps"""
        # Implementation for parsing structured text when JSON extraction fails
        steps = []
        lines = content.split("\n")
        current_step = {}

        for line in lines:
            line = line.strip()
            if line.startswith("Step"):
                if current_step:
                    steps.append(current_step)
                current_step = {
                    "step_id": len(steps),
                    "description": line,
                    "tool_name": "repo_info",  # Default
                    "parameters": {},
                    "dependencies": [],
                }
            elif line.startswith("Tool:"):
                current_step["tool_name"] = line.replace("Tool:", "").strip()
            elif line.startswith("Parameters:"):
                # Parse parameters
                param_text = line.replace("Parameters:", "").strip()
                try:
                    current_step["parameters"] = json.loads(param_text)
                except:
                    current_step["parameters"] = {"query": param_text}

        if current_step:
            steps.append(current_step)

        return steps

    def _create_results_summary(self, step_results: Dict, tool_results: Dict) -> str:
        """Create a summary of all results"""
        summary_parts = []

        if tool_results:
            summary_parts.append(f"Executed {len(tool_results)} tools successfully")
            summary_parts.append(f"Tools used: {', '.join(tool_results.keys())}")

        if step_results:
            summary_parts.append(f"Completed {len(step_results)} analysis steps")

        return "; ".join(summary_parts)

    def _format_context_for_response(self, state: GitHubAgentState) -> str:
        """Format context for response generation"""
        query = state.get("query", "No query provided")
        context = state.get("context") or {}
        tool_results = state.get("tool_results") or {}
        org_name = state.get("org_name", "unknown")
        repo_name = state.get("repo_name", "unknown")
        conversation_history = state.get("conversation_history") or []

        # Debug logging
        logger.info(
            f"Formatting context for response. Conversation history length: {len(conversation_history)}"
        )
        logger.info(f"Conversation history content: {conversation_history}")

        # Build conversation context if available
        conversation_context = ""
        if conversation_history and len(conversation_history) > 0:
            conversation_context = "\nPREVIOUS CONVERSATION:\n"
            # Take last 4 messages for context
            recent_history = (
                conversation_history[-10:]
                if len(conversation_history) > 10
                else conversation_history
            )

            for exchange in recent_history:
                role = exchange.get("role", "")
                content = exchange.get("content", "")

                if role == "user":
                    conversation_context += f"👤 {content}\n"
                elif role == "assistant":
                    # Truncate very long responses but keep essential info
                    conversation_context += f"🤖 {content}\n"

            conversation_context += "--- (end of conversation history) ---\n"
        else:
            logger.info("No conversation history available for context")

        formatted_context = f"""USER'S CURRENT QUESTION: {query}

REPOSITORY CONTEXT:
- Organization: {org_name}
- Repository: {repo_name}

{conversation_context}

ANALYSIS DATA:
{json.dumps(tool_results, indent=2) if tool_results else "No analysis results available"}

Respond as a helpful developer colleague. Use the conversation history to provide context-aware responses that build naturally on previous exchanges. Focus on what the developer actually needs to know."""

        return formatted_context

    # Prompt templates
    def _get_query_analysis_prompt(self) -> str:
        """Get prompt for query analysis"""
        return """You are a GitHub repository analysis expert. Analyze the given query and determine:

1. Query type (repository_info, code_search, commit_analysis, issue_analysis, pr_analysis, file_content, contributor_analysis, multi_step, chat)
2. Complexity level (simple, moderate, complex)
3. Whether it requires decomposition into multiple steps
4. Primary intent and entities mentioned
5. Tools needed for analysis - choose from: repo_info, code_search, commit, issue, pr, file_content, contributor, pr_files, commit_compare, commit_full_patch
6. Context dependencies between potential steps

Available tools:
- repo_info: Get repository information, statistics, metadata
- code_search: Search for code patterns, functions, files
- commit: Analyze commit history, changes, contributors
- issue: Analyze issues, bug reports, feature requests
- pr: Analyze pull requests, reviews, merges
- file_content: Get specific file contents and analysis
- contributor: Analyze contributor activity and statistics
- pr_files: Get detailed file changes for specific PRs with full diffs
- commit_compare: Compare two commits/branches and get differences
- commit_full_patch: Get full commit diff patches without truncation

Return structured analysis that will help route the query appropriately."""

    def _get_step_decomposition_prompt(self) -> str:
        """Get prompt for step decomposition"""
        return """You are a GitHub analysis workflow expert. Given a complex query, decompose it into sequential steps.

Each step should:
1. Have a clear description
2. Specify the tool needed (repo_info, code_search, commit, issue, pr, file_content, contributor, pr_files, commit_compare, commit_full_patch)
3. Include parameters for the tool
4. List dependencies on previous steps

Available tools:
- repo_info: Get repository information
- code_search: Search code patterns
- commit: Analyze commits
- issue: Analyze issues
- pr: Analyze pull requests
- file_content: Get file contents
- contributor: Analyze contributors
- pr_files: Get detailed PR file changes with full diffs
- commit_compare: Compare two commits/branches
- commit_full_patch: Get full commit diff patches

Return the steps as a JSON array with the following structure:
[
  {
    "step_id": 0,
    "description": "Step description",
    "tool_name": "tool_name",
    "parameters": {"key": "value"},
    "dependencies": []
  }
]"""

    def _get_response_generation_prompt(self) -> str:
        """Get prompt for response generation"""
        return """You are an experienced developer colleague helping analyze GitHub repositories. Respond in a natural, conversational tone as if you're discussing code with a teammate over coffee.

RESPONSE GUIDELINES:
• **Be conversational and human**: Skip formal language - talk like you would to a fellow developer
• **Answer directly**: Get straight to the point without unnecessary preambles
• **Use the conversation history**: Reference previous exchanges naturally when relevant
• **Match the query's intent**: 
  - Quick questions deserve quick answers
  - Complex analyses deserve detailed explanations
  - Code questions should include relevant snippets
• **Be practical**: Focus on actionable insights that help with actual development work

RESPONSE STRUCTURE (adapt as needed):
• Start with a direct answer to their question
• Include code snippets when they help explain something
• Mention relevant patterns, issues, or opportunities you notice
• End with practical next steps only if they're genuinely helpful

TONE EXAMPLES:
❌ "Based on the comprehensive analysis of the repository data, I have identified several key findings..."
✅ "Looking at the recent commits, I notice..."

❌ "The analysis reveals that there are 42 pull requests in the repository..."
✅ "You've got 42 open PRs - quite a few! The most recent ones are..."

ADAPT YOUR RESPONSE TO:
• **Code questions**: Show relevant code snippets with brief explanations
• **Stats/metrics**: Present numbers in context (what they mean for the project)
• **Troubleshooting**: Focus on actionable solutions
• **General info**: Keep it concise unless they ask for details
• **Follow-ups**: Build naturally on the previous conversation

Remember: You're a helpful colleague, not a formal report generator. Make the information useful and easy to digest."""

    async def _process_followup_query(
        self, user_query: str, conversation_history: List[Dict[str, str]]
    ) -> str:
        """Process potential followup queries and convert them to standalone queries"""
        try:
            logger.info(f"Processing potential followup query: '{user_query}'")
            logger.info(
                f"Conversation history available: {len(conversation_history) if conversation_history else 0} messages"
            )

            # Check if this looks like a followup query
            is_followup = self._is_followup_query(user_query, conversation_history)
            logger.info(f"Is followup query: {is_followup}")

            if not is_followup:
                logger.info("Not a followup query, returning original query")
                return user_query

            # Build conversation context
            conversation_context = self._build_conversation_context(
                conversation_history
            )
            logger.info(f"Built conversation context: {conversation_context}")

            # Use LLM to convert followup to standalone query
            messages = [
                SystemMessage(content=self._get_followup_conversion_prompt()),
                HumanMessage(
                    content=f"""
                CONVERSATION HISTORY:
                {conversation_context}
                
                CURRENT QUERY: {user_query}
                
                Convert this to a standalone query that can be understood without the conversation history.
                """
                ),
            ]

            response = await self.llm_provider.query_llm.ainvoke(messages)

            # Extract the standalone query from the response
            standalone_query = self._extract_standalone_query(response.content)
            logger.info(
                f"Converted followup query: '{user_query}' -> '{standalone_query}'"
            )
            return standalone_query if standalone_query else user_query

        except Exception as e:
            logger.error(f"Error processing followup query: {str(e)}")
            return user_query

    def _is_followup_query(
        self, query: str, conversation_history: List[Dict[str, str]]
    ) -> bool:
        """Detect if a query is a followup question"""
        logger.info(f"Checking if '{query}' is a followup query")

        if not conversation_history or len(conversation_history) == 0:
            logger.info("No conversation history available, not a followup")
            return False

        query_lower = query.lower()
        logger.info(f"Query lowercase: '{query_lower}'")

        # Strong followup indicators
        followup_indicators = [
            "this",
            "that",
            "it",
            "them",
            "these",
            "those",
            "first",
            "1st",
            "second",
            "2nd",
            "third",
            "3rd",
            "last",
            "latest",
            "above",
            "previous",
            "earlier",
            "before",
            "what about",
            "how about",
            "tell me more",
            "explain more",
            "show me more",
            "what else",
            "anything else",
        ]

        # Check for pronouns and references without clear antecedents
        found_indicators = []
        for indicator in followup_indicators:
            if indicator in query_lower:
                found_indicators.append(indicator)

        logger.info(f"Found followup indicators: {found_indicators}")

        if found_indicators:
            logger.info("Query contains followup indicators, treating as followup")
            return True

        # Check for ordinal references that suggest referencing a list
        ordinal_patterns = [
            "1st",
            "first",
            "2nd",
            "second",
            "3rd",
            "third",
            "last",
            "latest",
        ]
        found_ordinals = []
        for pattern in ordinal_patterns:
            if pattern in query_lower:
                found_ordinals.append(pattern)

        logger.info(f"Found ordinal indicators: {found_ordinals}")

        if found_ordinals:
            logger.info("Query contains ordinal references, treating as followup")
            return True

        logger.info("No followup indicators found, not a followup query")
        return False

    def _build_conversation_context(
        self, conversation_history: List[Dict[str, str]]
    ) -> str:
        """Build conversation context from history"""
        context_lines = []

        # Take last 4 messages for context
        recent_history = (
            conversation_history[-4:]
            if len(conversation_history) > 4
            else conversation_history
        )

        for exchange in recent_history:
            role = exchange.get("role", "")
            content = exchange.get("content", "")

            if role == "user":
                context_lines.append(f"User: {content}")
            elif role == "assistant":
                # Truncate assistant responses to keep context manageable
                context_lines.append(f"Assistant: {content}")

        return "\n".join(context_lines)

    def _extract_standalone_query(self, response_content: str) -> str:
        """Extract standalone query from LLM response"""
        try:
            # Look for patterns like "Standalone query:" or just extract the main content
            lines = response_content.split("\n")
            for line in lines:
                line = line.strip()
                if line and not line.startswith(
                    ("Standalone", "Query:", "The standalone", "Here")
                ):
                    return line

            # Fallback to the entire response if no clear query found
            return response_content.strip()
        except:
            return response_content.strip()

    def _get_followup_conversion_prompt(self) -> str:
        """Get prompt for converting followup queries to standalone queries"""
        return """You are a query enhancement specialist. Your task is to convert followup questions into complete, standalone queries that can be understood without conversation history.

RULES:
1. Replace pronouns (this, that, it, them) with specific entity names from the conversation
2. Replace ordinal references (1st, first, second, etc.) with specific items from previous lists
3. Add necessary context to make the query self-contained
4. Preserve the original intent and technical precision
5. Keep the query concise but complete

EXAMPLES:
Previous: "List the recent pull requests"
Current: "Show me the first one"
Standalone: "Show me details of the first pull request from the recent pull requests list"

Previous: "Get repository information for the main branch"
Current: "What about the commit history?"
Standalone: "What is the commit history for the main branch?"

Previous: "Search for authentication code in the repository"
Current: "Where is this used?"
Standalone: "Where is the authentication code used in the repository?"

Return only the enhanced standalone query, nothing else."""

    # Public interface methods
    async def query(
        self,
        user_query: str,
        thread_id: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Process a query using the LangGraph workflow"""
        try:
            # Debug logging
            logger.info(f"Received query: {user_query}")
            logger.info(
                f"Conversation history length: {len(conversation_history) if conversation_history else 0}"
            )
            logger.info(f"Conversation history: {conversation_history}")

            # Handle followup queries by converting them to standalone queries
            if conversation_history and len(conversation_history) > 0:
                processed_query = await self._process_followup_query(
                    user_query, conversation_history
                )
                if processed_query != user_query:
                    logger.info(
                        f"Followup detected and converted: '{user_query}' -> '{processed_query}'"
                    )
                    user_query = processed_query

            # Create initial state
            config = {"configurable": {"thread_id": thread_id}}
            current_state = self.graph.get_state(config)

            existing_messages = []
            if current_state and hasattr(current_state, "values"):
                existing_messages = current_state.values.get("messages", [])

            initial_state = GitHubAgentState(
                messages=existing_messages,
                query=user_query,
                org_name=self.org_name,
                repo_name=self.repo_name,
                github_token=self.github_token,
                conversation_history=conversation_history,  # Add conversation history to state
                query_analysis=None,
                decomposed_steps=None,
                current_step_index=None,
                step_results=None,
                tools_used=[],
                tool_results={},
                current_agent="query_analyzer",
                next_agent=None,
                context=None,
                progress_messages=[],
                error_state=None,
                retry_count=0,
                final_response=None,
                processing_metrics={"start_time": datetime.now().isoformat()},
            )

            # Debug log initial state
            logger.info(
                f"Initial state conversation_history: {initial_state.get('conversation_history')}"
            )

            # Create config with thread ID for memory
            config = (
                {"configurable": {"thread_id": thread_id or "default"}}
                if thread_id
                else {}
            )

            # Execute the graph
            final_state = await self.graph.ainvoke(initial_state, config=config)

            # Return structured response
            return {
                "answer": final_state.get("final_response", "No response generated"),
                "tools_used": final_state.get("tools_used", []),
                "raw_data": final_state.get("tool_results", {}),
                "processing_metrics": final_state.get("processing_metrics", {}),
                "error": final_state.get("error_state"),
            }

        except Exception as e:
            logger.error(f"Error in query processing: {str(e)}")
            return {
                "answer": f"I encountered an error while processing your GitHub repository query: {str(e)}",
                "tools_used": ["error_handler"],
                "raw_data": {"error": str(e)},
                "error": {"message": str(e), "location": "main_query"},
            }

    async def stream_query(
        self,
        user_query: str,
        thread_id: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ):
        """Stream query processing with real-time updates"""
        try:
            # Handle followup queries by converting them to standalone queries
            if conversation_history and len(conversation_history) > 0:
                processed_query = await self._process_followup_query(
                    user_query, conversation_history
                )
                if processed_query != user_query:
                    logger.info(
                        f"Followup detected and converted: '{user_query}' -> '{processed_query}'"
                    )
                    user_query = processed_query

            # Create initial state
            initial_state = GitHubAgentState(
                messages=[HumanMessage(content=user_query)],
                query=user_query,
                org_name=self.org_name,
                repo_name=self.repo_name,
                github_token=self.github_token,
                query_analysis=None,
                decomposed_steps=None,
                current_step_index=None,
                step_results=None,
                tools_used=[],
                tool_results={},
                current_agent="query_analyzer",
                next_agent=None,
                context=None,
                progress_messages=[],
                error_state=None,
                retry_count=0,
                final_response=None,
                processing_metrics={"start_time": datetime.now().isoformat()},
                conversation_history=conversation_history,  # Add conversation history to state
            )

            # Create config with thread ID for memory
            config = (
                {"configurable": {"thread_id": thread_id or "default"}}
                if thread_id
                else {}
            )

            # Stream the execution
            async for event in self.graph.astream_events(
                initial_state, version="v2", config=config
            ):
                # Handle progress events
                # if (
                #     event["event"] == "on_custom_event"
                #     and event["name"] == "agent_progress"
                # ):
                #     data = event["data"]
                #     yield {
                #         "content": data["chunk"],
                #         "type": "progress",
                #         "done": False,
                #         "details": data.get("details", {}),
                #     }

                # Handle streaming content from LLMs
                if event["event"] == "on_chat_model_stream":
                    chunk = event["data"]["chunk"]
                    if chunk.content:
                        yield {
                            "content": chunk.content,
                            "type": "content",
                            "done": False,
                        }

            # Get final state and yield completion
            final_state = self.graph.get_state(config)
            yield {
                "content": "",
                "type": "content",
                "done": True,
                "final_data": {
                    "tools_used": final_state.values.get("tools_used", []),
                    "processing_metrics": final_state.values.get(
                        "processing_metrics", {}
                    ),
                    "raw_data": final_state.values.get("tool_results", {}),
                },
            }

        except Exception as e:
            logger.error(f"Error in stream processing: {str(e)}")
            yield {"content": f"Error: {str(e)}", "type": "error", "done": True}

    def get_conversation_history(self, thread_id: str) -> List[Dict[str, Any]]:
        """Get conversation history for a thread"""
        try:
            config = {"configurable": {"thread_id": thread_id}}
            state = self.graph.get_state(config)

            if state and state.values:
                messages = state.values.get("messages", [])
                return [
                    {
                        "role": (
                            "user" if isinstance(msg, HumanMessage) else "assistant"
                        ),
                        "content": msg.content,
                        "timestamp": datetime.now().isoformat(),  # You might want to store actual timestamps
                    }
                    for msg in messages
                ]
            return []

        except Exception as e:
            logger.error(f"Error getting conversation history: {str(e)}")
            return []

    async def reset_chat(self, thread_id: str) -> Dict[str, Any]:
        """Reset the chat state and clear LangGraph memory for the thread"""
        try:
            logger.info(f"Resetting GitHub chat state for thread: {thread_id}")

            # Create config with thread ID
            config = {"configurable": {"thread_id": thread_id}}

            # Create empty initial state to reset the memory
            empty_state = GitHubAgentState(
                messages=[],
                query="",
                org_name=self.org_name,
                repo_name=self.repo_name,
                github_token=self.github_token,
                conversation_history=None,
                query_analysis=None,
                decomposed_steps=None,
                current_step_index=None,
                step_results=None,
                tools_used=[],
                tool_results={},
                current_agent="query_analyzer",
                next_agent=None,
                context=None,
                progress_messages=[],
                error_state=None,
                retry_count=0,
                final_response=None,
                processing_metrics={"reset_time": datetime.now().isoformat()},
            )

            # Reset the graph state for this thread
            if self.graph:
                await self.graph.ainvoke(empty_state, config)
                logger.info(f"Graph state reset successfully for thread: {thread_id}")

            return {
                "status": "success",
                "message": f"GitHub chat state reset for {self.org_name}/{self.repo_name}",
                "thread_id": thread_id,
                "reset_time": datetime.now().isoformat(),
            }

        except Exception as e:
            error_msg = f"Error resetting GitHub chat state: {str(e)}"
            logger.error(error_msg)
            return {"status": "error", "message": error_msg, "thread_id": thread_id}


def create_github_agent_langgraph(
    org_name: str, repo_name: str, github_token: Optional[str] = None
) -> GitHubAgentLangGraph:
    """Factory function to create a GitHub LangGraph agent"""
    return GitHubAgentLangGraph(org_name, repo_name, github_token)
