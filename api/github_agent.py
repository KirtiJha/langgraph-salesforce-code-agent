# api/github_agent.py
import os
from typing import List, Dict, Any, Optional
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import AgentExecutor
from langchain.memory import ConversationBufferMemory
from datetime import datetime
import json
import logging
import re
from api.github_tools import GitHubTools
from src.core.llm import LLMProvider

logger = logging.getLogger(__name__)

class GitHubAgent:
    """GitHub repository analysis agent with LLM integration"""

    def __init__(
        self, org_name: str, repo_name: str, github_token: Optional[str] = None
    ):
        self.org_name = org_name
        self.repo_name = repo_name
        self.github_tools = GitHubTools(token=github_token)
        self.llm_provider = LLMProvider()
        self.agent = None
        self._initialize_agent()

    def _initialize_agent(self):
        """Initialize the structured chat agent with GitHub tools"""
        try:
            # Create tools for the agent
            self.tools = self._create_tools()

            # Get LLM from existing provider
            llm = self.llm_provider.llm

            # Create a simple system prompt
            system_prompt = """You are a GitHub repository analysis assistant. You have access to several GitHub analysis tools.

When you need information about a GitHub repository, use the appropriate tools to gather the information before responding.

Available tools: {tool_names}

For each user query:
1. First think about what information you need
2. Use the appropriate tools to gather that information
3. Provide a comprehensive answer based on the tool results

Be thorough in your analysis and use multiple tools when necessary to provide complete answers."""

            # Create the prompt template
            prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", system_prompt),
                    MessagesPlaceholder("chat_history", optional=True),
                    ("human", "{input}"),
                ]
            )

            # Finalize prompt with tool information
            prompt = prompt.partial(
                tool_names=", ".join([t.name for t in self.tools]),
            )

            # Set up memory
            memory = ConversationBufferMemory(return_messages=True)

            # Create the agent executor directly with tools
            self.agent = AgentExecutor.from_agent_and_tools(
                agent_type="structured-chat-zero-shot-react-description",
                llm=llm,
                tools=self.tools,
                memory=memory,
                verbose=True,
                handle_parsing_errors=True,
                max_iterations=5,
                early_stopping_method="generate",
            )

            logger.info(
                f"GitHub agent initialized for {self.org_name}/{self.repo_name}"
            )

        except Exception as e:
            logger.error(f"Error initializing GitHub agent: {str(e)}")
            raise

    def _create_tools(self) -> List:
        """Create tools for GitHub repository analysis using @tool decorator pattern"""

        # Create tool functions that capture the instance context
        @tool
        def get_repository_info() -> str:
            """Get comprehensive repository information including description, statistics, settings, and metadata.
            Use this to understand the repository structure and basic information."""
            return self.github_tools.get_repository_info(self.org_name, self.repo_name)

        @tool
        def search_code(query: str) -> str:
            """Search for specific code patterns, functions, classes, or files within the repository.

            Args:
                query: The search query (e.g., 'function name', 'class definition', 'API endpoint')
            """
            return self.github_tools.search_code(query, self.org_name, self.repo_name)

        @tool
        def get_recent_commits(branch: str = "") -> str:
            """Get recent commits from the repository.

            Args:
                branch: Optional branch name to filter commits
            """
            return self.github_tools.get_recent_commits(
                self.org_name, self.repo_name, 20, branch if branch else None
            )

        @tool
        def get_issues(state: str = "open") -> str:
            """Get issues from the repository.

            Args:
                state: Issue state - 'open', 'closed', or 'all'
            """
            return self.github_tools.get_issues(self.org_name, self.repo_name, state)

        @tool
        def get_pull_requests(state: str = "open") -> str:
            """Get pull requests from the repository.

            Args:
                state: PR state - 'open', 'closed', or 'all'
            """
            return self.github_tools.get_pull_requests(
                self.org_name, self.repo_name, state
            )

        @tool
        def get_file_content(file_path: str) -> str:
            """Get the content of a specific file from the repository.

            Args:
                file_path: The relative file path (e.g., 'src/main.py', 'README.md')
            """
            return self.github_tools.get_file_content(
                self.org_name, self.repo_name, file_path
            )

        @tool
        def get_contributors() -> str:
            """Get the top contributors of the repository with their contribution statistics."""
            return self.github_tools.get_contributors(self.org_name, self.repo_name)

        @tool
        def search_issues_and_prs(query: str) -> str:
            """Search for specific issues and pull requests in the repository.

            Args:
                query: The search query (e.g., 'bug fix', 'feature request', 'API change')
            """
            return self.github_tools.search_issues_and_prs(
                query, self.org_name, self.repo_name
            )

        @tool
        def get_branches() -> str:
            """Get all branches in the repository with their latest commit information."""
            return self.github_tools.get_branches(self.org_name, self.repo_name)

        @tool
        def get_commit_details(commit_sha: str) -> str:
            """Get detailed information about a specific commit including files changed, diff patches, and statistics.

            Args:
                commit_sha: The commit SHA to get details for
            """
            return self.github_tools.get_commit_details(
                self.org_name, self.repo_name, commit_sha
            )

        @tool
        def get_pull_request_files(pr_number: int) -> str:
            """Get detailed file changes and diffs for a specific pull request.

            Args:
                pr_number: The PR number to get file changes for
            """
            return self.github_tools.get_pull_request_files(
                self.org_name, self.repo_name, pr_number
            )

        @tool
        def compare_commits(base: str, head: str) -> str:
            """Compare two commits/branches and get the differences.

            Args:
                base: Base commit SHA or branch name
                head: Head commit SHA or branch name
            """
            return self.github_tools.compare_commits(
                self.org_name, self.repo_name, base, head
            )

        @tool
        def get_commit_details_full_patch(commit_sha: str) -> str:
            """Get detailed commit information with complete diff patches (no truncation).

            Args:
                commit_sha: The commit SHA to get full details for
            """
            return self.github_tools.get_commit_details_full_patch(
                self.org_name, self.repo_name, commit_sha
            )

        return [
            get_repository_info,
            search_code,
            get_recent_commits,
            get_issues,
            get_pull_requests,
            get_file_content,
            get_contributors,
            search_issues_and_prs,
            get_branches,
            get_commit_details,
            get_pull_request_files,
            compare_commits,
            get_commit_details_full_patch,
        ]

    async def query(self, user_query: str) -> Dict[str, Any]:
        """Process a user query about the GitHub repository using structured chat agent"""
        try:
            if not self.agent:
                raise RuntimeError("Agent not properly initialized")

            logger.info(f"Processing GitHub query: {user_query}")

            # Use the agent executor invoke method (like in the working example)
            try:
                result = self.agent.invoke({"input": user_query})
            except Exception as agent_error:
                logger.warning(f"Agent execution error: {str(agent_error)}")
                # Fallback: try to get basic repository info
                try:
                    repo_info = self.github_tools.get_repository_info(
                        self.org_name, self.repo_name
                    )
                    return {
                        "answer": f"I encountered an issue with detailed analysis, but here's basic repository information:\n\n{repo_info}",
                        "tools_used": ["get_repository_info"],
                        "raw_data": {"fallback": True, "error": str(agent_error)},
                    }
                except Exception:
                    return {
                        "answer": f"I'm unable to analyze this repository due to technical issues: {str(agent_error)}",
                        "tools_used": [],
                        "raw_data": {"error": str(agent_error)},
                    }

            # Extract the final output from agent result
            final_response = result.get("output", "No response generated")

            # Try to extract tool usage information from intermediate steps
            tool_executions = []
            intermediate_steps = result.get("intermediate_steps", [])

            for step in intermediate_steps:
                if len(step) >= 1 and hasattr(step[0], "tool"):
                    tool_name = step[0].tool
                    tool_executions.append(tool_name)
                elif len(step) >= 1 and hasattr(step[0], "log"):
                    # Parse tool usage from log if available
                    log = step[0].log
                    if '"action":' in log:
                        try:
                            import re

                            action_match = re.search(r'"action":\s*"([^"]+)"', log)
                            if action_match:
                                tool_executions.append(action_match.group(1))
                        except:
                            pass

            # Add repository context to the response
            repo_context = f"\n\n---\n*Analysis for {self.org_name}/{self.repo_name}*"
            if not final_response.endswith(repo_context):
                final_response += repo_context

            return {
                "answer": final_response,
                "tools_used": tool_executions,
                "raw_data": {
                    "tool_executions": len(tool_executions),
                    "repository": f"{self.org_name}/{self.repo_name}",
                    "query": user_query,
                },
            }

        except Exception as e:
            logger.error(f"Error processing GitHub query: {str(e)}")
            return {
                "answer": f"I encountered an error while analyzing the repository: {str(e)}",
                "tools_used": ["_Exception"],
                "raw_data": {"error": str(e)},
            }

    def get_repository_summary(self) -> Dict[str, Any]:
        """Get a quick summary of the repository for context"""
        try:
            repo_info = self.github_tools.get_repository_info(
                self.org_name, self.repo_name
            )
            recent_commits = self.github_tools.get_recent_commits(
                self.org_name, self.repo_name, 5
            )

            return {
                "repository_info": (
                    json.loads(repo_info) if repo_info.startswith("{") else repo_info
                ),
                "recent_activity": (
                    json.loads(recent_commits)
                    if recent_commits.startswith("[")
                    else recent_commits
                ),
                "full_name": f"{self.org_name}/{self.repo_name}",
            }
        except Exception as e:
            logger.error(f"Error getting repository summary: {str(e)}")
            return {"error": str(e), "full_name": f"{self.org_name}/{self.repo_name}"}


def create_github_agent(
    org_name: str, repo_name: str, github_token: Optional[str] = None
) -> GitHubAgent:
    """Factory function to create a GitHub agent"""
    return GitHubAgent(org_name, repo_name, github_token)
