# api/github_agent_simple.py
import os
from typing import List, Dict, Any, Optional
import json
import logging
import re
from api.github_tools import GitHubTools
from src.core.llm import LLMProvider

logger = logging.getLogger(__name__)


class GitHubAgent:
    """GitHub repository analysis agent with LLM integration for natural responses"""

    def __init__(
        self, org_name: str, repo_name: str, github_token: Optional[str] = None
    ):
        self.org_name = org_name
        self.repo_name = repo_name
        self.github_tools = GitHubTools(token=github_token)
        self.llm_provider = LLMProvider()
        self.llm = self.llm_provider.llm

    async def query(
        self,
        user_query: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Process a user query about the GitHub repository using direct tool calls and LLM for response generation"""
        try:
            logger.info(f"Processing GitHub query: {user_query}")

            # First, use LLM to understand the query and determine what information is needed
            # Include conversation history for context
            conversation_context = ""
            extracted_context = {}

            if conversation_history and len(conversation_history) > 0:
                conversation_context = "\n\n=== CONVERSATION HISTORY ===\n"
                # Take last 4 messages (2 user-assistant pairs) for context
                recent_history = (
                    conversation_history[-4:]
                    if len(conversation_history) > 4
                    else conversation_history
                )

                for i, exchange in enumerate(recent_history):
                    role = exchange.get("role", "")
                    content = exchange.get("content", "")
                    if role == "user":
                        conversation_context += f"Previous User Query: {content}\n"
                        # Extract key entities from previous queries
                        if "pr" in content.lower() or "pull request" in content.lower():
                            extracted_context["mentioned_prs"] = True
                        if "commit" in content.lower():
                            extracted_context["mentioned_commits"] = True
                    elif role == "assistant":
                        # Extract specific PR numbers, commit SHAs, etc. from previous responses
                        pr_numbers = re.findall(r"#(\d+)", content)
                        if pr_numbers:
                            extracted_context["pr_numbers"] = pr_numbers[
                                :3
                            ]  # Keep up to 3

                        commit_shas = re.findall(r"\b[a-f0-9]{7,40}\b", content)
                        if commit_shas:
                            extracted_context["commit_shas"] = commit_shas[
                                :2
                            ]  # Keep up to 2

                        # Include a condensed version of the response
                        lines = content.split("\n")
                        # Get first meaningful line (skip empty lines)
                        first_line = next(
                            (line.strip() for line in lines if line.strip()), ""
                        )
                        conversation_context += (
                            f"Previous Assistant Response: {first_line[:150]}...\n"
                        )

                conversation_context += "\n=== END HISTORY ===\n"

                # Add extracted context information
                if extracted_context:
                    conversation_context += (
                        f"EXTRACTED CONTEXT: {json.dumps(extracted_context)}\n"
                    )

                # Add explicit follow-up detection hints
                followup_indicators = [
                    "this",
                    "that",
                    "it",
                    "the above",
                    "previous",
                    "1st",
                    "first",
                    "last one",
                    "in this list",
                    "2nd",
                    "second",
                    "3rd",
                    "third",
                ]
                is_likely_followup = any(
                    indicator in user_query.lower() for indicator in followup_indicators
                )
                if is_likely_followup:
                    conversation_context += "⚠️ IMPORTANT: This query contains follow-up indicators and likely references information from the previous conversation. Pay special attention to words like 'this', '1st', 'first', etc.\n"

            query_analysis_prompt = f"""
Analyze this user query about a GitHub repository and determine what information is needed:

{conversation_context}Current Query: "{user_query}"

Available tools:
- get_pull_requests: Get PR information
- get_issues: Get issue information  
- get_recent_commits: Get commit history
- search_code: Search for code/files
- get_repository_info: Get basic repo information
- get_commit_details: Get details about specific commits
- get_pull_request_files: Get detailed file changes for a specific PR
- compare_commits: Compare two commits/branches
- get_commit_details_full_patch: Get full commit diff patches

CRITICAL FOLLOW-UP DETECTION RULES:
1. If the query contains words like "this", "that", "it", "1st", "first", "second", "2nd", "3rd", "third", "in this list", "the above", "previous" AND there is conversation history, it's DEFINITELY a follow-up question.
2. If the query refers to ordinal positions ("1st PR", "first commit", "second issue") it's referencing items from a previous list.
3. If the query uses pronouns without clear antecedents in the current query, it's referencing previous context.

EXAMPLES OF FOLLOW-UP QUERIES:
- "what are the files changed in the 1st PR in this list" → FOLLOW-UP (references "1st PR" from a previous list)
- "tell me more about this issue" → FOLLOW-UP (uses "this")
- "what commits are in it" → FOLLOW-UP (uses "it")
- "show me the files in the first one" → FOLLOW-UP (uses "first one")

For follow-up questions, you MUST set "is_followup": true and provide context about what's being referenced.

Respond with a JSON object indicating which tools should be used and what specific information to look for:
{{
    "tools_needed": ["tool1", "tool2"],
    "search_terms": "any specific terms to search for",
    "intent": "what the user wants to know",
    "is_followup": true/false,
    "context_from_history": "relevant context from previous conversation if this is a followup",
    "referenced_item": "if this is a followup, what item from history is being referenced (e.g., 'PR #123', 'latest commit', etc.)"
}}
"""

            try:
                analysis_response = self.llm.invoke(query_analysis_prompt)
                logger.info(f"LLM analysis: {analysis_response.content}")

                # Try to parse the analysis, fall back to keyword detection if it fails
                try:
                    analysis = json.loads(analysis_response.content)
                    tools_needed = analysis.get("tools_needed", [])
                    search_terms = analysis.get("search_terms", "")
                    intent = analysis.get("intent", "")
                    is_followup = analysis.get("is_followup", False)
                    referenced_item = analysis.get("referenced_item", "")

                    logger.info(
                        f"Parsed analysis: tools={tools_needed}, is_followup={is_followup}, referenced_item={referenced_item}"
                    )

                    # Enhanced follow-up detection - override LLM if we have strong indicators
                    followup_indicators = [
                        "this",
                        "that",
                        "it",
                        "1st",
                        "first",
                        "second",
                        "2nd",
                        "third",
                        "3rd",
                        "in this list",
                        "the above",
                        "previous",
                    ]
                    has_followup_indicator = any(
                        indicator in user_query.lower()
                        for indicator in followup_indicators
                    )

                    if (
                        not is_followup
                        and has_followup_indicator
                        and conversation_history
                    ):
                        # Force follow-up detection if we have strong indicators
                        is_followup = True
                        logger.info(
                            f"Override: Detected follow-up question with indicator in '{user_query}'"
                        )

                    # If this is a follow-up question, try to extract specific information from history
                    if is_followup and conversation_history:
                        logger.info(
                            f"Processing follow-up question, conversation history length: {len(conversation_history)}"
                        )
                        # Look for specific PR numbers, commit SHAs, etc. in the conversation history
                        for exchange in reversed(
                            conversation_history[-4:]
                        ):  # Check last 4 exchanges
                            if exchange.get("role") == "assistant":
                                content = exchange.get("content", "")
                                # Extract PR numbers
                                pr_matches = re.findall(r"#(\d+)", content)
                                if pr_matches and (
                                    "pr" in user_query.lower()
                                    or "pull request" in user_query.lower()
                                    or "1st" in user_query.lower()
                                    or "first" in user_query.lower()
                                ):
                                    search_terms = f"PR #{pr_matches[0]}"
                                    referenced_item = f"PR #{pr_matches[0]}"
                                    # Ensure we get PR details and file changes
                                    if "get_pull_requests" not in tools_needed:
                                        tools_needed.append("get_pull_requests")
                                    logger.info(
                                        f"Found PR reference in history: {referenced_item}"
                                    )
                                    break
                                # Extract commit SHAs
                                commit_matches = re.findall(
                                    r"\b[a-f0-9]{7,40}\b", content
                                )
                                if commit_matches and "commit" in user_query.lower():
                                    search_terms = commit_matches[0]
                                    referenced_item = f"commit {commit_matches[0][:7]}"
                                    logger.info(
                                        f"Found commit reference in history: {referenced_item}"
                                    )
                                    break
                except:
                    # Fallback to keyword-based detection
                    tools_needed = self._detect_tools_needed(user_query)
                    search_terms = ""
                    intent = "Analyze repository information"
                    is_followup = False
                    # Check for follow-up indicators in fallback
                    followup_indicators = [
                        "this",
                        "that",
                        "it",
                        "1st",
                        "first",
                        "second",
                        "2nd",
                        "third",
                        "3rd",
                        "in this list",
                        "the above",
                        "previous",
                    ]
                    if conversation_history and any(
                        indicator in user_query.lower()
                        for indicator in followup_indicators
                    ):
                        is_followup = True
                        logger.info(
                            f"Fallback detected follow-up question: '{user_query}'"
                        )
            except Exception as e:
                logger.warning(f"LLM analysis failed, using fallback: {e}")
                tools_needed = self._detect_tools_needed(user_query)
                search_terms = ""
                intent = "Analyze repository information"

            # Execute the identified tools and collect data
            tools_used = []
            collected_data = {}

            # Execute tools based on analysis
            for tool in tools_needed:
                try:
                    if tool == "get_pull_requests":
                        pr_data = self.github_tools.get_pull_requests(
                            self.org_name, self.repo_name, "all", 5
                        )
                        collected_data["pull_requests"] = pr_data
                        tools_used.append("get_pull_requests")

                        # If query is about files changed, get commit details for latest PR
                        if (
                            "files" in user_query.lower()
                            or "changed" in user_query.lower()
                        ):
                            try:
                                prs = json.loads(pr_data)
                                if prs:
                                    # If this is a follow-up question about "1st PR", "first PR", etc., use the first PR from the list
                                    target_pr = prs[0]  # Default to most recent

                                    # Enhanced logic for follow-up questions
                                    if conversation_history and is_followup:
                                        # Check for ordinal indicators like "1st", "first", "second", etc.
                                        ordinal_match = re.search(
                                            r"\b(1st|first|2nd|second|3rd|third|last|latest)\b",
                                            user_query.lower(),
                                        )
                                        if ordinal_match:
                                            ordinal = ordinal_match.group(1)
                                            if ordinal in ["1st", "first"]:
                                                target_pr = (
                                                    prs[0] if len(prs) > 0 else None
                                                )
                                            elif ordinal in ["2nd", "second"]:
                                                target_pr = (
                                                    prs[1] if len(prs) > 1 else None
                                                )
                                            elif ordinal in ["3rd", "third"]:
                                                target_pr = (
                                                    prs[2] if len(prs) > 2 else None
                                                )
                                            elif ordinal in ["last", "latest"]:
                                                target_pr = prs[
                                                    0
                                                ]  # Most recent is first

                                        # Also look for specific PR numbers mentioned in recent conversation
                                        else:
                                            for exchange in reversed(
                                                conversation_history[-4:]
                                            ):
                                                if exchange.get("role") == "assistant":
                                                    content = exchange.get(
                                                        "content", ""
                                                    )
                                                    pr_matches = re.findall(
                                                        r"#(\d+)", content
                                                    )
                                                    if pr_matches:
                                                        pr_number = int(pr_matches[0])
                                                        # Find the matching PR in our current results
                                                        for pr in prs:
                                                            if (
                                                                pr.get("number")
                                                                == pr_number
                                                            ):
                                                                target_pr = pr
                                                                break
                                                        break

                                    # Get commit details for the target PR
                                    if target_pr and target_pr.get(
                                        "branch_info", {}
                                    ).get("head", {}).get("sha"):
                                        commit_sha = target_pr["branch_info"]["head"][
                                            "sha"
                                        ]
                                        commit_details = (
                                            self.github_tools.get_commit_details(
                                                self.org_name,
                                                self.repo_name,
                                                commit_sha,
                                            )
                                        )
                                        collected_data["commit_details"] = (
                                            commit_details
                                        )
                                        collected_data["target_pr"] = (
                                            target_pr  # Include the specific PR being analyzed
                                        )
                                        tools_used.append("get_commit_details")
                                        logger.info(
                                            f"Got commit details for PR #{target_pr.get('number', 'unknown')}"
                                        )
                            except Exception as e:
                                logger.warning(f"Failed to get commit details: {e}")

                    elif tool == "get_issues":
                        issues_data = self.github_tools.get_issues(
                            self.org_name, self.repo_name, "open", 5
                        )
                        collected_data["issues"] = issues_data
                        tools_used.append("get_issues")

                    elif tool == "get_recent_commits":
                        commits_data = self.github_tools.get_recent_commits(
                            self.org_name, self.repo_name, 5
                        )
                        collected_data["commits"] = commits_data
                        tools_used.append("get_recent_commits")

                    elif tool == "search_code":
                        search_query = search_terms if search_terms else user_query
                        search_data = self.github_tools.search_code(
                            search_query, self.org_name, self.repo_name, 5
                        )
                        collected_data["code_search"] = search_data
                        tools_used.append("search_code")

                    elif tool == "get_repository_info":
                        repo_data = self.github_tools.get_repository_info(
                            self.org_name, self.repo_name
                        )
                        collected_data["repository_info"] = repo_data
                        tools_used.append("get_repository_info")

                    elif tool == "get_pull_request_files":
                        # Need to extract PR number from context or search terms
                        pr_number = self._extract_pr_number(
                            user_query, search_terms, collected_data
                        )
                        if pr_number:
                            pr_files_data = self.github_tools.get_pull_request_files(
                                self.org_name, self.repo_name, pr_number
                            )
                            collected_data["pr_files"] = pr_files_data
                            tools_used.append("get_pull_request_files")
                        else:
                            logger.warning(
                                "Could not extract PR number for get_pull_request_files"
                            )

                    elif tool == "compare_commits":
                        # Extract base and head from query or use default (main vs latest commit)
                        base, head = self._extract_commit_refs(user_query, search_terms)
                        compare_data = self.github_tools.compare_commits(
                            self.org_name, self.repo_name, base, head
                        )
                        collected_data["commit_comparison"] = compare_data
                        tools_used.append("compare_commits")

                    elif tool == "get_commit_details_full_patch":
                        # Extract commit SHA from query or context
                        commit_sha = self._extract_commit_sha(
                            user_query, search_terms, extracted_context
                        )
                        if commit_sha:
                            full_commit_data = (
                                self.github_tools.get_commit_details_full_patch(
                                    self.org_name, self.repo_name, commit_sha
                                )
                            )
                            collected_data["full_commit_details"] = full_commit_data
                            tools_used.append("get_commit_details_full_patch")
                        else:
                            logger.warning(
                                "Could not extract commit SHA for get_commit_details_full_patch"
                            )

                except Exception as e:
                    logger.error(f"Error executing tool {tool}: {e}")

            # If no tools were executed, get basic repository info
            if not tools_used:
                try:
                    repo_data = self.github_tools.get_repository_info(
                        self.org_name, self.repo_name
                    )
                    collected_data["repository_info"] = repo_data
                    tools_used.append("get_repository_info")
                except Exception as e:
                    logger.error(f"Error getting repository info: {e}")

            # Use LLM to generate a natural response based on collected data
            response_prompt = f"""
You are a GitHub repository analysis assistant. Based on the user's query and the collected data, provide a helpful and comprehensive response.

{conversation_context}Current User Query: "{user_query}"
Repository: {self.org_name}/{self.repo_name}

Collected Data:
{json.dumps(collected_data, indent=2)}

Please provide a clear, helpful response that directly answers the user's question. Consider the conversation history when crafting your response - if this is a follow-up question, refer to previous context appropriately. Format the response nicely with markdown formatting where appropriate. If specific data like file names, PR numbers, or commit SHAs are available, include them in your response.
"""

            try:
                final_response = self.llm.invoke(response_prompt)
                answer = final_response.content

                # Add repository context
                repo_context = (
                    f"\n\n---\n*Analysis for {self.org_name}/{self.repo_name}*"
                )
                answer += repo_context

            except Exception as e:
                logger.error(f"LLM response generation failed: {e}")
                # Fallback to structured response
                answer = self._generate_fallback_response(user_query, collected_data)
                answer += f"\n\n---\n*Analysis for {self.org_name}/{self.repo_name}*"

            return {
                "answer": answer,
                "tools_used": tools_used,
                "raw_data": {
                    "tool_executions": len(tools_used),
                    "repository": f"{self.org_name}/{self.repo_name}",
                    "query": user_query,
                    "collected_data_keys": list(collected_data.keys()),
                },
            }

        except Exception as e:
            logger.error(f"Error processing GitHub query: {str(e)}")
            return {
                "answer": f"I encountered an error while analyzing the repository: {str(e)}",
                "tools_used": ["_Exception"],
                "raw_data": {"error": str(e)},
            }

    def _detect_tools_needed(self, query: str) -> List[str]:
        """Fallback method to detect needed tools based on keywords"""
        query_lower = query.lower()
        tools = []

        if any(
            keyword in query_lower
            for keyword in ["pr", "pull request", "merge", "files changed"]
        ):
            tools.append("get_pull_requests")
        if any(keyword in query_lower for keyword in ["issue", "bug", "problem"]):
            tools.append("get_issues")
        if any(keyword in query_lower for keyword in ["commit", "history", "changes"]):
            tools.append("get_recent_commits")
        if any(keyword in query_lower for keyword in ["file", "code", "search"]):
            tools.append("search_code")
        if any(
            keyword in query_lower
            for keyword in ["info", "about", "description", "stats"]
        ):
            tools.append("get_repository_info")

        # If no specific tools detected, get repository info
        if not tools:
            tools.append("get_repository_info")

        return tools

    def _generate_fallback_response(self, query: str, data: Dict[str, Any]) -> str:
        """Generate a fallback response when LLM fails"""
        response_parts = []

        if "pull_requests" in data:
            try:
                prs = json.loads(data["pull_requests"])
                if prs:
                    response_parts.append(
                        f"**Latest Pull Request:** #{prs[0]['number']} - {prs[0]['title']}"
                    )
                    response_parts.append(f"**Status:** {prs[0]['state']}")
            except:
                response_parts.append("Pull request information retrieved")

        if "commit_details" in data:
            try:
                commit_data = json.loads(data["commit_details"])
                if commit_data.get("files"):
                    response_parts.append(
                        f"\n**Files Changed ({len(commit_data['files'])}):**"
                    )
                    for file in commit_data["files"][:10]:
                        response_parts.append(f"  • {file['filename']}")
            except:
                response_parts.append("Commit details retrieved")

        if "repository_info" in data:
            try:
                repo_info = json.loads(data["repository_info"])
                response_parts.append(
                    f"**Repository:** {repo_info['basic_info']['full_name']}"
                )
                response_parts.append(
                    f"**Description:** {repo_info['basic_info']['description']}"
                )
            except:
                response_parts.append("Repository information retrieved")

        return (
            "\n\n".join(response_parts)
            if response_parts
            else "Information retrieved successfully."
        )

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
