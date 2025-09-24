# api/github_tools.py
import os
import requests
import json
import base64
from typing import Optional, Dict, Any, List
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class GitHubTools:
    """GitHub API tools for repository analysis and interaction"""

    def __init__(self, token: Optional[str] = None):
        # Use environment variable for GitHub API URL, defaulting to IBM's internal GitHub
        self.base_url = os.getenv("GITHUB_API_URL", "https://api.github.ibm.com")
        self.headers = {
            "Accept": "application/vnd.github.v3+json",
            "User-Agent": "ISC-Code-Connect-Agent",
        }
        if token:
            # Use Bearer authentication to match frontend implementation
            self.headers["Authorization"] = f"Bearer {token}"

    def get_repository_info(self, org_name: str, repo_name: str) -> str:
        """Get comprehensive repository information"""
        try:
            url = f"{self.base_url}/repos/{org_name}/{repo_name}"
            response = requests.get(url, headers=self.headers)
            response.raise_for_status()
            data = response.json()

            # Format repository information for better readability
            repo_info = {
                "basic_info": {
                    "name": data.get("name"),
                    "full_name": data.get("full_name"),
                    "description": data.get("description"),
                    "private": data.get("private"),
                    "language": data.get("language"),
                    "default_branch": data.get("default_branch"),
                },
                "statistics": {
                    "stars": data.get("stargazers_count"),
                    "forks": data.get("forks_count"),
                    "open_issues": data.get("open_issues_count"),
                    "watchers": data.get("watchers_count"),
                    "size_kb": data.get("size"),
                },
                "timestamps": {
                    "created_at": data.get("created_at"),
                    "updated_at": data.get("updated_at"),
                    "pushed_at": data.get("pushed_at"),
                },
                "settings": {
                    "has_issues": data.get("has_issues"),
                    "has_projects": data.get("has_projects"),
                    "has_wiki": data.get("has_wiki"),
                    "has_pages": data.get("has_pages"),
                    "archived": data.get("archived"),
                    "disabled": data.get("disabled"),
                },
                "topics": data.get("topics", []),
                "clone_url": data.get("clone_url"),
                "homepage": data.get("homepage"),
            }

            return json.dumps(repo_info, indent=2)
        except Exception as e:
            logger.error(f"Error fetching repository info: {str(e)}")
            return f"Error fetching repository info: {str(e)}"

    def search_code(
        self, query: str, org_name: str, repo_name: str, limit: int = 10
    ) -> str:
        """Search for code within a repository with enhanced filtering"""
        try:
            search_query = f"{query} repo:{org_name}/{repo_name}"
            url = f"{self.base_url}/search/code"
            params = {"q": search_query, "per_page": min(limit, 30)}
            response = requests.get(url, headers=self.headers, params=params)
            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get("items", [])[:limit]:
                # Get file extension for context
                file_path = item.get("path", "")
                file_extension = (
                    file_path.split(".")[-1] if "." in file_path else "unknown"
                )

                results.append(
                    {
                        "name": item.get("name"),
                        "path": item.get("path"),
                        "sha": item.get("sha"),
                        "url": item.get("html_url"),
                        "score": item.get("score"),
                        "file_type": file_extension,
                        "repository": item.get("repository", {}).get("full_name"),
                    }
                )

            return json.dumps(
                {
                    "total_count": data.get("total_count"),
                    "incomplete_results": data.get("incomplete_results"),
                    "results": results,
                },
                indent=2,
            )
        except Exception as e:
            logger.error(f"Error searching code: {str(e)}")
            return f"Error searching code: {str(e)}"

    def get_recent_commits(
        self, org_name: str, repo_name: str, limit: int = 20, branch: str = None
    ) -> str:
        """Get recent commits with enhanced information"""
        try:
            url = f"{self.base_url}/repos/{org_name}/{repo_name}/commits"
            params = {"per_page": min(limit, 100)}
            if branch:
                params["sha"] = branch

            response = requests.get(url, headers=self.headers, params=params)
            response.raise_for_status()
            data = response.json()

            commits = []
            for commit in data[:limit]:
                commit_data = commit.get("commit", {})
                author_info = commit_data.get("author", {})
                committer_info = commit_data.get("committer", {})

                commits.append(
                    {
                        "sha": commit.get("sha"),
                        "short_sha": commit.get("sha")[:7],
                        "message": {
                            "headline": commit_data.get("message", "").split("\n")[0],
                            "body": "\n".join(
                                commit_data.get("message", "").split("\n")[1:]
                            ).strip(),
                        },
                        "author": {
                            "name": author_info.get("name"),
                            "email": author_info.get("email"),
                            "date": author_info.get("date"),
                        },
                        "committer": {
                            "name": committer_info.get("name"),
                            "email": committer_info.get("email"),
                            "date": committer_info.get("date"),
                        },
                        "stats": {
                            "additions": commit.get("stats", {}).get("additions", 0),
                            "deletions": commit.get("stats", {}).get("deletions", 0),
                            "total": commit.get("stats", {}).get("total", 0),
                        },
                        "url": commit.get("html_url"),
                        "api_url": commit.get("url"),
                    }
                )

            return json.dumps(commits, indent=2)
        except Exception as e:
            logger.error(f"Error fetching commits: {str(e)}")
            return f"Error fetching commits: {str(e)}"

    def get_issues(
        self, org_name: str, repo_name: str, state: str = "open", limit: int = 20
    ) -> str:
        """Get issues with enhanced filtering and information"""
        try:
            url = f"{self.base_url}/repos/{org_name}/{repo_name}/issues"
            params = {
                "state": state,
                "per_page": min(limit, 100),
                "sort": "updated",
                "direction": "desc",
            }
            response = requests.get(url, headers=self.headers, params=params)
            response.raise_for_status()
            data = response.json()

            issues = []
            for issue in data[:limit]:
                # Skip pull requests (they appear in issues endpoint)
                if issue.get("pull_request"):
                    continue

                issues.append(
                    {
                        "number": issue.get("number"),
                        "title": issue.get("title"),
                        "body": (
                            issue.get("body", "")[:500] + "..."
                            if len(issue.get("body", "")) > 500
                            else issue.get("body", "")
                        ),
                        "state": issue.get("state"),
                        "created_at": issue.get("created_at"),
                        "updated_at": issue.get("updated_at"),
                        "closed_at": issue.get("closed_at"),
                        "author": {
                            "login": issue.get("user", {}).get("login"),
                            "avatar_url": issue.get("user", {}).get("avatar_url"),
                        },
                        "assignees": [
                            {"login": assignee.get("login")}
                            for assignee in issue.get("assignees", [])
                        ],
                        "labels": [
                            {"name": label.get("name"), "color": label.get("color")}
                            for label in issue.get("labels", [])
                        ],
                        "milestone": (
                            issue.get("milestone", {}).get("title")
                            if issue.get("milestone")
                            else None
                        ),
                        "comments_count": issue.get("comments"),
                        "url": issue.get("html_url"),
                    }
                )

            return json.dumps(issues, indent=2)
        except Exception as e:
            logger.error(f"Error fetching issues: {str(e)}")
            return f"Error fetching issues: {str(e)}"

    def get_pull_requests(
        self, org_name: str, repo_name: str, state: str = "open", limit: int = 20
    ) -> str:
        """Get pull requests with comprehensive information"""
        try:
            url = f"{self.base_url}/repos/{org_name}/{repo_name}/pulls"
            params = {
                "state": state,
                "per_page": min(limit, 100),
                "sort": "updated",
                "direction": "desc",
            }
            response = requests.get(url, headers=self.headers)
            response.raise_for_status()
            data = response.json()

            prs = []
            # Handle case where data might be None or empty
            if not data:
                return json.dumps([], indent=2)

            for pr in data[:limit]:
                prs.append(
                    {
                        "number": pr.get("number"),
                        "title": pr.get("title"),
                        "body": (
                            pr.get("body", "")[:500] + "..."
                            if pr.get("body") and len(pr.get("body", "")) > 500
                            else pr.get("body", "")
                        ),
                        "state": pr.get("state"),
                        "created_at": pr.get("created_at"),
                        "updated_at": pr.get("updated_at"),
                        "closed_at": pr.get("closed_at"),
                        "merged_at": pr.get("merged_at"),
                        "author": {
                            "login": pr.get("user", {}).get("login"),
                            "avatar_url": pr.get("user", {}).get("avatar_url"),
                        },
                        "assignees": [
                            {"login": assignee.get("login")}
                            for assignee in pr.get("assignees", [])
                        ],
                        "reviewers": [
                            {"login": reviewer.get("login")}
                            for reviewer in pr.get("requested_reviewers", [])
                        ],
                        "labels": [
                            {"name": label.get("name"), "color": label.get("color")}
                            for label in pr.get("labels", [])
                        ],
                        "branch_info": {
                            "base": {
                                "ref": pr.get("base", {}).get("ref"),
                                "sha": pr.get("base", {}).get("sha"),
                                "repo": pr.get("base", {})
                                .get("repo", {})
                                .get("full_name"),
                            },
                            "head": {
                                "ref": pr.get("head", {}).get("ref"),
                                "sha": pr.get("head", {}).get("sha"),
                                "repo": pr.get("head", {})
                                .get("repo", {})
                                .get("full_name"),
                            },
                        },
                        "stats": {
                            "additions": pr.get("additions", 0),
                            "deletions": pr.get("deletions", 0),
                            "changed_files": pr.get("changed_files", 0),
                            "commits": pr.get("commits", 0),
                            "comments": pr.get("comments", 0),
                            "review_comments": pr.get("review_comments", 0),
                        },
                        "mergeable": pr.get("mergeable"),
                        "merged": pr.get("merged"),
                        "draft": pr.get("draft"),
                        "url": pr.get("html_url"),
                    }
                )

            return json.dumps(prs, indent=2)
        except Exception as e:
            logger.error(f"Error fetching pull requests: {str(e)}")
            return f"Error fetching pull requests: {str(e)}"

    def get_file_content(
        self, org_name: str, repo_name: str, file_path: str, ref: str = None
    ) -> str:
        """Get content of a specific file with syntax awareness"""
        try:
            url = f"{self.base_url}/repos/{org_name}/{repo_name}/contents/{file_path}"
            params = {}
            if ref:
                params["ref"] = ref

            response = requests.get(url, headers=self.headers, params=params)
            response.raise_for_status()
            data = response.json()

            if data.get("type") == "file":
                content = base64.b64decode(data.get("content", "")).decode("utf-8")

                # Determine if we should truncate
                max_content_length = 2000
                is_truncated = len(content) > max_content_length
                display_content = (
                    content[:max_content_length] + "\n\n... [Content truncated]"
                    if is_truncated
                    else content
                )

                file_info = {
                    "name": data.get("name"),
                    "path": data.get("path"),
                    "sha": data.get("sha"),
                    "size": data.get("size"),
                    "encoding": data.get("encoding"),
                    "content": display_content,
                    "is_truncated": is_truncated,
                    "original_size": len(content),
                    "download_url": data.get("download_url"),
                    "url": data.get("html_url"),
                }

                return json.dumps(file_info, indent=2)
            else:
                return f"Path {file_path} is not a file, it's a {data.get('type')}"

        except Exception as e:
            logger.error(f"Error fetching file content: {str(e)}")
            return f"Error fetching file content: {str(e)}"

    def get_contributors(self, org_name: str, repo_name: str, limit: int = 20) -> str:
        """Get repository contributors with contribution statistics"""
        try:
            url = f"{self.base_url}/repos/{org_name}/{repo_name}/contributors"
            params = {"per_page": min(limit, 100)}
            response = requests.get(url, headers=self.headers, params=params)
            response.raise_for_status()
            data = response.json()

            contributors = []
            for contributor in data[:limit]:
                contributors.append(
                    {
                        "login": contributor.get("login"),
                        "contributions": contributor.get("contributions"),
                        "avatar_url": contributor.get("avatar_url"),
                        "profile_url": contributor.get("html_url"),
                        "type": contributor.get("type"),
                    }
                )

            return json.dumps(contributors, indent=2)
        except Exception as e:
            logger.error(f"Error fetching contributors: {str(e)}")
            return f"Error fetching contributors: {str(e)}"

    def search_issues_and_prs(
        self, query: str, org_name: str, repo_name: str, issue_type: str = "both"
    ) -> str:
        """Search for issues and/or pull requests with advanced filtering"""
        try:
            if issue_type == "issues":
                search_query = f"{query} repo:{org_name}/{repo_name} is:issue"
            elif issue_type == "prs":
                search_query = f"{query} repo:{org_name}/{repo_name} is:pr"
            else:  # both
                search_query = f"{query} repo:{org_name}/{repo_name}"

            url = f"{self.base_url}/search/issues"
            params = {"q": search_query, "per_page": 20, "sort": "updated"}
            response = requests.get(url, headers=self.headers, params=params)
            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get("items", [])[:15]:
                is_pr = bool(item.get("pull_request"))

                results.append(
                    {
                        "number": item.get("number"),
                        "title": item.get("title"),
                        "body": (
                            item.get("body", "")[:300] + "..."
                            if len(item.get("body", "")) > 300
                            else item.get("body", "")
                        ),
                        "state": item.get("state"),
                        "type": "pull_request" if is_pr else "issue",
                        "created_at": item.get("created_at"),
                        "updated_at": item.get("updated_at"),
                        "closed_at": item.get("closed_at"),
                        "author": {
                            "login": item.get("user", {}).get("login"),
                        },
                        "labels": [
                            label.get("name") for label in item.get("labels", [])
                        ],
                        "comments_count": item.get("comments"),
                        "score": item.get("score"),
                        "url": item.get("html_url"),
                    }
                )

            return json.dumps(
                {
                    "total_count": data.get("total_count"),
                    "incomplete_results": data.get("incomplete_results"),
                    "results": results,
                },
                indent=2,
            )
        except Exception as e:
            logger.error(f"Error searching issues/PRs: {str(e)}")
            return f"Error searching issues/PRs: {str(e)}"

    def get_branches(self, org_name: str, repo_name: str, limit: int = 10) -> str:
        """Get repository branches"""
        try:
            url = f"{self.base_url}/repos/{org_name}/{repo_name}/branches"
            params = {"per_page": min(limit, 100)}
            response = requests.get(url, headers=self.headers, params=params)
            response.raise_for_status()
            data = response.json()

            branches = []
            for branch in data[:limit]:
                branches.append(
                    {
                        "name": branch.get("name"),
                        "commit": {
                            "sha": branch.get("commit", {}).get("sha"),
                            "url": branch.get("commit", {}).get("url"),
                        },
                        "protected": branch.get("protected"),
                    }
                )

            return json.dumps(branches, indent=2)
        except Exception as e:
            logger.error(f"Error fetching branches: {str(e)}")
            return f"Error fetching branches: {str(e)}"

    def get_commit_details(self, org_name: str, repo_name: str, commit_sha: str) -> str:
        """Get detailed information about a specific commit"""
        try:
            url = f"{self.base_url}/repos/{org_name}/{repo_name}/commits/{commit_sha}"
            response = requests.get(url, headers=self.headers)
            response.raise_for_status()
            data = response.json()

            commit_info = {
                "sha": data.get("sha"),
                "message": data.get("commit", {}).get("message"),
                "author": data.get("commit", {}).get("author"),
                "committer": data.get("commit", {}).get("committer"),
                "stats": data.get("stats"),
                "files": [
                    {
                        "filename": file.get("filename"),
                        "status": file.get("status"),
                        "additions": file.get("additions"),
                        "deletions": file.get("deletions"),
                        "changes": file.get("changes"),
                        "patch": (
                            file.get("patch", "")[:500] + "..."
                            if len(file.get("patch", "")) > 500
                            else file.get("patch", "")
                        ),
                    }
                    for file in data.get("files", [])
                ],
                "url": data.get("html_url"),
            }

            return json.dumps(commit_info, indent=2)
        except Exception as e:
            logger.error(f"Error fetching commit details: {str(e)}")
            return f"Error fetching commit details: {str(e)}"

    def get_pull_request_files(
        self, org_name: str, repo_name: str, pr_number: int
    ) -> str:
        """Get detailed file changes for a specific pull request"""
        try:
            url = (
                f"{self.base_url}/repos/{org_name}/{repo_name}/pulls/{pr_number}/files"
            )
            response = requests.get(url, headers=self.headers)
            response.raise_for_status()
            data = response.json()

            files_info = []
            for file in data:
                files_info.append(
                    {
                        "filename": file.get("filename"),
                        "status": file.get(
                            "status"
                        ),  # "added", "modified", "removed", "renamed"
                        "additions": file.get("additions", 0),
                        "deletions": file.get("deletions", 0),
                        "changes": file.get("changes", 0),
                        "blob_url": file.get("blob_url"),
                        "patch": file.get("patch", ""),  # Full diff patch
                        "previous_filename": file.get(
                            "previous_filename"
                        ),  # For renames
                    }
                )

            return json.dumps(
                {
                    "pr_number": pr_number,
                    "total_files": len(files_info),
                    "files": files_info,
                },
                indent=2,
            )
        except Exception as e:
            logger.error(f"Error fetching PR files: {str(e)}")
            return f"Error fetching PR files: {str(e)}"

    def compare_commits(
        self, org_name: str, repo_name: str, base: str, head: str
    ) -> str:
        """Compare two commits/branches and get the diff"""
        try:
            url = (
                f"{self.base_url}/repos/{org_name}/{repo_name}/compare/{base}...{head}"
            )
            response = requests.get(url, headers=self.headers)
            response.raise_for_status()
            data = response.json()

            comparison_info = {
                "base_commit": {
                    "sha": data.get("base_commit", {}).get("sha"),
                    "message": data.get("base_commit", {})
                    .get("commit", {})
                    .get("message"),
                },
                "merge_base_commit": {
                    "sha": data.get("merge_base_commit", {}).get("sha"),
                },
                "status": data.get(
                    "status"
                ),  # "identical", "ahead", "behind", "diverged"
                "ahead_by": data.get("ahead_by", 0),
                "behind_by": data.get("behind_by", 0),
                "total_commits": data.get("total_commits", 0),
                "files": [
                    {
                        "filename": file.get("filename"),
                        "status": file.get("status"),
                        "additions": file.get("additions", 0),
                        "deletions": file.get("deletions", 0),
                        "changes": file.get("changes", 0),
                        "patch": (
                            file.get("patch", "")[:1000] + "..."
                            if len(file.get("patch", "")) > 1000
                            else file.get("patch", "")
                        ),
                    }
                    for file in data.get("files", [])
                ],
                "commits": [
                    {
                        "sha": commit.get("sha"),
                        "message": commit.get("commit", {})
                        .get("message", "")
                        .split("\n")[0],
                        "author": commit.get("commit", {}).get("author", {}),
                        "date": commit.get("commit", {}).get("author", {}).get("date"),
                    }
                    for commit in data.get("commits", [])
                ],
            }

            return json.dumps(comparison_info, indent=2)
        except Exception as e:
            logger.error(f"Error comparing commits: {str(e)}")
            return f"Error comparing commits: {str(e)}"

    def get_commit_details_full_patch(
        self, org_name: str, repo_name: str, commit_sha: str
    ) -> str:
        """Get detailed commit information with full patches (no truncation)"""
        try:
            url = f"{self.base_url}/repos/{org_name}/{repo_name}/commits/{commit_sha}"
            response = requests.get(url, headers=self.headers)
            response.raise_for_status()
            data = response.json()

            commit_info = {
                "sha": data.get("sha"),
                "message": data.get("commit", {}).get("message"),
                "author": data.get("commit", {}).get("author"),
                "committer": data.get("commit", {}).get("committer"),
                "stats": data.get("stats"),
                "files": [
                    {
                        "filename": file.get("filename"),
                        "status": file.get("status"),
                        "additions": file.get("additions"),
                        "deletions": file.get("deletions"),
                        "changes": file.get("changes"),
                        "patch": file.get("patch", ""),  # Full patch, no truncation
                        "blob_url": file.get("blob_url"),
                    }
                    for file in data.get("files", [])
                ],
                "url": data.get("html_url"),
            }

            return json.dumps(commit_info, indent=2)
        except Exception as e:
            logger.error(f"Error fetching commit details with full patch: {str(e)}")
            return f"Error fetching commit details with full patch: {str(e)}"

    def analyze_pr_patterns(self, org_name: str, repo_name: str, limit: int = 50) -> str:
        """Analyze PR patterns and metrics for repository insights"""
        try:
            # Fetch recent PRs (both open and closed)
            open_prs_response = requests.get(
                f"{self.base_url}/repos/{org_name}/{repo_name}/pulls?state=open&per_page={limit//2}&sort=updated&direction=desc",
                headers=self.headers
            )
            closed_prs_response = requests.get(
                f"{self.base_url}/repos/{org_name}/{repo_name}/pulls?state=closed&per_page={limit//2}&sort=updated&direction=desc",
                headers=self.headers
            )
            
            if not open_prs_response.ok or not closed_prs_response.ok:
                return f"Error fetching PRs: {open_prs_response.status_code} / {closed_prs_response.status_code}"
            
            open_prs = open_prs_response.json()
            closed_prs = closed_prs_response.json()
            all_prs = open_prs + closed_prs

            # Calculate metrics
            merged_prs = [pr for pr in all_prs if pr.get("merged_at")]
            merge_rate = (len(merged_prs) / len(all_prs)) * 100 if all_prs else 0

            # Average time to merge (in days)
            avg_time_to_merge = 0
            if merged_prs:
                total_time = 0
                for pr in merged_prs:
                    created = datetime.fromisoformat(pr["created_at"].replace('Z', '+00:00'))
                    merged = datetime.fromisoformat(pr["merged_at"].replace('Z', '+00:00'))
                    total_time += (merged - created).days
                avg_time_to_merge = total_time / len(merged_prs)

            # Active reviewers
            reviewers = set()
            for pr in all_prs:
                if pr.get("requested_reviewers"):
                    for reviewer in pr["requested_reviewers"]:
                        reviewers.add(reviewer["login"])

            # Largest PRs by changes
            largest_prs = sorted(
                [pr for pr in all_prs if pr.get("additions") is not None],
                key=lambda x: (x.get("additions", 0) + x.get("deletions", 0)),
                reverse=True
            )[:5]

            pr_insights = {
                "summary": {
                    "total_prs_analyzed": len(all_prs),
                    "merge_rate_percentage": round(merge_rate, 2),
                    "average_time_to_merge_days": round(avg_time_to_merge, 2),
                    "active_reviewers_count": len(reviewers),
                },
                "active_reviewers": list(reviewers),
                "largest_prs": [
                    {
                        "number": pr["number"],
                        "title": pr["title"],
                        "additions": pr.get("additions", 0),
                        "deletions": pr.get("deletions", 0),
                        "changed_files": pr.get("changed_files", 0),
                        "author": pr["user"]["login"]
                    }
                    for pr in largest_prs
                ],
                "recent_merged_prs": [
                    {
                        "number": pr["number"],
                        "title": pr["title"],
                        "author": pr["user"]["login"],
                        "merged_at": pr["merged_at"],
                        "changes": pr.get("additions", 0) + pr.get("deletions", 0)
                    }
                    for pr in merged_prs[:10]
                ]
            }

            return json.dumps(pr_insights, indent=2)
        except Exception as e:
            logger.error(f"Error analyzing PR patterns: {str(e)}")
            return f"Error analyzing PR patterns: {str(e)}"

    def analyze_commit_patterns(self, org_name: str, repo_name: str, limit: int = 100) -> str:
        """Analyze commit patterns and developer behavior"""
        try:
            response = requests.get(
                f"{self.base_url}/repos/{org_name}/{repo_name}/commits?per_page={min(limit, 100)}",
                headers=self.headers
            )
            response.raise_for_status()
            commits = response.json()

            # Initialize analysis data
            commit_frequency = {
                'Sunday': 0, 'Monday': 0, 'Tuesday': 0, 'Wednesday': 0,
                'Thursday': 0, 'Friday': 0, 'Saturday': 0
            }
            hour_counts = {}
            message_patterns = {'fix': 0, 'feat': 0, 'docs': 0, 'refactor': 0, 'test': 0, 'other': 0}
            committer_stats = {}

            for commit in commits:
                # Parse commit date
                commit_date = datetime.fromisoformat(commit["commit"]["author"]["date"].replace('Z', '+00:00'))
                day_name = commit_date.strftime('%A')
                hour = commit_date.hour
                
                commit_frequency[day_name] += 1
                hour_counts[hour] = hour_counts.get(hour, 0) + 1

                # Analyze commit message patterns
                message = commit["commit"]["message"].lower()
                if message.startswith(('fix:', 'fix(', 'fix ')):
                    message_patterns['fix'] += 1
                elif message.startswith(('feat:', 'feat(', 'feature:')):
                    message_patterns['feat'] += 1
                elif message.startswith(('docs:', 'doc:', 'documentation')):
                    message_patterns['docs'] += 1
                elif message.startswith(('refactor:', 'refactor(')):
                    message_patterns['refactor'] += 1
                elif message.startswith(('test:', 'test(')):
                    message_patterns['test'] += 1
                else:
                    message_patterns['other'] += 1

                # Track committer stats
                author = commit["commit"]["author"]["name"] or commit.get("author", {}).get("login", "Unknown")
                if author not in committer_stats:
                    committer_stats[author] = {"commits": 0, "total_changes": 0}
                committer_stats[author]["commits"] += 1
                
                # Add change stats if available
                if commit.get("stats"):
                    committer_stats[author]["total_changes"] += (
                        commit["stats"].get("additions", 0) + commit["stats"].get("deletions", 0)
                    )

            # Find peak hours
            peak_hours = sorted(hour_counts.items(), key=lambda x: x[1], reverse=True)[:3]
            peak_hours = [hour for hour, count in peak_hours]

            # Calculate average commit size
            commit_sizes = [
                commit["stats"]["additions"] + commit["stats"]["deletions"]
                for commit in commits if commit.get("stats")
            ]
            avg_commit_size = sum(commit_sizes) / len(commit_sizes) if commit_sizes else 0

            # Top committers
            top_committers = sorted(
                committer_stats.items(), 
                key=lambda x: x[1]["commits"], 
                reverse=True
            )[:10]

            commit_analysis = {
                "summary": {
                    "total_commits_analyzed": len(commits),
                    "average_commit_size": round(avg_commit_size),
                    "peak_commit_hours": peak_hours,
                    "most_active_day": max(commit_frequency, key=commit_frequency.get)
                },
                "commit_frequency_by_day": commit_frequency,
                "commit_message_patterns": message_patterns,
                "top_committers": [
                    {
                        "author": author,
                        "commits": stats["commits"],
                        "total_changes": stats["total_changes"],
                        "avg_commit_size": round(stats["total_changes"] / stats["commits"]) if stats["commits"] > 0 else 0
                    }
                    for author, stats in top_committers
                ],
                "hourly_distribution": dict(sorted(hour_counts.items()))
            }

            return json.dumps(commit_analysis, indent=2)
        except Exception as e:
            logger.error(f"Error analyzing commit patterns: {str(e)}")
            return f"Error analyzing commit patterns: {str(e)}"

    def calculate_repository_health(self, org_name: str, repo_name: str) -> str:
        """Calculate comprehensive repository health metrics"""
        try:
            # Get repository basic info
            repo_response = requests.get(f"{self.base_url}/repos/{org_name}/{repo_name}", headers=self.headers)
            repo_response.raise_for_status()
            repo_data = repo_response.json()

            # Get languages
            languages_response = requests.get(f"{self.base_url}/repos/{org_name}/{repo_name}/languages", headers=self.headers)
            languages = languages_response.json() if languages_response.ok else {}

            # Get recent activity (last 30 days)
            thirty_days_ago = datetime.now().replace(microsecond=0)
            thirty_days_ago = thirty_days_ago.replace(day=thirty_days_ago.day - 30)
            since = thirty_days_ago.isoformat() + "Z"

            # Fetch recent commits, PRs, and issues
            recent_commits_response = requests.get(
                f"{self.base_url}/repos/{org_name}/{repo_name}/commits?since={since}",
                headers=self.headers
            )
            recent_prs_response = requests.get(
                f"{self.base_url}/repos/{org_name}/{repo_name}/pulls?state=all&sort=updated&direction=desc",
                headers=self.headers
            )
            recent_issues_response = requests.get(
                f"{self.base_url}/repos/{org_name}/{repo_name}/issues?state=all&sort=updated&direction=desc",
                headers=self.headers
            )

            recent_commits = recent_commits_response.json() if recent_commits_response.ok else []
            recent_prs = recent_prs_response.json() if recent_prs_response.ok else []
            recent_issues = recent_issues_response.json() if recent_issues_response.ok else []

            # Calculate language distribution
            total_bytes = sum(languages.values()) if languages else 1
            language_distribution = {
                lang: round((bytes_count / total_bytes) * 100, 2)
                for lang, bytes_count in languages.items()
            }

            # Calculate active contributors
            active_contributors = set()
            for commit in recent_commits:
                if commit.get("author") and commit["author"].get("login"):
                    active_contributors.add(commit["author"]["login"])
                elif commit.get("commit", {}).get("author", {}).get("name"):
                    active_contributors.add(commit["commit"]["author"]["name"])

            # Filter issues (exclude PRs)
            actual_issues = [issue for issue in recent_issues if not issue.get("pull_request")]
            closed_issues = [issue for issue in actual_issues if issue["state"] == "closed"]
            issue_resolution_rate = (len(closed_issues) / len(actual_issues)) * 100 if actual_issues else 0

            # Filter recent PRs and issues by last 30 days
            thirty_days_ago_ts = thirty_days_ago.timestamp()
            recent_prs_month = [
                pr for pr in recent_prs
                if datetime.fromisoformat(pr["updated_at"].replace('Z', '+00:00')).timestamp() > thirty_days_ago_ts
            ]
            recent_issues_month = [
                issue for issue in actual_issues
                if datetime.fromisoformat(issue["updated_at"].replace('Z', '+00:00')).timestamp() > thirty_days_ago_ts
            ]

            health_metrics = {
                "repository_overview": {
                    "name": repo_data["name"],
                    "description": repo_data.get("description", ""),
                    "stars": repo_data["stargazers_count"],
                    "forks": repo_data["forks_count"],
                    "watchers": repo_data["watchers_count"],
                    "size_kb": repo_data["size"],
                    "default_branch": repo_data["default_branch"],
                    "created_at": repo_data["created_at"],
                    "last_push": repo_data["pushed_at"]
                },
                "codebase_composition": {
                    "primary_language": repo_data.get("language"),
                    "language_distribution": language_distribution,
                    "total_languages": len(languages)
                },
                "activity_metrics": {
                    "commits_last_30_days": len(recent_commits),
                    "prs_last_30_days": len(recent_prs_month),
                    "issues_last_30_days": len(recent_issues_month),
                    "active_contributors_last_30_days": len(active_contributors),
                    "open_issues": repo_data["open_issues_count"]
                },
                "quality_indicators": {
                    "issue_resolution_rate_percent": round(issue_resolution_rate, 2),
                    "pr_to_issue_ratio": round(len(recent_prs) / len(actual_issues), 2) if actual_issues else 0,
                    "avg_commits_per_contributor": round(len(recent_commits) / len(active_contributors), 2) if active_contributors else 0,
                    "has_description": bool(repo_data.get("description")),
                    "has_topics": len(repo_data.get("topics", [])) > 0,
                    "topics": repo_data.get("topics", [])
                }
            }

            return json.dumps(health_metrics, indent=2)
        except Exception as e:
            logger.error(f"Error calculating repository health: {str(e)}")
            return f"Error calculating repository health: {str(e)}"

    def analyze_pr_details_advanced(self, org_name: str, repo_name: str, pr_number: int) -> str:
        """Analyze specific PR for detailed insights with file analysis"""
        try:
            # Get PR details
            pr_response = requests.get(
                f"{self.base_url}/repos/{org_name}/{repo_name}/pulls/{pr_number}",
                headers=self.headers
            )
            pr_response.raise_for_status()
            pr = pr_response.json()

            # Get PR files
            files_response = requests.get(
                f"{self.base_url}/repos/{org_name}/{repo_name}/pulls/{pr_number}/files",
                headers=self.headers
            )
            files = files_response.json() if files_response.ok else []

            # Get PR reviews
            reviews_response = requests.get(
                f"{self.base_url}/repos/{org_name}/{repo_name}/pulls/{pr_number}/reviews",
                headers=self.headers
            )
            reviews = reviews_response.json() if reviews_response.ok else []

            # Analyze file types and changes
            file_types = {}
            for file in files:
                extension = file["filename"].split('.')[-1].lower() if '.' in file["filename"] else 'no-extension'
                file_types[extension] = file_types.get(extension, 0) + 1

            # Get largest file changes
            largest_files = sorted(
                files,
                key=lambda x: x.get("additions", 0) + x.get("deletions", 0),
                reverse=True
            )[:5]

            # Analyze review patterns
            reviewers = set()
            review_states = {"APPROVED": 0, "CHANGES_REQUESTED": 0, "COMMENTED": 0}
            for review in reviews:
                reviewers.add(review["user"]["login"])
                state = review["state"]
                review_states[state] = review_states.get(state, 0) + 1

            pr_analysis = {
                "pr_overview": {
                    "number": pr["number"],
                    "title": pr["title"],
                    "state": pr["state"],
                    "author": pr["user"]["login"],
                    "created_at": pr["created_at"],
                    "updated_at": pr["updated_at"],
                    "merged_at": pr.get("merged_at"),
                    "draft": pr.get("draft", False),
                    "mergeable": pr.get("mergeable")
                },
                "change_summary": {
                    "total_additions": pr.get("additions", 0),
                    "total_deletions": pr.get("deletions", 0),
                    "total_changes": pr.get("additions", 0) + pr.get("deletions", 0),
                    "changed_files": pr.get("changed_files", 0),
                    "commits": pr.get("commits", 0)
                },
                "file_analysis": {
                    "file_types_modified": file_types,
                    "largest_file_changes": [
                        {
                            "filename": f["filename"],
                            "additions": f.get("additions", 0),
                            "deletions": f.get("deletions", 0),
                            "status": f["status"]
                        }
                        for f in largest_files
                    ]
                },
                "review_analysis": {
                    "total_reviews": len(reviews),
                    "unique_reviewers": len(reviewers),
                    "reviewers": list(reviewers),
                    "review_states": review_states,
                    "approval_rate": round((review_states["APPROVED"] / len(reviews)) * 100, 2) if reviews else 0
                },
                "branch_info": {
                    "base_branch": pr["base"]["ref"],
                    "head_branch": pr["head"]["ref"],
                    "head_repo": pr["head"]["repo"]["full_name"] if pr["head"]["repo"] else None,
                    "is_cross_repo": pr["head"]["repo"]["full_name"] != pr["base"]["repo"]["full_name"] if pr["head"]["repo"] else False
                }
            }

            return json.dumps(pr_analysis, indent=2)
        except Exception as e:
            logger.error(f"Error analyzing PR details: {str(e)}")
            return f"Error analyzing PR details: {str(e)}"

    def generate_developer_insights(self, org_name: str, repo_name: str, limit: int = 50) -> str:
        """Generate developer insights and collaboration patterns"""
        try:
            # Get contributors
            contributors_response = requests.get(
                f"{self.base_url}/repos/{org_name}/{repo_name}/contributors?per_page={limit}",
                headers=self.headers
            )
            contributors_response.raise_for_status()
            contributors = contributors_response.json()

            # Get recent commits for detailed analysis
            commits_response = requests.get(
                f"{self.base_url}/repos/{org_name}/{repo_name}/commits?per_page=100",
                headers=self.headers
            )
            commits = commits_response.json() if commits_response.ok else []

            # Analyze contribution patterns
            contribution_patterns = {}
            for contributor in contributors[:20]:  # Limit to top 20 for performance
                login = contributor["login"]
                
                # Find commits by this contributor
                user_commits = [
                    commit for commit in commits
                    if (commit.get("author") and commit["author"].get("login") == login) or
                       (commit.get("commit", {}).get("author", {}).get("name") == login)
                ]

                if user_commits:
                    total_additions = sum(commit.get("stats", {}).get("additions", 0) for commit in user_commits)
                    total_deletions = sum(commit.get("stats", {}).get("deletions", 0) for commit in user_commits)
                    avg_commit_size = (total_additions + total_deletions) / len(user_commits) if user_commits else 0

                    contribution_patterns[login] = {
                        "total_contributions": contributor["contributions"],
                        "recent_commits": len(user_commits),
                        "total_additions": total_additions,
                        "total_deletions": total_deletions,
                        "avg_commit_size": round(avg_commit_size),
                        "contribution_percentage": round((contributor["contributions"] / sum(c["contributions"] for c in contributors)) * 100, 2)
                    }

            # Analyze collaboration patterns by looking at commit timing
            collaboration_analysis = {}
            commit_times = {}
            for commit in commits:
                author = None
                if commit.get("author") and commit["author"].get("login"):
                    author = commit["author"]["login"]
                elif commit.get("commit", {}).get("author", {}).get("name"):
                    author = commit["commit"]["author"]["name"]
                
                if author and author in contribution_patterns:
                    commit_date = datetime.fromisoformat(commit["commit"]["author"]["date"].replace('Z', '+00:00'))
                    hour = commit_date.hour
                    
                    if author not in commit_times:
                        commit_times[author] = []
                    commit_times[author].append(hour)

            # Calculate preferred working hours for each developer
            for author, hours in commit_times.items():
                if len(hours) >= 5:  # Only for developers with sufficient commits
                    hour_counts = {}
                    for hour in hours:
                        hour_counts[hour] = hour_counts.get(hour, 0) + 1
                    
                    peak_hour = max(hour_counts, key=hour_counts.get)
                    contribution_patterns[author]["peak_working_hour"] = peak_hour
                    contribution_patterns[author]["working_pattern"] = "morning" if 6 <= peak_hour <= 12 else "afternoon" if 13 <= peak_hour <= 18 else "evening"

            developer_insights = {
                "summary": {
                    "total_contributors": len(contributors),
                    "active_contributors_analyzed": len(contribution_patterns),
                    "top_contributor": max(contributors, key=lambda x: x["contributions"])["login"] if contributors else None,
                    "contribution_distribution": "concentrated" if contributors and contributors[0]["contributions"] > sum(c["contributions"] for c in contributors[1:5]) else "distributed"
                },
                "top_contributors": sorted(
                    contribution_patterns.items(),
                    key=lambda x: x[1]["total_contributions"],
                    reverse=True
                )[:10],
                "collaboration_insights": {
                    "contributors_with_working_patterns": len([c for c in contribution_patterns.values() if "working_pattern" in c]),
                    "working_patterns": {
                        pattern: len([c for c in contribution_patterns.values() if c.get("working_pattern") == pattern])
                        for pattern in ["morning", "afternoon", "evening"]
                    }
                }
            }

            return json.dumps(developer_insights, indent=2)
        except Exception as e:
            logger.error(f"Error generating developer insights: {str(e)}")
            return f"Error generating developer insights: {str(e)}"

    def analyze_cross_pr_impact(self, org_name: str, repo_name: str) -> str:
        """Analyze cross-PR impact and potential conflicts between open PRs"""
        try:
            # Get all open PRs
            prs_url = f"{self.base_url}/repos/{org_name}/{repo_name}/pulls"
            response = requests.get(prs_url, headers=self.headers, params={"state": "open", "per_page": 100})
            response.raise_for_status()
            open_prs = response.json()

            if not open_prs:
                return json.dumps({"message": "No open PRs found for analysis"})

            pr_files_map = {}
            pr_conflicts = []
            critical_path_overlaps = []

            # Get files changed for each PR
            for pr in open_prs:
                pr_number = pr["number"]
                files_url = f"{self.base_url}/repos/{org_name}/{repo_name}/pulls/{pr_number}/files"
                files_response = requests.get(files_url, headers=self.headers)
                
                if files_response.status_code == 200:
                    files = files_response.json()
                    pr_files_map[pr_number] = {
                        "title": pr["title"],
                        "author": pr["user"]["login"],
                        "created_at": pr["created_at"],
                        "files": [f["filename"] for f in files],
                        "critical_files": [f["filename"] for f in files if self._is_critical_file(f["filename"])],
                        "additions": sum(f.get("additions", 0) for f in files),
                        "deletions": sum(f.get("deletions", 0) for f in files),
                        "changes": sum(f.get("changes", 0) for f in files)
                    }

            # Analyze conflicts and overlaps
            pr_numbers = list(pr_files_map.keys())
            for i, pr1 in enumerate(pr_numbers):
                for pr2 in pr_numbers[i+1:]:
                    pr1_files = set(pr_files_map[pr1]["files"])
                    pr2_files = set(pr_files_map[pr2]["files"])
                    common_files = pr1_files.intersection(pr2_files)
                    
                    if common_files:
                        conflict_risk = self._calculate_conflict_risk(
                            pr_files_map[pr1], pr_files_map[pr2], common_files
                        )
                        
                        pr_conflicts.append({
                            "pr1": {"number": pr1, "title": pr_files_map[pr1]["title"], "author": pr_files_map[pr1]["author"]},
                            "pr2": {"number": pr2, "title": pr_files_map[pr2]["title"], "author": pr_files_map[pr2]["author"]},
                            "common_files": list(common_files),
                            "conflict_risk": conflict_risk,
                            "risk_level": "high" if conflict_risk > 0.7 else "medium" if conflict_risk > 0.4 else "low"
                        })

            # Identify critical path overlaps
            critical_files_all = set()
            for pr_data in pr_files_map.values():
                critical_files_all.update(pr_data["critical_files"])

            for critical_file in critical_files_all:
                affecting_prs = [
                    {"number": pr_num, "title": pr_data["title"], "author": pr_data["author"]}
                    for pr_num, pr_data in pr_files_map.items()
                    if critical_file in pr_data["critical_files"]
                ]
                
                if len(affecting_prs) > 1:
                    critical_path_overlaps.append({
                        "file": critical_file,
                        "affecting_prs": affecting_prs,
                        "impact_severity": "critical" if len(affecting_prs) > 2 else "moderate"
                    })

            impact_analysis = {
                "summary": {
                    "total_open_prs": len(open_prs),
                    "prs_with_conflicts": len(pr_conflicts),
                    "critical_path_conflicts": len(critical_path_overlaps),
                    "high_risk_conflicts": len([c for c in pr_conflicts if c["risk_level"] == "high"])
                },
                "pr_conflicts": sorted(pr_conflicts, key=lambda x: x["conflict_risk"], reverse=True),
                "critical_path_overlaps": critical_path_overlaps,
                "recommendations": self._generate_merge_recommendations(pr_conflicts, critical_path_overlaps)
            }

            return json.dumps(impact_analysis, indent=2)
        except Exception as e:
            logger.error(f"Error analyzing cross-PR impact: {str(e)}")
            return f"Error analyzing cross-PR impact: {str(e)}"

    def analyze_historical_context(self, org_name: str, repo_name: str, file_path: str = None) -> str:
        """Analyze historical context and evolution of code, linking to design decisions"""
        try:
            # Get commit history for the file or repository
            commits_url = f"{self.base_url}/repos/{org_name}/{repo_name}/commits"
            params = {"per_page": 100}
            if file_path:
                params["path"] = file_path

            response = requests.get(commits_url, headers=self.headers, params=params)
            response.raise_for_status()
            commits = response.json()

            if not commits:
                return json.dumps({"message": "No commits found for analysis"})

            # Analyze commit patterns and evolution
            evolution_timeline = []
            design_decisions = []
            refactoring_events = []
            
            for commit in commits:
                commit_sha = commit["sha"]
                commit_message = commit["commit"]["message"]
                author = commit["commit"]["author"]["name"]
                date = commit["commit"]["author"]["date"]
                
                # Identify significant changes
                change_type = self._classify_commit_type(commit_message)
                
                timeline_entry = {
                    "sha": commit_sha[:8],
                    "date": date,
                    "author": author,
                    "message": commit_message.split('\n')[0][:100],  # First line, truncated
                    "change_type": change_type,
                    "significance": self._assess_commit_significance(commit_message)
                }
                
                evolution_timeline.append(timeline_entry)
                
                # Identify design decisions
                if any(keyword in commit_message.lower() for keyword in 
                       ["design", "architecture", "refactor", "redesign", "approach", "pattern"]):
                    design_decisions.append({
                        "commit": timeline_entry,
                        "decision_type": self._extract_decision_type(commit_message),
                        "rationale": self._extract_rationale(commit_message)
                    })
                
                # Identify refactoring events
                if any(keyword in commit_message.lower() for keyword in 
                       ["refactor", "cleanup", "restructure", "optimize", "improve"]):
                    refactoring_events.append(timeline_entry)

            # Get associated issues and PRs for context
            issues_context = self._get_related_issues_context(org_name, repo_name, commits[:20])  # Recent commits only
            
            # Analyze code evolution patterns
            evolution_patterns = self._analyze_evolution_patterns(evolution_timeline)

            historical_context = {
                "summary": {
                    "total_commits_analyzed": len(commits),
                    "design_decisions_identified": len(design_decisions),
                    "refactoring_events": len(refactoring_events),
                    "analysis_scope": f"File: {file_path}" if file_path else "Entire repository",
                    "timeline_span": f"{commits[-1]['commit']['author']['date'][:10]} to {commits[0]['commit']['author']['date'][:10]}" if len(commits) > 1 else "Single commit"
                },
                "evolution_timeline": evolution_timeline[:50],  # Most recent 50 commits
                "design_decisions": design_decisions,
                "refactoring_history": refactoring_events[:20],
                "evolution_patterns": evolution_patterns,
                "related_context": issues_context,
                "insights": {
                    "most_active_period": self._find_most_active_period(evolution_timeline),
                    "primary_contributors": self._identify_primary_contributors(evolution_timeline),
                    "code_stability": self._assess_code_stability(evolution_timeline)
                }
            }

            return json.dumps(historical_context, indent=2)
        except Exception as e:
            logger.error(f"Error analyzing historical context: {str(e)}")
            return f"Error analyzing historical context: {str(e)}"

    def analyze_code_quality_trends(self, org_name: str, repo_name: str) -> str:
        """Analyze code quality trends over time using commit patterns and file changes"""
        try:
            # Get recent commits for analysis
            commits_url = f"{self.base_url}/repos/{org_name}/{repo_name}/commits"
            response = requests.get(commits_url, headers=self.headers, params={"per_page": 100})
            response.raise_for_status()
            commits = response.json()

            quality_metrics = {
                "test_coverage_trend": [],
                "complexity_indicators": [],
                "documentation_changes": [],
                "bug_fix_frequency": [],
                "refactoring_frequency": []
            }

            for commit in commits:
                commit_message = commit["commit"]["message"].lower()
                date = commit["commit"]["author"]["date"][:10]
                
                # Analyze commit for quality indicators
                if any(keyword in commit_message for keyword in ["test", "testing", "spec", "coverage"]):
                    quality_metrics["test_coverage_trend"].append({
                        "date": date,
                        "type": "test_addition" if "add" in commit_message else "test_improvement",
                        "message": commit["commit"]["message"][:100]
                    })
                
                if any(keyword in commit_message for keyword in ["fix", "bug", "issue", "error"]):
                    quality_metrics["bug_fix_frequency"].append({
                        "date": date,
                        "severity": "critical" if any(word in commit_message for word in ["critical", "urgent", "hotfix"]) else "normal",
                        "message": commit["commit"]["message"][:100]
                    })
                
                if any(keyword in commit_message for keyword in ["refactor", "cleanup", "optimize"]):
                    quality_metrics["refactoring_frequency"].append({
                        "date": date,
                        "type": self._classify_refactoring_type(commit_message),
                        "message": commit["commit"]["message"][:100]
                    })
                
                if any(keyword in commit_message for keyword in ["doc", "readme", "comment"]):
                    quality_metrics["documentation_changes"].append({
                        "date": date,
                        "type": "documentation",
                        "message": commit["commit"]["message"][:100]
                    })

            # Calculate quality trends
            quality_trends = {
                "summary": {
                    "commits_analyzed": len(commits),
                    "test_related_commits": len(quality_metrics["test_coverage_trend"]),
                    "bug_fixes": len(quality_metrics["bug_fix_frequency"]),
                    "refactoring_commits": len(quality_metrics["refactoring_frequency"]),
                    "documentation_updates": len(quality_metrics["documentation_changes"])
                },
                "quality_score": self._calculate_quality_score(quality_metrics, len(commits)),
                "trends": quality_metrics,
                "recommendations": self._generate_quality_recommendations(quality_metrics)
            }

            return json.dumps(quality_trends, indent=2)
        except Exception as e:
            logger.error(f"Error analyzing code quality trends: {str(e)}")
            return f"Error analyzing code quality trends: {str(e)}"

    def analyze_deployment_risk_assessment(self, org_name: str, repo_name: str) -> str:
        """Assess deployment risk based on recent changes, PR patterns, and repository health"""
        try:
            # Get recent commits, PRs, and repository stats
            recent_commits_url = f"{self.base_url}/repos/{org_name}/{repo_name}/commits"
            recent_prs_url = f"{self.base_url}/repos/{org_name}/{repo_name}/pulls"
            
            commits_response = requests.get(recent_commits_url, headers=self.headers, params={"per_page": 50})
            prs_response = requests.get(recent_prs_url, headers=self.headers, params={"state": "closed", "per_page": 20})
            
            commits_response.raise_for_status()
            prs_response.raise_for_status()
            
            recent_commits = commits_response.json()
            recent_prs = prs_response.json()

            risk_factors = {
                "recent_activity_risk": self._assess_recent_activity_risk(recent_commits),
                "pr_review_quality": self._assess_pr_review_quality(recent_prs),
                "change_size_risk": self._assess_change_size_risk(recent_commits),
                "critical_file_changes": self._assess_critical_file_changes(recent_commits),
                "testing_coverage_risk": self._assess_testing_coverage_risk(recent_commits)
            }

            # Calculate overall risk score
            overall_risk_score = self._calculate_overall_risk_score(risk_factors)
            risk_level = "high" if overall_risk_score > 0.7 else "medium" if overall_risk_score > 0.4 else "low"

            deployment_assessment = {
                "summary": {
                    "overall_risk_score": round(overall_risk_score, 2),
                    "risk_level": risk_level,
                    "recommendation": "proceed_with_caution" if risk_level == "high" else "safe_to_deploy" if risk_level == "low" else "review_recommended",
                    "commits_analyzed": len(recent_commits),
                    "prs_analyzed": len(recent_prs)
                },
                "risk_factors": risk_factors,
                "deployment_readiness": {
                    "green_flags": self._identify_green_flags(risk_factors),
                    "red_flags": self._identify_red_flags(risk_factors),
                    "mitigation_strategies": self._suggest_mitigation_strategies(risk_factors)
                }
            }

            return json.dumps(deployment_assessment, indent=2)
        except Exception as e:
            logger.error(f"Error assessing deployment risk: {str(e)}")
            return f"Error assessing deployment risk: {str(e)}"

    # Helper methods for the advanced features
    def _is_critical_file(self, filename: str) -> bool:
        """Determine if a file is critical based on common patterns"""
        critical_patterns = [
            "package.json", "requirements.txt", "Dockerfile", "docker-compose",
            "config", "settings", "env", ".env", "main.", "index.", "app.",
            "server.", "database", "migration", "schema", "auth", "security"
        ]
        return any(pattern in filename.lower() for pattern in critical_patterns)

    def _calculate_conflict_risk(self, pr1_data: dict, pr2_data: dict, common_files: set) -> float:
        """Calculate the risk of conflicts between two PRs"""
        base_risk = len(common_files) / max(len(pr1_data["files"]), len(pr2_data["files"]))
        
        # Increase risk for critical files
        critical_overlap = sum(1 for f in common_files if self._is_critical_file(f))
        critical_risk = critical_overlap * 0.3
        
        # Increase risk for large changes
        size_risk = min((pr1_data["changes"] + pr2_data["changes"]) / 1000, 0.3)
        
        return min(base_risk + critical_risk + size_risk, 1.0)

    def _generate_merge_recommendations(self, conflicts: list, critical_overlaps: list) -> list:
        """Generate recommendations for merge order and conflict resolution"""
        recommendations = []
        
        if not conflicts and not critical_overlaps:
            recommendations.append("No conflicts detected. PRs can be merged in any order.")
            return recommendations
            
        high_risk_conflicts = [c for c in conflicts if c["risk_level"] == "high"]
        if high_risk_conflicts:
            recommendations.append("High-risk conflicts detected. Manual review required before merging.")
            
        if critical_overlaps:
            recommendations.append("Critical path conflicts found. Consider coordinating merge timing.")
            
        return recommendations

    def _classify_commit_type(self, message: str) -> str:
        """Classify commit type based on message content"""
        message_lower = message.lower()
        
        if any(keyword in message_lower for keyword in ["feat", "feature", "add"]):
            return "feature"
        elif any(keyword in message_lower for keyword in ["fix", "bug", "issue"]):
            return "bugfix"
        elif any(keyword in message_lower for keyword in ["refactor", "cleanup", "restructure"]):
            return "refactoring"
        elif any(keyword in message_lower for keyword in ["doc", "readme", "comment"]):
            return "documentation"
        elif any(keyword in message_lower for keyword in ["test", "spec", "coverage"]):
            return "testing"
        else:
            return "other"

    def _assess_commit_significance(self, message: str) -> str:
        """Assess the significance of a commit based on its message"""
        message_lower = message.lower()
        
        if any(keyword in message_lower for keyword in ["major", "breaking", "significant", "important"]):
            return "high"
        elif any(keyword in message_lower for keyword in ["minor", "small", "fix", "update"]):
            return "low"
        else:
            return "medium"

    def _extract_decision_type(self, message: str) -> str:
        """Extract the type of design decision from commit message"""
        message_lower = message.lower()
        
        if "architecture" in message_lower:
            return "architectural"
        elif "pattern" in message_lower:
            return "design_pattern"
        elif "refactor" in message_lower:
            return "refactoring_decision"
        else:
            return "implementation_choice"

    def _extract_rationale(self, message: str) -> str:
        """Extract rationale from commit message if available"""
        lines = message.split('\n')
        if len(lines) > 1:
            return ' '.join(lines[1:]).strip()[:200]  # Return additional lines as rationale
        return "No additional rationale provided"

    def _get_related_issues_context(self, org_name: str, repo_name: str, commits: list) -> dict:
        """Get context from related issues and PRs"""
        try:
            # Extract issue numbers from commit messages
            issue_numbers = set()
            for commit in commits:
                message = commit["commit"]["message"]
                # Look for patterns like #123, fixes #123, closes #123
                import re
                matches = re.findall(r'#(\d+)', message)
                issue_numbers.update(matches)
            
            return {
                "referenced_issues": list(issue_numbers),
                "context_available": len(issue_numbers) > 0
            }
        except Exception:
            return {"referenced_issues": [], "context_available": False}

    def _analyze_evolution_patterns(self, timeline: list) -> dict:
        """Analyze patterns in code evolution"""
        if not timeline:
            return {}
            
        change_types = {}
        for entry in timeline:
            change_type = entry["change_type"]
            change_types[change_type] = change_types.get(change_type, 0) + 1
        
        return {
            "primary_change_type": max(change_types, key=change_types.get) if change_types else "unknown",
            "change_distribution": change_types,
            "evolution_velocity": len(timeline) / max(1, 30)  # commits per day approximation
        }

    def _find_most_active_period(self, timeline: list) -> str:
        """Find the most active development period"""
        if not timeline:
            return "No activity data"
            
        # Group by month and count commits
        monthly_activity = {}
        for entry in timeline:
            month = entry["date"][:7]  # YYYY-MM format
            monthly_activity[month] = monthly_activity.get(month, 0) + 1
        
        if monthly_activity:
            most_active_month = max(monthly_activity, key=monthly_activity.get)
            return f"{most_active_month} ({monthly_activity[most_active_month]} commits)"
        
        return "No clear pattern"

    def _identify_primary_contributors(self, timeline: list) -> list:
        """Identify primary contributors from timeline"""
        contributors = {}
        for entry in timeline:
            author = entry["author"]
            contributors[author] = contributors.get(author, 0) + 1
        
        return sorted(contributors.items(), key=lambda x: x[1], reverse=True)[:5]

    def _assess_code_stability(self, timeline: list) -> str:
        """Assess code stability based on commit patterns"""
        if not timeline:
            return "unknown"
            
        bug_fixes = sum(1 for entry in timeline if entry["change_type"] == "bugfix")
        total_commits = len(timeline)
        bug_ratio = bug_fixes / total_commits if total_commits > 0 else 0
        
        if bug_ratio > 0.3:
            return "unstable"
        elif bug_ratio > 0.15:
            return "moderate"
        else:
            return "stable"

    def _classify_refactoring_type(self, message: str) -> str:
        """Classify the type of refactoring"""
        message_lower = message.lower()
        
        if "performance" in message_lower or "optimize" in message_lower:
            return "performance"
        elif "cleanup" in message_lower or "clean" in message_lower:
            return "cleanup"
        elif "structure" in message_lower or "organize" in message_lower:
            return "structural"
        else:
            return "general"

    def _calculate_quality_score(self, metrics: dict, total_commits: int) -> float:
        """Calculate an overall quality score based on metrics"""
        if total_commits == 0:
            return 0.0
            
        test_ratio = len(metrics["test_coverage_trend"]) / total_commits
        bug_ratio = len(metrics["bug_fix_frequency"]) / total_commits
        refactor_ratio = len(metrics["refactoring_frequency"]) / total_commits
        doc_ratio = len(metrics["documentation_changes"]) / total_commits
        
        # Higher test and refactor ratios are good, lower bug ratio is good
        quality_score = (test_ratio * 0.3 + refactor_ratio * 0.2 + doc_ratio * 0.1) - (bug_ratio * 0.4)
        return max(0.0, min(1.0, quality_score + 0.5))  # Normalize to 0-1 range

    def _generate_quality_recommendations(self, metrics: dict) -> list:
        """Generate recommendations based on quality metrics"""
        recommendations = []
        
        if len(metrics["test_coverage_trend"]) < 5:
            recommendations.append("Consider increasing test coverage - few test-related commits detected")
            
        if len(metrics["bug_fix_frequency"]) > 20:
            recommendations.append("High number of bug fixes detected - consider preventive measures")
            
        if len(metrics["refactoring_frequency"]) < 3:
            recommendations.append("Limited refactoring activity - consider code cleanup")
            
        if len(metrics["documentation_changes"]) < 2:
            recommendations.append("Documentation updates are infrequent - consider improving docs")
            
        return recommendations

    def _assess_recent_activity_risk(self, commits: list) -> dict:
        """Assess risk based on recent commit activity"""
        if not commits:
            return {"level": "low", "reason": "No recent commits"}
            
        recent_count = len([c for c in commits if self._is_recent_commit(c, days=7)])
        
        if recent_count > 20:
            return {"level": "high", "reason": f"Very high activity: {recent_count} commits in last 7 days"}
        elif recent_count > 10:
            return {"level": "medium", "reason": f"Moderate activity: {recent_count} commits in last 7 days"}
        else:
            return {"level": "low", "reason": f"Normal activity: {recent_count} commits in last 7 days"}

    def _assess_pr_review_quality(self, prs: list) -> dict:
        """Assess the quality of PR reviews"""
        if not prs:
            return {"level": "unknown", "reason": "No recent PRs to analyze"}
            
        # This is a simplified assessment - in reality, you'd check review comments, approvals, etc.
        avg_pr_size = sum(1 for pr in prs) / len(prs) if prs else 0
        
        if avg_pr_size > 100:  # Arbitrary threshold
            return {"level": "medium", "reason": "Large PRs may indicate insufficient review"}
        else:
            return {"level": "low", "reason": "PR sizes appear manageable"}

    def _assess_change_size_risk(self, commits: list) -> dict:
        """Assess risk based on change sizes"""
        if not commits:
            return {"level": "low", "reason": "No commits to analyze"}
            
        # This is simplified - ideally you'd get actual file change stats
        large_commits = len([c for c in commits if len(c["commit"]["message"]) > 200])
        
        if large_commits > len(commits) * 0.3:
            return {"level": "high", "reason": "Many commits with extensive descriptions (potential large changes)"}
        else:
            return {"level": "low", "reason": "Commit sizes appear normal"}

    def _assess_critical_file_changes(self, commits: list) -> dict:
        """Assess risk from changes to critical files"""
        # This is simplified - ideally you'd check actual file changes
        critical_keywords = ["config", "database", "security", "auth", "deployment"]
        critical_commits = len([
            c for c in commits 
            if any(keyword in c["commit"]["message"].lower() for keyword in critical_keywords)
        ])
        
        if critical_commits > 5:
            return {"level": "high", "reason": f"{critical_commits} commits affecting potentially critical systems"}
        elif critical_commits > 2:
            return {"level": "medium", "reason": f"{critical_commits} commits affecting potentially critical systems"}
        else:
            return {"level": "low", "reason": "No obvious critical system changes"}

    def _assess_testing_coverage_risk(self, commits: list) -> dict:
        """Assess risk related to testing coverage"""
        test_commits = len([
            c for c in commits 
            if any(keyword in c["commit"]["message"].lower() for keyword in ["test", "spec", "coverage"])
        ])
        
        total_commits = len(commits)
        test_ratio = test_commits / total_commits if total_commits > 0 else 0
        
        if test_ratio < 0.1:
            return {"level": "high", "reason": f"Low test activity: only {test_commits}/{total_commits} commits mention testing"}
        elif test_ratio < 0.2:
            return {"level": "medium", "reason": f"Moderate test activity: {test_commits}/{total_commits} commits mention testing"}
        else:
            return {"level": "low", "reason": f"Good test activity: {test_commits}/{total_commits} commits mention testing"}

    def _calculate_overall_risk_score(self, risk_factors: dict) -> float:
        """Calculate overall risk score from individual factors"""
        risk_values = {
            "high": 0.8,
            "medium": 0.5,
            "low": 0.2,
            "unknown": 0.4
        }
        
        total_risk = 0
        factor_count = 0
        
        for factor_data in risk_factors.values():
            if isinstance(factor_data, dict) and "level" in factor_data:
                total_risk += risk_values.get(factor_data["level"], 0.4)
                factor_count += 1
        
        return total_risk / factor_count if factor_count > 0 else 0.5

    def _identify_green_flags(self, risk_factors: dict) -> list:
        """Identify positive indicators for deployment"""
        green_flags = []
        
        for factor_name, factor_data in risk_factors.items():
            if isinstance(factor_data, dict) and factor_data.get("level") == "low":
                green_flags.append(f"{factor_name}: {factor_data.get('reason', 'Low risk')}")
        
        return green_flags

    def _identify_red_flags(self, risk_factors: dict) -> list:
        """Identify concerning indicators for deployment"""
        red_flags = []
        
        for factor_name, factor_data in risk_factors.items():
            if isinstance(factor_data, dict) and factor_data.get("level") == "high":
                red_flags.append(f"{factor_name}: {factor_data.get('reason', 'High risk')}")
        
        return red_flags

    def _suggest_mitigation_strategies(self, risk_factors: dict) -> list:
        """Suggest strategies to mitigate identified risks"""
        strategies = []
        
        for factor_name, factor_data in risk_factors.items():
            if isinstance(factor_data, dict) and factor_data.get("level") in ["high", "medium"]:
                if "activity" in factor_name:
                    strategies.append("Consider gradual rollout or feature flags for high-activity periods")
                elif "review" in factor_name:
                    strategies.append("Enhance code review process and require multiple approvals")
                elif "testing" in factor_name:
                    strategies.append("Increase test coverage before deployment")
                elif "critical" in factor_name:
                    strategies.append("Extra validation and monitoring for critical system changes")
        
        return strategies

    def _is_recent_commit(self, commit: dict, days: int = 7) -> bool:
        """Check if a commit is recent (within specified days)"""
        try:
            commit_date = datetime.fromisoformat(commit["commit"]["author"]["date"].replace('Z', '+00:00'))
            now = datetime.now(commit_date.tzinfo)
            return (now - commit_date).days <= days
        except Exception:
            return False
