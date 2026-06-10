"""
src/agent/software_engineer.py
──────────────────────────────────────────────────────────────────────────────
Software Engineering Agent.
Provides repository structural analysis, code refactoring, test autogeneration,
API documentation drafting, and pull request reviews.
"""

import logging
import os
from typing import Any, Dict, List

from src.agent.ollama_client import OllamaClient
from src.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class SoftwareEngineeringAgent(BaseTool):
    """
    Software Engineering Agent Tool that automates repo analysis, coding, refactoring,
    writing test suites, generating doc READMEs, and reviewing PR diff blocks.
    """

    def __init__(self, ollama_client: OllamaClient, model: str = "llama3"):
        self.ollama = ollama_client
        self.model = model

    @property
    def name(self) -> str:
        return "swe_agent"

    @property
    def description(self) -> str:
        return (
            "Performs software engineering tasks: analyzes codebase layout, refactors "
            "code, generates unit tests, compiles documentation, and reviews PR diffs."
        )

    @property
    def args_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["analyze_repo", "generate_code", "refactor_code", "create_tests", "generate_docs", "review_pr"]
                },
                "repo_path": {"type": "string"},
                "code": {"type": "string"},
                "diff_content": {"type": "string"},
                "prompt": {"type": "string"}
            },
            "required": ["action"]
        }

    def execute(self, action: str, **kwargs) -> ToolResult:
        """Executes the targeted software engineering action."""
        try:
            if action == "analyze_repo":
                path = kwargs.get("repo_path")
                if not path or not os.path.exists(path):
                    return ToolResult.fail(f"Missing or invalid repository path: {path}")
                res = self.analyze_repo(path)
                return ToolResult.ok(res)

            elif action == "generate_code":
                prompt = kwargs.get("prompt")
                if not prompt:
                    return ToolResult.fail("Action 'generate_code' requires a 'prompt' string.")
                res = self.generate_code(prompt)
                return ToolResult.ok(res)

            elif action == "refactor_code":
                code = kwargs.get("code")
                if not code:
                    return ToolResult.fail("Action 'refactor_code' requires a 'code' block.")
                res = self.refactor_code(code)
                return ToolResult.ok(res)

            elif action == "create_tests":
                code = kwargs.get("code")
                if not code:
                    return ToolResult.fail("Action 'create_tests' requires the target source 'code' block.")
                res = self.create_tests(code)
                return ToolResult.ok(res)

            elif action == "generate_docs":
                code = kwargs.get("code")
                if not code:
                    return ToolResult.fail("Action 'generate_docs' requires the target source 'code' block.")
                res = self.generate_docs(code)
                return ToolResult.ok(res)

            elif action == "review_pr":
                diff = kwargs.get("diff_content")
                if not diff:
                    return ToolResult.fail("Action 'review_pr' requires a Git unified 'diff_content' string.")
                res = self.review_pr(diff)
                return ToolResult.ok(res)

            else:
                return ToolResult.fail(f"Unsupported action: {action}")

        except Exception as exc:
            logger.error("SWE Agent action '%s' failed: %s", action, exc)
            return ToolResult.fail(str(exc))

    def analyze_repo(self, repo_path: str) -> str:
        """Recursively parses repository directory structure and returns file tree overview."""
        tree_lines = []
        for root, dirs, files in os.walk(repo_path):
            # Prune hidden folders and vendor packages to prevent noise
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("node_modules", "venv", "env", "__pycache__")]
            
            level = root.replace(repo_path, '').count(os.sep)
            indent = ' ' * 4 * level
            tree_lines.append(f"{indent}📁 {os.path.basename(root)}/")
            subindent = ' ' * 4 * (level + 1)
            for f in files:
                if f.endswith((".py", ".java", ".cpp", ".c", ".h", ".js", ".ts", ".html", ".css", ".md", ".yaml", ".json")):
                    tree_lines.append(f"{subindent}📄 {f}")

        tree_str = "\n".join(tree_lines)
        system_prompt = (
            "You are a Software Architect.\n"
            "Analyze the following repository structure. Summarize the codebase layout, identify "
            "the architectural pattern (e.g. MVC, modular, monolithic), and describe the purpose of key packages."
        )
        return self._query_llm(system_prompt, f"Repository Structure:\n{tree_str}")

    def generate_code(self, prompt: str) -> str:
        """Generates clear, modular source code."""
        system_prompt = (
            "You are a Software Engineer.\n"
            "Generate production-ready, highly optimized, and commented code solving the prompt request. "
            "Explain the architectural decision briefly before returning the code block."
        )
        return self._query_llm(system_prompt, prompt)

    def refactor_code(self, code: str) -> str:
        """Refactors code blocks to optimize complexity, styles, and memory allocation."""
        system_prompt = (
            "You are a Refactoring Expert.\n"
            "Optimize the provided code to improve readability, efficiency, time/space complexity, "
            "and style compliance. Return the refactored code block along with a description of changes."
        )
        return self._query_llm(system_prompt, code)

    def create_tests(self, code: str) -> str:
        """Autogenerates comprehensive unit tests for a target module."""
        system_prompt = (
            "You are a Quality Assurance Automation Engineer.\n"
            "Write a complete suite of unit tests for the provided code block using the standard framework "
            "(e.g., unittest for Python, JUnit for Java, GoogleTest for C++). Make sure to cover edge cases, "
            "null inputs, and negative test paths."
        )
        return self._query_llm(system_prompt, code)

    def generate_docs(self, code: str) -> str:
        """Compiles clean API documentation or markdown READMEs."""
        system_prompt = (
            "You are a Technical Writer.\n"
            "Write a detailed API documentation manual explaining class inputs, output signatures, "
            "raised exceptions, and code usage examples."
        )
        return self._query_llm(system_prompt, code)

    def review_pr(self, diff_content: str) -> str:
        """Scans Git unified diff lines to flag syntax errors, design bugs, or style guidelines violations."""
        system_prompt = (
            "You are a Senior Code Reviewer. Review the provided git diff block.\n"
            "Identify bugs, security issues, performance concerns, or style guide deviations. "
            "Provide feedback with line numbers and refactoring recommendations where applicable."
        )
        return self._query_llm(system_prompt, diff_content)

    def _query_llm(self, system_prompt: str, user_content: str) -> str:
        """Queries Ollama client with structured engineering prompt messages."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        response = self.ollama.generate_chat_response(messages=messages, model=self.model)
        return response.strip()
