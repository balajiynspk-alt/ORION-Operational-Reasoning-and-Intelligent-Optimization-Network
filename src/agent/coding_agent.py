"""
src/agent/coding_agent.py
──────────────────────────────────────────────────────────────────────────────
ORION Coding Agent.
Provides code generation, debugging, review, algorithm explanation, and
doc generation for Python, Java, C, and C++.
"""

import logging
from typing import Any, Dict, List

from src.agent.ollama_client import OllamaClient
from src.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class CodingAgent(BaseTool):
    """
    Coding Agent Tool that automates code generation, debugging, explanation,
    DSA problem solving, project review, and documentation.
    """

    def __init__(self, ollama_client: OllamaClient, model: str = "llama3"):
        self.ollama = ollama_client
        self.model = model

    @property
    def name(self) -> str:
        return "coding_agent"

    @property
    def description(self) -> str:
        return (
            "Performs programming tasks: generates code, debugs errors, explains "
            "algorithms, solves DSA, reviews files, and writes docstrings. "
            "Supports Python, Java, C, and C++."
        )

    @property
    def args_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["generate", "debug", "explain", "solve_dsa", "review", "document"]
                },
                "language": {
                    "type": "string",
                    "enum": ["python", "java", "c", "c++"]
                },
                "prompt": {"type": "string"},
                "code": {"type": "string"},
                "error_message": {"type": "string"},
                "problem_statement": {"type": "string"},
                "file_contents": {"type": "string"}
            },
            "required": ["action"]
        }

    def execute(self, action: str, **kwargs) -> ToolResult:
        """Executes the targeted programming action using prompt templates."""
        language = kwargs.get("language", "python").lower()
        
        try:
            if action == "generate":
                prompt = kwargs.get("prompt")
                if not prompt:
                    return ToolResult.fail("Missing 'prompt' argument for code generation.")
                res = self.generate_code(language, prompt)
                return ToolResult.ok(res)

            elif action == "debug":
                code = kwargs.get("code")
                error_msg = kwargs.get("error_message", "")
                if not code:
                    return ToolResult.fail("Missing 'code' argument for debugging.")
                res = self.debug_code(language, code, error_msg)
                return ToolResult.ok(res)

            elif action == "explain":
                prompt = kwargs.get("prompt")  # name of algorithm
                if not prompt:
                    return ToolResult.fail("Missing 'prompt' specifying the algorithm to explain.")
                res = self.explain_algorithm(prompt)
                return ToolResult.ok(res)

            elif action == "solve_dsa":
                problem = kwargs.get("problem_statement")
                if not problem:
                    return ToolResult.fail("Missing 'problem_statement' for DSA solving.")
                res = self.solve_dsa(language, problem)
                return ToolResult.ok(res)

            elif action == "review":
                contents = kwargs.get("file_contents")
                if not contents:
                    return ToolResult.fail("Missing 'file_contents' for code review.")
                res = self.review_project(language, contents)
                return ToolResult.ok(res)

            elif action == "document":
                code = kwargs.get("code")
                if not code:
                    return ToolResult.fail("Missing 'code' for document generation.")
                res = self.generate_documentation(language, code)
                return ToolResult.ok(res)

            else:
                return ToolResult.fail(f"Unsupported action: {action}")

        except Exception as exc:
            logger.error("Coding Agent action '%s' failed: %s", action, exc)
            return ToolResult.fail(str(exc))

    def generate_code(self, language: str, prompt: str) -> str:
        """Generates clean code for a prompt."""
        system_prompt = (
            f"You are an expert software engineer writing {language.upper()} code.\n"
            "Generate clean, compilable, and highly optimized code.\n"
            "Include inline comments explaining critical sections. Return ONLY the code block."
        )
        return self._query_llm(system_prompt, prompt)

    def debug_code(self, language: str, code: str, error_message: str) -> str:
        """Corrects code according to a compile or runtime error message."""
        system_prompt = (
            f"You are an expert debugger for {language.upper()}.\n"
            "Identify the bug in the provided code, correct it, and return ONLY the fixed code block."
        )
        user_prompt = f"Buggy Code:\n```\n{code}\n```\n\nError Message:\n{error_message}"
        return self._query_llm(system_prompt, user_prompt)

    def explain_algorithm(self, algorithm_name: str) -> str:
        """Explains an algorithm, detail its time/space complexity."""
        system_prompt = (
            "You are an Computer Science professor.\n"
            "Explain the requested algorithm clearly. Provide time and space complexity analysis "
            "along with a brief pseudocode block."
        )
        return self._query_llm(system_prompt, f"Algorithm to explain: {algorithm_name}")

    def solve_dsa(self, language: str, problem_statement: str) -> str:
        """Produces optimized solutions for Data Structures & Algorithms challenges."""
        system_prompt = (
            f"You are an expert competitive programmer. Solve the DSA problem in {language.upper()}.\n"
            "Provide the most optimal approach (explain time/space complexity) followed by clean, "
            "bug-free code matching all edge cases."
        )
        return self._query_llm(system_prompt, problem_statement)

    def review_project(self, language: str, file_contents: str) -> str:
        """Flags styling issues, security vulnerabilities, or performance bottlenecks."""
        system_prompt = (
            f"You are a Principal Code Reviewer. Review this {language.upper()} file.\n"
            "Flag performance bottlenecks, memory leaks (especially C/C++ pointers), style guide deviations, "
            "and security issues. Provide clear recommendations for improvements."
        )
        return self._query_llm(system_prompt, file_contents)

    def generate_documentation(self, language: str, code: str) -> str:
        """Generates inline docstrings and documentation formats (e.g. Sphinx/Javadoc)."""
        system_prompt = (
            f"You are a technical writer. Write complete API documentation for the provided {language.upper()} code.\n"
            "Add standard headers, docstrings, parameter descriptions, and return value descriptions. "
            "Return the code containing documentation."
        )
        return self._query_llm(system_prompt, code)

    def _query_llm(self, system_prompt: str, user_content: str) -> str:
        """Queries Ollama client with structured messages."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        response = self.ollama.generate_chat_response(messages=messages, model=self.model)
        return response.strip()
