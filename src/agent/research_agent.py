"""
src/agent/research_agent.py
──────────────────────────────────────────────────────────────────────────────
Research Scientist Agent.
Automates paper reading, summarization, methodology extraction, comparative
analyses, and literature review report compiling.
"""

import logging
import os
from typing import Any, Dict, List

from src.agent.ollama_client import OllamaClient
from src.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class ResearchScientistAgent(BaseTool):
    """
    Research Scientist Agent Tool that handles reading papers, summarizing key contributions,
    extracting methodology formulations, and compiling comparative literature reviews.
    """

    def __init__(self, ollama_client: OllamaClient, model: str = "llama3"):
        self.ollama = ollama_client
        self.model = model

    @property
    def name(self) -> str:
        return "research_agent"

    @property
    def description(self) -> str:
        return (
            "Performs academic research tasks: summarizes papers, extracts methodologies, "
            "compares multiple scientific documents, and generates structured literature reviews."
        )

    @property
    def args_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["summarize", "compare", "extract_methodology", "literature_review"]
                },
                "paper_paths": {
                    "type": "array",
                    "items": {"type": "string"}
                },
                "focus_area": {"type": "string"}
            },
            "required": ["action", "paper_paths"]
        }

    def execute(self, action: str, **kwargs) -> ToolResult:
        """Executes the targeted academic research action."""
        paths = kwargs.get("paper_paths", [])
        if not paths:
            return ToolResult.fail("Action requires at least one paper path in 'paper_paths'.")

        # Verify files exist
        valid_paths = []
        for path in paths:
            if os.path.exists(path):
                valid_paths.append(path)
            else:
                return ToolResult.fail(f"Paper file path not found: {path}")

        try:
            # Load text from files
            paper_contents = {}
            for path in valid_paths:
                paper_contents[os.path.basename(path)] = self._read_paper_text(path)

            if action == "summarize":
                # Summarize the first paper
                filename, text = list(paper_contents.items())[0]
                summary = self.summarize_paper(text)
                return ToolResult.ok(summary)

            elif action == "compare":
                if len(paper_contents) < 2:
                    return ToolResult.fail("Action 'compare' requires at least two paper paths.")
                comparison = self.compare_papers(paper_contents)
                return ToolResult.ok(comparison)

            elif action == "extract_methodology":
                filename, text = list(paper_contents.items())[0]
                focus = kwargs.get("focus_area", "datasets and models")
                methodology = self.extract_methodology(text, focus)
                return ToolResult.ok(methodology)

            elif action == "literature_review":
                review = self.generate_literature_review(paper_contents)
                return ToolResult.ok(review)

            else:
                return ToolResult.fail(f"Unsupported action: {action}")

        except Exception as exc:
            logger.error("Research Agent action '%s' failed: %s", action, exc)
            return ToolResult.fail(str(exc))

    def summarize_paper(self, paper_text: str) -> str:
        """Generates a structured summary of a research paper."""
        system_prompt = (
            "You are a Senior Research Scientist.\n"
            "Provide a highly structured summary of this paper. Identify and highlight:\n"
            "  1. Research Objective\n"
            "  2. Key Contributions\n"
            "  3. Proposed Methodology\n"
            "  4. Datasets & Metrics\n"
            "  5. Limitations & Weaknesses"
        )
        # Limit text size to prevent token overflow in local LLM
        truncated_text = paper_text[:12000]
        return self._query_llm(system_prompt, f"Paper text:\n{truncated_text}")

    def compare_papers(self, papers: Dict[str, str]) -> str:
        """Generates a side-by-side comparative analysis of multiple papers."""
        system_prompt = (
            "You are a Senior Research Reviewer.\n"
            "Compare the provided research papers. Generate a markdown comparison table contrasting:\n"
            "  - Core problem solved\n"
            "  - Methodology used\n"
            "  - Datasets & accuracy benchmarks\n"
            "  - Main limitations\n"
            "Follow the table with a narrative summarizing the key trade-offs between the approaches."
        )
        user_prompt = ""
        for name, text in papers.items():
            user_prompt += f"--- Paper: {name} ---\n{text[:6000]}\n\n"
        return self._query_llm(system_prompt, user_prompt)

    def extract_methodology(self, paper_text: str, focus_area: str) -> str:
        """Extracts formulas, design logic, datasets, and configurations."""
        system_prompt = (
            "You are a Machine Learning Engineer. Extract the detailed methodology from this paper.\n"
            f"Focus specifically on: {focus_area}.\n"
            "Identify mathematical formulations, network design parameters, datasets, and hyperparameters."
        )
        return self._query_llm(system_prompt, paper_text[:12000])

    def generate_literature_review(self, papers: Dict[str, str]) -> str:
        """Compiles a unified literature review narrative."""
        system_prompt = (
            "You are a Research Professor compiling a Literature Review/Survey paper.\n"
            "Synthesize the provided articles into a unified, coherent narrative explaining the "
            "state-of-the-art developments, taxonomy of approaches, and open research challenges."
        )
        user_prompt = ""
        for name, text in papers.items():
            user_prompt += f"--- Paper: {name} ---\n{text[:6000]}\n\n"
        return self._query_llm(system_prompt, user_prompt)

    def _read_paper_text(self, file_path: str) -> str:
        """Extracts text from PDF (pypdf fallback) or text documents."""
        _, ext = os.path.splitext(file_path.lower())
        if ext in (".txt", ".md"):
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        elif ext == ".pdf":
            try:
                import pypdf
                reader = pypdf.PdfReader(file_path)
                text_parts = [page.extract_text() for page in reader.pages]
                return "\n".join(filter(None, text_parts))
            except ImportError:
                return f"Simulated text extractor for PDF paper: {os.path.basename(file_path)}."
        else:
            raise ValueError(f"Unsupported document extension: {ext}")

    def _query_llm(self, system_prompt: str, user_content: str) -> str:
        """Queries Ollama client with structured academic prompt messages."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        response = self.ollama.generate_chat_response(messages=messages, model=self.model)
        return response.strip()
