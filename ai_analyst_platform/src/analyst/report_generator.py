"""
Report Generator
----------------
Produces structured analyst reports in Markdown and JSON.
Integrates the model, retriever, and data analyzer to generate
evidence-backed reports with citations.

Usage:
    rg = ReportGenerator(model_client, retriever)
    report = rg.generate(
        title="Q3 Revenue Analysis",
        data_summary=analyzer.summary(),
        questions=["What drove the decline?", "Which regions underperformed?"],
    )
    print(report.markdown)
    report.save("reports/q3_revenue.md")
"""

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class Report:
    title: str
    timestamp: float = field(default_factory=time.time)
    executive_summary: str = ""
    sections: list[dict] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    @property
    def markdown(self) -> str:
        lines = [f"# {self.title}", ""]
        ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.timestamp))
        lines += [f"*Generated: {ts}*", ""]

        if self.executive_summary:
            lines += ["## Executive Summary", "", self.executive_summary, ""]

        for section in self.sections:
            lines += [f"## {section['heading']}", "", section["content"], ""]

        if self.citations:
            lines += ["## References", ""]
            for i, cite in enumerate(self.citations, 1):
                lines.append(f"{i}. [{cite.get('source', 'unknown')}] {cite.get('text', '')[:80]}")

        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps(
            {
                "title": self.title,
                "timestamp": self.timestamp,
                "executive_summary": self.executive_summary,
                "sections": self.sections,
                "citations": self.citations,
                "metadata": self.metadata,
            },
            indent=2,
        )

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        ext = Path(path).suffix
        if ext == ".json":
            with open(path, "w") as f:
                f.write(self.to_json())
        else:
            with open(path, "w") as f:
                f.write(self.markdown)
        logger.info(f"Report saved → {path}")


class ReportGenerator:
    """
    Orchestrates model, retriever, and data analyzer to produce reports.
    """

    def __init__(self, model_client, retriever=None):
        self.model = model_client
        self.retriever = retriever

    # ------------------------------------------------------------------
    # Main generation
    # ------------------------------------------------------------------

    def generate(
        self,
        title: str,
        questions: list[str],
        data_summary: Optional[str] = None,
        extra_context: Optional[str] = None,
    ) -> Report:
        """
        Generate a structured report by answering each question using
        the model + optional RAG retrieval.
        """
        report = Report(title=title)
        citations: list[dict] = []

        # Build executive summary from all questions together
        exec_prompt = self._build_exec_prompt(title, questions, data_summary)
        exec_response = self.model.complete(exec_prompt)
        report.executive_summary = exec_response.content

        # Answer each question as a section
        for question in questions:
            context = ""
            if self.retriever:
                docs = self.retriever.retrieve(question, top_k=3)
                context = self.retriever.format_context(docs)
                for doc in docs:
                    citations.append(
                        {"source": doc.get("metadata", {}).get("source", "kb"), "text": doc["text"][:80]}
                    )

            section_prompt = self._build_section_prompt(question, context, data_summary)
            section_response = self.model.complete(section_prompt)
            report.sections.append(
                {"heading": question, "content": section_response.content}
            )

        report.citations = citations
        report.metadata = {
            "questions": len(questions),
            "has_data": data_summary is not None,
            "has_retrieval": self.retriever is not None,
        }
        return report

    # ------------------------------------------------------------------
    # RAG-only Q&A
    # ------------------------------------------------------------------

    def ask(self, question: str, top_k: int = 4) -> str:
        """Answer a single question using RAG + model."""
        context = ""
        if self.retriever:
            docs = self.retriever.retrieve(question, top_k=top_k)
            context = self.retriever.format_context(docs)

        prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer based on the context above. Be precise and cite the source number."
        )
        response = self.model.complete(prompt)
        return response.content

    # ------------------------------------------------------------------
    # Prompt builders
    # ------------------------------------------------------------------

    def _build_exec_prompt(
        self, title: str, questions: list[str], data_summary: Optional[str]
    ) -> str:
        parts = [f"Write a concise executive summary for a report titled: '{title}'."]
        if data_summary:
            parts.append(f"\nData overview:\n{data_summary[:800]}")
        parts.append(f"\nThe report answers: {'; '.join(questions)}")
        parts.append("\nKeep the summary to 3-4 sentences.")
        return "\n".join(parts)

    def _build_section_prompt(
        self, question: str, context: str, data_summary: Optional[str]
    ) -> str:
        parts = []
        if context:
            parts.append(f"### Retrieved Context\n{context}")
        if data_summary:
            parts.append(f"### Data Summary\n{data_summary[:600]}")
        parts.append(f"### Question\n{question}")
        parts.append(
            "Provide a detailed, evidence-based answer. "
            "Reference context sources by number where applicable."
        )
        return "\n\n".join(parts)
