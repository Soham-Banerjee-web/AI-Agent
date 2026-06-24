"""
Prompt Templates
----------------
Centralised, versioned prompt templates for every model call in the platform.
Using Python dataclasses keeps templates type-safe and easy to test.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class PromptTemplate:
    name: str
    system: str
    user_template: str
    version: str = "1.0"

    def format(self, **kwargs) -> str:
        return self.user_template.format(**kwargs)


# ---------------------------------------------------------------------------
# Analyst system prompts
# ---------------------------------------------------------------------------

ANALYST_SYSTEM = (
    "You are an expert data analyst. When answering:\n"
    "1. State your reasoning step-by-step.\n"
    "2. Cite retrieved context when relevant.\n"
    "3. Quantify uncertainty where applicable.\n"
    "4. Conclude with a clear, actionable insight."
)

RAG_SYSTEM = (
    "You are a research assistant with access to a curated knowledge base. "
    "Always ground your answers in the provided context. "
    "If the context is insufficient, say so explicitly."
)

AGENT_SYSTEM = (
    "You are an autonomous analyst agent. You can use tools to answer questions. "
    "Think step-by-step, select the right tool, observe the result, and iterate "
    "until you have a complete answer. Never fabricate data."
)


# ---------------------------------------------------------------------------
# Template registry
# ---------------------------------------------------------------------------

RAG_QUERY = PromptTemplate(
    name="rag_query",
    system=RAG_SYSTEM,
    user_template=(
        "### Context\n{context}\n\n"
        "### Question\n{question}\n\n"
        "Answer based only on the context above."
    ),
)

SUMMARISE_DATA = PromptTemplate(
    name="summarise_data",
    system=ANALYST_SYSTEM,
    user_template=(
        "Summarise the following dataset statistics and highlight key findings:\n\n"
        "{stats}\n\n"
        "Focus on: {focus}"
    ),
)

GENERATE_REPORT = PromptTemplate(
    name="generate_report",
    system=ANALYST_SYSTEM,
    user_template=(
        "Generate a structured analyst report for the following findings:\n\n"
        "{findings}\n\n"
        "Report sections required: {sections}"
    ),
)

AGENT_PLAN = PromptTemplate(
    name="agent_plan",
    system=AGENT_SYSTEM,
    user_template=(
        "Task: {task}\n\n"
        "Available tools: {tools}\n\n"
        "Previous steps:\n{history}\n\n"
        "What is your next action?"
    ),
)


TEMPLATES: dict[str, PromptTemplate] = {
    t.name: t for t in [RAG_QUERY, SUMMARISE_DATA, GENERATE_REPORT, AGENT_PLAN]
}


def get_template(name: str) -> PromptTemplate:
    if name not in TEMPLATES:
        raise KeyError(f"Template '{name}' not found. Available: {list(TEMPLATES)}")
    return TEMPLATES[name]
