#!/usr/bin/env python3
"""
AI Analyst Platform – Interactive Entry Point
=============================================
Demonstrates all four capabilities in a single interactive session:
  1. Model Serving   – direct streaming chat with Claude
  2. Retrieval (RAG) – ask questions grounded in a knowledge base
  3. Agentic         – let the agent use tools to solve complex tasks
  4. Analyst Report  – generate a structured multi-section report

Run:
    python main.py

Environment:
    ANTHROPIC_API_KEY must be set (in .env or environment).
"""

import json
import logging
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Bootstrap environment
# ---------------------------------------------------------------------------

from dotenv import load_dotenv
load_dotenv()

if not os.environ.get("ANTHROPIC_API_KEY"):
    print("ERROR: ANTHROPIC_API_KEY is not set. Please add it to .env or your environment.")
    sys.exit(1)

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "WARNING"))

# ---------------------------------------------------------------------------
# Platform imports
# ---------------------------------------------------------------------------

from src.serving.model_client import ModelClient
from src.serving.prompt_templates import ANALYST_SYSTEM
from src.retrieval.embedder import Embedder
from src.retrieval.vector_store import VectorStore
from src.retrieval.retriever import Retriever
from src.agent.tools import TOOL_SCHEMAS
from src.agent.planner import AgentPlanner
from src.agent.memory import ConversationMemory, EpisodicMemory
from src.analyst.data_analyzer import DataAnalyzer
from src.analyst.report_generator import ReportGenerator
from src.analyst.dashboard import Dashboard, console


# ---------------------------------------------------------------------------
# Platform bootstrap
# ---------------------------------------------------------------------------

def build_platform():
    """Initialise and wire together all platform components."""
    dash = Dashboard()
    dash.show_welcome()

    with dash.spinner("Loading models and knowledge base…"):
        # Model serving
        model = ModelClient(system_prompt=ANALYST_SYSTEM)

        # Retrieval pipeline
        embedder = Embedder()
        vector_store = VectorStore(embedder)
        retriever = Retriever(vector_store)

        # Load sample knowledge base
        kb_path = Path("data/sample_docs.json")
        if kb_path.exists():
            with open(kb_path) as f:
                docs = json.load(f)
            retriever.index_documents(docs)
            dash.success(f"Knowledge base loaded: {len(docs)} documents")
        else:
            dash.warning("No knowledge base found at data/sample_docs.json")

        # Agent
        agent = AgentPlanner(model, tools=TOOL_SCHEMAS, retriever=retriever)

        # Analyst tools
        report_gen = ReportGenerator(model, retriever=retriever)
        memory = ConversationMemory(max_turns=12)
        episodic = EpisodicMemory("data/memory.json")

    return dash, model, retriever, agent, report_gen, memory, episodic


# ---------------------------------------------------------------------------
# Mode handlers
# ---------------------------------------------------------------------------

def mode_chat(dash, model, memory):
    """Direct conversational chat with streaming."""
    dash.info("Chat mode – streaming responses. Type 'back' to return to menu.\n")
    while True:
        user_input = dash.prompt()
        if user_input.lower() in ("back", "exit", "quit"):
            break
        memory.add_user(user_input)
        full = dash.stream_response(
            model.stream(user_input, conversation_history=memory.get_history()[:-1]),
            title="Claude"
        )
        memory.add_assistant(full)
        dash.show_token_usage(model.total_tokens_used)


def mode_rag(dash, retriever, model):
    """RAG-grounded Q&A."""
    dash.info("RAG mode – answers grounded in the knowledge base. Type 'back' to return.\n")
    report_gen = ReportGenerator(model, retriever=retriever)
    while True:
        question = dash.prompt("Question")
        if question.lower() in ("back", "exit", "quit"):
            break
        with dash.spinner("Searching knowledge base…"):
            answer = report_gen.ask(question)
        dash.show_response(answer, title="RAG Answer")


def mode_agent(dash, agent):
    """Agentic task solving with tool use."""
    dash.info(
        "Agent mode – I will use tools (calculator, code, search, reports) to solve tasks. "
        "Type 'back' to return.\n"
    )
    while True:
        task = dash.prompt("Task")
        if task.lower() in ("back", "exit", "quit"):
            break
        with dash.spinner(f"Agent working on: {task[:50]}…"):
            result = agent.run(task)
        dash.show_agent_trace(result)


def mode_report(dash, model, retriever):
    """Generate a structured analyst report."""
    dash.info("Report mode – I'll generate a full analyst report.\n")

    title = dash.prompt("Report title")
    if not title or title.lower() in ("back", "exit"):
        return

    console.print("[dim]Enter report questions (one per line, blank line to finish):[/dim]")
    questions = []
    while True:
        q = dash.prompt("  Q")
        if not q:
            break
        questions.append(q)

    if not questions:
        dash.warning("No questions provided. Using defaults.")
        questions = [
            "What are the key financial trends?",
            "What are the main risks and their drivers?",
            "What strategic actions are recommended?",
        ]

    with dash.spinner("Generating report…"):
        report_gen = ReportGenerator(model, retriever=retriever)
        report = report_gen.generate(title=title, questions=questions)

    dash.show_report(report)

    save_path = f"reports/{title.lower().replace(' ', '_')}.md"
    report.save(save_path)
    dash.success(f"Report saved → {save_path}")


def mode_data(dash, model):
    """Analyse a data file."""
    dash.info("Data mode – paste a CSV path to analyse.\n")
    path = dash.prompt("CSV path (or 'demo' for built-in demo)")

    analyzer = DataAnalyzer()
    if path.lower() == "demo":
        import pandas as pd, numpy as np
        np.random.seed(42)
        df = pd.DataFrame({
            "quarter": ["Q1", "Q2", "Q3", "Q4"] * 3,
            "region": ["Americas"] * 4 + ["EMEA"] * 4 + ["APAC"] * 4,
            "revenue": [4.2, 4.8, 4.1, 4.5, 2.1, 2.4, 2.0, 2.3, 1.5, 1.8, 1.7, 1.9],
            "churn_pct": [4.0, 3.8, 6.8, 5.2, 3.5, 3.2, 5.5, 4.1, 2.8, 2.5, 4.2, 3.1],
        })
        analyzer.load_dataframe(df, name="demo_dataset")
        dash.success("Demo dataset loaded (12 rows).")
    else:
        try:
            analyzer.load_csv(path)
            dash.success(f"Loaded: {analyzer.shape()}")
        except FileNotFoundError:
            dash.error(f"File not found: {path}")
            return

    dash.show_stats(analyzer.describe(), title="Descriptive Statistics")

    # Trend for first numeric column
    numeric_cols = analyzer.df.select_dtypes(include="number").columns.tolist()
    if numeric_cols:
        trend = analyzer.detect_trends(numeric_cols[0])
        dash.info(
            f"Trend ({numeric_cols[0]}): {trend['direction']} "
            f"({trend['pct_change_first_to_last']:+.1f}%)"
        )

    # LLM summary
    with dash.spinner("Generating AI data summary…"):
        from src.serving.prompt_templates import SUMMARISE_DATA
        prompt = SUMMARISE_DATA.format(
            stats=analyzer.summary(max_rows=3),
            focus="trends, anomalies, and business implications"
        )
        response = model.complete(prompt)
    dash.show_response(response.content, title="AI Data Insights")


# ---------------------------------------------------------------------------
# Main menu
# ---------------------------------------------------------------------------

MENU = {
    "1": ("💬  Chat          – conversational streaming chat", mode_chat),
    "2": ("🔍  RAG           – knowledge-base grounded Q&A", mode_rag),
    "3": ("🤖  Agent         – tool-using autonomous agent", mode_agent),
    "4": ("📊  Report        – generate analyst report", mode_report),
    "5": ("📈  Data          – analyse a CSV / dataframe", mode_data),
}


def show_menu(dash):
    console.print("\n[bold cyan]── Capabilities ─────────────────────[/bold cyan]")
    for key, (label, _) in MENU.items():
        console.print(f"  [bold]{key}[/bold]  {label}")
    console.print("  [bold]q[/bold]  Quit")
    console.print("[bold cyan]──────────────────────────────────────[/bold cyan]")


def main():
    dash, model, retriever, agent, report_gen, memory, episodic = build_platform()

    while True:
        show_menu(dash)
        choice = dash.prompt("Select").lower()

        if choice in ("q", "quit", "exit"):
            dash.show_token_usage(model.total_tokens_used)
            dash.success("Session ended.")
            break

        if choice == "1":
            mode_chat(dash, model, memory)
        elif choice == "2":
            mode_rag(dash, retriever, model)
        elif choice == "3":
            mode_agent(dash, agent)
        elif choice == "4":
            mode_report(dash, model, retriever)
        elif choice == "5":
            mode_data(dash, model)
        else:
            dash.warning(f"Unknown option: '{choice}'")


if __name__ == "__main__":
    main()
