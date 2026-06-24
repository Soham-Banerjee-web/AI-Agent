"""
Agent Tools
-----------
Tool definitions compatible with the Anthropic tool-use API.

Each tool has:
  - An Anthropic-format schema (for model declaration)
  - A Python executor function (called when the model uses the tool)

Available tools:
  - calculator       : evaluate arithmetic expressions
  - data_summariser  : compute stats on a JSON list of numbers
  - keyword_search   : search the retrieval index
  - python_sandbox   : execute safe Python snippets
  - report_writer    : format structured markdown reports
"""

import ast
import json
import math
import operator
import statistics
import logging
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tool schemas (Anthropic tool-use format)
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "name": "calculator",
        "description": (
            "Evaluates a mathematical expression and returns the numeric result. "
            "Supports +, -, *, /, **, sqrt, log, sin, cos, etc."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "A valid Python math expression, e.g. '2 ** 10 + sqrt(16)'",
                }
            },
            "required": ["expression"],
        },
    },
    {
        "name": "data_summariser",
        "description": (
            "Computes descriptive statistics (mean, median, std, min, max, percentiles) "
            "for a list of numbers."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "data": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "List of numeric values to summarise.",
                },
                "label": {
                    "type": "string",
                    "description": "Human-readable name for the dataset.",
                },
            },
            "required": ["data"],
        },
    },
    {
        "name": "keyword_search",
        "description": (
            "Searches the knowledge base for documents relevant to a query. "
            "Returns the top matching passages with their source metadata."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query."},
                "top_k": {
                    "type": "integer",
                    "description": "Number of results to return (default 3).",
                    "default": 3,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "python_sandbox",
        "description": (
            "Executes a short Python snippet in a restricted sandbox and returns stdout. "
            "Only safe builtins (print, range, len, sum, sorted, …) are available. "
            "Do NOT use for file I/O or imports."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute. Must use print() for output.",
                }
            },
            "required": ["code"],
        },
    },
    {
        "name": "report_writer",
        "description": (
            "Formats a structured analyst report in Markdown given title, findings, "
            "and optional recommendations."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "findings": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of key findings.",
                },
                "recommendations": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of recommendations.",
                },
                "summary": {"type": "string", "description": "Executive summary paragraph."},
            },
            "required": ["title", "findings"],
        },
    },
]


# ---------------------------------------------------------------------------
# Tool executors
# ---------------------------------------------------------------------------

_SAFE_MATH_ENV = {
    k: getattr(math, k) for k in dir(math) if not k.startswith("_")
}
_SAFE_MATH_ENV.update({"__builtins__": {}})


def execute_calculator(expression: str) -> dict:
    try:
        result = eval(expression, _SAFE_MATH_ENV)  # noqa: S307
        return {"result": result, "expression": expression}
    except Exception as e:
        return {"error": str(e)}


def execute_data_summariser(data: list[float], label: str = "dataset") -> dict:
    if not data:
        return {"error": "Empty data list."}
    try:
        n = len(data)
        mean = statistics.mean(data)
        median = statistics.median(data)
        std = statistics.stdev(data) if n > 1 else 0.0
        q1 = sorted(data)[n // 4]
        q3 = sorted(data)[3 * n // 4]
        return {
            "label": label,
            "count": n,
            "mean": round(mean, 4),
            "median": round(median, 4),
            "std": round(std, 4),
            "min": min(data),
            "max": max(data),
            "q1": q1,
            "q3": q3,
        }
    except Exception as e:
        return {"error": str(e)}


def execute_python_sandbox(code: str) -> dict:
    """Execute Python in a very restricted environment."""
    safe_builtins = {
        "print": print,
        "range": range,
        "len": len,
        "sum": sum,
        "sorted": sorted,
        "enumerate": enumerate,
        "zip": zip,
        "map": map,
        "filter": filter,
        "list": list,
        "dict": dict,
        "set": set,
        "str": str,
        "int": int,
        "float": float,
        "bool": bool,
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
    }
    import io, sys

    stdout_capture = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = stdout_capture
    try:
        exec(code, {"__builtins__": safe_builtins})  # noqa: S102
        output = stdout_capture.getvalue()
        return {"output": output}
    except Exception as e:
        return {"error": str(e)}
    finally:
        sys.stdout = old_stdout


def execute_report_writer(
    title: str,
    findings: list[str],
    recommendations: list[str] = None,
    summary: str = "",
) -> dict:
    lines = [f"# {title}\n"]
    if summary:
        lines += ["## Executive Summary\n", summary + "\n"]
    lines += ["## Key Findings\n"]
    for i, f in enumerate(findings, 1):
        lines.append(f"{i}. {f}")
    if recommendations:
        lines += ["\n## Recommendations\n"]
        for r in recommendations:
            lines.append(f"- {r}")
    return {"report": "\n".join(lines)}


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def dispatch_tool(name: str, inputs: dict, retriever=None) -> str:
    """
    Route a tool call to its executor. Returns a JSON string result.
    The *retriever* argument is optional — only needed for keyword_search.
    """
    try:
        if name == "calculator":
            result = execute_calculator(**inputs)
        elif name == "data_summariser":
            result = execute_data_summariser(**inputs)
        elif name == "keyword_search":
            if retriever is None:
                result = {"error": "No retriever configured."}
            else:
                docs = retriever.retrieve(inputs["query"], top_k=inputs.get("top_k", 3))
                result = {"results": [{"id": d["id"], "text": d["text"][:300]} for d in docs]}
        elif name == "python_sandbox":
            result = execute_python_sandbox(**inputs)
        elif name == "report_writer":
            result = execute_report_writer(**inputs)
        else:
            result = {"error": f"Unknown tool: {name}"}
    except Exception as e:
        result = {"error": str(e)}

    return json.dumps(result, indent=2)
