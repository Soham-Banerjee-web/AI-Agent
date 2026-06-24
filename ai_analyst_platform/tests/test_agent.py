"""
Tests for agent tools and data analyzer (no API key required).
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import pandas as pd
from src.agent.tools import (
    execute_calculator,
    execute_data_summariser,
    execute_python_sandbox,
    execute_report_writer,
    dispatch_tool,
)
from src.agent.memory import ConversationMemory, EpisodicMemory
from src.analyst.data_analyzer import DataAnalyzer


# -----------------------------------------------------------------------
# Tool executor tests
# -----------------------------------------------------------------------

class TestCalculator:
    def test_basic_arithmetic(self):
        r = execute_calculator("2 + 2 * 10")
        assert r["result"] == 22

    def test_power(self):
        r = execute_calculator("2 ** 8")
        assert r["result"] == 256

    def test_sqrt(self):
        r = execute_calculator("sqrt(144)")
        assert r["result"] == 12.0

    def test_invalid_expression(self):
        r = execute_calculator("import os")
        assert "error" in r


class TestDataSummariser:
    def test_basic_stats(self):
        r = execute_data_summariser([1, 2, 3, 4, 5])
        assert r["count"] == 5
        assert r["mean"] == 3.0
        assert r["min"] == 1
        assert r["max"] == 5

    def test_empty_data(self):
        r = execute_data_summariser([])
        assert "error" in r


class TestPythonSandbox:
    def test_simple_print(self):
        r = execute_python_sandbox("print(sum(range(10)))")
        assert "45" in r["output"]

    def test_blocked_import(self):
        r = execute_python_sandbox("import os; print(os.listdir('/'))")
        assert "error" in r

    def test_list_operations(self):
        r = execute_python_sandbox("data=[3,1,4,1,5]; print(sorted(data))")
        assert "error" not in r


class TestReportWriter:
    def test_generates_markdown(self):
        r = execute_report_writer(
            title="Test Report",
            findings=["Revenue declined", "Churn increased"],
            recommendations=["Invest in retention"],
            summary="Performance was below expectations.",
        )
        md = r["report"]
        assert "# Test Report" in md
        assert "Revenue declined" in md
        assert "Invest in retention" in md

    def test_no_recommendations(self):
        r = execute_report_writer(title="Min Report", findings=["Finding 1"])
        assert "# Min Report" in r["report"]


class TestDispatch:
    def test_dispatch_calculator(self):
        result_json = dispatch_tool("calculator", {"expression": "3 * 7"})
        import json
        r = json.loads(result_json)
        assert r["result"] == 21

    def test_dispatch_unknown_tool(self):
        import json
        r = json.loads(dispatch_tool("nonexistent", {}))
        assert "error" in r


# -----------------------------------------------------------------------
# Memory tests
# -----------------------------------------------------------------------

class TestConversationMemory:
    def test_add_and_retrieve(self):
        mem = ConversationMemory(max_turns=3)
        mem.add_user("Hello")
        mem.add_assistant("Hi there!")
        history = mem.get_history()
        assert len(history) == 2
        assert history[0]["role"] == "user"

    def test_trimming(self):
        mem = ConversationMemory(max_turns=2)
        for i in range(5):
            mem.add_user(f"msg {i}")
            mem.add_assistant(f"reply {i}")
        # Should keep only last 2 turns = 4 messages
        assert len(mem.get_history()) == 4

    def test_clear(self):
        mem = ConversationMemory()
        mem.add_user("test")
        mem.clear()
        assert len(mem) == 0


class TestEpisodicMemory:
    def test_store_and_recall(self, tmp_path):
        mem = EpisodicMemory(path=str(tmp_path / "mem.json"))
        mem.store("Q3 revenue finding", "Revenue declined 12%.")
        results = mem.recall("Q3 revenue")
        assert len(results) == 1
        assert "Revenue declined" in results[0]["value"]

    def test_persistence(self, tmp_path):
        path = str(tmp_path / "mem.json")
        mem1 = EpisodicMemory(path=path)
        mem1.store("key1", "value1")
        mem2 = EpisodicMemory(path=path)
        assert "value1" in mem2.recall("key1")[0]["value"]


# -----------------------------------------------------------------------
# DataAnalyzer tests
# -----------------------------------------------------------------------

class TestDataAnalyzer:
    def setup_method(self):
        self.analyzer = DataAnalyzer()
        df = pd.DataFrame({
            "revenue": [100, 120, 110, 90, 80, 95],
            "churn_rate": [4.0, 4.2, 4.5, 5.0, 6.0, 6.8],
            "region": ["US", "EU", "APAC", "US", "EU", "APAC"],
        })
        self.analyzer.load_dataframe(df, name="test_data")

    def test_shape(self):
        s = self.analyzer.shape()
        assert s["rows"] == 6
        assert s["columns"] == 3

    def test_describe_has_numeric_cols(self):
        desc = self.analyzer.describe()
        assert "revenue" in desc
        assert "churn_rate" in desc

    def test_trend_downward(self):
        trend = self.analyzer.detect_trends("revenue")
        assert trend["direction"] == "downward"

    def test_trend_upward(self):
        trend = self.analyzer.detect_trends("churn_rate")
        assert trend["direction"] == "upward"

    def test_anomaly_detection(self):
        result = self.analyzer.flag_anomalies("revenue")
        assert "anomaly_count" in result

    def test_summary_is_string(self):
        s = self.analyzer.summary()
        assert isinstance(s, str)
        assert "revenue" in s.lower()
