"""
ReAct Agent Planner
-------------------
Implements a Reason-Act-Observe loop using Claude's tool-use API.

The agent:
  1. Receives a task from the analyst
  2. Plans which tools to use (Reason)
  3. Calls tools via the Anthropic API (Act)
  4. Observes results and iterates (Observe)
  5. Returns a final answer when done

Usage:
    planner = AgentPlanner(model_client, tools=TOOL_SCHEMAS, retriever=retriever)
    result = planner.run("What was the average revenue for Q3 across all regions?")
    print(result.final_answer)
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Optional

from src.agent.tools import TOOL_SCHEMAS, dispatch_tool

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 8


@dataclass
class AgentStep:
    step_num: int
    thought: str
    tool_name: Optional[str] = None
    tool_input: Optional[dict] = None
    observation: Optional[str] = None


@dataclass
class AgentResult:
    task: str
    steps: list[AgentStep] = field(default_factory=list)
    final_answer: str = ""
    success: bool = False
    iterations: int = 0


class AgentPlanner:
    """
    ReAct agent that uses Claude tool-use to iteratively solve analyst tasks.
    """

    def __init__(self, model_client, tools: list = None, retriever=None):
        self.model = model_client
        self.tools = tools or TOOL_SCHEMAS
        self.retriever = retriever

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self, task: str) -> AgentResult:
        """
        Run the ReAct loop for the given task.
        Returns an AgentResult with steps and the final answer.
        """
        result = AgentResult(task=task)
        messages = []   # conversation history for the model

        # Initial user message
        messages.append({"role": "user", "content": task})

        for iteration in range(MAX_ITERATIONS):
            result.iterations = iteration + 1
            logger.debug(f"Agent iteration {iteration + 1}")

            # Ask the model what to do next
            response = self.model.complete_with_tools(
                user_message="",  # history already contains messages
                tools=self.tools,
                conversation_history=messages[:-1],  # exclude last (already queued)
            )

            # Append assistant message to history
            assistant_msg = {"role": "assistant", "content": response.content or ""}

            # ---- Did the model call a tool? ----
            if response.tool_calls:
                tool_call = response.tool_calls[0]   # handle one at a time
                step = AgentStep(
                    step_num=iteration + 1,
                    thought=response.content,
                    tool_name=tool_call["name"],
                    tool_input=tool_call["input"],
                )

                # Execute the tool
                observation = dispatch_tool(
                    tool_call["name"],
                    tool_call["input"],
                    retriever=self.retriever,
                )
                step.observation = observation
                result.steps.append(step)
                logger.info(f"Tool called: {tool_call['name']} → {observation[:120]}…")

                # Feed tool result back as a tool_result message
                messages.append({"role": "assistant", "content": response.content or ""})
                messages.append({
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_call["id"],
                            "content": observation,
                        }
                    ],
                })
                continue

            # ---- No tool call → model is done ----
            result.final_answer = response.content
            result.success = True
            result.steps.append(
                AgentStep(step_num=iteration + 1, thought=response.content)
            )
            break

        else:
            result.final_answer = (
                "Agent reached maximum iterations without a conclusive answer."
            )
            logger.warning("AgentPlanner hit MAX_ITERATIONS.")

        return result

    # ------------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------------

    def format_trace(self, result: AgentResult) -> str:
        """Return a human-readable trace of the agent's reasoning."""
        lines = [f"## Agent Trace: {result.task}\n"]
        for step in result.steps:
            lines.append(f"### Step {step.step_num}")
            if step.thought:
                lines.append(f"**Thought:** {step.thought}")
            if step.tool_name:
                lines.append(f"**Action:** `{step.tool_name}({json.dumps(step.tool_input)})`")
            if step.observation:
                lines.append(f"**Observation:**\n```\n{step.observation[:400]}\n```")
            lines.append("")

        lines.append(f"### Final Answer\n{result.final_answer}")
        return "\n".join(lines)
