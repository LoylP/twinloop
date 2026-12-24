"""The inner loop: one fresh smolagents CodeAgent per attempt."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from smolagents import CodeAgent, LogLevel
from smolagents.agents import EMPTY_PROMPT_TEMPLATES
from smolagents.memory import ActionStep
from smolagents.models import ChatMessage, MessageRole
from smolagents.utils import AgentGenerationError

from .answer import Answer, parse_answer
from .budget import LimitReached
from .llm import FatalModelError, ModelError, SolverModel
from .prompts import FORCED_FINAL, SYSTEM
from .router import Route
from .safety import AGENT_IMPORTS, GuardedExecutor
from .tools import ToolContext, build_tools

# What one step may print. Each tool result is already capped at 6,000 characters.
PRINT_CAP = 12_000


@dataclass(frozen=True)
class Attempt:
    answer: Answer
    steps: int
    forced: bool = False
    error: str = ""


class SolverAgent(CodeAgent):
    """CodeAgent whose forced final answer keeps the cached prefix and never hides errors."""

    def provide_final_answer(self, task: str) -> ChatMessage:
        messages = self.write_memory_to_messages()
        content = [{"type": "text", "text": FORCED_FINAL + task}]
        messages.append(ChatMessage(role=MessageRole.USER, content=content))
        return self.model.generate(messages, final=True)


def build_agent(route: Route, ctx: ToolContext) -> SolverAgent:
    templates = copy.deepcopy(EMPTY_PROMPT_TEMPLATES)
    templates["system_prompt"] = SYSTEM

    def record(step: ActionStep) -> None:
        ctx.trace(
            "step",
            number=step.step_number,
            output=step.model_output,
            observations=step.observations,
            error=str(step.error) if step.error else "",
        )

    agent = SolverAgent(
        tools=build_tools(ctx, route.tools),
        model=SolverModel(ctx.llm, ctx.budget, frozenset(route.tools) | {"final_answer"}),
        prompt_templates=templates,
        instructions=route.note,
        max_steps=ctx.settings.max_steps,
        verbosity_level=LogLevel.OFF,
        step_callbacks=[record],
        executor=GuardedExecutor(PRINT_CAP),
    )
    agent.authorized_imports = list(AGENT_IMPORTS)  # the library adds more to the prompt
    return agent


def solve(task: str, route: Route, ctx: ToolContext) -> Attempt:
    """Run one attempt. Raises FatalModelError or ModelError; limits lead to a forced answer."""
    agent = build_agent(route, ctx)
    ctx.budget.hold_final()
    forced, error = False, ""
    raw: Any = ""
    try:
        try:
            raw = agent.run(task)
            forced = not any(
                isinstance(step, ActionStep) and step.is_final_answer for step in agent.memory.steps
            )
            error = "step limit" if forced else ""
        except AgentGenerationError as exc:
            cause = exc.__cause__
            if isinstance(cause, FatalModelError | ModelError):
                raise cause from None
            if not isinstance(cause, LimitReached):
                raise
            forced, error = True, str(cause)
            raw = agent.provide_final_answer(task).content
    except LimitReached as exc:  # not even the final call was affordable
        forced, error = True, str(exc)
    finally:
        ctx.budget.release_final()
    steps = sum(
        isinstance(s, ActionStep) and s.model_output is not None for s in agent.memory.steps
    )
    attempt = Attempt(parse_answer(raw), steps, forced, error)
    ctx.trace("attempt", answer=attempt.answer, steps=steps, forced=forced, error=error)
    return attempt
