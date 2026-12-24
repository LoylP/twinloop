"""The solver's tools."""

from __future__ import annotations

from smolagents import Tool

from .context import ToolContext
from .files import file_tools
from .web import video_tools, web_tools

__all__ = ["ToolContext", "build_tools"]


def build_tools(ctx: ToolContext, names: tuple[str, ...]) -> list[Tool]:
    """Create the named tools, bound to one question."""
    available = web_tools(ctx) | video_tools(ctx) | file_tools(ctx)
    return [available[name] for name in names]
