"""Harness tooling & MCP subsystem exports and default registry builder."""

from __future__ import annotations

from typing import Optional

from .automation_tools import register_automation_tools
from .filesystem import register_filesystem_tools
from .git_tools import register_git_tools
from .image_tools import register_image_tools
from .mcp_manager import MCPManager
from .memory_tools import register_memory_tools
from .plan_tools import register_plan_tools
from .registry import ToolContext, ToolRegistry, ToolSpec
from .shell import register_shell_tools
from .subagent import register_subagent_tools
from .web_browser import BrowserManager, register_web_and_browser_tools


def build_default_registry(
    auto_approve_shell: bool = False,
    auto_approve_browser: bool = True,
    registry: Optional[ToolRegistry] = None,
) -> ToolRegistry:
    """Create (or populate) a ToolRegistry with all built-in harness tools."""
    reg = registry if registry is not None else ToolRegistry()
    register_filesystem_tools(reg)
    register_shell_tools(reg, auto_approve_shell=auto_approve_shell)
    register_web_and_browser_tools(reg, auto_approve_browser=auto_approve_browser)
    register_memory_tools(reg)
    register_image_tools(reg)
    register_git_tools(reg)
    register_plan_tools(reg)
    register_subagent_tools(reg)
    register_automation_tools(reg)
    return reg


__all__ = [
    "BrowserManager",
    "MCPManager",
    "ToolContext",
    "ToolRegistry",
    "ToolSpec",
    "build_default_registry",
]
