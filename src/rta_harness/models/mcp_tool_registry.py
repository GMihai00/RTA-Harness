"""MCP tool and bound-argument registry for agents."""

from collections.abc import Callable
from copy import deepcopy
import logging

from fastmcp.client import Client
from mcp import Tool


class MCPToolRegistry:
    """Own registered MCP clients, argument bindings, and provider tools."""

    def __init__(self):
        self.clients: dict[str, Client] = {}
        self.bound_arguments: dict[str, dict[str, object]] = {}
        self.tools: list[object] = []

    def register(
        self,
        mcp_client: Client,
        tools: list[Tool],
        convert: Callable[[Tool], object],
        *,
        overwrite: bool = False,
        throw_on_collision: bool = False,
        bound_arguments: dict[str, object] | None = None,
    ) -> None:
        for tool in tools:
            if not overwrite and tool.name in self.clients:
                if throw_on_collision:
                    raise ValueError(f"Tool name collision for tool {tool.name}")
                logging.warning("Skipping registration of tool %s", tool.name)
                continue

            self.clients[tool.name] = mcp_client
            schema = deepcopy(tool.inputSchema)
            bound = {
                name: value
                for name, value in (bound_arguments or {}).items()
                if name in schema.get("properties", {})
            }
            self.bound_arguments[tool.name] = bound
            if bound:
                for name in bound:
                    schema["properties"].pop(name)
                schema["required"] = [
                    name for name in schema.get("required", []) if name not in bound
                ]
                tool = tool.model_copy(update={
                    "inputSchema": schema,
                    "description": (
                        f"{tool.description or ''}\n"
                        "Bound arguments are fixed by the caller; "
                        "do not supply them as arguments."
                    ),
                })
            self.tools.append(convert(tool))

    def bind_arguments(self, tool_name: str, arguments: dict) -> dict:
        bound = self.bound_arguments.get(tool_name, {})
        if not bound:
            return arguments
        for name in bound.keys() & arguments.keys():
            if (
                type(arguments[name]) is not type(bound[name])
                or arguments[name] != bound[name]
            ):
                raise ValueError(
                    f"Tool '{tool_name}' cannot override bound argument '{name}'"
                )
        return {**arguments, **bound}

    def client_for(self, tool_name: str) -> Client | None:
        return self.clients.get(tool_name)
