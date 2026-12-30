"""Base agent interface composed from orchestration components."""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
from typing import TYPE_CHECKING

from fastmcp.client import Client
from mcp import Tool

from ..telemetry.agent_telemetry import AgentTelemetry
from .agent_delegator import AgentDelegator
from .mcp_tool_registry import MCPToolRegistry
from .token_usage import TokenUsage
from .usage_tracker import UsageTracker

if TYPE_CHECKING:
    from ..knowledge.knowledge_extractor import IKnowledgeExtractor


class Agent(ABC):
    """Common identity and provider-independent agent orchestration."""

    def __init__(
        self,
        agent_name: str,
        agent_description: str = "",
        *,
        model: str | None = None,
        system_prompt: str = "",
        knowledge_extractor: IKnowledgeExtractor | None = None,
        max_message_queue_depth: int = 50,
        **unsupported_options: object,
    ):
        if unsupported_options:
            logging.warning(
                "%s ignored unsupported option(s): %s",
                type(self).__name__,
                ", ".join(sorted(unsupported_options)),
            )
        self.agent_name = agent_name
        self.agent_description = agent_description
        self.model = model
        self.system_prompt = system_prompt
        self.knowledge_extractor = knowledge_extractor
        self.max_message_queue_depth = max_message_queue_depth
        self.telemetry = AgentTelemetry(agent_name)
        self.usage = UsageTracker(agent_name)
        self.mcp_tools = MCPToolRegistry()
        self.delegator = AgentDelegator(self)
        self.stream_handler = None
        self.last_response_streamed = False
        self.last_streamed_response = ""

    def emit_stream_event(self, event_type: str, content: str) -> None:
        """Forward provider and orchestration progress to an optional UI."""
        if self.stream_handler is not None:
            self.stream_handler(self.agent_name, event_type, content)

    def extract_token_usage(self, provider_data: object) -> TokenUsage | None:
        """Extract exact usage from provider data; subclasses may override."""
        del provider_data
        return None

    def _begin_usage_run(self) -> None:
        self.usage.begin_run()

    def _record_token_usage(self, provider_data: object, span=None) -> TokenUsage | None:
        return self.usage.record(
            provider_data, self.extract_token_usage, self.telemetry, span
        )

    def _accumulate_token_usage(self, usage: TokenUsage) -> None:
        self.usage.add(usage)

    def _finish_usage_run(self, span) -> None:
        self.usage.finish_run(self.telemetry, span)

    def get_token_usage(self) -> dict[str, dict[str, int]]:
        """Return provider-reported usage for the last chat and agent lifetime."""
        return self.usage.as_dict()

    @abstractmethod
    async def chat(self, message: str, image_path: str | None = None) -> str:
        """Send a message to the agent and get a response."""
        raise NotImplementedError

    def register_tools(
        self,
        mcp_client: Client,
        tools: list[Tool],
        overwrite: bool = False,
        throw_on_tool_collision: bool = False,
        *,
        bound_arguments: dict[str, object] | None = None,
    ) -> None:
        """Register MCP tools using the provider's tool converter."""
        self.mcp_tools.register(
            mcp_client,
            tools,
            self._convert_mcp_tool,
            overwrite=overwrite,
            throw_on_collision=throw_on_tool_collision,
            bound_arguments=bound_arguments,
        )

    def _convert_mcp_tool(self, tool: Tool):
        """Convert an MCP tool to the common function-tool representation."""
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.inputSchema,
            },
        }

    def _bound_mcp_arguments(self, tool_name: str, arguments: dict) -> dict:
        return self.mcp_tools.bind_arguments(tool_name, arguments)

    def _get_client_for_tool(self, call) -> Client | None:
        return self.mcp_tools.client_for(call.function.name)

    def register_agents(self, agent_clients: list) -> None:
        """Register sub-agents that this agent can delegate work to."""
        self.delegator.register(agent_clients)

    async def call_agent(
        self,
        agent_name: str,
        message: str,
        image_path: str | None = None,
    ) -> str:
        """Delegate a task to a registered sub-agent."""
        return await self.delegator.call(agent_name, message, image_path)

    @property
    def tools(self) -> list:
        return self.mcp_tools.tools

    @tools.setter
    def tools(self, tools: list) -> None:
        self.mcp_tools.tools = tools

    @property
    def tool_name_to_client(self) -> dict:
        return self.mcp_tools.clients

    @property
    def tool_bound_arguments(self) -> dict[str, dict[str, object]]:
        return self.mcp_tools.bound_arguments

    @property
    def agent_name_to_client(self) -> dict[str, object]:
        return self.delegator.agents

    @property
    def tracer(self):
        return self.telemetry.tracer

    @tracer.setter
    def tracer(self, tracer) -> None:
        self.telemetry.tracer = tracer

    @property
    def _active_trace_context(self):
        return self.telemetry.active_context

    @_active_trace_context.setter
    def _active_trace_context(self, context) -> None:
        self.telemetry.active_context = context

    @property
    def _active_session_id(self) -> str | None:
        return self.telemetry.active_session_id

    @_active_session_id.setter
    def _active_session_id(self, session_id: str | None) -> None:
        self.telemetry.active_session_id = session_id

    @property
    def _inherited_trace_context(self):
        return self.telemetry.inherited_context

    @_inherited_trace_context.setter
    def _inherited_trace_context(self, context) -> None:
        self.telemetry.inherited_context = context

    @property
    def _inherited_session_id(self) -> str | None:
        return self.telemetry.inherited_session_id

    @_inherited_session_id.setter
    def _inherited_session_id(self, session_id: str | None) -> None:
        self.telemetry.inherited_session_id = session_id

    @property
    def last_token_usage(self) -> TokenUsage:
        return self.usage.last

    @last_token_usage.setter
    def last_token_usage(self, usage: TokenUsage) -> None:
        self.usage.last = usage

    @property
    def total_token_usage(self) -> TokenUsage:
        return self.usage.total

    @property
    def chat_count(self) -> int:
        return self.usage.chat_count

    @property
    def usage_observer(self):
        return self.usage.observer

    @usage_observer.setter
    def usage_observer(self, observer) -> None:
        self.usage.observer = observer
