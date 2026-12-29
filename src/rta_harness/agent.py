"""Base agent class with MCP tool support."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from copy import deepcopy
from fastmcp.client import Client
from mcp import Tool
import logging
from opentelemetry import context as otel_context
from opentelemetry import trace

from .token_usage import TokenUsage


class Agent(ABC):
    """Base class for all agents."""
    
    def __init__(self, agent_name: str, agent_description: str = ""):
        self.agent_name = agent_name
        self.agent_description = agent_description
        self.tool_name_to_client = {}
        self.tool_bound_arguments: dict[str, dict[str, object]] = {}
        self.agent_name_to_client = {}
        self.tracer = trace.get_tracer(self.agent_name)
        self._active_trace_context = None
        self._active_session_id: str | None = None
        self._inherited_trace_context = None
        self._inherited_session_id: str | None = None
        self.last_token_usage = TokenUsage()
        self.total_token_usage = TokenUsage()
        self._run_token_usage = TokenUsage()
        self._run_token_usage_available = False
        self.chat_count = 0
        self.usage_observer: Callable[[str, object, TokenUsage | None], None] | None = None
        self.stream_handler = None
        self.last_response_streamed = False
        self.last_streamed_response = ""

    def emit_stream_event(self, event_type: str, content: str) -> None:
        """Forward provider and orchestration progress to an optional UI."""
        if self.stream_handler is not None:
            self.stream_handler(self.agent_name, event_type, content)

    def _begin_usage_run(self) -> None:
        self.chat_count += 1
        self._run_token_usage = TokenUsage()
        self._run_token_usage_available = False

    def extract_token_usage(self, provider_data: object) -> TokenUsage | None:
        """Extract exact usage from provider data; subclasses may override."""
        del provider_data
        return None

    def _record_token_usage(self, provider_data: object, span=None) -> TokenUsage | None:
        usage = self.extract_token_usage(provider_data)
        if self.usage_observer is not None:
            self.usage_observer(self.agent_name, provider_data, usage)
        if usage is None:
            if span is not None:
                self._set_usage_span_attributes(span, None)
            return None

        self._accumulate_token_usage(usage)
        if span is not None:
            self._set_usage_span_attributes(span, usage)
        return usage

    def _accumulate_token_usage(self, usage: TokenUsage) -> None:
        """Add exact provider or delegated-agent usage to this agent."""
        self._run_token_usage.add(usage)
        self.total_token_usage.add(usage)
        self._run_token_usage_available = True
        logging.info(
            "Recorded token usage for agent '%s': input=%d, output=%d, total=%d; "
            "run_total=%d, lifetime_total=%d",
            self.agent_name,
            usage.input_tokens,
            usage.output_tokens,
            usage.total_tokens,
            self._run_token_usage.total_tokens,
            self.total_token_usage.total_tokens,
        )

    def _set_usage_span_attributes(self, span, usage: TokenUsage | None) -> None:
        if usage is None:
            logging.debug(
                "Token usage unavailable for agent '%s'; skipping span attributes.",
                self.agent_name,
            )
            return
        span.set_attribute("llm.token_count.prompt", usage.input_tokens)
        span.set_attribute("llm.token_count.completion", usage.output_tokens)
        span.set_attribute("llm.token_count.total", usage.total_tokens)
        span.set_attribute("llm.token_count.source", "provider")

    def _finish_usage_run(self, span) -> None:
        if not self._run_token_usage_available:
            self.last_token_usage = TokenUsage()
            self._set_usage_span_attributes(span, None)
            return
        self.last_token_usage = TokenUsage(
            input_tokens=self._run_token_usage.input_tokens,
            output_tokens=self._run_token_usage.output_tokens,
        )
        self._set_usage_span_attributes(span, self.last_token_usage)

    def get_token_usage(self) -> dict[str, dict[str, int]]:
        """Return provider-reported usage for the last chat and agent lifetime."""
        return {
            "last": self.last_token_usage.to_dict(),
            "total": self.total_token_usage.to_dict(),
        }
    
    @abstractmethod
    async def chat(self, message: str, image_path: str = None) -> str:
        """Send a message to the agent and get a response."""
        pass
    
    def register_tools(
        self, mcp_client: Client, tools: list[Tool], overwrite: bool = False,
        *, bound_arguments: dict[str, object] | None = None,
    ):
        """Register MCP tools with the agent."""
        for tool in tools:
            if not overwrite and self.tool_name_to_client.get(tool.name) is not None:
                logging.warning(f"Skipping registration of tool {tool.name}")
                continue
            else:
                self.tool_name_to_client[tool.name] = mcp_client
            schema = deepcopy(tool.inputSchema)
            bound = {
                name: value for name, value in (bound_arguments or {}).items()
                if name in schema.get("properties", {})
            }
            self.tool_bound_arguments[tool.name] = bound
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
            model_tool = self._convert_mcp_tool(tool)
            if hasattr(self, 'tools'):  # Only if subclass has tools list
                self.tools.append(model_tool)

    def _bound_mcp_arguments(self, tool_name: str, arguments: dict) -> dict:
        bound = self.tool_bound_arguments.get(tool_name, {})
        if not bound:
            return arguments
        for name in bound.keys() & arguments.keys():
            if type(arguments[name]) is not type(bound[name]) or arguments[name] != bound[name]:
                raise ValueError(f"Tool '{tool_name}' cannot override bound argument '{name}'")
        return {**arguments, **bound}
    
    def _convert_mcp_tool(self, tool: Tool) -> dict:
        """Convert MCP tool. Override in subclasses if needed."""
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.inputSchema
            }
        }
    
    def register_agents(self, agent_clients: list) -> None:
        """Register remote agents or agent clients that this agent can call.
        
        Args:
            agent_clients: List of AgentClient instances or Agent instances to register.
        """
        for agent_client in agent_clients:
            # Support both AgentClient and Agent instances
            name = getattr(agent_client, 'name', None) or getattr(agent_client, 'agent_name', None)
            if name is None:
                raise ValueError("Agent must have 'name' or 'agent_name' attribute")
            
            self.agent_name_to_client[name] = agent_client
            logging.debug(f"Registered agent: {name}")
    
    def _get_client_for_tool(self, call) -> Client:
        """Retrieve the MCP client for a given tool call."""
        return self.tool_name_to_client.get(call.function.name)
    
    async def call_agent(self, agent_name: str, message: str, image_path: str = None) -> str:
        """Call another agent and get a response.
        
        Args:
            agent_name: The name of the registered agent to call.
            message: The message to send to the agent.
            image_path: Optional path to an image to analyze.
            
        Returns:
            The response from the called agent.
        """
        parent_context = self._active_trace_context or otel_context.get_current()
        with self.tracer.start_as_current_span("agent.call", context=parent_context) as span:
            span.set_attribute("openinference.span.kind", "AGENT_CALL")
            span.set_attribute("agent.name", agent_name)
            span.set_attribute("input.value", str(message))
            if self._active_session_id:
                span.set_attribute("session.id", self._active_session_id)
            
            agent_client = self.agent_name_to_client.get(agent_name)
            
            if agent_client is None:
                err_msg = f"Agent '{agent_name}' not found. Available agents: {list(self.agent_name_to_client.keys())}"
                span.set_status(trace.Status(trace.StatusCode.ERROR, err_msg))
                raise Exception(err_msg)
            
            previous_context = getattr(agent_client, "_inherited_trace_context", None)
            previous_session_id = getattr(agent_client, "_inherited_session_id", None)
            child_total = getattr(agent_client, "total_token_usage", None)
            child_input_before = child_total.input_tokens if isinstance(child_total, TokenUsage) else 0
            child_output_before = child_total.output_tokens if isinstance(child_total, TokenUsage) else 0
            agent_client._inherited_trace_context = otel_context.get_current()
            agent_client._inherited_session_id = self._active_session_id
            self.emit_stream_event(
                "delegation",
                f"Delegating work to {agent_name}",
            )
            try:
                result = await agent_client.chat(message, image_path)
                self.emit_stream_event(
                    "delegation",
                    f"{agent_name} completed",
                )
            except Exception:
                self.emit_stream_event(
                    "delegation",
                    f"{agent_name} failed",
                )
                raise
            finally:
                agent_client._inherited_trace_context = previous_context
                agent_client._inherited_session_id = previous_session_id
                child_total = getattr(agent_client, "total_token_usage", None)
                if isinstance(child_total, TokenUsage):
                    delegated_usage = TokenUsage(
                        input_tokens=max(0, child_total.input_tokens - child_input_before),
                        output_tokens=max(0, child_total.output_tokens - child_output_before),
                    )
                    if delegated_usage.total_tokens > 0:
                        self._accumulate_token_usage(delegated_usage)
                        self._set_usage_span_attributes(span, delegated_usage)
                    else:
                        logging.debug(
                            "Token usage unavailable for delegated agent '%s'; "
                            "nothing added to master agent '%s'.",
                            agent_name,
                            self.agent_name,
                        )
                else:
                    logging.debug(
                        "Delegated agent '%s' does not expose token usage; "
                        "nothing added to master agent '%s'.",
                        agent_name,
                        self.agent_name,
                    )
            
            span.set_attribute("output.value", str(result))
            return result
