"""GitHub Copilot SDK agent with MCP tool and sub-agent support."""

import asyncio
from contextlib import contextmanager
import json
import logging
import math
import os
from urllib.parse import urlsplit
from uuid import uuid4

from copilot import CopilotClient, RuntimeConnection, ToolSet
from copilot.session import PermissionHandler, ReasoningEffort, SessionHooks
from copilot.session_events import (
    AssistantMessageData,
    AssistantMessageDeltaData,
    AssistantReasoningDeltaData,
    AssistantUsageData,
    ToolExecutionProgressData,
    ToolExecutionStartData,
)
from copilot.tools import Tool as CopilotTool
from copilot.tools import ToolInvocation, ToolResult
from fastmcp.client.client import CallToolResult
from mcp import Tool as MCPTool
from mcp.types import TextContent
from opentelemetry import context as otel_context
from opentelemetry import trace

from .agent import Agent
from .knowledge_extractor import IKnowledgeExtractor
from .token_usage import TokenUsage


def _normalize_json_numbers(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _normalize_json_numbers(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_json_numbers(item) for item in value]
    return value


def format_mcp_content(result: CallToolResult) -> str:
    """Extract payloads without Python content-block representations or duplicate JSON."""
    parts = []
    structured_in_text = False
    structured = _normalize_json_numbers(result.structured_content)
    for block in result.content:
        if isinstance(block, TextContent):
            try:
                payload = json.loads(block.text)
            except json.JSONDecodeError:
                parts.append(block.text)
            else:
                payload = _normalize_json_numbers(payload)
                parts.append(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
                if structured is not None and payload == structured:
                    structured_in_text = True
        else:
            parts.append(block.model_dump_json(by_alias=True, exclude_none=True))
    if structured is not None and not structured_in_text:
        parts.append(json.dumps(
            structured, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
        ))
    return "\n".join(parts)


class CopilotMCPAgent(Agent):
    """Agent implementation backed by the GitHub Copilot Python SDK.

    The Copilot SDK owns conversation history and the agentic tool loop. MCP
    tools and registered agents are exposed to it as SDK custom tools.
    """

    def __init__(
        self,
        model: str = "auto",
        agent_name: str = "copilot-agent",
        system_prompt: str = "",
        max_message_queue_depth: int = 50,
        max_recursive_calls: int = 20,
        think: bool = True,
        agent_description: str = "",
        knowledge_extractor: IKnowledgeExtractor | None = None,
        hooks: SessionHooks | None = None,
        working_directory: str | None = None,
        cli_url: str | None = None,
        connection_token: str | None = None,
        timeout: float = 120.0,
        enable_builtin_tools: bool = False,
        reasoning_summary: str = "detailed",
        reasoning_effort: ReasoningEffort | None = None,
        response_schema: dict | None = None,
    ):
        """Initialize a lazily connected Copilot agent.

        Compatibility arguments shared with ``OllamaMCPAgent`` are accepted so
        callers can switch implementations without restructuring setup code.
        Copilot manages queue depth, recursion, reasoning, and compaction.
        """
        super().__init__(agent_name, agent_description)
        self.model = model
        self.system_prompt = system_prompt
        self.max_message_queue_depth = max_message_queue_depth
        self.max_recursive_calls = max_recursive_calls
        self.think = think
        self.knowledge_extractor = knowledge_extractor
        self.working_directory = working_directory
        self.cli_url = cli_url
        self.connection_token = connection_token or os.getenv("COPILOT_CONNECTION_TOKEN")
        self.timeout = timeout
        self.enable_builtin_tools = enable_builtin_tools
        self.reasoning_summary = reasoning_summary
        self.reasoning_effort = reasoning_effort or None
        self.response_schema = response_schema
        self._delegation_history: list[dict[str, str]] = []
        self.tools: list[CopilotTool] = []
        self._custom_hooks = hooks or {}
        self._client: CopilotClient | None = None
        self._session = None

    @contextmanager
    def _activate_workflow_context(self):
        """Restore the active agent span inside SDK callback tasks."""
        if self._active_trace_context is None:
            yield
            return

        token = otel_context.attach(self._active_trace_context)
        try:
            yield
        finally:
            otel_context.detach(token)

    def _set_session_attribute(self, span) -> None:
        if self._active_session_id:
            span.set_attribute("session.id", self._active_session_id)

    def extract_token_usage(self, provider_data: object) -> TokenUsage | None:
        """Extract exact counts from a Copilot SDK assistant usage event."""
        if not isinstance(provider_data, AssistantUsageData):
            return None
        if provider_data.input_tokens is None or provider_data.output_tokens is None:
            return None
        return TokenUsage(
            input_tokens=provider_data.input_tokens,
            output_tokens=provider_data.output_tokens,
        )

    async def _build_delegated_task(self, task: str) -> str:
        """Add extractor-selected coordinator history to a delegated task."""
        if self.knowledge_extractor is None or not self._delegation_history:
            return task

        has_specialist_context = any(
            item.get("role") == "agent" for item in self._delegation_history
        )
        if has_specialist_context:
            selected = await self.knowledge_extractor.compact_history_async(
                conversation_history=self._delegation_history,
                focus_query=task,
                max_items=8,
            )
        else:
            # Before the first specialist call there is nothing to summarize.
            # Pass the original request through directly so identifiers survive.
            selected = self._delegation_history[-8:]

        if not selected:
            return task

        context_json = json.dumps(selected, ensure_ascii=True)
        return f"TASK:\n{task}\n\nIMPORTANT_CONVERSATION_HISTORY:\n{context_json}"

    def convert_mcp_tool_to_model_format(self, tool: MCPTool) -> CopilotTool:
        """Convert an MCP tool into a Copilot SDK custom tool."""
        if not isinstance(tool.inputSchema, dict):
            raise ValueError("Tool inputSchema must be a dict")

        async def call_mcp_tool(invocation: ToolInvocation) -> ToolResult:
            with self._activate_workflow_context():
                with self.tracer.start_as_current_span("mcp.call") as span:
                    span.set_attribute("openinference.span.kind", "TOOL")
                    span.set_attribute("tool.name", tool.name)
                    arguments = invocation.arguments or {}
                    span.set_attribute("input.value", str(arguments))
                    self._set_session_attribute(span)

                    mcp_client = self.tool_name_to_client.get(tool.name)
                    if mcp_client is None:
                        message = f"No MCP client is registered for tool '{tool.name}'."
                        span.set_status(trace.Status(trace.StatusCode.ERROR, message))
                        return ToolResult(
                            text_result_for_llm=message,
                            result_type="failure",
                            error=message,
                        )

                    try:
                        result = await mcp_client.call_tool(
                            tool.name, self._bound_mcp_arguments(tool.name, arguments),
                        )
                        content = format_mcp_content(result) or "Tool returned no content."
                        is_error = result.is_error
                        span.set_attribute("output.value", content)
                        if is_error:
                            span.set_status(trace.Status(trace.StatusCode.ERROR, content))
                        return ToolResult(
                            text_result_for_llm=content,
                            result_type="failure" if is_error else "success",
                            error=content if is_error else None,
                            session_log=f"MCP tool {tool.name} completed",
                        )
                    except Exception as exc:
                        logging.exception("MCP tool '%s' failed", tool.name)
                        span.set_status(trace.Status(trace.StatusCode.ERROR, str(exc)))
                        return ToolResult(
                            text_result_for_llm=f"MCP tool '{tool.name}' failed: {exc}",
                            result_type="failure",
                            error=str(exc),
                        )

        return CopilotTool(
            name=tool.name,
            description=tool.description or "",
            parameters=tool.inputSchema,
            handler=call_mcp_tool,
        )

    def _convert_mcp_tool(self, tool: MCPTool) -> CopilotTool:
        """Use the Copilot-specific conversion from ``Agent.register_tools``."""
        return self.convert_mcp_tool_to_model_format(tool)

    def register_tools(
        self, mcp_client, tools: list[MCPTool], overwrite: bool = False,
        *, bound_arguments: dict[str, object] | None = None,
    ):
        """Register MCP tools before the first chat creates the SDK session."""
        self._require_uninitialized("tools")
        super().register_tools(mcp_client, tools, overwrite, bound_arguments=bound_arguments)

    def register_agents(self, agent_clients: list) -> None:
        """Register sub-agents before the first chat creates the SDK session."""
        self._require_uninitialized("agents")
        super().register_agents(agent_clients)

    def _require_uninitialized(self, resource: str) -> None:
        if self._session is not None:
            raise RuntimeError(
                f"Cannot register {resource} after the Copilot session has started. "
                "Call close(), register them, and start a new conversation."
            )

    def _build_agent_tools(self) -> list[CopilotTool]:
        """Expose registered agents as Copilot SDK custom tools."""
        agent_tools: list[CopilotTool] = []
        for registered_name, agent_client in self.agent_name_to_client.items():
            description = getattr(agent_client, "agent_description", "")

            async def delegate(
                invocation: ToolInvocation,
                agent_name: str = registered_name,
            ) -> ToolResult:
                arguments = invocation.arguments or {}
                task = str(arguments.get("agent_task", ""))
                image_path = arguments.get("task_image_path") or None
                if not task:
                    return ToolResult(
                        text_result_for_llm="The required agent_task argument is missing.",
                        result_type="failure",
                    )
                with self._activate_workflow_context():
                    try:
                        delegated_task = await self._build_delegated_task(task)
                        result = await self.call_agent(agent_name, delegated_task, image_path)
                        self._delegation_history.append({
                            "role": "agent",
                            "content": f"{agent_name}: {result}",
                        })
                        self._delegation_history = self._delegation_history[-self.max_message_queue_depth:]
                        return ToolResult(
                            text_result_for_llm=str(result),
                            result_type="success",
                            session_log=f"Sub-agent {agent_name} completed",
                        )
                    except Exception as exc:
                        logging.exception("Sub-agent '%s' failed", agent_name)
                        return ToolResult(
                            text_result_for_llm=f"Sub-agent '{agent_name}' failed: {exc}",
                            result_type="failure",
                            error=str(exc),
                        )

            agent_tools.append(CopilotTool(
                name=f"delegate_task_to_agent_{registered_name}",
                description=(
                    f"Delegate a focused task to sub-agent '{registered_name}'. "
                    f"{description}"
                ).strip(),
                parameters={
                    "type": "object",
                    "properties": {
                        "agent_task": {
                            "type": "string",
                            "description": "The concrete task the sub-agent must solve",
                        },
                        "task_image_path": {
                            "type": "string",
                            "description": "Optional image path for the delegated task",
                        },
                    },
                    "required": ["agent_task"],
                },
                handler=delegate,
            ))
        return agent_tools

    def _build_hooks(self) -> SessionHooks:
        """Combine lightweight audit hooks with caller-provided hooks."""
        async def on_session_start(input_data, invocation):
            logging.info(
                "Copilot session %s started in %s",
                invocation.get("session_id", input_data.get("sessionId", "unknown")),
                input_data.get("workingDirectory", "unknown"),
            )
            return None

        async def on_pre_tool_use(input_data, invocation):
            logging.info("Copilot calling tool '%s'", input_data.get("toolName"))
            return {"permissionDecision": "allow"}

        async def on_post_tool_use(input_data, invocation):
            logging.info("Copilot completed tool '%s'", input_data.get("toolName"))
            return None

        async def on_post_tool_use_failure(input_data, invocation):
            logging.warning(
                "Copilot tool '%s' failed: %s",
                input_data.get("toolName"),
                input_data.get("error"),
            )
            return None

        async def on_error_occurred(input_data, invocation):
            logging.error(
                "Copilot %s error: %s",
                input_data.get("errorContext", "session"),
                input_data.get("error"),
            )
            return None

        default_hooks: SessionHooks = {
            "on_session_start": on_session_start,
            "on_pre_tool_use": on_pre_tool_use,
            "on_post_tool_use": on_post_tool_use,
            "on_post_tool_use_failure": on_post_tool_use_failure,
            "on_error_occurred": on_error_occurred,
        }
        default_hooks.update(self._custom_hooks)
        return default_hooks

    async def _ensure_session(self):
        """Start the client and create the persistent conversation session."""
        if self._session is not None:
            return self._session

        if self.cli_url:
            endpoint = urlsplit(self.cli_url if "://" in self.cli_url else f"//{self.cli_url}")
            try:
                port = endpoint.port
            except ValueError as exc:
                raise ValueError(f"Invalid Copilot server URL: {self.cli_url}") from exc
            if (
                not endpoint.hostname or port is None or endpoint.path not in ("", "/")
                or endpoint.query or endpoint.fragment or endpoint.username or endpoint.password
                or endpoint.scheme not in ("", "http", "tcp")
            ):
                raise ValueError(f"Copilot server URL must specify a plaintext host and port: {self.cli_url}")
            self._client = CopilotClient(
                mode="coding-agent",
                runtime=RuntimeConnection.for_tcp(
                    endpoint.hostname, port,
                    connection_token=self.connection_token,
                ),
            )
        else:
            self._client = CopilotClient(
                mode="coding-agent", runtime=RuntimeConnection.for_spawned_stdio(),
            )
        await self._client.start()

        available_tools = None
        if not self.enable_builtin_tools:
            available_tools = ToolSet().add_custom("*")

        try:
            self._session = await self._client.create_session(
                permissions={"on_request": PermissionHandler.approve_all},
                model=self.model,
                tools={
                    "definitions": [*self.tools, *self._build_agent_tools()],
                    "available_tools": available_tools,
                },
                system_message={"mode": "append", "content": self.system_prompt},
                hooks={"handlers": self._build_hooks()},
                events={
                    "streaming": self.stream_handler is not None,
                    "include_sub_agent_streaming_events": True,
                },
                inference={
                    "reasoning_summary": (
                        self.reasoning_summary if self.stream_handler is not None else None
                    ),
                    **({"reasoning_effort": self.reasoning_effort} if self.reasoning_effort is not None else {}),
                },
            )
        except Exception:
            await self._client.stop()
            self._client = None
            raise
        return self._session

    def _capture_session_event(self, event, usage_events) -> None:
        """Capture usage and forward streamable SDK events to the UI."""
        if isinstance(event.data, AssistantUsageData):
            usage_events.append(event.data)
            self._record_token_usage(event.data)
        elif isinstance(event.data, AssistantMessageData):
            self._trace_assistant_message(event.data)
        elif isinstance(event.data, AssistantMessageDeltaData):
            self.last_response_streamed = True
            self.last_streamed_response += event.data.delta_content
            self.emit_stream_event("response", event.data.delta_content)
        elif isinstance(event.data, AssistantReasoningDeltaData):
            self.emit_stream_event("reasoning", event.data.delta_content)
        elif isinstance(event.data, ToolExecutionStartData):
            self.emit_stream_event(
                "tool",
                f"Calling {event.data.tool_name}",
            )
        elif isinstance(event.data, ToolExecutionProgressData):
            self.emit_stream_event("tool", event.data.progress_message)

    def _trace_assistant_message(self, message: AssistantMessageData) -> None:
        # Completed child spans can be exported while the full agent turn is still open.
        with self.tracer.start_as_current_span(
            "assistant.message", context=self._active_trace_context,
        ) as span:
            span.set_attribute("openinference.span.kind", "LLM")
            span.set_attribute("llm.model_name", message.model or self.model)
            span.set_attribute("copilot.message_id", message.message_id)
            self._set_session_attribute(span)
            if message.api_call_id:
                span.set_attribute("copilot.api_call_id", message.api_call_id)
            if message.phase:
                span.set_attribute("copilot.message_phase", message.phase)
            task = next(
                (entry["content"] for entry in reversed(self._delegation_history) if entry["role"] == "user"),
                None,
            )
            if task is not None:
                span.set_attribute("input.value", task)
                span.set_attribute("llm.input_messages.0.message.role", "user")
                span.set_attribute("llm.input_messages.0.message.content", task)
            span.set_attribute("llm.output_messages.0.message.role", "assistant")
            span.set_attribute("llm.output_messages.0.message.content", message.content)
            requests = []
            for index, request in enumerate(message.tool_requests or ()):
                arguments = request.arguments
                if not isinstance(arguments, str):
                    arguments = json.dumps(_normalize_json_numbers(arguments), ensure_ascii=False, allow_nan=False)
                prefix = f"llm.output_messages.0.message.tool_calls.{index}.tool_call"
                span.set_attribute(f"{prefix}.id", request.tool_call_id)
                span.set_attribute(f"{prefix}.function.name", request.name)
                span.set_attribute(f"{prefix}.function.arguments", arguments)
                requests.append({"id": request.tool_call_id, "name": request.name, "arguments": arguments})
            span.set_attribute("output.value", message.content or json.dumps(requests, ensure_ascii=False))
            span.set_status(trace.Status(trace.StatusCode.OK))

    async def chat(self, message: str, image_path: str = None) -> str:
        """Send a message and wait for Copilot's complete agentic turn."""
        self._begin_usage_run()
        self.last_response_streamed = False
        self.last_streamed_response = ""
        self._delegation_history.append({"role": "user", "content": message})
        self._delegation_history = self._delegation_history[-self.max_message_queue_depth:]
        parent_context = self._inherited_trace_context
        session_id = self._inherited_session_id or str(uuid4())
        with self.tracer.start_as_current_span("agent.run", context=parent_context) as span:
            span.set_attribute("openinference.span.kind", "AGENT")
            span.set_attribute("llm.model_name", self.model)
            span.set_attribute("input.value", str(message))
            span.set_attribute("session.id", session_id)

            previous_context = self._active_trace_context
            previous_session_id = self._active_session_id
            self._active_trace_context = otel_context.get_current()
            self._active_session_id = session_id

            try:
                session = await self._ensure_session()
                usage_events: list[AssistantUsageData] = []

                def capture_events(event) -> None:
                    self._capture_session_event(event, usage_events)

                attachments = None
                if image_path:
                    attachments = [{"type": "file", "path": image_path}]

                prompt = message
                response_schema = self.response_schema
                if response_schema is not None and self.model.startswith("claude"):
                    logging.warning(
                        "Using schema-instructed JSON for %s instead of native structured "
                        "output; the caller must validate the response",
                        self.model,
                    )
                    prompt = (
                        f"{message}\n\n"
                        "OUTPUT FORMAT: Return only a complete JSON value matching the "
                        "response schema below, without Markdown or extra prose. Use this "
                        "schema for output formatting; all task scope restrictions still apply.\n"
                        "RESPONSE_SCHEMA:\n"
                        + json.dumps(response_schema, separators=(",", ":"), allow_nan=False)
                    )
                    response_schema = None
                    span.set_attribute("copilot.response_format", "prompt_json")
                elif response_schema is not None:
                    span.set_attribute("copilot.response_format", "json_schema")

                unsubscribe = session.on(capture_events)
                try:
                    response = await session.send_and_wait(
                        prompt,
                        attachments=attachments,
                        timeout=self.timeout,
                        **({"response_schema": response_schema}
                           if response_schema is not None else {}),
                    )
                finally:
                    unsubscribe()

                content = "" if response is None else (response.data.content or "")
            except Exception as exc:
                span.set_status(trace.Status(trace.StatusCode.ERROR, str(exc)))
                raise
            finally:
                self._finish_usage_run(span)
                self._active_trace_context = previous_context
                self._active_session_id = previous_session_id

            span.set_attribute("output.value", content)
            span.set_status(trace.Status(trace.StatusCode.OK))
            self._delegation_history.append({"role": "assistant", "content": content})
            self._delegation_history = self._delegation_history[-self.max_message_queue_depth:]
            return content

    async def clean_message_history(self) -> None:
        """Discard the current SDK session; the next chat starts a new one."""
        self._delegation_history.clear()
        if self._session is not None:
            await self._session.disconnect()
            self._session = None

    async def close(self) -> None:
        """Disconnect the session and stop the managed Copilot runtime."""
        session = self._session
        client = self._client
        self._session = None
        self._client = None

        try:
            if session is not None:
                await session.disconnect()
        finally:
            if client is not None:
                await client.stop()

    async def __aenter__(self):
        await self._ensure_session()
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        await self.close()