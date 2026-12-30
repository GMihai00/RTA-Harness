"""Registered sub-agent management and traced delegation."""

from contextlib import nullcontext
import logging

from opentelemetry import context as otel_context
from opentelemetry import trace

from ..telemetry.agent_telemetry import AgentTelemetry
from .token_usage import TokenUsage


class AgentDelegator:
    """Own registered child agents and coordinate their calls."""

    def __init__(self, agent):
        self.agent = agent
        self.agents: dict[str, object] = {}

    @staticmethod
    def format_task(task: str, context: str) -> str:
        payload = f"TASK:\n{task}"
        if context:
            payload += f"\n\nIMPORTANT_CONVERSATION_HISTORY:\n{context}"
        return payload

    def register(self, agent_clients: list) -> None:
        for agent_client in agent_clients:
            name = (
                getattr(agent_client, "name", None)
                or getattr(agent_client, "agent_name", None)
            )
            if name is None:
                raise ValueError("Agent must have 'name' or 'agent_name' attribute")
            self.agents[name] = agent_client
            logging.debug("Registered agent: %s", name)

    async def call(
        self,
        agent_name: str,
        message: str,
        image_path: str | None = None,
    ) -> str:
        telemetry = self.agent.telemetry
        parent_context = telemetry.active_context or otel_context.get_current()
        with telemetry.start_span("agent.call", context=parent_context) as span:
            span.set_attribute("openinference.span.kind", "AGENT_CALL")
            span.set_attribute("agent.name", agent_name)
            span.set_attribute("input.value", str(message))
            if telemetry.active_session_id:
                span.set_attribute("session.id", telemetry.active_session_id)

            agent_client = self.agents.get(agent_name)
            if agent_client is None:
                error = (
                    f"Agent '{agent_name}' not found. Available agents: "
                    f"{list(self.agents)}"
                )
                span.set_status(trace.Status(trace.StatusCode.ERROR, error))
                raise Exception(error)

            child_usage = getattr(agent_client, "total_token_usage", None)
            input_before = (
                child_usage.input_tokens if isinstance(child_usage, TokenUsage) else 0
            )
            output_before = (
                child_usage.output_tokens if isinstance(child_usage, TokenUsage) else 0
            )

            child_telemetry = getattr(agent_client, "telemetry", None)
            context_scope = (
                telemetry.inherit_to(
                    child_telemetry,
                    otel_context.get_current(),
                    telemetry.active_session_id,
                )
                if isinstance(child_telemetry, AgentTelemetry)
                else nullcontext()
            )
            self.agent.emit_stream_event("delegation", f"Delegating work to {agent_name}")
            try:
                with context_scope:
                    result = await agent_client.chat(message, image_path)
                self.agent.emit_stream_event("delegation", f"{agent_name} completed")
            except Exception as exc:
                self.agent.emit_stream_event("delegation", f"{agent_name} failed")
                span.set_status(trace.Status(trace.StatusCode.ERROR, str(exc)))
                raise
            finally:
                child_usage = getattr(agent_client, "total_token_usage", None)
                if isinstance(child_usage, TokenUsage):
                    delegated_usage = TokenUsage(
                        input_tokens=max(0, child_usage.input_tokens - input_before),
                        output_tokens=max(0, child_usage.output_tokens - output_before),
                    )
                    if delegated_usage.total_tokens:
                        self.agent.usage.add(delegated_usage)
                        self.agent.telemetry.set_usage_attributes(
                            span, delegated_usage, self.agent.agent_name
                        )
                    else:
                        logging.debug(
                            "Token usage unavailable for delegated agent '%s'; "
                            "nothing added to master agent '%s'.",
                            agent_name,
                            self.agent.agent_name,
                        )
                else:
                    logging.debug(
                        "Delegated agent '%s' does not expose token usage; "
                        "nothing added to master agent '%s'.",
                        agent_name,
                        self.agent.agent_name,
                    )

            span.set_attribute("output.value", str(result))
            return result
