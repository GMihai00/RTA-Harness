"""OpenTelemetry state and common span helpers for agents."""

from __future__ import annotations

from contextlib import contextmanager
import logging
from typing import Iterator

from opentelemetry import context as otel_context
from opentelemetry import trace

from ..models.token_usage import TokenUsage


class AgentTelemetry:
    """Own tracing state shared by an agent's provider operations."""

    def __init__(self, agent_name: str):
        self.tracer = trace.get_tracer(agent_name)
        self.active_context = None
        self.active_session_id: str | None = None
        self.inherited_context = None
        self.inherited_session_id: str | None = None

    def start_span(self, name: str, *, context=None):
        return self.tracer.start_as_current_span(name, context=context)

    @staticmethod
    def current_context():
        return otel_context.get_current()

    def begin_session(self, session_id: str):
        previous = (self.active_context, self.active_session_id)
        self.active_context = self.current_context()
        self.active_session_id = session_id
        return previous

    def end_session(self, previous) -> None:
        self.active_context, self.active_session_id = previous

    @contextmanager
    def activate_workflow_context(self) -> Iterator[None]:
        if self.active_context is None:
            yield
            return
        token = otel_context.attach(self.active_context)
        try:
            yield
        finally:
            otel_context.detach(token)

    def set_session_attribute(self, span) -> None:
        if self.active_session_id:
            span.set_attribute("session.id", self.active_session_id)

    @staticmethod
    def set_usage_attributes(
        span,
        usage: TokenUsage | None,
        agent_name: str,
    ) -> None:
        if usage is None:
            logging.debug(
                "Token usage unavailable for agent '%s'; skipping span attributes.",
                agent_name,
            )
            return
        span.set_attribute("llm.token_count.prompt", usage.input_tokens)
        span.set_attribute("llm.token_count.completion", usage.output_tokens)
        span.set_attribute("llm.token_count.total", usage.total_tokens)
        span.set_attribute("llm.token_count.source", "provider")

    @contextmanager
    def inherit_to(self, child: AgentTelemetry, context, session_id) -> Iterator[None]:
        previous_context = child.inherited_context
        previous_session_id = child.inherited_session_id
        child.inherited_context = context
        child.inherited_session_id = session_id
        try:
            yield
        finally:
            child.inherited_context = previous_context
            child.inherited_session_id = previous_session_id
