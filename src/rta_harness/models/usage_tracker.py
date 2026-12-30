"""Provider token-usage accounting shared by agents."""

import logging
from collections.abc import Callable

from .token_usage import TokenUsage


class UsageTracker:
    """Track provider-reported usage for one agent."""

    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self.last = TokenUsage()
        self.total = TokenUsage()
        self._run = TokenUsage()
        self._run_available = False
        self.chat_count = 0
        self.observer: Callable[[str, object, TokenUsage | None], None] | None = None

    def begin_run(self) -> None:
        self.chat_count += 1
        self._run = TokenUsage()
        self._run_available = False

    def record(
        self,
        provider_data: object,
        extract: Callable[[object], TokenUsage | None],
        telemetry,
        span=None,
    ) -> TokenUsage | None:
        usage = extract(provider_data)
        if self.observer is not None:
            self.observer(self.agent_name, provider_data, usage)
        if usage is None:
            if span is not None:
                telemetry.set_usage_attributes(span, None, self.agent_name)
            return None

        self.add(usage)
        if span is not None:
            telemetry.set_usage_attributes(span, usage, self.agent_name)
        return usage

    def add(self, usage: TokenUsage) -> None:
        self._run.add(usage)
        self.total.add(usage)
        self._run_available = True
        logging.info(
            "Recorded token usage for agent '%s': input=%d, output=%d, total=%d; "
            "run_total=%d, lifetime_total=%d",
            self.agent_name,
            usage.input_tokens,
            usage.output_tokens,
            usage.total_tokens,
            self._run.total_tokens,
            self.total.total_tokens,
        )

    def finish_run(self, telemetry, span) -> None:
        if not self._run_available:
            self.last = TokenUsage()
            telemetry.set_usage_attributes(span, None, self.agent_name)
            return
        self.last = TokenUsage(
            input_tokens=self._run.input_tokens,
            output_tokens=self._run.output_tokens,
        )
        telemetry.set_usage_attributes(span, self.last, self.agent_name)

    def as_dict(self) -> dict[str, dict[str, int]]:
        return {
            "last": self.last.to_dict(),
            "total": self.total.to_dict(),
        }
