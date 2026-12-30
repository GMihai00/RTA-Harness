"""Provider-reported token usage data."""

from dataclasses import asdict, dataclass


@dataclass
class TokenUsage:
    """Exact token counts reported by a model provider."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, other: "TokenUsage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens

    def to_dict(self) -> dict[str, int]:
        return {
            **asdict(self),
            "total_tokens": self.total_tokens,
        }
