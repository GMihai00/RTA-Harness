"""OpenTelemetry tracing setup for agents."""

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry import trace


def setup_tracing(
    *,
    endpoint: str | None = None,
    exporter: SpanExporter | None = None,
    register_global: bool = True,
) -> TracerProvider:
    """Create a provider with batched span export.

    With no custom exporter, use OTLP/HTTP and standard OpenTelemetry
    environment settings. An explicit endpoint overrides the environment.
    Unless register_global is false, install the provider for agent tracing.
    """
    if endpoint is not None and exporter is not None:
        raise ValueError("Specify either an OTLP endpoint or a custom exporter, not both.")

    if exporter is None:
        exporter = OTLPSpanExporter(endpoint=endpoint)
    provider = TracerProvider()
    provider.add_span_processor(BatchSpanProcessor(exporter))
    if register_global:
        trace.set_tracer_provider(provider)
        if trace.get_tracer_provider() is not provider:
            provider.shutdown()
            raise RuntimeError("An OpenTelemetry tracer provider is already installed.")
    return provider


def setup_phoenix_tracing(*, register_global: bool = True) -> TracerProvider:
    """Set up OTLP/HTTP export to a local Phoenix dashboard on port 6006."""
    return setup_tracing(
        endpoint="http://localhost:6006/v1/traces",
        register_global=register_global,
    )
