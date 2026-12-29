"""OpenTelemetry tracing setup for agents."""

import socket
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry import trace


def is_port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    """Check if a port is open on a host."""
    try:
        with socket.create_connection((host, port), timeout):
            return True
    except OSError:
        return False


def setup_tracing() -> TracerProvider:
    """
    Setup OpenTelemetry tracing with Phoenix dashboard.
    
    Requires arize phoenix dashboard to be started on local.
    """
    provider = TracerProvider()
    
    if is_port_open("localhost", 6006):
        provider.add_span_processor(
            BatchSpanProcessor(
                OTLPSpanExporter(
                    endpoint="http://localhost:6006/v1/traces"
                )
            )
        )
        print("Tracing enabled.")
    else:
        print("Tracing disabled (Phoenix dashboard not running).")
    
    trace.set_tracer_provider(provider)
    return provider
