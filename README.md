# RTA Harness

Research Traceable Agent Harness (RTA Harness) is a standalone Python agent harness that merges in capabilities of common model providers while adding full system traceability by orchestrating OTel events, spans and traces on every tool/model/agent call. Distribution:
`rta-harness`; Python imports: `rta_harness`. Requires Python 3.11 or newer.

## Install

From this project directory:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/rta-harness --help
.venv/bin/rta-harness list
```

For another Python project, install this directory with that project's
interpreter:

```bash
python -m pip install -e /path/to/rta-harness
```

No datasets, model weights, credentials, application servers, benchmark runners
or clinical fleet configurations are included. Dependencies are declared in
[pyproject.toml](pyproject.toml), rather than copied from the research
environment's full dependency list. The Copilot SDK is pinned to the API version
used by this implementation.

## CLI

Edit the generic [fleet config](agents.json) to select your provider, model and
initial message:

```json
{
  "defaults": {
    "agent": "coordinator",
    "provider": "ghcopilot",
    "model": "auto",
    "message": "Describe how you would approach this task."
  }
}
```

These are fields within the complete supplied config, not a replacement for it.
Then run from this directory:

```bash
rta-harness
```

There is no need to repeat provider, model or message on the command line.
The default command is `chat`; `rta-harness --config /path/to/agents.json`
works from another directory. Set `defaults.model` to your chosen model ID;
the example's `auto` value lets Copilot choose. To start the REPL instead,
remove `defaults.message` or set it to `null`.

CLI flags remain optional overrides:

```bash
# Requires an installed and authenticated Copilot CLI.
rta-harness chat \
  --provider ghcopilot --model YOUR_MODEL --message "Compare two approaches."

# Connect to an existing Copilot runtime instead of allowing a managed fallback.
rta-harness chat \
  --provider ghcopilot --model YOUR_MODEL --url localhost:4321 \
  --no-managed-copilot-fallback

# Requires Ollama running with the selected model already installed.
rta-harness chat \
  --provider ollama --model YOUR_LOCAL_MODEL
```

`python -m rta_harness` and `python -m rta_harness.cli` expose the same CLI.
When no CLI or configured message is supplied, the interactive REPL starts;
`/help` lists its commands.
The default config is `agents.json` relative to the current working directory,
not the installation location. Provider services are not launched by this
package, except for the Copilot SDK's optional managed runtime.

### MCP tools

In your fleet JSON, declare a server and assign its exact tool names to agents:

```json
{
  "mcpServers": {
    "documents": {
      "url": "http://localhost:8080/mcp",
      "authEnv": "DOCUMENTS_TOKEN"
    }
  },
  "agents": [
    {
      "id": "assistant",
      "name": "assistant",
      "description": "Searches documents.",
      "systemPrompt": "Use the supplied search tool to answer questions.",
      "mcpTools": {"documents": ["search_documents"]}
    }
  ]
}
```

Merge those fields into a complete fleet config and set `defaults.agent` to
`assistant`. Omit `authEnv` for an unauthenticated server. `--no-mcp` skips MCP
connections. The CLI coordinator can delegate to every other configured agent;
non-coordinator agents use their configured `delegates`.

Environment files are **not automatically discovered or loaded**. Export
credentials in the calling environment or explicitly use:

```bash
rta-harness --env-file /path/to/private.env \
  --config agents.json list
```

Repeat `--env-file` if needed. Existing environment variables take precedence;
earlier files take precedence over later ones. Keep credentials out of fleet
JSON and version control.

### OpenTelemetry and orchestration visibility

![Sample Otel trace orchestration Pheonix dashboard view](./misc/Pheonix.png)

The harness orchestrates agents; **OpenTelemetry (OTel) observes that
orchestration**. Spans connect a coordinator turn to its delegations, specialist
turns, model activity and MCP calls. This helps distinguish a slow model from a
slow tool, a failed specialist or a coordinator that did not use the retrieved
evidence.

Importing the library does not probe ports, configure global tracing or start
an exporter. Agents use the host application's OTel provider if one is already
configured. The optional [tracing helper](src/rta_harness/tracing.py) installs a
`TracerProvider`, a `BatchSpanProcessor` and an OTLP/HTTP exporter targeting
`http://localhost:6006/v1/traces`. It exports **traces**, not a separate stream
of application logs or metrics.

#### What appears in a trace

| Span | Meaning and useful fields |
| --- | --- |
| `agent.run` | An agent turn: input, final output, status and provider-reported token totals when available. Copilot turns also include the model and `session.id`. |
| `agent.call` | Delegation to another agent: target `agent.name`, delegated task and returned findings. The local/Ollama path can contain an extra delegation wrapper. |
| `model.call` | An Ollama model invocation: model name, latest message, output, duration and reported tokens. |
| `assistant.message` | A completed Copilot SDK assistant message: model, message/API-call identifiers when supplied, phase, text and structured tool requests. |
| `mcp.call` | A registered MCP tool invocation: `tool.name`, input arguments, output and error status when the tool fails. |

A typical Copilot delegation has this shape; actual order and repetition depend
on the model's decisions:

```text
agent.run                         coordinator turn
  assistant.message               task/delegation request
  agent.call                      delegation to specialist
    agent.run                     specialist turn
      assistant.message           tool request
      mcp.call                    tool arguments and returned evidence
      assistant.message           specialist findings
  assistant.message               coordinator synthesis
```

Spans carry OpenInference-style attributes such as `openinference.span.kind`,
`input.value`, `output.value`, `llm.model_name` and `llm.token_count.*` where
implemented. Phoenix can present LLM inputs/outputs and tool requests using
these fields; generic OTel viewers can inspect the underlying attributes.

For Copilot, the harness explicitly restores the active trace context inside
SDK callbacks and passes it into delegated agents. Nested Copilot turns share
the coordinator's `session.id` for that turn. In the CLI, each new top-level
Copilot `chat()` call creates a new trace/session grouping, even if it continues
the same conversation; this ID is not the persistent Copilot SDK conversation
ID. An embedding application's active parent span can instead join turns into
its own trace.

#### Debugging with Arize Phoenix

**Arize Phoenix** is the LLM-focused dashboard referred to here. It is not the
same product as the **.NET Aspire dashboard**, which is a general OTel viewer.
The built-in `--trace` option is wired to local Phoenix, not Aspire.

1. **Start Phoenix before the harness.** Reuse your existing dashboard launch
   command if you have one. Alternatively, with Docker installed, this starts
   a temporary local instance without installing Phoenix into the harness's
   Python environment:

   ```bash
   docker run --rm -it --name rta-phoenix \
     -p 127.0.0.1:6006:6006 arizephoenix/phoenix:latest
   ```

   Do not start a second instance if port 6006 is already in use. This example
   has no persistent storage; configure persistence and pin a published image
   version for reproducible experiment tracking.

2. **Enable export when starting the harness:**

   ```bash
   .venv/bin/rta-harness --trace
   # Or use another fleet config:
   .venv/bin/rta-harness --trace --config /path/to/agents.json
   ```

   Provider, model and initial message still come from the fleet config.
   For multiple interactive turns, remove `defaults.message` or set it to
   `null`. For library use, call `setup_tracing()` once before constructing
   agents and retain the returned provider for flushing/shutdown.

3. **Open [Phoenix](http://localhost:6006)** and inspect the traces view. Find
   the run by start time, model or input, then open its span tree.

4. **Follow the evidence through the tree:**
   - At the coordinator `agent.run`, check the original task and final answer.
   - At `agent.call`, inspect the exact delegated task and specialist response.
     This exposes lost identifiers, incomplete instructions or irrelevant
     delegation.
   - At `mcp.call`, compare arguments with the intended scope, then inspect the
     returned payload. An empty successful result differs from a tool error;
     do not infer missing data merely from the final prose.
   - At `assistant.message`, inspect the message phase and requested tool names
     and arguments. These completed-message spans can arrive before the full
     turn finishes, giving visibility into a long-running conversation.
   - Compare the specialist findings with the coordinator synthesis to see
     whether retrieved evidence was omitted or misinterpreted.
   - Check error spans and their parents. A tool failure can be returned to the
     model as an explicit failure while the overall turn still finishes
     successfully; a green root span does not mean every child call succeeded.

5. **Interpret time and tokens carefully.** `agent.run` covers the full turn;
   `mcp.call` covers a tool round trip, and Ollama's `model.call` covers its model
   invocation. Copilot `assistant.message` spans describe completed events,
   not the full network inference duration. Coordinator token totals can
   already include delegated usage, so summing every parent and child
   double-counts tokens. Missing token attributes mean usage was unavailable,
   not that the call cost zero tokens.

#### Visibility limits and missing traces

- The Copilot SDK owns its internal model/tool loop. These traces expose
  harness activity and completed SDK messages, not every internal provider
  request, retry or reasoning step. Streamed reasoning/progress text is not
  automatically stored as its own trace span.
- `mcp.call` is a client-side span. The harness does not automatically inject
  trace headers into MCP requests or instrument MCP server internals.
  `RemoteAgent` likewise does not currently add HTTP/client spans or propagate
  trace headers. Instrument those services separately when server-side
  visibility is needed.
- The helper checks whether `localhost:6006` accepts a TCP connection **once at
  startup**. If Phoenix is unavailable, it installs a provider without an
  exporter; start Phoenix and restart the harness with `--trace`. An open port
  and the message `Tracing enabled` do not prove successful OTLP ingestion.
- Export is batched, so allow a short delay and refresh the dashboard. A hard
  kill can lose pending spans. A still-open parent span is not exported until
  it ends, and silence in the dashboard alone does not establish that a run
  was cancelled. Check terminal logs and process state as well.
- If spans remain absent, check exporter errors in the terminal, the receiver's
  `/v1/traces` endpoint and network reachability. Here `localhost` means the
  harness process's host/container, not necessarily the dashboard's.
- Configure the global OTel provider once. Do not combine `--trace` or
  `setup_tracing()` with a different provider already installed by your host
  application.

For an embedding application, call `provider.force_flush()` and
`provider.shutdown()` in its shutdown path after agents have closed. This is
especially useful for short-lived experiments.

#### Using Aspire or another OTLP collector

The [standalone Aspire dashboard](https://aspire.dev/dashboard/standalone/)
can also receive these OTel traces. Its documented default OTLP/HTTP endpoint
is `http://localhost:4318` and its UI is at `http://localhost:18888`; collector
authentication and actual port mappings depend on how it is started. Phoenix's
LLM-specific presentation is not guaranteed in a generic viewer.

To select a different collector, configure OTel in your embedding application
instead of using `--trace`. For example, set
`OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://localhost:4318/v1/traces` and use:

```python
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from rta_harness.cli import main

provider = TracerProvider(
    resource=Resource.create({"service.name": "rta-harness"})
)
provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
trace.set_tracer_provider(provider)
try:
    raise SystemExit(main(["--config", "agents.json"]))
finally:
    provider.force_flush()
    provider.shutdown()
```

The exporter in this example reads standard OTel environment configuration,
including `OTEL_EXPORTER_OTLP_TRACES_HEADERS` if the collector requires
authentication. The built-in Phoenix helper supplies its endpoint explicitly:
setting `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` alone does **not** retarget
`--trace`.

See the official [Phoenix Docker guide](https://arize.com/docs/phoenix/self-hosting/deployment-options/docker)
and [Aspire standalone guide](https://aspire.dev/dashboard/standalone/) for
dashboard deployment, persistence and authentication options.

#### Data handling

Traces include prompts, responses, tool arguments and tool payloads. They are
not automatically redacted; bound arguments hidden from a model's tool schema
can still appear in a tool result or span. Dashboard retention is separate
from the agent's conversation history, and `/reset` does not delete exported
traces. Keep collectors private and enable exporting only when those data may
be sent to and retained by the collector.

Copilot built-in tools are disabled by default; explicitly registered tools
and delegations are approved automatically. Register only trusted tools and
endpoints.

## Python API

```python
import asyncio

from rta_harness import CopilotMCPAgent


async def main():
    agent = CopilotMCPAgent(
        model="YOUR_MODEL",
        agent_name="assistant",
        system_prompt="Answer accurately and concisely.",
        reasoning_effort="high",
    )
    try:
        print(await agent.chat("Explain the tradeoffs."))
        print(agent.get_token_usage())
    finally:
        await agent.close()


asyncio.run(main())
```

The package also exports `Agent`, `LocalAgent`, `OllamaMCPAgent`,
`RemoteAgent`, authentication helpers and history extractors. Use
`agent.register_agents([specialist])` for delegation, and
`agent.register_tools(client, tools, bound_arguments={...})` for MCP tools.
Keep the MCP client open for the entire conversation and register tools and
subagents before the first Copilot turn. The HTTP `RemoteAgent` expects
`POST <endpoint>/chat` with `{"message": "..."}` and a response containing
`{"content": "..."}`.

Fleet configuration loading is available through
`rta_harness.config.load_fleet_config(path)`. The programmatic Copilot API
supports reasoning effort and structured response schemas; those options are
not additional CLI flags in this extraction. Callers must validate structured
responses, particularly the schema-instructed JSON path used for Claude models.

## Tests and builds

```bash
python -m unittest discover -s tests -v
python -m pip wheel --no-deps . --wheel-dir dist
```

Tests use synthetic data, mock provider sessions and HTTP transports, and an
in-memory trace exporter. No running models, MCP servers, Phoenix instance or
datasets are needed.

## Extraction boundary

This is an independent copy, not a symlink or an import shim. The original
application and its `models` imports are unchanged. Future changes will not
automatically propagate between the two copies; migrating the application to
this dependency is a separate step.

The extraction preserves the agent classes and orchestration behavior. The
standalone-specific changes are the `rta_harness` namespace, installable
packaging and CLI entry points, current-directory config lookup, explicit
environment loading, opt-in tracing and domain-neutral instruction wording.
Tests tied to clinical benchmark schemas/configs are intentionally excluded.
No new license grant or package publication is implied.
