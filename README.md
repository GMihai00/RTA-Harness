# RTA Harness

Research Traceable Agent Harness (RTA Harness) is a standalone Python agent harness that merges in capabilities of common model providers while adding full system traceability by orchestrating OTel events, spans and traces on every tool/model/agent call. Distribution:
`rta-harness`; Python imports: `rta_harness`. Requires Python 3.12 or newer.

## Install

From this project directory:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/rta-harness --help
.venv/bin/rta-harness list
```

For a non-editable install, rebuild and reinstall with
`.venv/bin/python -m pip install .`, then exit the running CLI and start
`.venv/bin/rta-harness` again. The supported provider values are `ghcopilot`
and `ollama`; change any `defaults.provider` set to `remote` before restarting.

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

`python -m rta_harness` and `python -m rta_harness.tools.cli` expose the same CLI.
When no CLI or configured message is supplied, the interactive REPL starts;
`/help` lists its commands.
Without `--config`, the CLI looks for `agents.json` in the current working
directory, then tries `~/agents.json` if the local file is missing. Passing
`--config` uses only the specified path. Provider services are not launched
by this package, except for the Copilot SDK's optional managed runtime.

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

To also expose Copilot's built-in tools, set `"enableBuiltinTools": true`
inside `defaults`. The setting is off by default and applies to Copilot fleet
agents (including specialists), not Ollama or the separate history extractor.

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
configured. The optional [tracing helper](src/rta_harness/telemetry/tracing.py)
creates a provider with batched span export. It uses standard OpenTelemetry
settings for OTLP/HTTP unless given an explicit endpoint or a custom exporter.
It exports **traces**, not a separate stream of application logs or metrics.

#### What appears in a trace

| Span                  | Meaning and useful fields                                                                                                                                |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `agent.run`         | An agent turn: input, final output, status and provider-reported token totals when available. Copilot turns also include the model and `session.id`.   |
| `agent.call`        | Delegation to another agent: target `agent.name`, delegated task and returned findings. The local/Ollama path can contain an extra delegation wrapper. |
| `model.call`        | An Ollama model invocation: model name, latest message, output, duration and reported tokens.                                                            |
| `assistant.message` | A completed Copilot SDK assistant message: model, message/API-call identifiers when supplied, phase, text and structured tool requests.                  |
| `mcp.call`          | A registered MCP tool invocation: `tool.name`, input arguments, output and error status when the tool fails.                                           |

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
The `--trace` option defaults to local Phoenix unless an OTLP endpoint is configured.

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
   `null`. For library use, import `setup_phoenix_tracing` from `rta_harness`
   and call it once before constructing agents. It targets
   `http://localhost:6006/v1/traces`; retain the returned provider for
   flushing/shutdown.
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
  Instrument those services separately when server-side visibility is needed.
- Tracing setup does not probe the collector. Connectivity or authentication
  failures are reported by the exporter when it attempts to send spans.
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

To select a different collector in the CLI, set the traces endpoint (full
URL) or the base `OTEL_EXPORTER_OTLP_ENDPOINT`:

```bash
OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://localhost:4318/v1/traces rta-harness --trace
```

In Python, `setup_tracing()` reads the same environment variables or accepts
an explicit endpoint. For example:

```python
from rta_harness import setup_tracing
from rta_harness.tools.cli import main

provider = setup_tracing(endpoint="http://localhost:4318/v1/traces")
try:
    raise SystemExit(main(["--config", "agents.json"]))
finally:
    provider.force_flush()
    provider.shutdown()
```

For authentication, the default exporter reads standard OTel settings such as
`OTEL_EXPORTER_OTLP_TRACES_HEADERS`. For a different transport or export
destination, pass `setup_tracing(exporter=my_exporter)` instead. Use
`register_global=False` if you want to manage the returned provider yourself;
agents continue using the application's global provider.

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

Copilot tool requests are approved automatically, including built-in tool
requests when enabled. Enable built-ins only in a workspace you trust, and
register only trusted tools and endpoints.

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

The package also exports `Agent`, `OllamaMCPAgent`,
authentication helpers and history extractors. Every agent exposes
`agent_name`, `agent_description`, `model` and `system_prompt`. Constructors
take these shared settings explicitly and provider-specific settings as
keyword arguments (`CopilotAgentOptions`, `OllamaAgentOptions`). Unsupported
options are logged as warnings and ignored, so callers can reuse an options
dictionary when switching providers. For example, Copilot ignores Ollama's
`think`; it does not change Copilot's reasoning behavior. Use
`agent.register_agents([specialist])` for delegation, and
`agent.register_tools(client, tools, bound_arguments={...})` for MCP tools.
Internally, `Agent` owns shared history settings and composes separate
telemetry, usage tracking, MCP registration, and delegation components.
Ollama builds tool schemas for each model call that allows tools and handles
the results in its own loop. Copilot registers tools and callbacks when the
SDK session starts, and the SDK invokes those callbacks.

Package layout: the concrete agents (`copilot_agent`, `ollama_agent`)
live at the package root. The [base agent](src/rta_harness/models/agent.py)
lives with delegation, MCP registration, and token-usage tracking.
[Authentication](src/rta_harness/auth/) and [telemetry](src/rta_harness/telemetry/)
are shared library infrastructure; telemetry contains both tracing setup and
per-agent instrumentation. [Knowledge extractors](src/rta_harness/knowledge/)
stay separate, and [tools](src/rta_harness/tools/) contains only the CLI and
fleet configuration. Package-level imports such as `from rta_harness import AuthProvider, setup_tracing` work independently of the CLI.

Keep the MCP client open for the entire conversation and register tools and
subagents before the first Copilot turn.

Fleet configuration loading is available through
`rta_harness.tools.config.load_fleet_config(path)`. Omitting `path` uses the same
current-directory-then-home lookup as the CLI. The programmatic Copilot API
supports reasoning effort and structured response schemas; those options are
not additional CLI flags in this extraction. Callers must validate structured
responses, particularly the schema-instructed JSON path used for Claude models.

## Tests and builds

The [Package CI workflow](.github/workflows/package-ci.yml) runs for every pull
request targeting `master`, when started manually from **Actions → Python
package CI → Run workflow**, and when called by the publish workflow. Its first
step checks whether the PR changes any path in the workflow's `PACKAGE_PATHS`
variable: `src/`, `pyproject.toml`, the Package CI workflow, or the
[shared Grype](.github/workflows/grype-audit.yml) or
[pip-audit](.github/workflows/pip-audit.yml) workflow. If not, the build, tests,
and audits are skipped. Manual and publish runs always run them. When they run,
the workflow:

- builds the wheel once, then runs the unit tests against the installed wheel
  and scans the unpacked wheel with Grype;
- audits the resolved dependencies with `pip-audit`, which fails on any known
  vulnerability;
- audits the resolved dependencies with Grype, which fails on high or critical
  findings.

The final `ci-passed` job passes only if every package job succeeded, or if all
were skipped because no package files changed.

There is no push-triggered workflow on `master`; changes are expected to land
through pull requests. To enforce that, add a `master` branch ruleset under
**Settings → Rules → Rulesets** that requires a pull request and the
`ci-passed` status check before merging.

Run the tests and build a wheel from the repository root:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m pip wheel --no-deps . --wheel-dir dist
```

The wheel is written to `dist/`. To install it into the project virtual
environment and use the rebuilt CLI:

```bash
.venv/bin/python -m pip install --no-deps --force-reinstall dist/rta_harness-0.1.0-py3-none-any.whl
.venv/bin/rta-harness --help
```

For a fresh environment that does not already have the dependencies installed,
omit `--no-deps` from the install command.

Tests use synthetic data, mock provider sessions, and an
in-memory trace exporter. No running models, MCP servers, Phoenix instance or
datasets are needed.

## Contributing

Create a branch from `master` for your changes and open a pull request targeting
`master`. Before opening the PR, run the local checks described in
[Tests and builds](#tests-and-builds). The
Package CI workflow reports the `ci-passed` check, which should be required by
the `master` branch ruleset before merging.

## Vulnerability scans

To run only the vulnerability scans, use **Actions → Vulnerability scan →
Run workflow** and select `master`. The
[workflow](.github/workflows/vulnerability-scan.yml) builds a wheel for Grype
and audits resolved dependencies with Grype and `pip-audit`. It does not run
unit tests or publish anything.

All scan failures use a single "Vulnerability scan failed on master" tracking
issue, even if multiple scanners report the same vulnerability. The workflow
comments with a link to the run if the issue already exists, even if it is
closed. It does not reopen closed issues. Scan jobs can also fail because of
errors, so check the run for details. Package CI and publish runs do not
create issues.

The weekly schedule is disabled. To enable it, uncomment `schedule` in the
workflow; GitHub will run it Mondays at 06:17 UTC on the default branch, which
must be `master`.

## Publishing to PyPI

The [publish workflow](.github/workflows/publish-package.yml) runs only when
manually dispatched from `master` in the **Actions** tab:

1. Run **Publish Python package** with `operation: prepare` and choose a
   `patch`, `minor`, or `major` bump. It opens a PR updating `pyproject.toml`.
2. Review and merge the version-bump PR.
3. Run the workflow again with `operation: publish` and the merged PR number.
   The workflow checks the version on `master`, runs Package CI (wheel build,
   unit tests, and audits), and publishes a wheel only if all checks pass.

One-time setup: allow GitHub Actions to create pull requests in **Settings →
Actions → General**. Create a GitHub environment named `pypi`, restrict it
to `master`, and configure a [Trusted Publisher on PyPI](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
for this repository, workflow `publish-package.yml`, and environment `pypi`.
Use a pending publisher for the first upload. No PyPI API token is needed.

## Extraction boundary

This is an independent copy, not a symlink or an import shim. The original
application and its `models` imports are unchanged. Future changes will not
automatically propagate between the two copies; migrating the application to
this dependency is a separate step.

The extraction preserves the Copilot and Ollama orchestration behavior. The
standalone-specific changes are the `rta_harness` namespace, installable
packaging and CLI entry points, local and home config lookup, explicit
environment loading, opt-in tracing and domain-neutral instruction wording.
Tests tied to clinical benchmark schemas/configs are intentionally excluded.
No new license grant or package publication is implied.
