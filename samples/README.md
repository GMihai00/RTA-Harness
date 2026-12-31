# Samples

Runnable examples for `rta-harness`. Install the package first (see the
[main README](../README.md#install)), then run from the repository root.

| Sample | Shows |
| --- | --- |
| [copilot_agent.py](./copilot_agent.py) | A single Copilot SDK agent. |
| [ollama_agent.py](./ollama_agent.py) | A single local Ollama agent, with optional image input. |
| [multi_agent.py](./multi_agent.py) | A Copilot coordinator delegating to `researcher` and `reviewer` specialists (Copilot or Ollama), with optional MCP tools and Phoenix tracing. |
| [agents.json](./agents.json) | The same multi-agent fleet, configured for the `rta-harness` CLI. |
| [mcp_server.py](./mcp_server.py) | A local temperature-conversion tool for testing MCP calls and their traces. |

## Starting the model servers

### Copilot runtime

Install and sign in to the GitHub Copilot CLI once:

```bash
npm install -g @github/copilot
copilot login
```

Start a local headless runtime in a separate terminal and point the samples at it:

```bash
copilot --headless --port 4321
export COPILOT_CLI_URL=localhost:4321
```

If `COPILOT_CLI_URL` is not set, the Copilot SDK starts and stops its own
runtime for each run. Running a separate server avoids that startup cost and
lets several scripts share one runtime.

#### Connect with a token

`COPILOT_CONNECTION_TOKEN` is a shared secret you choose for the headless
runtime connection, not a GitHub access token or a replacement for
`copilot login`. In **both** Bash terminals, enter the same non-empty secret
at the hidden prompt:

```bash
read -rsp "Copilot connection token: " COPILOT_CONNECTION_TOKEN
printf '\n'
export COPILOT_CONNECTION_TOKEN
```

In the server terminal, set the token **before** starting
`copilot --headless --port 4321`. Restart the server if it was already running.
In the sample terminal, set `COPILOT_CLI_URL` as above, then run either
[copilot_agent.py](./copilot_agent.py) or [multi_agent.py](./multi_agent.py).
Both read the token from the environment automatically. Leave it unset when
using an SDK-managed runtime or when the headless server does not require one.

### Ollama

Install Ollama (Linux; see [ollama.com/download](https://ollama.com/download)
for other platforms), start the server, and pull a model:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama serve                 # listens on http://localhost:11434
ollama pull qwen3:8b         # in another terminal
ollama list                  # check the model is installed
export OLLAMA_MODEL=qwen3:8b
```

On Linux the installer usually registers a systemd service. If `ollama serve`
reports that the address is already in use, the server is already running.
Pull a vision model such as `llava` to run the image example.

## Copilot agent

```bash
python samples/copilot_agent.py "Explain what an MCP server is in two sentences."
```

Set `COPILOT_MODEL` to choose a model (the default is `auto`).

## Ollama agent

Requires a running Ollama server and an installed model (see above).

```bash
OLLAMA_MODEL=qwen3:8b python samples/ollama_agent.py "What is a vector database?"
OLLAMA_MODEL=llava python samples/ollama_agent.py "Describe this image." --image photo.png
```

## Multi-agent

```bash
# Copilot coordinator + Copilot specialists
python samples/multi_agent.py "Compare SQLite and PostgreSQL for a small web app."

# Copilot coordinator + local Ollama specialists
python samples/multi_agent.py --specialist-provider ollama "..."

# Give the researcher tools from a streamable HTTP MCP server
python samples/multi_agent.py --mcp-url http://localhost:8000/mcp "..."

# Export traces to a local Phoenix dashboard (http://localhost:6006)
python samples/multi_agent.py --trace "..."
```

Copilot agents need tools and sub-agents registered before their first
`chat()`, so registration happens before the coordinator is called.

## Trace a local MCP tool call

Start the sample MCP server and leave it running:

```bash
python samples/mcp_server.py
```

Start [Phoenix](https://arize.com/docs/phoenix/self-hosting/deployment-options/docker)
on port 6006, then run in another terminal:

```bash
python samples/multi_agent.py --trace --mcp-url http://127.0.0.1:8000/mcp \
  "Delegate to the researcher and ask it to use the temperature tool to convert 25 C to Fahrenheit."
```

Open [Phoenix](http://localhost:6006), select the latest trace, and expand
`agent.run` → `agent.call` → the researcher's `agent.run` → `mcp.call`.
The tool span shows the arguments, result, duration, and status if the model
chose to call the tool. See the [PyPI guide](../README.pypi.md#trace-a-request-in-phoenix)
for how to read the trace and configure another receiver.

## Multi-agent from the CLI

```bash
rta-harness --config samples/agents.json list
rta-harness --config samples/agents.json chat \
  --message "Compare SQLite and PostgreSQL for a small web app."

# Use the local Copilot server started above
rta-harness --config samples/agents.json chat --url localhost:4321 \
  --message "Compare SQLite and PostgreSQL for a small web app."
```
