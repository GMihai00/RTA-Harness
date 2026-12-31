# RTA Harness

Research Traceable Agent Harness (RTA Harness) is a standalone Python agent harness that merges in capabilities of common model providers while adding full system traceability by orchestrating OTel events, spans and traces on every tool/model/agent call.

## Requirements and installation

Requires **Python 3.12+** and access to at least one model provider:

```bash
python -m pip install rta-harness
```
Have either supported model providers installed locally:
- **Copilot:** [Install the GitHub Copilot CLI](https://docs.github.com/en/copilot/how-tos/copilot-cli/install-copilot-cli)
  and sign in with `copilot login`. The SDK can start its own Copilot runtime.
- **Ollama:** [Install Ollama](https://ollama.com/download), run `ollama serve`
  if it isn't already running, and pull a model (for example,
  `ollama pull qwen3:8b`).

## Python Samples

### Local Ollama agents

```python
import asyncio

from rta_harness import OllamaMCPAgent


async def main():
    agent = OllamaMCPAgent(
        model="qwen3:8b",
        agent_name="researcher",
        system_prompt="Answer clearly and concisely.",
    )
    print(await agent.chat("What is a vector database?"))


asyncio.run(main())
```

### Multi-Agent orchestration with Github Copilot

```python
import asyncio
from contextlib import AsyncExitStack

from fastmcp.client import Client
from rta_harness import CopilotMCPAgent


async def chat_with_fleet(prompt: str, *, mcp_url: str | None = None) -> None:
    async with AsyncExitStack() as stack:
        client = await stack.enter_async_context(Client(mcp_url)) if mcp_url else None

        researcher = CopilotMCPAgent(
            model="auto",
            agent_name="researcher",
            agent_description="Answers focused questions and uses MCP tools when available.",
            system_prompt="Answer the delegated question. Use the relevant tool if available.",
            enable_builtin_tools=False,
        )
        stack.push_async_callback(researcher.close)
        if client is not None:
            researcher.register_tools(client, await client.list_tools())

        coordinator = CopilotMCPAgent(
            model="auto",
            agent_name="coordinator",
            system_prompt="Delegate the question to the researcher and summarize the result.",
            enable_builtin_tools=False,
        )
        stack.push_async_callback(coordinator.close)
        coordinator.register_agents([researcher])

        print(await coordinator.chat(prompt))
        print("Coordinator token usage:", coordinator.get_token_usage())


if __name__ == "__main__":
    asyncio.run(chat_with_fleet("Compare SQLite and PostgreSQL for a small web app."))
```

## OpenTelemetry tracing and Phoenix

**Prerequisite**: [Phoenix running](https://arize.com/docs/phoenix/self-hosting/deployment-options/docker)
running locally on `localhost:6006`

```python
from rta_harness import setup_tracing

provider = setup_tracing(endpoint="http://localhost:6006/v1/traces")
try:
    await chat_with_fleet(
        "Predict ....",
        mcp_url="http://127.0.0.1:8000/mcp",
    )
finally:
    provider.shutdown()
```

![Sample Otel trace orchestration Pheonix dashboard view](https://raw.githubusercontent.com/GMihai00/RTA-Harness/master/misc/Pheonix.png)


## Tools - CLI

`rta-harness` provides and optional CLI that allows you to preconfigure an agent fleet through and `agents.json` file JSON.

```json
{
  "defaults": {
    "agent": "coordinator",
    "provider": "ghcopilot",
    "model": "auto",
    "enableBuiltinTools": false
  },
  "delegationPrompt": "Send the researcher a focused question and summarize its findings.",
  "agents": [
    {
      "id": "coordinator",
      "name": "Coordinator",
      "description": "Delegates questions and summarizes the results.",
      "systemPrompt": "Delegate the question to the researcher before answering.",
      "delegates": ["researcher"]
    },
    {
      "id": "researcher",
      "name": "Researcher",
      "description": "Answers focused questions.",
      "systemPrompt": "Answer the delegated question clearly and concisely."
    }
  ]
}
```

```bash
rta-harness --config agents.json chat
```

For view the full list of CLI options run `rta-harness --help`.

## Get to know more

For more examples, visit the [GitHub repository](https://github.com/GMihai00/RTA-Harness). You can find more usage `samples` as well as instructions on how to contribute to the repo.

### Contributing

Contributions are welcome, from bug fixes to new model providers. Fork the
repository, make your change with tests, and open a pull request against
`master`; it is merged once the CI checks pass and a maintainer approves it.

To add a provider, subclass `rta_harness.Agent` and implement `chat()`. The
base class already supplies MCP tool registration, delegation to other
agents, token-usage tracking, and OpenTelemetry instrumentation, so a new
provider only has to translate between the harness and its model API.
`CopilotMCPAgent` and `OllamaMCPAgent` are reference implementations, and
agents from different providers can be mixed in the same fleet.

### Security updates

Every pull request is audited with `pip-audit` and Grype for known
vulnerabilities in the package's dependencies. Vulnerability fixes and
dependency patches are shipped as new patch releases, so keep the package
up to date with `python -m pip install --upgrade rta-harness`. To report a
suspected vulnerability, [open an issue](https://github.com/GMihai00/RTA-Harness/issues/new)
asking for a private contact, without including any vulnerability details.