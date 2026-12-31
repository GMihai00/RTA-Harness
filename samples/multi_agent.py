"""Coordinator agent that delegates to specialist sub-agents.

Each registered sub-agent is exposed to the coordinator as a delegation tool.
Agents of different providers can be mixed, e.g. a Copilot coordinator with
local Ollama specialists.

Run:
    python samples/multi_agent.py "Compare SQLite and PostgreSQL for a small web app."
    python samples/multi_agent.py --specialist-provider ollama "..."
    python samples/multi_agent.py --mcp-url http://localhost:8000/mcp "..."
    python samples/multi_agent.py --trace "..."   # local Phoenix on :6006
"""

import argparse
import asyncio
import os
from contextlib import AsyncExitStack

from fastmcp.client import Client

from rta_harness import CopilotMCPAgent, OllamaMCPAgent, setup_phoenix_tracing


def build_specialist(provider: str, name: str, description: str, prompt: str):
    if provider == "ollama":
        return OllamaMCPAgent(
            model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
            agent_name=name,
            agent_description=description,
            system_prompt=prompt,
            think=False,
        )
    return CopilotMCPAgent(
        model=os.getenv("COPILOT_MODEL", "auto"),
        agent_name=name,
        agent_description=description,
        system_prompt=prompt,
        cli_url=os.getenv("COPILOT_CLI_URL"),
        reasoning_summary="none",
    )


async def run_agents(args: argparse.Namespace) -> None:
    researcher = build_specialist(
        args.specialist_provider,
        "researcher",
        "Gathers facts, trade-offs and evidence for a focused question.",
        "Research the delegated task. Return facts and trade-offs; flag uncertainty.",
    )
    reviewer = build_specialist(
        args.specialist_provider,
        "reviewer",
        "Critically reviews a draft answer for errors and gaps.",
        "Review the provided draft. List concrete errors, gaps and risky claims.",
    )
    coordinator = CopilotMCPAgent(
        model=os.getenv("COPILOT_MODEL", "auto"),
        agent_name="coordinator",
        agent_description="Plans work and synthesizes specialist findings.",
        system_prompt=(
            "Break the user's request into focused tasks. Delegate research to "
            "'researcher', have 'reviewer' check your draft, then give a final answer."
        ),
        cli_url=os.getenv("COPILOT_CLI_URL"),
        timeout=600,
        reasoning_summary="none",
    )

    agents = [coordinator, researcher, reviewer]
    async with AsyncExitStack() as stack:
        # Copilot agents require tools and sub-agents before their first chat.
        if args.mcp_url:
            client = await stack.enter_async_context(Client(args.mcp_url))
            researcher.register_tools(client, await client.list_tools())
        coordinator.register_agents([researcher, reviewer])

        try:
            print(await coordinator.chat(args.prompt))
            print()
            for agent in agents:
                print(f"{agent.agent_name}: {agent.get_token_usage()}")
        finally:
            await asyncio.gather(
                *(agent.close() for agent in agents if hasattr(agent, "close"))
            )


async def main(args: argparse.Namespace) -> None:
    provider = setup_phoenix_tracing() if args.trace else None
    try:
        await run_agents(args)
    finally:
        if provider is not None:
            provider.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "prompt",
        nargs="?",
        default="Compare SQLite and PostgreSQL for a small web app.",
    )
    parser.add_argument(
        "--specialist-provider", choices=["ghcopilot", "ollama"], default="ghcopilot"
    )
    parser.add_argument("--mcp-url", help="Streamable HTTP MCP server for the researcher.")
    parser.add_argument("--trace", action="store_true", help="Export traces to local Phoenix.")
    asyncio.run(main(parser.parse_args()))
