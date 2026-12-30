"""Single Copilot agent.

Run:
    python samples/copilot_agent.py "Explain what an MCP server is in two sentences."

Set COPILOT_CLI_URL=host:port to reuse a running Copilot runtime; otherwise
the SDK spawns one. If the headless runtime requires a connection token,
export the same COPILOT_CONNECTION_TOKEN before running this sample.
"""

import asyncio
import os
import sys

from rta_harness import CopilotMCPAgent


async def main(prompt: str) -> None:
    agent = CopilotMCPAgent(
        model=os.getenv("COPILOT_MODEL", "auto"),
        agent_name="assistant",
        agent_description="General-purpose assistant.",
        system_prompt="You are a concise, accurate assistant.",
        cli_url=os.getenv("COPILOT_CLI_URL"),
        timeout=300,
        reasoning_summary="none",
        enable_builtin_tools=False,
    )
    try:
        print(await agent.chat(prompt))
        print(f"\nToken usage: {agent.get_token_usage()}")
    finally:
        await agent.close()


if __name__ == "__main__":
    asyncio.run(main(" ".join(sys.argv[1:]) or "Say hello and introduce yourself."))
