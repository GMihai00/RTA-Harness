"""Single Ollama agent, optionally with an image.

Requires a running Ollama server (`ollama serve`) and a pulled model.

Run:
    OLLAMA_MODEL=qwen3:8b python samples/ollama_agent.py "What is a vector database?"
    OLLAMA_MODEL=llava python samples/ollama_agent.py "Describe this image." --image photo.png
"""

import argparse
import asyncio
import os

from rta_harness import OllamaMCPAgent


async def main(prompt: str, image_path: str | None) -> None:
    agent = OllamaMCPAgent(
        model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
        agent_name="local-assistant",
        agent_description="Local assistant running on Ollama.",
        system_prompt="You are a concise, accurate assistant.",
        think=False,
        num_ctx=16384,
    )
    print(await agent.chat(prompt, image_path=image_path))
    print(f"\nToken usage: {agent.get_token_usage()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", nargs="?", default="Say hello and introduce yourself.")
    parser.add_argument("--image", help="Optional image path for vision models.")
    args = parser.parse_args()
    asyncio.run(main(args.prompt, args.image))
