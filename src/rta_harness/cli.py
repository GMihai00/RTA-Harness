"""Config-driven development CLI for agent fleets.

Run with ``rta-harness --help`` or ``python -m rta_harness --help``.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import AsyncExitStack
import inspect
import json
import logging
import os
from pathlib import Path
import shlex
import sys
from typing import Sequence
from urllib.parse import urlparse

from dotenv import load_dotenv
from fastmcp.client import Client
from fastmcp.client.transports import StreamableHttpTransport

from .config import DEFAULT_CONFIG_PATH, FleetConfig, load_fleet_config
from .copilot_agent import CopilotMCPAgent
from .knowledge_extractor import (
    IKnowledgeExtractor,
    LLMDelegatedKnowledgeExtractor,
    SemanticRelevanceKnowledgeExtractor,
)
from .ollama_agent import OllamaMCPAgent
from .remote_agent import RemoteAgent
from .tracing import is_port_open, setup_tracing


REPL_COMMANDS = {
    "help": "Show this command list.",
    "agents": "List configured agents.",
    "use": "Switch coordinator: /use <agent-id>.",
    "status": "Show the active runtime configuration.",
    "tools": "List the active agent's MCP tools and subagents.",
    "reset": "Clear the active agent's conversation.",
    "usage": "Show token usage: /usage [all].",
    "reasoning": (
        "Set Copilot reasoning summaries: "
        "/reasoning <none|concise|detailed>."
    ),
    "quit": "Exit the CLI. /exit is an alias.",
}

REPL_HELP = """Slash commands:
  /help                         Show this command list
  /agents                       List configured agents
  /use <agent-id>               Switch the coordinating agent
  /status                       Show active provider/model settings
  /tools                        List active MCP tools and subagents
  /reset                        Clear the active conversation
  /usage [all]                  Show active or fleet token usage
  /reasoning <level>            Set none, concise, or detailed summaries
  /quit                         Exit (/exit also works)

Prefix a normal message with // to send a literal leading slash.
"""


class CLIStreamRenderer:
    """Render labelled streaming output from coordinators and subagents."""

    def __init__(self) -> None:
        self._active_section: tuple[str, str] | None = None
        self._line_open = False

    def __call__(
        self, agent_name: str, event_type: str, content: str
    ) -> None:
        if not content:
            return
        section = (agent_name, event_type)
        if section != self._active_section:
            if self._line_open:
                print()
            print(f"\n[{agent_name} | {event_type}]")
            self._active_section = section
            self._line_open = False

        if event_type in {"response", "reasoning"}:
            print(content, end="", flush=True)
            self._line_open = not content.endswith("\n")
        else:
            print(content, flush=True)
            self._line_open = False

    def finish(self) -> None:
        if self._line_open:
            print()
        self._active_section = None
        self._line_open = False


def _parse_repl_command(message: str) -> tuple[str, list[str]] | None:
    if not message.startswith("/") or message.startswith("//"):
        return None
    try:
        parts = shlex.split(message[1:])
    except ValueError as exc:
        raise ValueError(f"Invalid command syntax: {exc}") from exc
    if not parts:
        return "help", []
    return parts[0].lower(), parts[1:]


def _configure_readline(config: FleetConfig) -> None:
    try:
        import readline
    except ImportError:
        return

    commands = [f"/{name}" for name in REPL_COMMANDS]
    commands.append("/exit")

    def complete(text: str, state: int):
        line = readline.get_line_buffer()
        if line.startswith("/use "):
            candidates = [
                agent_id
                for agent_id in config.agents
                if agent_id.startswith(text)
            ]
        else:
            candidates = [
                command
                for command in commands
                if command.startswith(text)
            ]
        return candidates[state] if state < len(candidates) else None

    readline.set_completer(complete)
    readline.parse_and_bind("tab: complete")


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rta-harness",
        description="Inspect and chat with a configured development agent fleet.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Fleet JSON config (default: agents.json in the current directory).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        action="append",
        default=[],
        help=(
            "Load an explicit dotenv file; repeat to load additional files. "
            "Existing environment variables and earlier files take precedence."
        ),
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Enable tracing to a local Phoenix dashboard on localhost:6006.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="WARNING",
        help="Application log level (default: WARNING).",
    )
    subparsers = parser.add_subparsers(dest="command")

    list_parser = subparsers.add_parser(
        "list",
        help="List configured agents without starting a model provider.",
    )
    list_parser.set_defaults(handler=_list_agents)

    chat_parser = subparsers.add_parser(
        "chat",
        help="Send one message or start an interactive development session.",
    )
    chat_parser.add_argument(
        "-a",
        "--agent",
        help=(
            "Coordinating agent id. Every other configured agent is registered "
            "as its subagent (defaults to defaults.agent in the config)."
        ),
    )
    chat_parser.add_argument(
        "-p",
        "--provider",
        choices=("ollama", "ghcopilot", "remote"),
        help="Model provider (defaults to defaults.provider in the config).",
    )
    chat_parser.add_argument(
        "--model",
        help="Provider model (required when defaults.model is omitted or null).",
    )
    chat_parser.add_argument(
        "--url",
        help="Copilot CLI server URL or remote agent base URL.",
    )
    chat_parser.add_argument(
        "--managed-copilot-fallback",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Let the SDK start a managed Copilot runtime when --url is "
            "unreachable (defaults to config)."
        ),
    )
    chat_parser.add_argument(
        "--timeout",
        type=float,
        help="Maximum seconds for a turn (defaults to config).",
    )
    chat_parser.add_argument(
        "-m",
        "--message",
        help=(
            "Send one message and exit (defaults to defaults.message in the config). "
            "When neither supplies a message, starts a REPL."
        ),
    )
    chat_parser.add_argument("--image", help="Image path for a one-shot message.")
    chat_parser.add_argument(
        "--mcp-url",
        help="Override the URL of the first configured MCP server.",
    )
    chat_parser.add_argument(
        "--no-mcp",
        action="store_true",
        help="Do not connect or register configured MCP tools.",
    )
    chat_parser.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Stream labelled responses and progress (defaults to config).",
    )
    chat_parser.add_argument(
        "--reasoning-summary",
        choices=("none", "concise", "detailed"),
        help="Copilot reasoning-summary detail (defaults to config).",
    )
    chat_parser.add_argument(
        "--knowledge-extractor",
        choices=("semantic", "delegated", "none"),
        help="History extraction for opted-in agents (defaults to config).",
    )
    chat_parser.add_argument(
        "--knowledge-extractor-provider",
        choices=("ollama", "ghcopilot"),
        help="Provider for delegated extraction (defaults to main provider).",
    )
    chat_parser.add_argument(
        "--knowledge-extractor-model",
        help="Model for delegated extraction (defaults to main model).",
    )
    chat_parser.set_defaults(handler=_chat)
    return parser


def _apply_config_defaults(args: argparse.Namespace, config: FleetConfig) -> None:
    args.agent = args.agent or config.default_agent
    args.provider = args.provider or config.default_provider
    args.model = args.model or config.default_model
    if args.message is None:
        args.message = config.default_message
    args.url = args.url or config.default_url
    if args.managed_copilot_fallback is None:
        args.managed_copilot_fallback = (
            config.default_managed_copilot_fallback
        )
    if args.timeout is None:
        args.timeout = config.default_timeout
    if args.stream is None:
        args.stream = config.default_stream
    args.reasoning_summary = (
        args.reasoning_summary or config.default_reasoning_summary
    )
    args.knowledge_extractor = (
        args.knowledge_extractor or config.default_knowledge_extractor
    )
    args.knowledge_extractor_provider = (
        args.knowledge_extractor_provider
        or config.default_knowledge_extractor_provider
    )
    args.knowledge_extractor_model = (
        args.knowledge_extractor_model
        or config.default_knowledge_extractor_model
    )


def _list_agents(args: argparse.Namespace) -> int:
    config = load_fleet_config(args.config)
    for agent in config.agents.values():
        print(f"{agent.id:<24} {agent.description}")
    return 0


def _validate_chat_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    config: FleetConfig,
) -> None:
    _apply_config_defaults(args, config)
    if args.model is None or not args.model.strip():
        parser.error("--model is required when the fleet config has no default model")
    if args.agent not in config.agents:
        parser.error(
            f"unknown agent '{args.agent}'; configured agents: "
            f"{', '.join(config.agents)}"
        )
    if args.timeout <= 0:
        parser.error("--timeout must be greater than zero")
    if args.provider == "remote" and not args.url:
        parser.error("--url is required when --provider remote is used")
    if args.provider == "remote" and args.knowledge_extractor == "delegated":
        if not args.knowledge_extractor_provider:
            parser.error(
                "--knowledge-extractor-provider is required for delegated "
                "extraction with --provider remote"
            )
    if args.image and not args.message:
        parser.error("--image requires a one-shot --message")
    if args.mcp_url and not config.mcp_servers:
        parser.error("--mcp-url requires at least one configured MCP server")


def _copilot_endpoint(args: argparse.Namespace) -> tuple[str, int] | None:
    if args.provider != "ghcopilot" or not args.url:
        return None
    parsed = urlparse(args.url if "://" in args.url else f"//{args.url}")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid Copilot server URL: {args.url}") from exc
    if not parsed.hostname or port is None:
        raise ValueError(
            f"Copilot server URL must include host and port: {args.url}"
        )
    return parsed.hostname, port


def _prepare_copilot_connection(
    args: argparse.Namespace,
    renderer: CLIStreamRenderer | None,
) -> None:
    endpoint = _copilot_endpoint(args)
    if endpoint is None or is_port_open(*endpoint):
        return

    message = (
        f"Copilot server at {args.url} is not reachable. "
        "Starting an SDK-managed Copilot runtime instead."
    )
    if not args.managed_copilot_fallback:
        raise RuntimeError(
            f"Copilot server at {args.url} is not reachable. Start it with "
            "`copilot --headless --port 4321`, or enable "
            "--managed-copilot-fallback."
        )
    if renderer is not None:
        renderer("cli", "status", message)
    else:
        logging.warning(message)
    args.url = None


def _build_knowledge_extractor(
    args: argparse.Namespace,
) -> tuple[IKnowledgeExtractor | None, CopilotMCPAgent | OllamaMCPAgent | None]:
    if args.knowledge_extractor == "none":
        return None, None
    if args.knowledge_extractor == "semantic":
        return SemanticRelevanceKnowledgeExtractor(), None

    provider = args.knowledge_extractor_provider or args.provider
    model = args.knowledge_extractor_model or args.model
    agent_class = CopilotMCPAgent if provider == "ghcopilot" else OllamaMCPAgent
    options = (
        {"cli_url": args.url, "timeout": args.timeout}
        if provider == "ghcopilot"
        else {}
    )
    extractor_agent = agent_class(
        model,
        "knowledge-extractor-agent",
        "Extract only task-relevant facts from conversation history and return strict JSON.",
        think=False,
        agent_description="Compacts agent history for delegation.",
        **options,
    )
    return LLMDelegatedKnowledgeExtractor(extractor_agent), extractor_agent


async def _build_agents(
    args: argparse.Namespace,
    config: FleetConfig,
    stream_handler=None,
) -> dict:
    if args.provider == "remote":
        selected = config.agents[args.agent]
        return {
            selected.id: RemoteAgent(
                agent_name=selected.name,
                endpoint=args.url,
                timeout=args.timeout,
                agent_description=selected.description,
            )
        }

    knowledge_extractor, extractor_agent = _build_knowledge_extractor(args)
    agent_class = (
        CopilotMCPAgent if args.provider == "ghcopilot" else OllamaMCPAgent
    )
    provider_options = (
        {
            "cli_url": args.url,
            "timeout": args.timeout,
            "reasoning_summary": args.reasoning_summary,
            **({"reasoning_effort": args.reasoning_effort}
               if getattr(args, "reasoning_effort", None) else {}),
        }
        if args.provider == "ghcopilot"
        else {"num_ctx": getattr(args, "num_ctx", None)}
    )

    agents = {}
    for agent_config in config.agents.values():
        system_prompt = agent_config.system_prompt
        if agent_config.id == args.agent:
            system_prompt = (
                f"{system_prompt.rstrip()}\n\n{config.delegation_prompt}"
            )
        agents[agent_config.id] = agent_class(
            args.model,
            agent_config.name,
            system_prompt,
            think=agent_config.think,
            agent_description=agent_config.description,
            knowledge_extractor=(
                knowledge_extractor
                if agent_config.use_knowledge_extractor
                else None
            ),
            **provider_options,
            **({"response_schema": args.response_schema}
               if args.provider == "ghcopilot" and agent_config.id == args.agent
               and getattr(args, "response_schema", None) is not None else {}),
        )
        agents[agent_config.id].stream_handler = stream_handler
        agents[agent_config.id]._cli_delegation_prompt_applied = (
            agent_config.id == args.agent
        )

    for agent_config in config.agents.values():
        if agent_config.id != args.agent and agent_config.delegates:
            agents[agent_config.id].register_agents(
                [agents[delegate] for delegate in agent_config.delegates]
            )

    coordinator = agents[args.agent]
    coordinator.register_agents(
        [
            agent
            for agent_id, agent in agents.items()
            if agent_id != args.agent
        ]
    )
    if extractor_agent is not None:
        extractor_agent.stream_handler = stream_handler
        agents["_knowledge_extractor"] = extractor_agent
    return agents


async def _register_mcp_tools(
    stack: AsyncExitStack,
    agents: dict,
    args: argparse.Namespace,
    config: FleetConfig,
) -> None:
    if args.no_mcp or args.provider == "remote":
        return

    for index, server in enumerate(config.mcp_servers.values()):
        url = args.mcp_url if index == 0 and args.mcp_url else server.url
        auth_token = os.getenv(server.auth_env) if server.auth_env else None
        options = {"auth": auth_token} if auth_token else {}
        headers = getattr(args, "mcp_headers", None)
        server_headers = getattr(args, "mcp_headers_by_server", None)
        if server_headers is not None:
            headers = server_headers.get(server.name)
        target = StreamableHttpTransport(url, headers=headers, **options) if headers else url
        client = await stack.enter_async_context(
            Client(target, **({} if headers else options))
        )
        available_tools = {tool.name: tool for tool in await client.list_tools()}

        for agent_config in config.agents.values():
            requested_names = agent_config.mcp_tools.get(server.name, ())
            missing_names = set(requested_names) - set(available_tools)
            if missing_names:
                raise RuntimeError(
                    f"MCP server '{server.name}' is missing tools configured "
                    f"for '{agent_config.id}': {', '.join(sorted(missing_names))}"
                )
            if requested_names:
                bound = getattr(args, "mcp_bound_arguments_by_server", {}).get(server.name)
                agents[agent_config.id].register_tools(
                    client, [available_tools[name] for name in requested_names],
                    **({"bound_arguments": bound} if bound else {}),
                )


async def _reset_agent(agent) -> None:
    reset = getattr(agent, "clean_message_history", None)
    if reset is None:
        print(f"Agent '{agent.agent_name}' does not support conversation reset.")
        return
    result = reset()
    if inspect.isawaitable(result):
        await result
    print(f"Reset conversation for {agent.agent_name}.")


async def _close_agents(agents: dict) -> None:
    close_calls = []
    seen = set()
    for agent in agents.values():
        if id(agent) in seen:
            continue
        seen.add(id(agent))
        close = getattr(agent, "close", None)
        if close is not None:
            result = close()
            if inspect.isawaitable(result):
                close_calls.append(result)
    if close_calls:
        await asyncio.gather(*close_calls)


async def _send_message(
    agent,
    message: str,
    image: str | None = None,
    renderer: CLIStreamRenderer | None = None,
) -> None:
    if renderer is not None:
        renderer(agent.agent_name, "status", "Starting agent turn...")
    response = await agent.chat(message, image_path=image)
    if renderer is not None:
        renderer.finish()
    streamed_response = getattr(agent, "last_streamed_response", "")
    if response and response not in streamed_response:
        print(response)


async def _activate_coordinator(
    agents: dict,
    config: FleetConfig,
    agent_id: str,
) -> None:
    agent = agents[agent_id]
    close = getattr(agent, "close", None)
    if close is not None:
        result = close()
        if inspect.isawaitable(result):
            await result

    if (
        hasattr(agent, "system_prompt")
        and not getattr(agent, "_cli_delegation_prompt_applied", False)
    ):
        agent.system_prompt = (
            f"{agent.system_prompt.rstrip()}\n\n{config.delegation_prompt}"
        )
        agent._cli_delegation_prompt_applied = True
        reset = getattr(agent, "clean_message_history", None)
        if reset is not None:
            result = reset()
            if inspect.isawaitable(result):
                await result

    agent.register_agents(
        [
            candidate
            for candidate_id, candidate in agents.items()
            if not candidate_id.startswith("_") and candidate_id != agent_id
        ]
    )


def _print_agents(config: FleetConfig, active_id: str) -> None:
    for agent in config.agents.values():
        marker = "*" if agent.id == active_id else " "
        print(f"{marker} {agent.id:<22} {agent.description}")


async def _handle_repl_command(
    command: str,
    command_args: list[str],
    *,
    active_id: str,
    agents: dict,
    config: FleetConfig,
    args: argparse.Namespace,
) -> tuple[str, bool]:
    if command in {"quit", "exit"}:
        if command_args:
            print(f"/{command} does not accept arguments.")
            return active_id, False
        return active_id, True

    if command == "help":
        if len(command_args) > 1:
            print("Usage: /help [command]")
        elif command_args:
            requested = command_args[0].removeprefix("/")
            description = REPL_COMMANDS.get(requested)
            if description is None:
                print(f"Unknown command '/{requested}'.")
            else:
                print(f"/{requested}: {description}")
        else:
            print(REPL_HELP)
        return active_id, False

    if command == "agents":
        if command_args:
            print("/agents does not accept arguments.")
        else:
            _print_agents(config, active_id)
        return active_id, False

    if command == "use":
        if len(command_args) != 1:
            print("Usage: /use <agent-id>")
            return active_id, False
        requested = command_args[0]
        if requested not in config.agents:
            print(
                f"Unknown agent '{requested}'. "
                "Use /agents to list configured agents."
            )
            return active_id, False
        if requested not in agents:
            print("Remote sessions expose only the startup agent.")
            return active_id, False
        await _activate_coordinator(agents, config, requested)
        print(f"Coordinating agent: {requested}")
        return requested, False

    agent = agents[active_id]
    if command == "status":
        if command_args:
            print("/status does not accept arguments.")
        else:
            print(
                json.dumps(
                    {
                        "agent": active_id,
                        "provider": args.provider,
                        "model": args.model,
                        "copilot_url": args.url or "SDK-managed",
                        "mcp": not args.no_mcp,
                        "stream": args.stream,
                        "reasoning_summary": args.reasoning_summary,
                    },
                    indent=2,
                )
            )
        return active_id, False

    if command == "tools":
        if command_args:
            print("/tools does not accept arguments.")
        else:
            mcp_tools = sorted(agent.tool_name_to_client)
            subagents = sorted(agent.agent_name_to_client)
            print("MCP tools:")
            print(
                "\n".join(f"  - {name}" for name in mcp_tools)
                or "  (none)"
            )
            print("Subagents:")
            print(
                "\n".join(f"  - {name}" for name in subagents)
                or "  (none)"
            )
        return active_id, False

    if command == "reset":
        if command_args:
            print("/reset does not accept arguments.")
        else:
            await _reset_agent(agent)
        return active_id, False

    if command == "usage":
        if len(command_args) > 1 or (
            command_args and command_args[0] != "all"
        ):
            print("Usage: /usage [all]")
        elif command_args:
            usage = {
                agent_id: candidate.get_token_usage()
                for agent_id, candidate in agents.items()
                if not agent_id.startswith("_")
            }
            print(json.dumps(usage, indent=2))
        else:
            print(json.dumps(agent.get_token_usage(), indent=2))
        return active_id, False

    if command == "reasoning":
        if len(command_args) != 1 or command_args[0] not in {
            "none",
            "concise",
            "detailed",
        }:
            print("Usage: /reasoning <none|concise|detailed>")
            return active_id, False
        level = command_args[0]
        copilot_agents = [
            candidate
            for candidate in agents.values()
            if isinstance(candidate, CopilotMCPAgent)
        ]
        for candidate in copilot_agents:
            candidate.reasoning_summary = level
        await _close_agents(
            {
                str(index): candidate
                for index, candidate in enumerate(copilot_agents)
            }
        )
        args.reasoning_summary = level
        print(f"Reasoning summary: {level}")
        return active_id, False

    print(f"Unknown command '/{command}'. Type /help for commands.")
    return active_id, False


async def _interactive(
    agents: dict,
    config: FleetConfig,
    initial_agent: str,
    renderer: CLIStreamRenderer | None,
    args: argparse.Namespace,
) -> None:
    active_id = initial_agent
    _configure_readline(config)
    print(
        f"Interactive agent session. Coordinating agent: {active_id}. "
        "Type /help for commands."
    )
    while True:
        try:
            message = await asyncio.to_thread(input, f"{active_id}> ")
        except EOFError:
            print()
            return
        message = message.strip()
        if not message:
            continue

        try:
            parsed_command = _parse_repl_command(message)
        except ValueError as exc:
            print(exc)
            continue
        if parsed_command is not None:
            command, command_args = parsed_command
            active_id, should_exit = await _handle_repl_command(
                command,
                command_args,
                active_id=active_id,
                agents=agents,
                config=config,
                args=args,
            )
            if should_exit:
                return
            continue

        if message.startswith("//"):
            message = message[1:]
        agent = agents[active_id]
        await _send_message(agent, message, renderer=renderer)


async def _run_chat(args: argparse.Namespace, config: FleetConfig) -> int:
    renderer = CLIStreamRenderer() if args.stream else None
    _prepare_copilot_connection(args, renderer)
    agents = await _build_agents(args, config, renderer)
    try:
        async with AsyncExitStack() as stack:
            if renderer is not None and not args.no_mcp:
                renderer(
                    "cli",
                    "status",
                    "Connecting configured MCP tools...",
                )
            await _register_mcp_tools(stack, agents, args, config)
            if args.message:
                await _send_message(
                    agents[args.agent],
                    args.message,
                    image=args.image,
                    renderer=renderer,
                )
            else:
                await _interactive(
                    agents, config, args.agent, renderer, args
                )
        return 0
    finally:
        await _close_agents(agents)


def _chat(args: argparse.Namespace) -> int:
    return asyncio.run(_run_chat(args, args.fleet_config))


def main(argv: Sequence[str] | None = None) -> int:
    parser = create_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    if args.command is None:
        args = parser.parse_args([*argv, "chat"])
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    try:
        for path in args.env_file:
            path = path.expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"Environment file does not exist: {path}")
            load_dotenv(path, override=False)
        if args.trace:
            setup_tracing()
        if args.command == "chat":
            args.fleet_config = load_fleet_config(args.config)
            _validate_chat_args(parser, args, args.fleet_config)
        return args.handler(args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        logging.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
