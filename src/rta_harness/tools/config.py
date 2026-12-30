"""Validated configuration loading for development agent fleets."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MCPServerConfig:
    name: str
    url: str
    auth_env: str | None = None


@dataclass(frozen=True)
class AgentConfig:
    id: str
    name: str
    description: str
    system_prompt: str
    think: bool = True
    delegates: tuple[str, ...] = ()
    mcp_tools: dict[str, tuple[str, ...]] = field(default_factory=dict)
    use_knowledge_extractor: bool = False


@dataclass(frozen=True)
class FleetConfig:
    default_agent: str
    default_provider: str
    default_model: str | None
    default_message: str | None
    default_url: str | None
    default_managed_copilot_fallback: bool
    default_timeout: float
    default_stream: bool
    default_reasoning_summary: str
    default_knowledge_extractor: str
    default_knowledge_extractor_provider: str | None
    default_knowledge_extractor_model: str | None
    delegation_prompt: str
    mcp_servers: dict[str, MCPServerConfig]
    agents: dict[str, AgentConfig]
    default_enable_builtin_tools: bool = False


def _require_string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location} must be a non-empty string")
    return value


def _string_list(value: Any, location: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError(f"{location} must be an array of non-empty strings")
    return tuple(value)


def _read_config_text(path: str | Path | None) -> tuple[Path, str]:
    default_path = Path("agents.json")
    config_path = default_path if path is None else Path(path).expanduser()
    config_path = config_path.resolve()
    try:
        return config_path, config_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        if path is not None:
            raise ValueError(f"Agent config does not exist: {config_path}") from exc

    home_config_path = (Path.home() / default_path).resolve()
    try:
        return home_config_path, home_config_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ValueError(
            f"Agent config does not exist: {config_path} or {home_config_path}"
        ) from exc


def load_fleet_config(path: str | Path | None = None) -> FleetConfig:
    """Load a fleet config, trying ./agents.json then ~/agents.json by default."""
    config_path, text = _read_config_text(path)
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in agent config {config_path}: "
            f"line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc

    if not isinstance(raw, dict):
        raise ValueError("Agent config root must be a JSON object")

    defaults = raw.get("defaults", {})
    if not isinstance(defaults, dict):
        raise ValueError("defaults must be a JSON object")

    raw_servers = raw.get("mcpServers", {})
    if not isinstance(raw_servers, dict):
        raise ValueError("mcpServers must be a JSON object")
    mcp_servers: dict[str, MCPServerConfig] = {}
    for server_name, server_data in raw_servers.items():
        if not isinstance(server_data, dict):
            raise ValueError(f"mcpServers.{server_name} must be a JSON object")
        auth_env = server_data.get("authEnv")
        if auth_env is not None:
            auth_env = _require_string(
                auth_env, f"mcpServers.{server_name}.authEnv"
            )
        mcp_servers[server_name] = MCPServerConfig(
            name=server_name,
            url=_require_string(
                server_data.get("url"), f"mcpServers.{server_name}.url"
            ),
            auth_env=auth_env,
        )

    raw_agents = raw.get("agents")
    if not isinstance(raw_agents, list) or not raw_agents:
        raise ValueError("agents must be a non-empty JSON array")

    agents: dict[str, AgentConfig] = {}
    for index, agent_data in enumerate(raw_agents):
        location = f"agents[{index}]"
        if not isinstance(agent_data, dict):
            raise ValueError(f"{location} must be a JSON object")
        agent_id = _require_string(agent_data.get("id"), f"{location}.id")
        if agent_id in agents:
            raise ValueError(f"Duplicate agent id: {agent_id}")

        raw_mcp_tools = agent_data.get("mcpTools", {})
        if not isinstance(raw_mcp_tools, dict):
            raise ValueError(f"{location}.mcpTools must be a JSON object")
        mcp_tools = {
            server_name: _string_list(
                tool_names, f"{location}.mcpTools.{server_name}"
            )
            for server_name, tool_names in raw_mcp_tools.items()
        }
        unknown_servers = set(mcp_tools) - set(mcp_servers)
        if unknown_servers:
            raise ValueError(
                f"{location}.mcpTools references unknown MCP servers: "
                f"{', '.join(sorted(unknown_servers))}"
            )

        think = agent_data.get("think", True)
        use_extractor = agent_data.get("useKnowledgeExtractor", False)
        if not isinstance(think, bool):
            raise ValueError(f"{location}.think must be a boolean")
        if not isinstance(use_extractor, bool):
            raise ValueError(
                f"{location}.useKnowledgeExtractor must be a boolean"
            )

        agents[agent_id] = AgentConfig(
            id=agent_id,
            name=_require_string(agent_data.get("name"), f"{location}.name"),
            description=_require_string(
                agent_data.get("description"), f"{location}.description"
            ),
            system_prompt=_require_string(
                agent_data.get("systemPrompt"), f"{location}.systemPrompt"
            ),
            think=think,
            delegates=_string_list(
                agent_data.get("delegates"), f"{location}.delegates"
            ),
            mcp_tools=mcp_tools,
            use_knowledge_extractor=use_extractor,
        )

    for agent in agents.values():
        unknown_delegates = set(agent.delegates) - set(agents)
        if unknown_delegates:
            raise ValueError(
                f"Agent '{agent.id}' references unknown delegates: "
                f"{', '.join(sorted(unknown_delegates))}"
            )

    default_agent = _require_string(
        defaults.get("agent"), "defaults.agent"
    )
    if default_agent not in agents:
        raise ValueError(
            f"defaults.agent references unknown agent: {default_agent}"
        )

    default_timeout = defaults.get("timeout", 600.0)
    if (
        isinstance(default_timeout, bool)
        or not isinstance(default_timeout, (int, float))
        or default_timeout <= 0
    ):
        raise ValueError("defaults.timeout must be a number greater than zero")

    default_provider = _require_string(
        defaults.get("provider"), "defaults.provider"
    )
    if default_provider not in {"ollama", "ghcopilot"}:
        raise ValueError(
            "defaults.provider must be one of: ollama, ghcopilot"
        )
    default_url = defaults.get("url")
    if default_url is not None:
        default_url = _require_string(default_url, "defaults.url")
    default_managed_fallback = defaults.get("managedCopilotFallback", True)
    if not isinstance(default_managed_fallback, bool):
        raise ValueError(
            "defaults.managedCopilotFallback must be a boolean"
        )
    default_enable_builtin_tools = defaults.get("enableBuiltinTools", False)
    if not isinstance(default_enable_builtin_tools, bool):
        raise ValueError("defaults.enableBuiltinTools must be a boolean")
    default_extractor = defaults.get("knowledgeExtractor", "semantic")
    if default_extractor not in {"semantic", "delegated", "none"}:
        raise ValueError(
            "defaults.knowledgeExtractor must be one of: "
            "semantic, delegated, none"
        )
    default_extractor_provider = defaults.get("knowledgeExtractorProvider")
    if default_extractor_provider is not None:
        default_extractor_provider = _require_string(
            default_extractor_provider,
            "defaults.knowledgeExtractorProvider",
        )
        if default_extractor_provider not in {"ollama", "ghcopilot"}:
            raise ValueError(
                "defaults.knowledgeExtractorProvider must be one of: "
                "ollama, ghcopilot"
            )
    default_extractor_model = defaults.get("knowledgeExtractorModel")
    if default_extractor_model is not None:
        default_extractor_model = _require_string(
            default_extractor_model, "defaults.knowledgeExtractorModel"
        )
    default_stream = defaults.get("stream", True)
    if not isinstance(default_stream, bool):
        raise ValueError("defaults.stream must be a boolean")
    default_reasoning_summary = defaults.get("reasoningSummary", "detailed")
    if default_reasoning_summary not in {"none", "concise", "detailed"}:
        raise ValueError(
            "defaults.reasoningSummary must be one of: "
            "none, concise, detailed"
        )

    return FleetConfig(
        default_agent=default_agent,
        default_provider=default_provider,
        default_model=(
            _require_string(defaults["model"], "defaults.model")
            if defaults.get("model") is not None else None
        ),
        default_message=(
            _require_string(defaults["message"], "defaults.message")
            if defaults.get("message") is not None else None
        ),
        default_url=default_url,
        default_managed_copilot_fallback=default_managed_fallback,
        default_timeout=float(default_timeout),
        default_stream=default_stream,
        default_reasoning_summary=default_reasoning_summary,
        default_knowledge_extractor=default_extractor,
        default_knowledge_extractor_provider=default_extractor_provider,
        default_knowledge_extractor_model=default_extractor_model,
        delegation_prompt=_require_string(
            raw.get("delegationPrompt"), "delegationPrompt"
        ),
        mcp_servers=mcp_servers,
        agents=agents,
        default_enable_builtin_tools=default_enable_builtin_tools,
    )
