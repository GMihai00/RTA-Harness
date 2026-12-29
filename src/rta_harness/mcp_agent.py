"""
DEPRECATED: This file has been split for better code organization.

Use the following instead:
- from rta_harness import Agent              (or from rta_harness.agent import Agent)
- from rta_harness import CopilotMCPAgent    (or from rta_harness.copilot_agent import CopilotMCPAgent)
- from rta_harness import LocalAgent         (or from rta_harness.local_agent import LocalAgent)
- from rta_harness import OllamaMCPAgent     (or from rta_harness.ollama_agent import OllamaMCPAgent)
- from rta_harness import RemoteAgent        (or from rta_harness.remote_agent import RemoteAgent)
- from rta_harness import setup_tracing      (or from rta_harness.tracing import setup_tracing)

New file structure:
- agent.py        - Base Agent ABC class (agent_name, chat, register agents/tools, call_agent)
- copilot_agent.py - CopilotMCPAgent implementation (GitHub Copilot SDK)
- local_agent.py  - LocalAgent for LLM agents (message history, model calling, tool management)
- ollama_agent.py - OllamaMCPAgent implementation (Ollama-specific)
- remote_agent.py - RemoteAgent implementation (HTTP communication)
- auth.py         - Authentication providers (API Key, Bearer Token, No Auth)
- tracing.py      - Tracing setup utilities
- __init__.py     - Package exports
"""

from .agent import Agent
from .copilot_agent import CopilotMCPAgent
from .local_agent import LocalAgent
from .ollama_agent import OllamaMCPAgent
from .remote_agent import RemoteAgent

__all__ = ["Agent", "CopilotMCPAgent", "LocalAgent", "OllamaMCPAgent", "RemoteAgent"]