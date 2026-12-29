"""Agent module with MCP tool support."""

from .agent import Agent
from .copilot_agent import CopilotMCPAgent
from .local_agent import LocalAgent
from .ollama_agent import OllamaMCPAgent
from .remote_agent import RemoteAgent
from .knowledge_extractor import LLMDelegatedKnowledgeExtractor, SemanticRelevanceKnowledgeExtractor
from .auth import AuthProvider, NoAuth
from .tracing import setup_tracing, is_port_open

__all__ = [
    "Agent",
    "CopilotMCPAgent",
    "LocalAgent",
    "OllamaMCPAgent",
    "RemoteAgent",
    "LLMDelegatedKnowledgeExtractor",
    "SemanticRelevanceKnowledgeExtractor",
    "AuthProvider",
    "NoAuth",
    "setup_tracing",
    "is_port_open",
]
