"""Agent module with MCP tool support."""

from .models.agent import Agent
from .copilot_agent import CopilotAgentOptions, CopilotMCPAgent
from .ollama_agent import OllamaAgentOptions, OllamaMCPAgent
from .knowledge.knowledge_extractor import LLMDelegatedKnowledgeExtractor, SemanticRelevanceKnowledgeExtractor
from .auth import AuthProvider, NoAuth
from .telemetry.tracing import setup_phoenix_tracing, setup_tracing

__all__ = [
    "Agent",
    "CopilotMCPAgent",
    "CopilotAgentOptions",
    "OllamaMCPAgent",
    "OllamaAgentOptions",
    "LLMDelegatedKnowledgeExtractor",
    "SemanticRelevanceKnowledgeExtractor",
    "AuthProvider",
    "NoAuth",
    "setup_tracing",
    "setup_phoenix_tracing",
]
