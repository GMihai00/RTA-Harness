"""Ollama-specific MCP agent implementation."""

import asyncio
import logging
import json
from mcp import Tool
from ollama import chat, ChatResponse, list as ollama_list
from .local_agent import LocalAgent
from .token_usage import TokenUsage


class OllamaMCPAgent(LocalAgent):
    """Ollama-specific implementation of LocalAgent."""
    
    def __init__(self, model: str, agent_name: str, system_prompt: str, 
                max_message_queue_depth: int = 50, max_recursive_calls: int = 20, 
                think: bool = True, agent_description: str = "",
                knowledge_extractor = None, num_ctx: int | None = None):
        # Validate Ollama is running before proceeding
        try:
            available_models = ollama_list()
            model_names = [m.model if hasattr(m, 'model') else m for m in available_models.models] if hasattr(available_models, 'models') else []
            
            if model not in model_names:
                raise RuntimeError(f"Model '{model}' not found. Available models: {', '.join(model_names)}")
        except RuntimeError:
            raise
        except Exception:
            raise RuntimeError("Unable to initiate. Please make sure ollama is installed, running and accessible. You can start it with `ollama serve`.")
        
        super().__init__(
            agent_name,
            system_prompt,
            max_message_queue_depth,
            max_recursive_calls,
            think,
            agent_description,
            knowledge_extractor,
        )
        self.model = model
        # Ollama defaults to a small context window and silently drops the oldest messages
        # (including the system prompt and task) when tool results exceed it.
        self.num_ctx = num_ctx
    
    def convert_mcp_tool_to_model_format(self, tool: Tool) -> dict:
        """Convert MCP tool to Ollama format."""
        if not isinstance(tool.inputSchema, dict):
            raise ValueError("Tool inputSchema must be a dict")
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.inputSchema
            }
        }
    
    def _set_model_span_attributes(self, span) -> None:
        """Add Ollama-specific span attributes."""
        span.set_attribute("llm.model_name", self.model)

    def extract_token_usage(self, provider_data: object) -> TokenUsage | None:
        """Extract exact counts reported by an Ollama ChatResponse."""
        if not isinstance(provider_data, ChatResponse):
            return None

        input_tokens = provider_data.prompt_eval_count
        output_tokens = provider_data.eval_count
        if input_tokens is None or output_tokens is None:
            return None

        return TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
    
    async def _do_call_model(self, nr_calls: int, should_use_tools: bool) -> ChatResponse:
        """Call the Ollama model.
        
        Args:
            nr_calls: The current recursive call number.
            should_use_tools: True if tools should be available for this call.
        """
        # Build complete tools list including both MCP tools and registered agents
        available_tools = self._build_available_tools() if should_use_tools else []
        logging.info(f"Making model call with {len(self.messages)} messages and {len(available_tools)} tools. Recursive call number: {nr_calls}")
        
        # Preprocess messages: convert any JSON string tool_call arguments back to dicts
        # This is necessary because we store them as JSON strings to preserve integer types,
        # but Ollama's Pydantic validation expects dicts.
        processed_messages = []
        for msg in self.messages:
            processed_msg = msg.copy()
            if "tool_calls" in processed_msg and processed_msg["tool_calls"]:
                processed_calls = []
                for call in processed_msg["tool_calls"]:
                    processed_call = call.copy()
                    if "function" in processed_call:
                        func = processed_call["function"].copy()
                        # Parse JSON string back to dict if needed
                        if isinstance(func.get("arguments"), str):
                            try:
                                func["arguments"] = json.loads(func["arguments"])
                            except (json.JSONDecodeError, ValueError):
                                pass  # Keep as-is if not valid JSON
                        processed_call["function"] = func
                    processed_calls.append(processed_call)
                processed_msg["tool_calls"] = processed_calls
            processed_messages.append(processed_msg)
        
        kwargs = {
            "model": self.model,
            "messages": processed_messages,
            "think": self.think,
        }
        
        if self.num_ctx is not None:
            kwargs["options"] = {"num_ctx": self.num_ctx}

        if should_use_tools and available_tools:
            kwargs["tools"] = available_tools
        
        # this is debatable
        if nr_calls == 0:
            kwargs["keep_alive"] = "15m"
        
        response = await asyncio.to_thread(chat, **kwargs)
        return response
