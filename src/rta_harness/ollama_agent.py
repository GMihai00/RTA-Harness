"""Ollama agent with message history and tool support."""

import asyncio
import json
import logging
import re
from typing import TypedDict, Unpack

from mcp import Tool
from ollama import ChatResponse, chat, list as ollama_list
from opentelemetry import trace

from .knowledge.knowledge_extractor import (
    IKnowledgeExtractor,
    SemanticRelevanceKnowledgeExtractor,
)
from .models.agent import Agent
from .models.token_usage import TokenUsage


class OllamaAgentOptions(TypedDict, total=False):
    """Options for Ollama's message history and tool loop."""

    max_message_queue_depth: int
    """Messages kept before history is compacted (default 50)."""
    max_recursive_calls: int
    """Model calls allowed to request tools in one chat (default 20)."""
    think: bool
    """Enable the model's thinking mode (default True)."""
    num_ctx: int | None
    """Context window size; ``None`` keeps Ollama's default."""


class OllamaMCPAgent(Agent):
    """Agent that runs model calls and MCP tool orchestration with Ollama."""

    def __init__(
        self,
        model: str,
        agent_name: str,
        system_prompt: str,
        agent_description: str = "",
        knowledge_extractor: IKnowledgeExtractor | None = None,
        **options: Unpack[OllamaAgentOptions],
    ):
        # Ollama defaults to a small context window and silently drops the oldest messages
        # (including the system prompt and task) when tool results exceed it.
        self.num_ctx = options.pop("num_ctx", None)
        try:
            available_models = ollama_list()
            model_names = [m.model if hasattr(m, 'model') else m for m in available_models.models] if hasattr(available_models, 'models') else []

            if model not in model_names:
                raise RuntimeError(f"Model '{model}' not found. Available models: {', '.join(model_names)}")
        except RuntimeError:
            raise
        except Exception:
            raise RuntimeError("Unable to initiate. Please make sure ollama is installed, running and accessible. You can start it with `ollama serve`.")

        self.max_recursive_calls = options.pop("max_recursive_calls", 20)
        self.think = options.pop("think", True)
        super().__init__(
            agent_name,
            agent_description,
            model=model,
            system_prompt=system_prompt,
            knowledge_extractor=knowledge_extractor or SemanticRelevanceKnowledgeExtractor(),
            **options,
        )
        self.important_conversation_history: list[dict[str, str]] = []

        self.messages = []
        self.messages.insert(0, {
            "role": "system",
            "content": self.system_prompt
        })

    def convert_mcp_tool_to_model_format(self, tool: Tool) -> dict:
        """Convert an MCP tool to Ollama format."""
        if not isinstance(tool.inputSchema, dict):
            raise ValueError("Tool inputSchema must be a dict")
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.inputSchema,
            },
        }

    def _convert_mcp_tool(self, tool: Tool):
        return self.convert_mcp_tool_to_model_format(tool)

    def extract_token_usage(self, provider_data: object) -> TokenUsage | None:
        """Extract exact counts reported by an Ollama ChatResponse."""
        if not isinstance(provider_data, ChatResponse):
            return None

        input_tokens = provider_data.prompt_eval_count
        output_tokens = provider_data.eval_count
        if input_tokens is None or output_tokens is None:
            return None
        return TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens)

    async def _do_call_model(self, nr_calls: int, should_use_tools: bool) -> ChatResponse:
        """Call Ollama with the current history and any available tools."""
        available_tools = self._build_available_tools() if should_use_tools else []
        logging.info(f"Making model call with {len(self.messages)} messages and {len(available_tools)} tools. Recursive call number: {nr_calls}")

        # History stores tool arguments as JSON strings; Ollama expects mappings.
        processed_messages = []
        for msg in self.messages:
            processed_msg = msg.copy()
            if "tool_calls" in processed_msg and processed_msg["tool_calls"]:
                processed_calls = []
                for call in processed_msg["tool_calls"]:
                    processed_call = call.copy()
                    if "function" in processed_call:
                        func = processed_call["function"].copy()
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
        if nr_calls == 0:
            kwargs["keep_alive"] = "15m"

        return await asyncio.to_thread(chat, **kwargs)

    def _set_model_span_attributes(self, span) -> None:
        """Add Ollama-specific span attributes."""
        span.set_attribute("llm.model_name", self.model)

    async def call_model(self, nr_calls: int, use_tools: bool = True) -> ChatResponse:
        """Call the LLM model with built-in OpenTelemetry tracing."""
        should_use_tools = use_tools and nr_calls < self.max_recursive_calls

        with self.telemetry.start_span("model.call") as span:
            span.set_attribute("openinference.span.kind", "LLM")
            span.set_attribute("input.value", str(self.messages[-1]['content']))

            # Allow subclasses to add model-specific attributes
            self._set_model_span_attributes(span)

            response = await self._do_call_model(nr_calls, should_use_tools)

            self._record_token_usage(response, span)

            span.set_attribute("output.value", response.message.content)
            return response

    def _append_message(self, message: dict):
        """Append a message to the message history, respecting the max queue depth."""
        if len(self.messages) >= self.max_message_queue_depth:
            self.messages = self.messages[2:]
            self.messages.insert(0, {
                "role": "system",
                "content": self.system_prompt
            })

        self.messages.append(message)

    def clean_message_history(self):
        """Clear message history and reset to system prompt."""
        self.messages = []
        self.messages.insert(0, {
            "role": "system",
            "content": self.system_prompt
        })
        self.important_conversation_history = []

    def set_important_conversation_history(self, history_items: list[dict]):
        """Replace automatically curated important conversation history."""
        if history_items is None:
            self.important_conversation_history = []
            return

        normalized: list[dict[str, str]] = []
        for item in history_items:
            if not isinstance(item, dict):
                normalized_item = str(item).strip()
                if normalized_item:
                    normalized.append({"role": "context", "content": normalized_item})
                continue

            role = str(item.get("role", "context")).strip() or "context"
            content = str(item.get("content", "")).strip()
            if content:
                normalized.append({"role": role, "content": content})

        self.important_conversation_history = normalized

    def add_important_conversation_item(self, role: str, content: str):
        """Append one important conversation item."""
        normalized_role = str(role or "context").strip() or "context"
        normalized_content = str(content or "").strip()
        if not normalized_content:
            return
        self.important_conversation_history.append({
            "role": normalized_role,
            "content": normalized_content,
        })

    def set_shared_index_memory(self, memory_items: list[str]):
        """Backward-compatible alias mapping to important conversation history."""
        if memory_items is None:
            self.set_important_conversation_history([])
            return
        self.set_important_conversation_history([
            {"role": "memory", "content": str(item)} for item in memory_items
        ])

    def add_shared_index_memory_item(self, memory_item: str):
        """Backward-compatible alias mapping to important conversation history."""
        if memory_item is None:
            return
        self.add_important_conversation_item("memory", str(memory_item))

    def _extract_default_value_from_schema_args(self, args: dict, field_name: str, default=None):
        """Best-effort extraction for cases where tool args contain schema-like data."""
        if "properties" not in args:
            return default
        field_schema = args.get("properties", {}).get(field_name, {})
        if isinstance(field_schema, dict):
            return field_schema.get("default", default)
        return default

    def _extract_missing_required_arguments(self, error_text: str) -> list[str]:
        """Extract missing argument names from validation-style tool errors."""
        if not error_text:
            return []

        matches = re.findall(
            r"(?m)^([A-Za-z_][A-Za-z0-9_]*)\s*$\n\s*Missing required argument",
            error_text,
        )
        # Preserve order while deduplicating.
        unique: list[str] = []
        for arg in matches:
            if arg not in unique:
                unique.append(arg)
        return unique

    def _build_fallback_coordinator_summary(self, start_idx: int, max_entries: int = 20) -> str:
        """Build a coordinator-level summary from tool and sub-agent outputs."""
        findings: list[str] = []
        saw_errors = False

        for message in self.messages[start_idx:]:
            if not isinstance(message, dict):
                continue

            role = message.get("role")
            if role not in {"tool", "agent"}:
                continue

            raw_content = str(message.get("content", "") or "").strip()
            if not raw_content:
                continue

            source_name = (
                message.get("tool_name") if role == "tool" else message.get("agent_name")
            ) or role
            summarized = raw_content

            if "error" in summarized.lower() or "failed" in summarized.lower():
                saw_errors = True

            findings.append(f"- [{role}:{source_name}] {summarized}")

        if not findings:
            return ""

        findings = findings[-max_entries:]
        header = "Detailed coordinator summary across tool and sub-agent calls:"
        if saw_errors:
            header += " Some calls reported errors; successful findings are included below."

        return "\n".join([header, *findings])

    def _normalize_context_history(self, context_history) -> str:
        """Normalize conversation history to a compact string payload."""
        if context_history is None:
            return ""

        if isinstance(context_history, str):
            return context_history.strip()

        if isinstance(context_history, list):
            normalized_entries: list[str] = []
            for item in context_history:
                if isinstance(item, dict):
                    role = item.get("role", "unknown")
                    content = item.get("content", "")
                    normalized_entries.append(f"- {role}: {content}")
                else:
                    normalized_entries.append(f"- {str(item)}")
            return "\n".join(normalized_entries).strip()

        return str(context_history).strip()

    def _normalize_history_for_storage(self, context_history) -> list[dict[str, str]]:
        """Normalize context history into a canonical list of role/content items."""
        if context_history is None:
            return []

        if isinstance(context_history, str):
            normalized = context_history.strip()
            return [{"role": "context", "content": normalized}] if normalized else []

        if isinstance(context_history, list):
            normalized_list: list[dict[str, str]] = []
            for item in context_history:
                if isinstance(item, dict):
                    role = str(item.get("role", "context")).strip() or "context"
                    content = str(item.get("content", "")).strip()
                else:
                    role = "context"
                    content = str(item).strip()
                if content:
                    normalized_list.append({"role": role, "content": content})
            return normalized_list

        if isinstance(context_history, dict):
            try:
                payload = json.dumps(context_history, ensure_ascii=True)
            except (TypeError, ValueError):
                payload = str(context_history)
            payload = payload.strip()
            return [{"role": "context", "content": payload}] if payload else []

        fallback = str(context_history).strip()
        return [{"role": "context", "content": fallback}] if fallback else []

    def _extract_important_conversation_history(self, agent_task: str, max_items: int = 8) -> list[dict[str, str]]:
        """Select the most relevant conversation turns using the configured extractor."""
        extractor = self.knowledge_extractor
        selected = extractor.compact_history(
            conversation_history=self.messages,
            focus_query=agent_task,
            max_items=max_items,
        ) if extractor is not None else []

        if not selected:
            # Generic safety net: if extractor returns nothing, keep the latest
            # non-system turns so sub-agents still receive context.
            fallback_messages = [
                message
                for message in self.messages
                if isinstance(message, dict)
                and message.get("role") != "system"
                and str(message.get("content", "") or "").strip()
            ]
            selected = [
                {
                    "role": str(message.get("role", "context")),
                    "content": str(message.get("content", "")).strip(),
                }
                for message in fallback_messages[-max_items:]
            ]

        self.important_conversation_history = selected
        return selected

    def _build_sub_agent_task_payload(self, agent_task: str, context_history) -> str:
        """Build a structured payload so sub-agents receive rich delegation context."""
        task = agent_task.strip() if isinstance(agent_task, str) else str(agent_task)
        return self.delegator.format_task(task, self._normalize_context_history(context_history))

    def _extract_agent_name_from_tool_call(self, tool_name: str) -> str:
        """Extract agent name from delegation tool call names."""
        if tool_name.startswith("delegate_task_to_agent_"):
            return tool_name.replace("delegate_task_to_agent_", "")
        if tool_name.startswith("call_agent_"):
            return tool_name.replace("call_agent_", "")
        return tool_name

    def _get_registered_agent_delegation_tools(self) -> list[dict]:
        """Convert registered agents to tool schemas so they can be used during reasoning.

        Returns:
            List of agent tools that can be invoked by the model.
        """
        agent_tools = []
        for agent_name, agent_client in self.agent_name_to_client.items():
            agent_description = getattr(agent_client, 'agent_description', '') or f"Agent: {agent_name}"
            agent_tools.append({
                "type": "function",
                "function": {
                    "name": f"delegate_task_to_agent_{agent_name}",
                    "description": (
                        f"TOOL CALL: Delegate a focused task to sub-agent '{agent_name}'. "
                        f"Agent description: {agent_description}. "
                        "Provide the current task. The coordinator will automatically add relevant "
                        "important conversation history; you may optionally override it."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "agent_task": {
                                "type": "string",
                                "description": "The concrete task or question this sub-agent must solve"
                            },
                            "conversation_history": {
                                "oneOf": [
                                    {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "role": {
                                                    "type": "string",
                                                    "description": "Speaker role, e.g. user/assistant/tool/agent"
                                                },
                                                "content": {
                                                    "type": "string",
                                                    "description": "Turn content"
                                                }
                                            }
                                        }
                                    },
                                    {
                                        "type": "string"
                                    }
                                ],
                                "description": "Optional override for important conversation history",
                            },
                            "task_image_path": {
                                "type": "string",
                                "description": "Optional image path associated with this delegated task"
                            }
                        },
                        "required": ["agent_task"]
                    }
                }
            })
        return agent_tools

    def _get_available_agents_as_tools(self) -> list[dict]:
        """Backward-compatible alias for legacy callers."""
        return self._get_registered_agent_delegation_tools()

    def _build_available_tools(self) -> list[dict]:
        """Build complete tools list including MCP tools and registered agents.

        Returns:
            Combined list of MCP tools and agent tools.
        """
        all_tools = self.tools.copy()
        all_tools.extend(self._get_registered_agent_delegation_tools())
        return all_tools

    async def call_mcp(self, call):
        """Call an MCP tool and append the result to message history."""
        with self.telemetry.start_span("mcp.call") as span:
            span.set_attribute("openinference.span.kind", "TOOL")
            span.set_attribute("tool.name", call.function.name)
            span.set_attribute("input.value", str(call.function.arguments))

            mcp_client = self._get_client_for_tool(call)

            if mcp_client is None:
                # caused by hallucination
                err_msg = f"We were not able to provide you with an answer. An internal error occurred while calling tool {call.function.name}."
                span.set_status(trace.Status(trace.StatusCode.ERROR, err_msg))
                self._append_message({
                    "role": "tool",
                    "tool_name": call.function.name,
                    "content": err_msg
                })
                logging.error(err_msg)
                return

            try:
                call_args = self._bound_mcp_arguments(call.function.name, call.function.arguments)

                result = await mcp_client.call_tool(
                    call.function.name,
                    call_args
                )

                # Validate that we got a meaningful result
                result_content = str(result.content) if result.content else ""
                if not result_content.strip():
                    err_msg = f"Tool '{call.function.name}' returned empty result. Arguments were: {call.function.arguments}"
                    logging.warning(err_msg)
                    self._append_message({
                        "role": "tool",
                        "tool_name": call.function.name,
                        "content": err_msg
                    })
                else:
                    self._append_message({
                        "role": "tool",
                        "tool_name": call.function.name,
                        "content": result_content
                    })

                span.set_attribute("output.value", result_content)
            except Exception as e:
                error_details = str(e)
                missing_args = self._extract_missing_required_arguments(error_details)
                if missing_args:
                    err_msg = (
                        f"Tool '{call.function.name}' failed because required arguments are missing: "
                        f"{', '.join(missing_args)}. Re-call the same tool and provide those fields. "
                        f"Original error: {error_details}"
                    )
                else:
                    err_msg = f"Error calling tool '{call.function.name}': {error_details}"
                span.set_status(trace.Status(trace.StatusCode.ERROR, err_msg))
                logging.error(err_msg, exc_info=True)
                self._append_message({
                    "role": "tool",
                    "tool_name": call.function.name,
                    "content": err_msg
                })

    def _is_agent_call(self, call) -> bool:
        """Check if a tool call is actually an agent call.

        Args:
            call: The tool call to check.

        Returns:
            True if the call is targeting a registered agent.
        """
        return call.function.name.startswith("call_agent_") or call.function.name.startswith("delegate_task_to_agent_")

    async def delegate_task_to_sub_agent(self, call):
        """Call a registered agent during reasoning and append the result to message history.

        Args:
            call: The agent call from the model.
        """

        # Extract agent name from function call (delegate_task_to_agent_<agent_name>)
        agent_name = self._extract_agent_name_from_tool_call(call.function.name)
        logging.info(f"Calling agent for reasoning Agent: {agent_name} with arguments: {call.function.arguments}")

        try:
            # Extract agent_task, conversation_history, and task_image_path.
            args = call.function.arguments

            # Handle legacy calls that pass a schema instead of values.
            if isinstance(args, dict):
                if "properties" in args:
                    agent_task = self._extract_default_value_from_schema_args(
                        args, "agent_task", ""
                    )
                    if not agent_task:
                        agent_task = self._extract_default_value_from_schema_args(
                            args, "message", ""
                        )
                    task_image_path = self._extract_default_value_from_schema_args(
                        args, "task_image_path", None
                    )
                    if task_image_path is None:
                        task_image_path = self._extract_default_value_from_schema_args(
                            args, "image_path", None
                        )
                    conversation_history = self._extract_default_value_from_schema_args(
                        args, "conversation_history", None
                    )
                else:
                    agent_task = args.get("agent_task", args.get("message", ""))
                    task_image_path = args.get(
                        "task_image_path", args.get("image_path")
                    )
                    conversation_history = args.get("conversation_history")
            else:
                agent_task = ""
                task_image_path = None
                conversation_history = None

            if task_image_path == "":
                task_image_path = None

            important_history_for_call = conversation_history
            if important_history_for_call is None:
                important_history_for_call = (
                    self._extract_important_conversation_history(agent_task)
                )
            else:
                normalized_override = self._normalize_history_for_storage(
                    important_history_for_call
                )
                self.set_important_conversation_history(normalized_override)
                important_history_for_call = self.important_conversation_history

            delegated_payload = self._build_sub_agent_task_payload(
                agent_task=agent_task,
                context_history=important_history_for_call,
            )
            summary_instruction = (
                "\n\nIMPORTANT: After completing your task, return a complete structured "
                "summary of ALL data retrieved and conclusions drawn. "
                "Include every relevant field — do not return only a status message."
            )
            result = await self.call_agent(
                agent_name,
                delegated_payload + summary_instruction,
                task_image_path,
            )
            self._append_message({
                "role": "agent",
                "agent_name": call.function.name,
                "content": str(result),
            })
        except Exception as exc:
            err_msg = f"Error calling agent '{agent_name}': {exc}"
            self._append_message({
                "role": "agent",
                "agent_name": call.function.name,
                "content": err_msg,
            })

    async def call_agent_for_reasoning(self, call):
        """Backward-compatible alias for legacy callers."""
        await self.delegate_task_to_sub_agent(call)

    async def chat(self, message: str, image_path: str | None = None) -> str:
        """Send a message to the agent and get a response."""
        self._begin_usage_run()
        with self.telemetry.start_span("agent.run") as span:
            span.set_attribute("openinference.span.kind", "AGENT")
            span.set_attribute("input.value", str(message))
            conversation_start_idx = len(self.messages)

            if image_path is None:
                self._append_message({'role': 'user', 'content': message})
            else:
                self._append_message({
                    'role': 'user',
                    'content': f"Analyze an image stored under path: '{image_path}'." + message,
                    'images': [image_path]
                })

            nr_calls = 0
            response = await self.call_model(nr_calls)

            # Track already-executed calls to prevent the model from repeating the same tool call
            seen_calls: set[tuple] = set()
            made_any_tool_calls = False
            made_any_agent_calls = False

            while response.message.tool_calls and nr_calls < self.max_recursive_calls:
                if self.think:
                    logging.debug('Thinking:\n', response.message.thinking)

                unique_calls = []
                for call in response.message.tool_calls:
                    args_key = str(sorted(call.function.arguments.items()) if isinstance(call.function.arguments, dict) else call.function.arguments)
                    call_key = (call.function.name, args_key)
                    if call_key in seen_calls:
                        logging.warning(f"Skipping duplicate tool call: '{call.function.name}' with args {call.function.arguments}")
                        continue
                    seen_calls.add(call_key)
                    unique_calls.append(call)

                if not unique_calls:
                    # All pending calls were duplicates. Stop the loop, but let the model answer
                    # from the results it already has instead of returning an empty tool-call turn.
                    logging.warning("All pending tool calls were duplicates. Requesting the final answer without tools.")
                    self._append_message({
                        "role": "user",
                        "content": (
                            "Those tool calls were already executed and their results are above. "
                            "Do not call any tools. Give your final answer now, exactly in the "
                            "format your instructions require."
                        ),
                    })
                    nr_calls += 1
                    response = await self.call_model(nr_calls, use_tools=False)
                    break

                # Append the assistant turn (with its tool_calls) before the tool results,
                # so the model has a coherent view of what it decided to call and why.
                # Store arguments as JSON strings to preserve types through serialization.
                self._append_message({
                    "role": "assistant",
                    "content": response.message.content or "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": c.function.name,
                                "arguments": json.dumps(c.function.arguments)
                            }
                        }
                        for c in unique_calls
                    ],
                })

                for call in unique_calls:
                    if self._is_agent_call(call):
                        made_any_agent_calls = True
                        await self.delegate_task_to_sub_agent(call)
                    else:
                        await self.call_mcp(call)
                        made_any_tool_calls = True

                nr_calls += 1
                response = await self.call_model(nr_calls)

            if self.think:
                logging.debug('Thinking:\n', response.message.thinking)

            final_content = response.message.content or ""

            if not final_content.strip() and made_any_agent_calls:
                # Give the coordinator one final pass to synthesize all tool/sub-agent findings.
                summary_prompt = (
                    "Produce a detailed final synthesis using all prior tool and sub-agent outputs in this conversation. "
                    "Do not provide only workflow status. Include concrete findings, key evidence, and final conclusions. "
                    "Use sections: 1) Task Summary, 2) Key Findings, 3) Evidence by source (tool/agent), "
                    "4) Final Conclusions, 5) Unresolved Gaps with exact missing information. "
                    "If any part failed, name the failed tool/agent and why. Do not call additional tools."
                )
                self._append_message({"role": "user", "content": summary_prompt})
                nr_calls += 1
                summary_response = await self.call_model(nr_calls)
                final_content = summary_response.message.content or ""

                if not final_content.strip():
                    fallback_summary = self._build_fallback_coordinator_summary(conversation_start_idx)
                    if fallback_summary:
                        final_content = fallback_summary

                if final_content.strip():
                    self._append_message({
                        "role": "assistant",
                        "content": final_content,
                    })
            elif not final_content.strip() and made_any_tool_calls:
                fallback_summary = self._build_fallback_coordinator_summary(conversation_start_idx)
                if fallback_summary:
                    final_content = fallback_summary
                    self._append_message({
                        "role": "assistant",
                        "content": final_content,
                    })

            span.set_attribute("output.value", final_content)
            self._finish_usage_run(span)
            span.set_status(trace.Status(trace.StatusCode.OK))

            return final_content
