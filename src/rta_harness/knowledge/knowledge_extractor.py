"""Knowledge extraction strategies for compacting conversation history."""

from abc import ABC, abstractmethod
import asyncio
import inspect
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..models.agent import Agent


class IKnowledgeExtractor(ABC):
    """Interface for compacting conversation history into relevant context."""

    @abstractmethod
    def compact_history(
        self,
        conversation_history: list[dict],
        focus_query: str = "",
        max_items: int = 8,
    ) -> list[dict[str, str]]:
        """Return a compacted, relevant subset of the provided conversation history."""

    async def compact_history_async(
        self,
        conversation_history: list[dict],
        focus_query: str = "",
        max_items: int = 8,
    ) -> list[dict[str, str]]:
        """Run synchronous extractors without blocking the caller's event loop."""
        return await asyncio.to_thread(
            self.compact_history,
            conversation_history,
            focus_query,
            max_items,
        )


class SemanticRelevanceKnowledgeExtractor(IKnowledgeExtractor):
    """Lightweight semantic relevance extractor using token overlap and recency."""

    def compact_history(
        self,
        conversation_history: list[dict],
        focus_query: str = "",
        max_items: int = 8,
    ) -> list[dict[str, str]]:
        searchable_messages = [
            message for message in conversation_history if isinstance(message, dict) and message.get("role") != "system"
        ]

        if not searchable_messages:
            return []

        query_tokens = self._tokenize(focus_query)
        ranked_candidates: list[tuple[float, int, dict[str, str]]] = []
        total = len(searchable_messages)

        for idx, message in enumerate(searchable_messages):
            text = self._message_text(message)
            if not text:
                continue

            msg_tokens = self._tokenize(text)
            token_overlap = len(query_tokens & msg_tokens) if query_tokens else 0
            recency = (idx + 1) / total
            role = str(message.get("role", "context"))
            role_bonus = 0.2 if role in {"user", "assistant"} else 0.1
            score = (3.0 * token_overlap) + recency + role_bonus

            if token_overlap > 0 or recency > 0.85:
                ranked_candidates.append((score, idx, {"role": role, "content": text}))

        if not ranked_candidates:
            fallback_messages = searchable_messages[-min(4, total):]
            return [
                {"role": str(message.get("role", "context")), "content": self._message_text(message)}
                for message in fallback_messages
                if self._message_text(message)
            ]

        top_ranked = sorted(ranked_candidates, key=lambda item: item[0], reverse=True)[:max_items]
        top_ranked.sort(key=lambda item: item[1])
        return [item[2] for item in top_ranked]

    def _message_text(self, message: dict) -> str:
        """Build searchable text from a message record."""
        content = message.get("content", "")
        role = message.get("role", "")

        if content is None:
            content = ""
        text = str(content)

        if role == "tool" and message.get("tool_name"):
            text = f"Tool {message.get('tool_name')}: {text}"
        if role == "agent" and message.get("agent_name"):
            text = f"Agent {message.get('agent_name')}: {text}"

        return text.strip()

    def _tokenize(self, text: str) -> set[str]:
        """Tokenize text for lightweight relevance scoring."""
        return {
            token
            for token in re.findall(r"[A-Za-z0-9_]+", (text or "").lower())
            if len(token) > 2
        }


class LLMDelegatedKnowledgeExtractor(IKnowledgeExtractor):
    """Knowledge extractor that delegates compaction to an LLM/specialized agent call."""

    STRICT_SUMMARIZER_DESCRIPTION = (
        "You are a strict conversation-history summarizer. "
        "Only extract and return the most relevant prior turns needed to execute a delegated task. "
        "Never answer the delegated task, provide recommendations, or add extra commentary."
    )

    def __init__(
        self,
        summarizer_agent: Agent,
        fallback_extractor: IKnowledgeExtractor | None = None,
    ):
        self.summarizer_agent = summarizer_agent
        self.fallback_extractor = fallback_extractor or SemanticRelevanceKnowledgeExtractor()
        self._apply_strict_summarizer_scope()

    def compact_history(
        self,
        conversation_history: list[dict],
        focus_query: str = "",
        max_items: int = 8,
    ) -> list[dict[str, str]]:
        normalized_history = self._normalize_history(conversation_history)
        if not normalized_history:
            return []

        prompt = self._build_extraction_prompt(normalized_history, focus_query, max_items)

        try:
            raw_output = self._call_summarizer_agent(prompt)
            extracted = self._parse_llm_output(raw_output)
            cleaned = self._normalize_history(extracted)
            if cleaned:
                return cleaned[:max_items]
            logging.warning(
                "Delegated knowledge extractor returned invalid or empty JSON; "
                "using semantic fallback"
            )
        except Exception as exc:
            logging.warning(
                "Delegated knowledge extraction failed; using semantic fallback: %s",
                exc,
            )
        finally:
            self._clean_summarizer_history()

        return self.fallback_extractor.compact_history(
            conversation_history=conversation_history,
            focus_query=focus_query,
            max_items=max_items,
        )

    async def compact_history_async(
        self,
        conversation_history: list[dict],
        focus_query: str = "",
        max_items: int = 8,
    ) -> list[dict[str, str]]:
        """Compact history with the summarizer on the active asyncio loop."""
        normalized_history = self._normalize_history(conversation_history)
        if not normalized_history:
            return []

        prompt = self._build_extraction_prompt(normalized_history, focus_query, max_items)
        try:
            raw_output = await self.summarizer_agent.chat(prompt)
            extracted = self._parse_llm_output(raw_output)
            cleaned = self._normalize_history(extracted)
            if cleaned:
                return cleaned[:max_items]
            logging.warning(
                "Delegated knowledge extractor returned invalid or empty JSON; "
                "using semantic fallback"
            )
        except Exception as exc:
            logging.warning(
                "Delegated knowledge extraction failed; using semantic fallback: %s",
                exc,
            )
        finally:
            clean_result = self.summarizer_agent.clean_message_history()
            if asyncio.iscoroutine(clean_result):
                await clean_result

        return await self.fallback_extractor.compact_history_async(
            conversation_history=conversation_history,
            focus_query=focus_query,
            max_items=max_items,
        )

    def _normalize_history(self, history: Any) -> list[dict[str, str]]:
        """Normalize arbitrary history payload to role/content dictionaries."""
        if not isinstance(history, list):
            return []

        normalized: list[dict[str, str]] = []
        for item in history:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "context")).strip() or "context"
            content = str(item.get("content", "")).strip()
            if content:
                normalized.append({"role": role, "content": content})

        return normalized

    def _apply_strict_summarizer_scope(self) -> None:
        """Enforce strict summarization scope on the underlying summarizer agent."""
        self.summarizer_agent.agent_description = self.STRICT_SUMMARIZER_DESCRIPTION

        if hasattr(self.summarizer_agent, "system_prompt"):
            self.summarizer_agent.system_prompt = self.STRICT_SUMMARIZER_DESCRIPTION
            if hasattr(self.summarizer_agent, "clean_message_history"):
                clean_method = self.summarizer_agent.clean_message_history
                if not inspect.iscoroutinefunction(clean_method):
                    clean_method()

    def _call_summarizer_agent(self, prompt: str) -> Any:
        """Run async Agent.chat from a synchronous extractor context."""
        coroutine = self.summarizer_agent.chat(prompt)
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coroutine)

        if running_loop.is_running():
            # Avoid nested-loop failures by executing in an isolated thread loop.
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(lambda: asyncio.run(self.summarizer_agent.chat(prompt)))
                return future.result()

        return running_loop.run_until_complete(coroutine)

    def _clean_summarizer_history(self) -> None:
        """Clear underlying summarizer message history after each extraction."""
        if hasattr(self.summarizer_agent, "clean_message_history"):
            try:
                clean_method = self.summarizer_agent.clean_message_history
                if not inspect.iscoroutinefunction(clean_method):
                    clean_method()
            except Exception:
                pass

    def _build_extraction_prompt(
        self,
        conversation_history: list[dict[str, str]],
        focus_query: str,
        max_items: int,
    ) -> str:
        """Build prompt requesting compact relevant history in strict JSON."""
        payload = {
            "focus_query": focus_query,
            "max_items": max_items,
            "conversation_history": conversation_history,
        }
        payload_json = json.dumps(payload, ensure_ascii=True)
        return (
            "Extract only prior conversation information relevant to the focus query. "
            "Preserve exact identifiers, values, constraints, decisions, results, source names, "
            "and unresolved issues. Do not answer the focus query, add new information, summarize "
            "these instructions, or invent messages. "
            "Output must be ONLY JSON as an array of objects with keys 'role' and 'content'. "
            "Do not include markdown, explanation, or extra keys. "
            f"At most {max_items} items. Input payload: {payload_json}"
        )

    def _parse_llm_output(self, raw_output: Any) -> list[dict[str, str]]:
        """Parse LLM output from several common shapes into history entries."""
        if isinstance(raw_output, list):
            return raw_output

        if isinstance(raw_output, dict):
            if "role" in raw_output and "content" in raw_output:
                return [raw_output]
            for key in ("conversation_history", "history", "items", "rows"):
                value = raw_output.get(key)
                if isinstance(value, list):
                    return value
            return []

        if isinstance(raw_output, str):
            parsed = self._parse_json_from_text(raw_output)
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict):
                if "role" in parsed and "content" in parsed:
                    return [parsed]
                for key in ("conversation_history", "history", "items", "rows"):
                    value = parsed.get(key)
                    if isinstance(value, list):
                        return value

        return []

    def _parse_json_from_text(self, text: str) -> Any:
        """Parse strict JSON or best-effort JSON fragment from text."""
        stripped = text.strip()
        if not stripped:
            return []

        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass

        # Best-effort extraction of first JSON array/object in mixed text.
        start_candidates = [idx for idx in (stripped.find("["), stripped.find("{")) if idx >= 0]
        if not start_candidates:
            return []

        start_idx = min(start_candidates)
        for end_char in ("]", "}"):
            end_idx = stripped.rfind(end_char)
            if end_idx > start_idx:
                candidate = stripped[start_idx : end_idx + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    continue

        return []
