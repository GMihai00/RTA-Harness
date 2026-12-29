import asyncio
from contextvars import Context
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from copilot.session_events import (
    AssistantMessageData,
    AssistantMessageDeltaData,
    AssistantMessageToolRequest,
    AssistantReasoningDeltaData,
    AssistantUsageData,
    ToolExecutionStartData,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from rta_harness import CopilotMCPAgent


class CopilotStreamingTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.agent = CopilotMCPAgent(
            model="auto",
            agent_name="test-agent",
            system_prompt="Test.",
        )
        self.agent.stream_handler = (
            lambda agent, event_type, content: self.events.append(
                (agent, event_type, content)
            )
        )

    def test_forwards_response_and_reasoning_deltas(self):
        usage_events = []

        self.agent._capture_session_event(
            SimpleNamespace(
                data=AssistantReasoningDeltaData(
                    delta_content="Considering evidence",
                    reasoning_id="reasoning-1",
                )
            ),
            usage_events,
        )
        self.agent._capture_session_event(
            SimpleNamespace(
                data=AssistantMessageDeltaData(
                    delta_content="Final answer",
                    message_id="message-1",
                )
            ),
            usage_events,
        )

        self.assertEqual(
            self.events,
            [
                ("test-agent", "reasoning", "Considering evidence"),
                ("test-agent", "response", "Final answer"),
            ],
        )
        self.assertTrue(self.agent.last_response_streamed)
        self.assertEqual(self.agent.last_streamed_response, "Final answer")

    def test_forwards_tool_progress(self):
        self.agent._capture_session_event(
            SimpleNamespace(
                data=ToolExecutionStartData(
                    tool_call_id="tool-1",
                    tool_name="delegate_task_to_agent_worker",
                )
            ),
            [],
        )

        self.assertEqual(
            self.events,
            [
                (
                    "test-agent",
                    "tool",
                    "Calling delegate_task_to_agent_worker",
                )
            ],
        )

    async def _failed_turn(self):
        session = Mock()
        callbacks = []
        unsubscribe = Mock()

        def subscribe(callback):
            callbacks.append(callback)
            return unsubscribe

        session.on.side_effect = subscribe

        async def fail(*args, **kwargs):
            callbacks[0](SimpleNamespace(data=AssistantUsageData(
                model="test-model", input_tokens=12, output_tokens=3,
            )))
            raise TimeoutError("Synthetic timeout")

        session.send_and_wait = AsyncMock(side_effect=fail)
        self.agent.usage_observer = Mock()
        with patch.object(self.agent, "_ensure_session", new_callable=AsyncMock, return_value=session):
            with self.assertRaisesRegex(TimeoutError, "Synthetic timeout"):
                await self.agent.chat("Synthetic task")
        self.assertEqual(self.agent.total_token_usage.input_tokens, 12)
        self.assertEqual(self.agent.last_token_usage.output_tokens, 3)
        self.agent.usage_observer.assert_called_once()
        unsubscribe.assert_called_once()

    def test_preserves_usage_when_a_turn_fails(self):
        import asyncio
        asyncio.run(self._failed_turn())


class CopilotConversationTracingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.agent = CopilotMCPAgent(model="test-model", agent_name="test-agent")
        self.agent.tracer = self.provider.get_tracer("test-agent")

    def tearDown(self):
        self.provider.shutdown()

    async def test_structured_response_schema_reaches_sdk_without_changing_returned_content(self):
        self.agent.response_schema = {
            "type": "object", "properties": {"answer": {"type": "string"}},
            "required": ["answer"], "additionalProperties": False,
        }
        session = Mock()
        session.send_and_wait = AsyncMock(return_value=SimpleNamespace(
            data=SimpleNamespace(content='{"answer":"synthetic"}'),
        ))
        with patch.object(self.agent, "_ensure_session", AsyncMock(return_value=session)):
            self.assertEqual(await self.agent.chat("Synthetic task"), '{"answer":"synthetic"}')
        self.assertEqual(
            session.send_and_wait.call_args.kwargs["response_schema"], self.agent.response_schema,
        )

    async def test_claude_uses_the_full_schema_in_prompt_without_native_structured_output(self):
        schema = {
            "type": "object",
            "properties": {"maximum": {"$ref": "#/$defs/Score"}},
            "$defs": {"Score": {"anyOf": [
                {"type": "number", "minimum": 0, "maximum": 1}, {"type": "null"},
            ]}},
        }
        self.agent.model = "claude-sonnet-5.6"
        self.agent.response_schema = schema
        session = Mock()
        session.send_and_wait = AsyncMock(return_value=SimpleNamespace(
            data=SimpleNamespace(content='{"maximum":0.5}'),
        ))
        with (
            patch.object(self.agent, "_ensure_session", AsyncMock(return_value=session)),
            self.assertLogs(level="WARNING"),
        ):
            self.assertEqual(await self.agent.chat("Synthetic task"), '{"maximum":0.5}')
        session.send_and_wait.assert_awaited_once()
        call = session.send_and_wait.call_args
        self.assertNotIn("response_schema", call.kwargs)
        self.assertTrue(call.args[0].startswith("Synthetic task\n\n"))
        self.assertEqual(json.loads(call.args[0].split("RESPONSE_SCHEMA:\n", 1)[1]), schema)
        self.assertEqual(call.kwargs["timeout"], self.agent.timeout)
        self.assertEqual(self.agent._delegation_history[0], {
            "role": "user", "content": "Synthetic task",
        })
        self.assertEqual(
            self.exporter.get_finished_spans()[-1].attributes["copilot.response_format"],
            "prompt_json",
        )
        self.assertEqual(schema["$defs"]["Score"]["anyOf"][0]["maximum"], 1)

    async def test_invalid_claude_schema_fails_before_subscribing_or_sending(self):
        self.agent.model = "claude-sonnet-5.6"
        self.agent.response_schema = {"type": "number", "maximum": float("nan")}
        session = Mock()
        session.send_and_wait = AsyncMock()
        with (
            patch.object(self.agent, "_ensure_session", AsyncMock(return_value=session)),
            self.assertLogs(level="WARNING"),
            self.assertRaises(ValueError),
        ):
            await self.agent.chat("Synthetic task")
        session.on.assert_not_called()
        session.send_and_wait.assert_not_awaited()

    async def test_only_claude_changes_schema_transport_and_invalid_output_is_not_repaired(self):
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string", "pattern": r"^[A-Z]+$"}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        original = json.loads(json.dumps(schema))
        truncated = '{"answer":"Synthetic'
        for model in ("claude-sonnet-5.6", "claude-opus-5.6", "gpt-6.2-sol"):
            with self.subTest(model=model):
                self.agent.model = model
                self.agent.response_schema = schema
                session = Mock()
                session.send_and_wait = AsyncMock(return_value=SimpleNamespace(
                    data=SimpleNamespace(content=truncated),
                ))
                with patch.object(self.agent, "_ensure_session", AsyncMock(return_value=session)):
                    if model.startswith("claude"):
                        with self.assertLogs(level="WARNING"):
                            returned = await self.agent.chat("Synthetic task")
                    else:
                        returned = await self.agent.chat("Synthetic task")
                self.assertEqual(returned, truncated)
                session.send_and_wait.assert_awaited_once()
                call = session.send_and_wait.call_args
                if model.startswith("claude"):
                    self.assertNotIn("response_schema", call.kwargs)
                    self.assertEqual(
                        json.loads(call.args[0].split("RESPONSE_SCHEMA:\n", 1)[1]),
                        original,
                    )
                else:
                    self.assertEqual(call.kwargs["response_schema"], original)
                    self.assertEqual(call.args[0], "Synthetic task")
                self.assertEqual(schema, original)
                with self.assertRaises(json.JSONDecodeError):
                    json.loads(returned)

    async def test_assistant_messages_export_before_turn_completion_with_correct_parent(self):
        callback = None
        unsubscribe = Mock()

        def subscribe(handler):
            nonlocal callback
            callback = handler
            return unsubscribe

        async def emit(message):
            callback(SimpleNamespace(data=message))

        async def send(*args, **kwargs):
            callback(SimpleNamespace(data=AssistantMessageDeltaData(
                message_id="intermediate", delta_content="Reviewing evidence",
            )))
            self.assertEqual(self.exporter.get_finished_spans(), ())
            await asyncio.create_task(emit(AssistantMessageData(
                message_id="intermediate", content="Reviewing evidence", model="resolved-model",
                phase="commentary", api_call_id="call-1",
                tool_requests=[AssistantMessageToolRequest(
                    name="synthetic_tool", tool_call_id="tool-1", arguments={"query": "synthetic"},
                )],
            )), context=Context())
            spans = self.exporter.get_finished_spans()
            self.assertEqual(len(spans), 1)
            self.assertEqual(spans[0].name, "assistant.message")
            self.assertEqual(spans[0].attributes["input.value"], "Synthetic task")
            self.assertEqual(spans[0].attributes["llm.input_messages.0.message.role"], "user")
            self.assertEqual(spans[0].attributes["llm.input_messages.0.message.content"], "Synthetic task")
            self.assertEqual(spans[0].attributes["output.value"], "Reviewing evidence")
            self.assertEqual(spans[0].attributes["llm.model_name"], "resolved-model")
            prefix = "llm.output_messages.0.message.tool_calls.0.tool_call"
            self.assertEqual(spans[0].attributes[f"{prefix}.function.name"], "synthetic_tool")
            self.assertEqual(json.loads(spans[0].attributes[f"{prefix}.function.arguments"]), {"query": "synthetic"})
            callback(SimpleNamespace(data=AssistantMessageData(message_id="final", content="Final answer")))
            return SimpleNamespace(data=SimpleNamespace(content="Final answer"))

        session = SimpleNamespace(on=subscribe, send_and_wait=AsyncMock(side_effect=send))
        with patch.object(self.agent, "_ensure_session", AsyncMock(return_value=session)):
            self.assertEqual(await self.agent.chat("Synthetic task"), "Final answer")
        spans = self.exporter.get_finished_spans()
        self.assertEqual([span.name for span in spans], ["assistant.message", "assistant.message", "agent.run"])
        for child in spans[:2]:
            self.assertEqual(child.context.trace_id, spans[2].context.trace_id)
            self.assertEqual(child.parent.span_id, spans[2].context.span_id)
            self.assertEqual(child.attributes["session.id"], spans[2].attributes["session.id"])
        self.assertEqual(self.agent._delegation_history, [
            {"role": "user", "content": "Synthetic task"},
            {"role": "assistant", "content": "Final answer"},
        ])
        unsubscribe.assert_called_once()

    async def test_tool_only_messages_and_failed_turn_preserve_completed_conversation_spans(self):
        callback = None

        def subscribe(handler):
            nonlocal callback
            callback = handler
            return Mock()

        async def fail(*args, **kwargs):
            callback(SimpleNamespace(data=AssistantMessageData(
                message_id="tool-only", content="",
                tool_requests=[AssistantMessageToolRequest(
                    name="synthetic_tool", tool_call_id="tool-1", arguments='{"query":"synthetic"}',
                )],
            )))
            raise TimeoutError("Synthetic timeout")

        session = SimpleNamespace(on=subscribe, send_and_wait=AsyncMock(side_effect=fail))
        with patch.object(self.agent, "_ensure_session", AsyncMock(return_value=session)):
            with self.assertRaisesRegex(TimeoutError, "Synthetic timeout"):
                await self.agent.chat("Synthetic task")
        spans = self.exporter.get_finished_spans()
        self.assertEqual([span.name for span in spans], ["assistant.message", "agent.run"])
        self.assertEqual(json.loads(spans[0].attributes["output.value"])[0]["name"], "synthetic_tool")
        self.assertEqual(spans[0].attributes["llm.output_messages.0.message.content"], "")
        self.assertEqual(self.agent._delegation_history, [{"role": "user", "content": "Synthetic task"}])


if __name__ == "__main__":
    unittest.main()
