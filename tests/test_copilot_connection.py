import inspect
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from copilot import CopilotClient
from copilot.session import PermissionHandler

from rta_harness.copilot_agent import CopilotMCPAgent


class CopilotConnectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_external_connection_and_nested_session_options(self):
        client = SimpleNamespace(
            start=AsyncMock(), stop=AsyncMock(),
            create_session=AsyncMock(return_value=SimpleNamespace(disconnect=AsyncMock())),
        )
        agent = CopilotMCPAgent(
            model="test-model", system_prompt="test prompt",
            cli_url="http://localhost:4321", connection_token="test-token",
            reasoning_effort="high",
        )
        agent.stream_handler = lambda *args: None
        with patch("rta_harness.copilot_agent.CopilotClient", return_value=client) as constructor:
            await agent._ensure_session()
        kwargs = constructor.call_args.kwargs
        self.assertEqual(kwargs["mode"], "coding-agent")
        connection = kwargs["runtime"]
        self.assertEqual((connection.host, connection.port), ("localhost", 4321))
        self.assertEqual(connection.connection_token, "test-token")
        options = client.create_session.call_args.kwargs
        inspect.signature(CopilotClient.create_session).bind(client, **options)
        self.assertEqual(options["model"], "test-model")
        self.assertEqual(options["system_message"], {"mode": "append", "content": "test prompt"})
        self.assertIs(options["permissions"]["on_request"], PermissionHandler.approve_all)
        self.assertEqual(options["tools"]["definitions"], [])
        self.assertIsNotNone(options["tools"]["available_tools"])
        self.assertIn("on_pre_tool_use", options["hooks"]["handlers"])
        self.assertEqual(options["events"], {
            "streaming": True, "include_sub_agent_streaming_events": True,
        })
        self.assertEqual(options["inference"], {
            "reasoning_summary": "detailed", "reasoning_effort": "high",
        })
        await agent.close()
        client.stop.assert_awaited_once()

    async def test_managed_connection_is_spawned_and_builtin_tools_can_be_enabled(self):
        client = SimpleNamespace(
            start=AsyncMock(), stop=AsyncMock(),
            create_session=AsyncMock(return_value=SimpleNamespace(disconnect=AsyncMock())),
        )
        agent = CopilotMCPAgent(enable_builtin_tools=True)
        with patch("rta_harness.copilot_agent.CopilotClient", return_value=client) as constructor:
            await agent._ensure_session()
        self.assertEqual(type(constructor.call_args.kwargs["runtime"]).__name__, "SpawnedStdioRuntimeConnection")
        options = client.create_session.call_args.kwargs
        self.assertIsNone(options["tools"]["available_tools"])
        self.assertFalse(options["events"]["streaming"])
        self.assertIsNone(options["inference"]["reasoning_summary"])
        await agent.close()

    async def test_invalid_external_endpoints_do_not_connect(self):
        for url in ("localhost", "localhost:bad", "https://localhost:4321", "localhost:4321/path"):
            with self.subTest(url=url):
                agent = CopilotMCPAgent(cli_url=url)
                with patch("rta_harness.copilot_agent.CopilotClient") as constructor:
                    with self.assertRaises(ValueError):
                        await agent._ensure_session()
                    constructor.assert_not_called()

    async def test_session_creation_failure_stops_client(self):
        client = SimpleNamespace(
            start=AsyncMock(), stop=AsyncMock(),
            create_session=AsyncMock(side_effect=RuntimeError("session failed")),
        )
        agent = CopilotMCPAgent()
        with patch("rta_harness.copilot_agent.CopilotClient", return_value=client):
            with self.assertRaisesRegex(RuntimeError, "session failed"):
                await agent._ensure_session()
        client.stop.assert_awaited_once()
        self.assertIsNone(agent._client)
