import asyncio
from contextlib import chdir, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from mcp import Tool
from ollama import ChatResponse
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from rta_harness import (
    CopilotMCPAgent,
    OllamaMCPAgent,
    setup_phoenix_tracing,
    setup_tracing,
)
from rta_harness.telemetry import tracing
from rta_harness.tools import cli
from rta_harness.tools.config import load_fleet_config
from rta_harness.models.token_usage import TokenUsage

from test_models_cli import write_config


class StandaloneTests(unittest.TestCase):
    def test_import_has_no_network_tracing_or_application_dependency(self):
        script = """
import importlib.abc
import socket
import sys
from unittest.mock import patch
from opentelemetry import trace

class RejectApplicationImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'mimic', 'models'}:
            raise AssertionError(f'Application dependency: {fullname}')

sys.meta_path.insert(0, RejectApplicationImports())
provider = trace.get_tracer_provider()
with patch.object(socket, 'create_connection', side_effect=AssertionError('Network access')):
    import rta_harness
    import rta_harness.tools.cli
assert trace.get_tracer_provider() is provider
"""
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=directory, text=True, capture_output=True, check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")

    def test_default_config_is_resolved_from_callers_working_directory(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            tempfile.TemporaryDirectory() as home,
            patch.object(Path, "home", return_value=Path(home)),
        ):
            write_config(directory)
            (Path(home) / "agents.json").write_text("{", encoding="utf-8")
            output = io.StringIO()
            with chdir(directory), redirect_stdout(output):
                self.assertEqual(load_fleet_config().default_agent, "developer")
                self.assertEqual(cli.main(["list"]), 0)
        self.assertIn("developer", output.getvalue())

    def test_home_config_is_used_only_when_no_path_is_specified(self):
        output = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as directory,
            tempfile.TemporaryDirectory() as home,
            patch.object(Path, "home", return_value=Path(home)),
            chdir(directory),
            redirect_stdout(output),
        ):
            write_config(home)
            self.assertEqual(load_fleet_config().default_agent, "developer")
            self.assertEqual(cli.main(["list"]), 0)
            with self.assertRaisesRegex(ValueError, "Agent config does not exist"):
                load_fleet_config("agents.json")
            with self.assertLogs(level="ERROR"):
                self.assertEqual(cli.main(["--config", "agents.json", "list"]), 1)
        self.assertIn("developer", output.getvalue())

    def test_missing_default_config_reports_both_locations(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            tempfile.TemporaryDirectory() as home,
            patch.object(Path, "home", return_value=Path(home)),
            chdir(directory),
        ):
            with self.assertRaisesRegex(
                ValueError, "Agent config does not exist"
            ) as result:
                load_fleet_config()
            for location in (directory, home):
                self.assertIn(
                    str(Path(location).resolve() / "agents.json"),
                    str(result.exception),
                )

    def test_invalid_local_config_does_not_fall_back_to_home(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            tempfile.TemporaryDirectory() as home,
            patch.object(Path, "home", return_value=Path(home)),
            chdir(directory),
        ):
            write_config(home)
            Path("agents.json").write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid JSON in agent config"):
                load_fleet_config()

    def test_configured_run_needs_no_command_provider_model_or_message_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_config(directory)
            raw = json.loads(path.read_text())
            raw["defaults"]["provider"] = "ghcopilot"
            raw["defaults"]["message"] = "Analyze the configured task."
            path.write_text(json.dumps(raw))
            with chdir(directory), patch.object(cli, "_chat", return_value=0) as chat:
                self.assertEqual(cli.main([]), 0)
            args = chat.call_args.args[0]
            self.assertEqual(args.command, "chat")
            self.assertEqual(args.provider, "ghcopilot")
            self.assertEqual(args.model, "test-model")
            self.assertEqual(args.message, "Analyze the configured task.")

    def test_configured_message_can_be_overridden_and_null_preserves_repl(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_config(directory)
            raw = json.loads(path.read_text())
            for message in ("Configured task.", None):
                raw["defaults"]["message"] = message
                path.write_text(json.dumps(raw))
                config = load_fleet_config(path)
                parser = cli.create_parser()
                args = parser.parse_args(["chat"])
                cli._validate_chat_args(parser, args, config)
                self.assertEqual(args.message, message)
                args = parser.parse_args(["chat", "--message", "Override task."])
                cli._validate_chat_args(parser, args, config)
                self.assertEqual(args.message, "Override task.")

    def test_invalid_configured_message_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_config(directory)
            raw = json.loads(path.read_text())
            raw["defaults"]["message"] = 123
            path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "defaults.message"):
                load_fleet_config(path)

    def test_environment_files_are_explicit_and_never_override_callers_values(self):
        with tempfile.TemporaryDirectory() as directory:
            config = write_config(directory)
            first = Path(directory) / "first.env"
            second = Path(directory) / "second.env"
            first.write_text("HARNESS_TEST_EXISTING=file\nHARNESS_TEST_ORDER=first\n")
            second.write_text("HARNESS_TEST_ORDER=second\nHARNESS_TEST_EXTRA=extra\n")
            with (
                patch.dict(os.environ, {"HARNESS_TEST_EXISTING": "caller"}, clear=True),
                patch.object(cli, "load_dotenv", wraps=cli.load_dotenv) as load,
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(cli.main(["--config", str(config), "list"]), 0)
                load.assert_not_called()
                self.assertEqual(cli.main([
                    "--config", str(config),
                    "--env-file", str(first), "--env-file", str(second), "list",
                ]), 0)
                self.assertEqual(os.environ["HARNESS_TEST_EXISTING"], "caller")
                self.assertEqual(os.environ["HARNESS_TEST_ORDER"], "first")
                self.assertEqual(os.environ["HARNESS_TEST_EXTRA"], "extra")

    def test_missing_explicit_environment_file_fails_before_running_command(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.env"
            with patch.object(cli, "_list_agents") as run, self.assertLogs(level="ERROR") as logs:
                self.assertEqual(cli.main(["--env-file", str(missing), "list"]), 1)
            run.assert_not_called()
        self.assertIn("Environment file does not exist", "\n".join(logs.output))

    def test_tracing_is_only_initialized_when_requested(self):
        with tempfile.TemporaryDirectory() as directory:
            config = write_config(directory)
            with (
                patch.dict(os.environ, {}, clear=True),
                patch.object(cli, "setup_tracing") as setup,
                patch.object(cli, "setup_phoenix_tracing") as setup_phoenix,
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(cli.main(["--config", str(config), "list"]), 0)
                setup.assert_not_called()
                setup_phoenix.assert_not_called()
                self.assertEqual(cli.main(["--trace", "--config", str(config), "list"]), 0)
                setup_phoenix.assert_called_once_with()
                setup.assert_not_called()
                os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = "https://collector.example"
                self.assertEqual(cli.main(["--trace", "--config", str(config), "list"]), 0)
                setup.assert_called_once_with()
                setup_phoenix.assert_called_once_with()


class TracingTests(unittest.TestCase):
    def test_phoenix_helper_targets_local_collector(self):
        exporter = InMemorySpanExporter()
        with patch.object(tracing, "OTLPSpanExporter", return_value=exporter) as factory:
            provider = setup_phoenix_tracing(register_global=False)
        self.addCleanup(provider.shutdown)
        factory.assert_called_once_with(endpoint="http://localhost:6006/v1/traces")

    def test_explicit_endpoint_is_used_without_probing_the_collector(self):
        exporter = InMemorySpanExporter()
        endpoint = "https://collector.example/v1/traces"
        with (
            patch.object(tracing, "OTLPSpanExporter", return_value=exporter) as factory,
            patch("socket.create_connection") as connect,
        ):
            provider = setup_tracing(endpoint=endpoint, register_global=False)
        self.addCleanup(provider.shutdown)
        factory.assert_called_once_with(endpoint=endpoint)
        connect.assert_not_called()

    def test_custom_exporter_receives_spans_without_replacing_global_provider(self):
        global_provider = trace.get_tracer_provider()
        exporter = InMemorySpanExporter()
        provider = setup_tracing(exporter=exporter, register_global=False)
        self.addCleanup(provider.shutdown)
        with provider.get_tracer("test").start_as_current_span("example"):
            pass
        self.assertTrue(provider.force_flush())
        self.assertEqual([span.name for span in exporter.get_finished_spans()], ["example"])
        self.assertIs(trace.get_tracer_provider(), global_provider)

    def test_endpoint_and_custom_exporter_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "not both"):
            setup_tracing(
                endpoint="https://collector.example/v1/traces",
                exporter=InMemorySpanExporter(),
                register_global=False,
            )


class ProviderExtractionTests(unittest.IsolatedAsyncioTestCase):
    async def test_delegator_propagates_trace_state_and_aggregates_child_usage(self):
        parent = CopilotMCPAgent(agent_name="parent")
        child = CopilotMCPAgent(agent_name="child")
        child.telemetry.inherited_context = "previous-context"
        child.telemetry.inherited_session_id = "previous-session"
        parent.telemetry.active_session_id = "parent-session"
        observed = {}

        async def respond(message, image_path=None):
            observed["context"] = child.telemetry.inherited_context
            observed["session_id"] = child.telemetry.inherited_session_id
            child.total_token_usage.add(TokenUsage(input_tokens=7, output_tokens=3))
            return "Child result."

        child.chat = AsyncMock(side_effect=respond)
        parent.register_agents([child])
        parent._begin_usage_run()

        self.assertEqual(await parent.call_agent("child", "Do the task."), "Child result.")
        self.assertIsNotNone(observed["context"])
        self.assertEqual(observed["session_id"], "parent-session")
        self.assertEqual(child.telemetry.inherited_context, "previous-context")
        self.assertEqual(child.telemetry.inherited_session_id, "previous-session")
        self.assertEqual(parent.get_token_usage()["total"]["total_tokens"], 10)

    async def test_ollama_chat_and_delegation_work_without_application_imports(self):
        available = SimpleNamespace(models=[SimpleNamespace(model="synthetic")])
        responses = [
            ChatResponse(
                model="synthetic", prompt_eval_count=10, eval_count=2,
                message={"role": "assistant", "content": "", "tool_calls": [
                    {"function": {
                        "name": "delegate_task_to_agent_specialist",
                        "arguments": {"agent_task": "Analyze the synthetic task."},
                    }},
                ]},
            ),
            ChatResponse(
                model="synthetic", prompt_eval_count=20, eval_count=5,
                message={"role": "assistant", "content": "Synthetic synthesis."},
            ),
        ]
        specialist = SimpleNamespace(
            agent_name="specialist", agent_description="Synthetic analyst",
            chat=AsyncMock(return_value="Synthetic findings."),
        )
        with (
            patch("rta_harness.ollama_agent.ollama_list", return_value=available),
            patch("rta_harness.ollama_agent.chat", side_effect=responses) as call,
        ):
            agent = OllamaMCPAgent("synthetic", "coordinator", "Coordinate.", think=False)
            agent.register_agents([specialist])
            self.assertEqual(await agent.chat("Synthetic task."), "Synthetic synthesis.")
        specialist.chat.assert_awaited_once()
        self.assertIn("Analyze the synthetic task.", specialist.chat.call_args.args[0])
        self.assertIn("Synthetic task.", specialist.chat.call_args.args[0])
        self.assertEqual(
            call.call_args_list[0].kwargs["tools"][0]["function"]["name"],
            "delegate_task_to_agent_specialist",
        )
        self.assertEqual(agent.get_token_usage()["last"]["total_tokens"], 37)

    async def test_ollama_passes_image_path_directly_to_model(self):
        available = SimpleNamespace(models=[SimpleNamespace(model="synthetic")])
        response = ChatResponse(message={"role": "assistant", "content": "Image described."})
        image_path = "/example/input.png"
        with (
            patch("rta_harness.ollama_agent.ollama_list", return_value=available),
            patch("rta_harness.ollama_agent.chat", return_value=response) as call,
        ):
            agent = OllamaMCPAgent("synthetic", "worker", "Describe images.")
            self.assertEqual(await agent.chat("Describe it.", image_path), "Image described.")

        message = call.call_args.kwargs["messages"][-1]
        self.assertEqual(message["images"], [image_path])
        self.assertIn(image_path, message["content"])


class AgentInterfaceTests(unittest.TestCase):
    def test_agents_expose_shared_identity_and_take_provider_options(self):
        available = SimpleNamespace(models=[SimpleNamespace(model="local-model")])
        with patch("rta_harness.ollama_agent.ollama_list", return_value=available):
            ollama = OllamaMCPAgent(
                "local-model", "local", "Local prompt.", "Local agent",
                think=False, num_ctx=4096,
            )
        copilot = CopilotMCPAgent(
            "copilot-model", "copilot", "Copilot prompt.", "Copilot agent",
            reasoning_effort="high",
        )
        identities = [
            (agent.agent_name, agent.agent_description, agent.model, agent.system_prompt)
            for agent in (ollama, copilot)
        ]
        self.assertEqual(identities, [
            ("local", "Local agent", "local-model", "Local prompt."),
            ("copilot", "Copilot agent", "copilot-model", "Copilot prompt."),
        ])
        self.assertEqual((ollama.think, ollama.num_ctx), (False, 4096))
        self.assertEqual(copilot.reasoning_effort, "high")

    def test_mcp_tool_registry_uses_provider_converter(self):
        available = SimpleNamespace(models=[SimpleNamespace(model="local-model")])
        tool = Tool(
            name="synthetic_tool",
            inputSchema={"type": "object", "properties": {"value": {"type": "string"}}},
        )
        client = object()
        with patch("rta_harness.ollama_agent.ollama_list", return_value=available):
            agent = OllamaMCPAgent("local-model", "local", "Local prompt.")
        agent.register_tools(client, [tool], bound_arguments={"value": "fixed"})
        self.assertIs(agent.tool_name_to_client["synthetic_tool"], client)
        self.assertEqual(agent.tool_bound_arguments["synthetic_tool"], {"value": "fixed"})
        self.assertEqual(agent.tools[0]["function"]["name"], "synthetic_tool")
        self.assertNotIn("value", agent.tools[0]["function"]["parameters"]["properties"])
        self.assertEqual(
            agent._bound_mcp_arguments("synthetic_tool", {}),
            {"value": "fixed"},
        )

    def test_unsupported_provider_options_are_logged_and_ignored(self):
        available = SimpleNamespace(models=[SimpleNamespace(model="local-model")])
        cases = [
            (lambda: CopilotMCPAgent(think=False), "think"),
            (lambda: CopilotMCPAgent(max_recursive_calls=1), "max_recursive_calls"),
        ]
        with patch("rta_harness.ollama_agent.ollama_list", return_value=available):
            cases.append((
                lambda: OllamaMCPAgent("local-model", "local", "", reasoning_effort="high"),
                "reasoning_effort",
            ))
            for build, option in cases:
                with self.subTest(option=option):
                    with self.assertLogs(level="WARNING") as logs:
                        agent = build()
                    warning = "\n".join(logs.output)
                    self.assertIn(type(agent).__name__, warning)
                    self.assertIn(option, warning)
                    self.assertFalse(hasattr(agent, option))


class ProviderOptionRoutingTests(unittest.TestCase):
    def test_cli_sends_think_but_not_enable_builtin_tools_to_ollama(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_config(directory, [{
                "id": "developer", "name": "developer-agent",
                "description": "Development agent", "systemPrompt": "Help.",
                "think": False,
            }])
            raw = json.loads(path.read_text())
            raw["defaults"]["enableBuiltinTools"] = True
            path.write_text(json.dumps(raw))
            config = load_fleet_config(path)
        args = cli.create_parser().parse_args(["chat", "--provider", "ollama"])
        cli._validate_chat_args(cli.create_parser(), args, config)
        with patch.object(cli, "OllamaMCPAgent") as agent_class:
            asyncio.run(cli._build_agents(args, config))
        self.assertIs(agent_class.call_args.kwargs["think"], False)
        self.assertNotIn("enable_builtin_tools", agent_class.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()
