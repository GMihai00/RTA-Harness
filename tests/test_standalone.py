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

import httpx
from ollama import ChatResponse

from rta_harness import OllamaMCPAgent, RemoteAgent
from rta_harness import cli
from rta_harness.config import load_fleet_config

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
    import rta_harness.cli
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
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory)
            output = io.StringIO()
            with chdir(directory), redirect_stdout(output):
                self.assertEqual(load_fleet_config().default_agent, "developer")
                self.assertEqual(cli.main(["list"]), 0)
        self.assertIn("developer", output.getvalue())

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
            with patch.object(cli, "setup_tracing") as setup, redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["--config", str(config), "list"]), 0)
                setup.assert_not_called()
                self.assertEqual(cli.main(["--trace", "--config", str(config), "list"]), 0)
                setup.assert_called_once_with()


class ProviderExtractionTests(unittest.IsolatedAsyncioTestCase):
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

    async def test_remote_agent_preserves_http_contract(self):
        def respond(request):
            self.assertEqual(str(request.url), "http://synthetic.invalid/chat")
            self.assertEqual(json.loads(request.content), {"message": "Synthetic task."})
            return httpx.Response(200, json={"content": "Synthetic response."})

        transport = httpx.MockTransport(respond)
        client = httpx.AsyncClient(transport=transport)
        agent = RemoteAgent("remote", "http://synthetic.invalid")
        with patch("rta_harness.remote_agent.httpx.AsyncClient", return_value=client):
            self.assertEqual(await agent.chat("Synthetic task."), "Synthetic response.")


if __name__ == "__main__":
    unittest.main()
