import argparse
import asyncio
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import AsyncMock, Mock, patch

from rta_harness.tools import cli
from rta_harness.tools.config import load_fleet_config


def write_config(directory: str, agents: list[dict] | None = None) -> Path:
    config = {
        "delegationPrompt": "Delegate matching work or answer directly.",
        "defaults": {
            "agent": "developer",
            "provider": "ollama",
            "model": "test-model",
            "url": "http://localhost:4321",
            "managedCopilotFallback": True,
            "timeout": 30,
            "knowledgeExtractor": "none",
            "knowledgeExtractorProvider": "ghcopilot",
            "knowledgeExtractorModel": "extractor-model",
        },
        "mcpServers": {},
        "agents": agents
        or [
            {
                "id": "developer",
                "name": "developer-agent",
                "description": "Development agent",
                "systemPrompt": "Help with development.",
            }
        ],
    }
    path = Path(directory) / "agents.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


class ModelsCliTests(unittest.TestCase):
    def test_list_comes_from_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_config(directory)
            output = io.StringIO()

            with redirect_stdout(output):
                exit_code = cli.main(["--config", str(path), "list"])

        self.assertEqual(exit_code, 0)
        self.assertIn("developer", output.getvalue())
        self.assertNotIn("coordinator", output.getvalue())

    def test_config_rejects_unknown_delegate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_config(
                directory,
                [
                    {
                        "id": "developer",
                        "name": "developer-agent",
                        "description": "Development agent",
                        "systemPrompt": "Help.",
                        "delegates": ["missing"],
                    }
                ],
            )

            with self.assertRaisesRegex(ValueError, "unknown delegates"):
                load_fleet_config(path)

    def test_chat_uses_config_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_config(directory)
            config = load_fleet_config(path)
            args = cli.create_parser().parse_args(
                ["--config", str(path), "chat"]
            )

        parser = cli.create_parser()
        cli._validate_chat_args(parser, args, config)
        self.assertEqual(args.agent, "developer")
        self.assertEqual(args.provider, "ollama")
        self.assertEqual(args.model, "test-model")
        self.assertEqual(args.url, "http://localhost:4321")
        self.assertTrue(args.managed_copilot_fallback)
        self.assertEqual(args.timeout, 30)
        self.assertEqual(args.knowledge_extractor, "none")
        self.assertEqual(args.knowledge_extractor_provider, "ghcopilot")
        self.assertEqual(
            args.knowledge_extractor_model, "extractor-model"
        )

    def test_removed_remote_provider_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_config(directory)
            raw = json.loads(path.read_text())
            raw["defaults"]["provider"] = "remote"
            path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "defaults.provider must be one of"):
                load_fleet_config(path)

        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as result:
            cli.create_parser().parse_args(["chat", "--provider", "remote"])
        self.assertEqual(result.exception.code, 2)
        self.assertIn("invalid choice: 'remote'", stderr.getvalue())

    def test_builtin_tools_config_defaults_to_off_and_requires_boolean(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_config(directory)
            self.assertFalse(load_fleet_config(path).default_enable_builtin_tools)

            raw = json.loads(path.read_text())
            for value in ("true", 1, None):
                with self.subTest(value=value):
                    raw["defaults"]["enableBuiltinTools"] = value
                    path.write_text(json.dumps(raw))
                    with self.assertRaisesRegex(ValueError, "defaults.enableBuiltinTools"):
                        load_fleet_config(path)

    def test_config_without_default_model_requires_explicit_cli_model(self):
        for setting in ("omitted", None):
            with self.subTest(setting=setting), tempfile.TemporaryDirectory() as directory:
                path = write_config(directory)
                raw = json.loads(path.read_text())
                if setting == "omitted":
                    del raw["defaults"]["model"]
                else:
                    raw["defaults"]["model"] = setting
                path.write_text(json.dumps(raw))
                config = load_fleet_config(path)
                self.assertIsNone(config.default_model)
                parser = cli.create_parser()
                args = parser.parse_args(["chat"])
                stderr = io.StringIO()
                with redirect_stderr(stderr), self.assertRaises(SystemExit) as result:
                    cli._validate_chat_args(parser, args, config)
                self.assertEqual(result.exception.code, 2)
                self.assertIn("--model is required", stderr.getvalue())
                args = parser.parse_args(["chat", "--model", "explicit-model"])
                cli._validate_chat_args(parser, args, config)
                self.assertEqual(args.model, "explicit-model")

    def test_invalid_default_models_are_still_rejected(self):
        for model in ("", "  ", 123, True):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as directory:
                path = write_config(directory)
                raw = json.loads(path.read_text())
                raw["defaults"]["model"] = model
                path.write_text(json.dumps(raw))
                with self.assertRaisesRegex(ValueError, "defaults.model"):
                    load_fleet_config(path)

    def test_build_registers_all_agents_under_selected_coordinator(self):
        coordinator = {
            "id": "coordinator",
            "name": "coordinator-agent",
            "description": "Coordinates",
            "systemPrompt": "Coordinate.",
        }
        worker = {
            "id": "worker",
            "name": "worker-agent",
            "description": "Works",
            "systemPrompt": "Work.",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = write_config(directory, [coordinator, worker])
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw["defaults"]["agent"] = "coordinator"
            raw["defaults"]["enableBuiltinTools"] = True
            path.write_text(json.dumps(raw), encoding="utf-8")
            config = load_fleet_config(path)

        args = argparse.Namespace(
            provider="ghcopilot",
            model="test-model",
            url=None,
            timeout=30,
            knowledge_extractor="none",
            knowledge_extractor_provider=None,
            knowledge_extractor_model=None,
            agent="coordinator",
            reasoning_summary="detailed",
        )
        with patch.object(cli, "CopilotMCPAgent") as agent_class:
            first = Mock()
            second = Mock()
            agent_class.side_effect = [first, second]
            agents = asyncio.run(cli._build_agents(args, config))

        first.register_agents.assert_called_once_with([second])
        for call in agent_class.call_args_list:
            self.assertNotIn("think", call.kwargs)
            self.assertIs(call.kwargs["enable_builtin_tools"], True)
        self.assertIn(
            "Delegate matching work or answer directly.",
            agent_class.call_args_list[0].args[2],
        )
        self.assertNotIn(
            "Delegate matching work or answer directly.",
            agent_class.call_args_list[1].args[2],
        )
        self.assertEqual(agents, {"coordinator": first, "worker": second})

    def test_reset_supports_async_agents(self):
        agent = Mock()
        agent.agent_name = "copilot-agent"
        agent.clean_message_history = AsyncMock()

        asyncio.run(cli._reset_agent(agent))

        agent.clean_message_history.assert_awaited_once_with()

    def test_stream_renderer_labels_agent_output(self):
        renderer = cli.CLIStreamRenderer()
        output = io.StringIO()

        with redirect_stdout(output):
            renderer("worker-agent", "reasoning", "Checking records...")
            renderer("worker-agent", "response", "Found a result.")
            renderer.finish()

        rendered = output.getvalue()
        self.assertIn("[worker-agent | reasoning]", rendered)
        self.assertIn("Checking records...", rendered)
        self.assertIn("[worker-agent | response]", rendered)
        self.assertIn("Found a result.", rendered)

    def test_slash_command_parser_and_literal_escape(self):
        self.assertEqual(
            cli._parse_repl_command('/use "medical-history"'),
            ("use", ["medical-history"]),
        )
        self.assertEqual(cli._parse_repl_command("/"), ("help", []))
        self.assertIsNone(cli._parse_repl_command("//not-a-command"))
        self.assertIsNone(cli._parse_repl_command("normal prompt"))

    def test_use_command_switches_coordinator(self):
        config = Mock()
        config.agents = {"coordinator": Mock(), "worker": Mock()}
        agents = {"coordinator": Mock(), "worker": Mock()}
        args = Mock()

        with patch.object(
            cli, "_activate_coordinator", new_callable=AsyncMock
        ) as activate:
            active_id, should_exit = asyncio.run(
                cli._handle_repl_command(
                    "use",
                    ["worker"],
                    active_id="coordinator",
                    agents=agents,
                    config=config,
                    args=args,
                )
            )

        activate.assert_awaited_once_with(agents, config, "worker")
        self.assertEqual(active_id, "worker")
        self.assertFalse(should_exit)

    def test_unknown_slash_command_does_not_exit(self):
        output = io.StringIO()
        with redirect_stdout(output):
            active_id, should_exit = asyncio.run(
                cli._handle_repl_command(
                    "missing",
                    [],
                    active_id="coordinator",
                    agents={"coordinator": Mock()},
                    config=Mock(),
                    args=Mock(),
                )
            )

        self.assertEqual(active_id, "coordinator")
        self.assertFalse(should_exit)
        self.assertIn("Unknown command '/missing'", output.getvalue())

    def test_unreachable_copilot_server_uses_managed_runtime(self):
        args = argparse.Namespace(
            provider="ghcopilot",
            url="localhost:4321",
            managed_copilot_fallback=True,
        )

        with patch.object(cli, "_is_port_open", return_value=False):
            cli._prepare_copilot_connection(args, None)

        self.assertIsNone(args.url)

    def test_unreachable_required_copilot_server_is_explicit(self):
        args = argparse.Namespace(
            provider="ghcopilot",
            url="localhost:4321",
            managed_copilot_fallback=False,
        )

        with patch.object(cli, "_is_port_open", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "not reachable"):
                cli._prepare_copilot_connection(args, None)


if __name__ == "__main__":
    unittest.main()
