import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from fastmcp.client.client import CallToolResult
from mcp import Tool
from mcp.types import (
    EmbeddedResource, ImageContent, ResourceLink, TextContent, TextResourceContents,
)

from rta_harness.copilot_agent import CopilotMCPAgent, format_mcp_content


def response(content=(), structured=None, error=False):
    return CallToolResult(
        content=list(content), structured_content=structured, meta=None, is_error=error,
    )


class MCPContentFormattingTests(unittest.TestCase):
    def test_json_payload_is_compact_without_content_block_wrappers(self):
        payload = {
            "status": "ok",
            "rows": [{
                "charttime": "2150-01-01T01:00:00", "label": "Heart Rate", "value": 80,
                "note": "Two words\r\nand a quoted \"value\".",
            }],
        }
        result = response([TextContent(type="text", text=json.dumps(payload, indent=2))])
        text = format_mcp_content(result)
        self.assertEqual(json.loads(text), payload)
        self.assertEqual(text, json.dumps(payload, separators=(",", ":")))
        self.assertNotIn("\r", text)
        self.assertNotIn("\n", text)
        self.assertLess(len(text), len(str(result.content)))
        self.assertNotIn("TextContent(", text)

    def test_plain_text_and_multiple_blocks_preserve_content_and_order(self):
        result = response([
            TextContent(type="text", text="First clinical note.\nKeep its line breaks."),
            TextContent(type="text", text='{"label": "Heart Rate", "value": 80}'),
            TextContent(type="text", text="Second clinical note."),
        ])
        self.assertEqual(
            format_mcp_content(result),
            'First clinical note.\nKeep its line breaks.\n'
            '{"label":"Heart Rate","value":80}\nSecond clinical note.',
        )

    def test_structured_only_and_empty_objects_are_preserved(self):
        for structured in ({"rows": [], "status": "no_data"}, {}):
            with self.subTest(structured=structured):
                self.assertEqual(json.loads(format_mcp_content(response(structured=structured))), structured)

    def test_duplicate_structured_content_is_not_sent_twice(self):
        payload = {"rows": [{"value": 80}]}
        result = response(
            [TextContent(type="text", text=json.dumps(payload, indent=2))], structured=payload,
        )
        self.assertEqual(format_mcp_content(result), '{"rows":[{"value":80}]}')

    def test_non_finite_lab_values_become_null_without_losing_the_observation(self):
        payload = {"rows": [{
            "label": "Synthetic laboratory result", "value": "POSITIVE",
            "valuenum": float("nan"), "bounds": [float("inf"), -float("inf")],
            "finite": 3.5, "literal": "NaN", "nested": {"missing": float("nan")},
        }]}
        expected = {"rows": [{
            "label": "Synthetic laboratory result", "value": "POSITIVE",
            "valuenum": None, "bounds": [None, None],
            "finite": 3.5, "literal": "NaN", "nested": {"missing": None},
        }]}
        for content in (
            response([TextContent(type="text", text=json.dumps(payload))]),
            response(structured=payload),
            response([TextContent(type="text", text=json.dumps(payload))], structured=payload),
        ):
            with self.subTest(structured=content.structured_content is not None):
                text = format_mcp_content(content)
                self.assertEqual(json.loads(text), expected)
                self.assertEqual(text, json.dumps(expected, separators=(",", ":")))

    def test_distinct_text_and_structured_payloads_are_both_preserved(self):
        result = response(
            [TextContent(type="text", text="Additional information.")],
            structured={"rows": [{"value": 80}]},
        )
        self.assertEqual(format_mcp_content(result), 'Additional information.\n{"rows":[{"value":80}]}')

    def test_non_text_blocks_keep_their_payload_and_type(self):
        blocks = [
            ImageContent(type="image", mimeType="image/png", data="c3ludGhldGlj"),
            ResourceLink(type="resource_link", name="synthetic", uri="test://synthetic/resource"),
            EmbeddedResource(
                type="resource",
                resource=TextResourceContents(
                    uri="test://synthetic/note", mimeType="text/plain", text="Synthetic note.",
                ),
            ),
        ]
        for block in blocks:
            with self.subTest(type=block.type):
                self.assertEqual(
                    json.loads(format_mcp_content(response([block]))),
                    block.model_dump(mode="json", by_alias=True, exclude_none=True),
                )

    def test_large_synthetic_response_preserves_every_observation(self):
        payload = {"rows": [
            {"charttime": "2150-01-01T01:00:00", "label": "Heart Rate", "value": index}
            for index in range(500)
        ]}
        result = response([TextContent(type="text", text=json.dumps(payload))], structured=payload)
        compact = format_mcp_content(result)
        self.assertEqual(json.loads(compact), payload)
        self.assertEqual(len(json.loads(compact)["rows"]), 500)
        self.assertLess(len(compact), len(str(result.content)))


class CopilotToolResultTests(unittest.IsolatedAsyncioTestCase):
    async def test_bound_case_arguments_are_hidden_in_schema_and_cannot_be_overridden(self):
        agent = CopilotMCPAgent(model="synthetic-model")
        client = SimpleNamespace(call_tool=AsyncMock(return_value=response(structured={"rows": []})))
        original = Tool(name="scoped", inputSchema={
            "type": "object", "properties": {
                "subject_id": {"type": "integer"}, "hadm_id": {"type": "integer"},
                "start_time": {"type": "string"}, "end_time": {"type": "string"},
                "limit": {"type": "integer"},
            }, "required": ["subject_id", "hadm_id"],
        })
        bound = {
            "subject_id": 1, "hadm_id": 10,
            "start_time": "2150-01-01 00:00:00", "end_time": "2150-01-01 06:00:00",
        }
        agent.register_tools(client, [original], bound_arguments=bound)
        tool = agent.tools[0]
        self.assertEqual(set(tool.parameters["properties"]), {"limit"})
        self.assertEqual(tool.parameters["required"], [])
        self.assertIn("subject_id", original.inputSchema["properties"])
        actual = await tool.handler(SimpleNamespace(arguments={"limit": 20}))
        self.assertEqual(actual.result_type, "success")
        client.call_tool.assert_awaited_once_with("scoped", {**bound, "limit": 20})
        for arguments in ({"hadm_id": 20}, {"subject_id": True}, {"end_time": "2151-01-01"}):
            actual = await tool.handler(SimpleNamespace(arguments=arguments))
            self.assertEqual(actual.result_type, "failure")
            self.assertIn("cannot override", actual.error)
        self.assertEqual(client.call_tool.await_count, 1)

    async def invoke(self, result=None, error=None):
        agent = CopilotMCPAgent(model="synthetic-model", agent_name="test-agent")
        client = SimpleNamespace(call_tool=AsyncMock(return_value=result, side_effect=error))
        agent.tool_name_to_client["synthetic_tool"] = client
        tool = agent.convert_mcp_tool_to_model_format(Tool(
            name="synthetic_tool", inputSchema={"type": "object", "properties": {}},
        ))
        invocation = SimpleNamespace(arguments={"subject_id": 1})
        actual = await tool.handler(invocation)
        client.call_tool.assert_awaited_once_with("synthetic_tool", {"subject_id": 1})
        return actual

    async def test_successful_json_tool_result_is_extracted(self):
        actual = await self.invoke(response([
            TextContent(type="text", text='{"status": "ok", "rows": []}'),
        ]))
        self.assertEqual(actual.text_result_for_llm, '{"status":"ok","rows":[]}')
        self.assertEqual(actual.result_type, "success")
        self.assertIsNone(actual.error)

    async def test_fastmcp_error_flag_is_not_reported_as_success(self):
        actual = await self.invoke(response(
            [TextContent(type="text", text="Requested interval is outside the benchmark scope")],
            error=True,
        ))
        self.assertEqual(actual.result_type, "failure")
        self.assertEqual(actual.error, actual.text_result_for_llm)
        self.assertIn("outside the benchmark scope", actual.error)

    async def test_non_finite_values_do_not_turn_successful_lab_calls_into_failures(self):
        payload = {"status": "ok", "rows": [{"value": "POSITIVE", "valuenum": float("nan")}]}
        actual = await self.invoke(response(
            [TextContent(type="text", text=json.dumps(payload))], structured=payload,
        ))
        self.assertEqual(actual.result_type, "success", actual.error)
        self.assertIsNone(actual.error)
        self.assertEqual(
            json.loads(actual.text_result_for_llm),
            {"status": "ok", "rows": [{"value": "POSITIVE", "valuenum": None}]},
        )

    async def test_empty_success_and_failure_remain_explicit(self):
        for error in (False, True):
            with self.subTest(error=error):
                actual = await self.invoke(response(error=error))
                self.assertEqual(actual.text_result_for_llm, "Tool returned no content.")
                self.assertEqual(actual.result_type, "failure" if error else "success")
                self.assertEqual(actual.error, actual.text_result_for_llm if error else None)

    async def test_exceptions_still_produce_explicit_failures(self):
        with self.assertLogs(level="ERROR"):
            actual = await self.invoke(error=TimeoutError("Synthetic timeout"))
        self.assertEqual(actual.result_type, "failure")
        self.assertEqual(actual.error, "Synthetic timeout")


if __name__ == "__main__":
    unittest.main()
