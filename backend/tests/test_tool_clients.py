import json
import unittest

import httpx

from app.agent.llm_client import LLMClient, LLMEvent, LLMUnavailable
from app.agent.tools import FirecrawlSearch, ToolRegistry
from app.config import settings


def sse(*objects):
    content = "".join(f"data: {json.dumps(obj)}\n\n" for obj in objects)
    return httpx.Response(200, content=content.encode())


class ToolClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_llm_plain_stream_keeps_existing_sampling_temperature(self):
        captured = {}
        chunks = [
            {"choices": [{"delta": {"content": "The sky is blue."}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]

        def handler(request):
            captured["payload"] = json.loads(request.content)
            return sse(*chunks)

        client = LLMClient(
            "http://llm.test/v1", "", "test",
            transport=httpx.MockTransport(handler))
        events = [event async for event in client.stream_events(
            [{"role": "user", "content": "Why is the sky blue?"}])]

        self.assertEqual([event.text for event in events], ["The sky is blue."])
        self.assertEqual(captured["payload"]["temperature"], settings.llm_temperature)
        self.assertNotIn("tools", captured["payload"])
        self.assertNotIn("chat_template_kwargs", captured["payload"])

    async def test_llm_per_request_thinking_flag_controls_template_kwargs(self):
        captured = []

        def handler(request):
            captured.append(json.loads(request.content))
            return sse(
                {"choices": [{"delta": {"content": "ok"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            )

        client = LLMClient(
            "http://llm.test/v1", "", "test",
            transport=httpx.MockTransport(handler))

        async def run(**kwargs):
            return [event async for event in client.stream_events(
                [{"role": "user", "content": "Hi"}], **kwargs)]

        await run()
        await run(thinking=False)
        await run(thinking=True)
        await run(temperature=0.0, max_tokens=128, thinking=False,
                  purpose="followup_rewrite")

        self.assertNotIn("chat_template_kwargs", captured[0])
        self.assertEqual(captured[0]["max_tokens"], settings.llm_max_tokens)
        self.assertEqual(
            captured[1]["chat_template_kwargs"],
            {"enable_thinking": False})
        self.assertEqual(captured[1]["max_tokens"], settings.llm_max_tokens)
        self.assertEqual(
            captured[2]["chat_template_kwargs"],
            {"enable_thinking": True})
        self.assertEqual(
            captured[2]["max_tokens"],
            max(settings.llm_max_tokens, settings.llm_thinking_max_tokens))
        self.assertEqual(
            captured[3]["chat_template_kwargs"],
            {"enable_thinking": False})
        self.assertEqual(captured[3]["temperature"], 0.0)
        self.assertEqual(captured[3]["max_tokens"], 128)

    async def test_llm_accumulates_fragmented_tool_call_and_uses_auto(self):
        chunks = [
            {"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "call-1", "type": "function",
                 "function": {"name": "web_", "arguments": "{\"query\":"}}
            ]}}]},
            {"choices": [{"delta": {"tool_calls": [
                {"index": 0, "function": {"name": "search",
                                          "arguments": "\"latest news\"}"}}
            ]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]
        captured = {}

        def handler(request):
            captured["payload"] = json.loads(request.content)
            return sse(*chunks)

        client = LLMClient(
            "http://llm.test/v1", "", "test",
            transport=httpx.MockTransport(handler))
        events = [event async for event in client.stream_events(
            [{"role": "user", "content": "Search"}],
            [{"type": "function", "function": {"name": "web_search"}}])]

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].kind, "tool_calls")
        call = events[0].tool_calls[0]
        self.assertEqual(call.id, "call-1")
        self.assertEqual(call.name, "web_search")
        self.assertEqual(json.loads(call.arguments), {"query": "latest news"})
        self.assertEqual(captured["payload"]["tool_choice"], "auto")
        self.assertEqual(captured["payload"]["temperature"],
                         settings.llm_tool_temperature)

    async def test_llm_rejects_mixed_text_and_tool_call_response(self):
        chunks = [
            {"choices": [{"delta": {"content": "partial answer"}}]},
            {"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "call-1", "function": {
                    "name": "web_search", "arguments": "{\"query\":\"q\"}"}}
            ]}}]},
        ]
        client = LLMClient(
            "http://llm.test/v1", "", "test",
            transport=httpx.MockTransport(lambda _: sse(*chunks)))

        with self.assertRaises(LLMUnavailable):
            _ = [event async for event in client.stream_events(
                [{"role": "user", "content": "Search"}],
                [{"type": "function"}])]

    async def test_llm_rejects_tool_call_stream_without_completion(self):
        chunks = [
            {"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "call-1", "function": {
                    "name": "web_search", "arguments": "{\"query\":\"q\"}"}}
            ]}}]},
        ]
        client = LLMClient(
            "http://llm.test/v1", "", "test",
            transport=httpx.MockTransport(lambda _: sse(*chunks)))

        with self.assertRaises(LLMUnavailable):
            _ = [event async for event in client.stream_events(
                [{"role": "user", "content": "Search"}],
                [{"type": "function"}])]

    async def test_firecrawl_search_compacts_results_and_validates_query(self):
        captured = {}

        def handler(request):
            captured["payload"] = json.loads(request.content)
            return httpx.Response(200, json={
                "success": True,
                "data": {"web": [{
                    "title": "Weather now",
                    "url": "https://weather.example/",
                    "description": "A short provider description",
                    "highlights": ["Current conditions: partly cloudy."],
                }]},
            })

        tool = FirecrawlSearch(
            api_key="test-key",
            transport=httpx.MockTransport(handler))
        result = await tool.execute({"query": " Reykjavik weather "})

        self.assertEqual(captured["payload"]["query"], "Reykjavik weather")
        self.assertEqual(captured["payload"]["limit"], 5)
        self.assertEqual(result["results"][0]["snippet"],
                         "Current conditions: partly cloudy.")
        self.assertEqual(result["results"][0]["url"],
                         "https://weather.example/")

        registry = ToolRegistry([tool])
        invalid = await registry.execute("web_search", "not-json")
        self.assertTrue(invalid.error)
        self.assertIn("Invalid tool arguments", invalid.result["error"])
        unknown = await registry.execute("not_registered", "{}")
        self.assertTrue(unknown.error)

    async def test_firecrawl_http_failure_is_returned_as_tool_error(self):
        tool = FirecrawlSearch(
            api_key="test-key",
            transport=httpx.MockTransport(
                lambda _: httpx.Response(503, text="unavailable")))
        result = await ToolRegistry([tool]).execute(
            "web_search", '{"query":"q"}')
        self.assertTrue(result.error)
        self.assertEqual(result.result["error"],
                         "web search returned HTTP 503")
        self.assertIsNotNone(result.duration_ms)

    async def test_missing_firecrawl_configuration_fails_without_request(self):
        requests = []
        tool = FirecrawlSearch(
            transport=httpx.MockTransport(
                lambda request: requests.append(request)
                or httpx.Response(200, json={"success": True, "data": {"web": []}})))
        result = await ToolRegistry([tool]).execute(
            "web_search", '{"query":"current facts"}')
        self.assertTrue(result.error)
        self.assertEqual(result.result["error"], "web search is not configured")
        self.assertIsNone(result.duration_ms)
        self.assertEqual(requests, [])


if __name__ == "__main__":
    unittest.main()
