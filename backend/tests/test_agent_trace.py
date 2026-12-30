import json
import logging
import os
import tempfile
import unittest
from datetime import datetime, timezone

import httpx

from app.agent.classifier import IntentClassifier, IntentResult
from app.agent.llm_client import LLMClient
from app.agent.loop import AgentLoop
from app.agent.tools import FirecrawlSearch, ToolFailure, ToolRegistry
from app.agent.trace import (AgentTrace, configure_trace_logging,
                             resolve_trace_file_path)


def sse(*objects):
    content = "".join(f"data: {json.dumps(obj)}\n\n" for obj in objects)
    return httpx.Response(200, content=content.encode())


class FixedClassifier(IntentClassifier):
    def __init__(self, result: IntentResult):
        self.result = result

    async def classify(self, text, messages):
        return self.result


class FakeTool:
    name = "web_search"
    description = "Search web"
    parameters = {"type": "object"}

    def __init__(self):
        self.calls = []

    async def execute(self, arguments):
        self.calls.append(arguments)
        return {"results": [{"title": "Example", "url": "https://example.test",
                             "snippet": "An example result."}]}


class FailingTool:
    name = "web_search"
    description = "Search web"
    parameters = {"type": "object"}

    async def execute(self, arguments):
        raise ToolFailure("search backend down", timed=True)


class ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


class AgentTraceTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _events(captured):
        return [json.loads(record.getMessage()) for record in captured.records]

    def _assert_envelope(self, events, turn_id):
        self.assertEqual([event["seq"] for event in events],
                         list(range(1, len(events) + 1)))
        for event in events:
            self.assertEqual(event["type"], "agent_trace")
            self.assertEqual(event["version"], 1)
            self.assertEqual(event["turn_id"], turn_id)
            self.assertTrue(event["ts"])

    async def test_enabled_plain_text_turn_logs_raw_request_response_and_output(self):
        seen_headers = []

        def handler(request):
            seen_headers.append(request.headers.get("authorization"))
            return sse(
                {"choices": [{"delta": {"reasoning_content": "Check "}}]},
                {"choices": [{"delta": {"reasoning": "carefully."}}]},
                {"choices": [{"delta": {"content": "Hello "}}]},
                {"choices": [{"delta": {"content": "there."},
                              "finish_reason": "stop"}]},
                {"usage": {"prompt_tokens": 10, "completion_tokens": 4}},
            )

        client = LLMClient(
            "http://llm.test/v1", "trace-secret-llm", "test-model",
            transport=httpx.MockTransport(handler))
        loop = AgentLoop(client, ToolRegistry([FakeTool()]))
        messages = [{"role": "user", "content": "Hi there"}]
        trace = AgentTrace("turn-plain", enabled=True)

        with self.assertLogs("app.agent.trace", level="INFO") as captured:
            outputs = [output async for output in loop.stream(
                messages, trace=trace)]

        events = self._events(captured)
        self._assert_envelope(events, "turn-plain")
        self.assertEqual(
            [event["event"] for event in events],
            ["classifier", "llm_request", "llm_response",
             "agent_output", "agent_complete"])

        self.assertEqual(seen_headers, ["Bearer trace-secret-llm"])
        classifier_event = events[0]
        self.assertEqual(classifier_event["intent"], "smalltalk")
        self.assertFalse(classifier_event["needs_search"])

        request_event = events[1]
        self.assertEqual(request_event["call_id"], "llm-1")
        self.assertEqual(request_event["model"], "test-model")
        self.assertEqual(request_event["messages"], messages)
        self.assertIsNone(request_event["thinking"])
        self.assertIsNone(request_event["purpose"])
        self.assertEqual(
            request_event["tools"][0]["function"]["name"], "web_search")

        response_event = events[2]
        self.assertEqual(response_event["call_id"], "llm-1")
        self.assertEqual(response_event["text"], "Hello there.")
        # Reasoning/thinking deltas are traced but never spoken.
        self.assertEqual(response_event["reasoning"], "Check carefully.")
        self.assertEqual(response_event["tool_calls"], [])
        self.assertEqual(response_event["finish_reason"], "stop")
        self.assertEqual(response_event["usage"],
                         {"prompt_tokens": 10, "completion_tokens": 4})
        self.assertIsNone(response_event["error"])
        self.assertEqual([output.text for output in outputs], ["Hello there."])

        self.assertEqual(events[3]["text"], "Hello there.")
        self.assertEqual(events[3]["segment"], "answer")
        self.assertEqual(events[4]["answer"], "Hello there.")
        self.assertEqual(events[4]["outputs"],
                         [{"segment": "answer", "text": "Hello there."}])
        self.assertIsNone(events[4]["error"])

    async def test_enabled_tool_turn_logs_tool_arguments_result_and_outputs(self):
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            if len(requests) == 1:
                return sse(
                    {"choices": [{"delta": {"tool_calls": [
                        {"index": 0, "id": "call-1", "type": "function",
                         "function": {"name": "web_",
                                      "arguments": "{\"query\":"}}]}}]},
                    {"choices": [{"delta": {"tool_calls": [
                        {"index": 0, "function": {
                            "name": "search",
                            "arguments": "\"latest news\"}"}}]}}]},
                    {"choices": [{"delta": {},
                                  "finish_reason": "tool_calls"}]},
                )
            return sse(
                {"choices": [{"delta": {"content": "It is sunny today."},
                              "finish_reason": "stop"}]},
            )

        client = LLMClient(
            "http://llm.test/v1", "", "test-model",
            transport=httpx.MockTransport(handler))
        tool = FakeTool()
        loop = AgentLoop(
            client, ToolRegistry([tool]),
            classifier=FixedClassifier(
                IntentResult(intent="opinion", needs_search=False)))
        trace = AgentTrace("turn-tool", enabled=True)

        with self.assertLogs("app.agent.trace", level="INFO") as captured:
            outputs = [output async for output in loop.stream(
                [{"role": "user", "content": "Search for latest news"}],
                trace=trace)]

        events = self._events(captured)
        self._assert_envelope(events, "turn-tool")
        self.assertEqual(
            [event["event"] for event in events],
            ["classifier", "llm_request", "llm_response",
             "tool_call", "agent_output", "tool_result",
             "llm_request", "llm_response", "agent_output",
             "agent_complete"])

        self.assertEqual(len(requests), 2)
        self.assertEqual(tool.calls, [{"query": "latest news"}])

        first_response = events[2]
        self.assertEqual(first_response["call_id"], "llm-1")
        self.assertEqual(first_response["text"], "")
        self.assertEqual(first_response["tool_calls"], [{
            "id": "call-1", "name": "web_search",
            "arguments": "{\"query\":\"latest news\"}",
        }])

        tool_call = events[3]
        self.assertEqual(tool_call["call_id"], "call-1")
        self.assertEqual(tool_call["tool"], "web_search")
        self.assertEqual(tool_call["arguments"], {"query": "latest news"})
        self.assertEqual(tool_call["raw_arguments"],
                         "{\"query\":\"latest news\"}")

        self.assertEqual(events[4]["segment"], "progress")
        tool_result = events[5]
        self.assertEqual(tool_result["call_id"], "call-1")
        self.assertEqual(tool_result["tool"], "web_search")
        self.assertEqual(tool_result["outcome"], "ok")
        self.assertFalse(tool_result["error"])
        self.assertEqual(tool_result["result"]["results"][0]["title"],
                         "Example")
        self.assertIsInstance(tool_result["duration_ms"], float)

        second_request = events[6]
        self.assertEqual(second_request["call_id"], "llm-2")
        self.assertEqual(second_request["messages"][-1]["role"], "tool")
        self.assertIn("Example",
                      second_request["messages"][-1]["content"])
        self.assertTrue(any(
            message.get("tool_calls")
            for message in second_request["messages"]))

        second_response = events[7]
        self.assertEqual(second_response["call_id"], "llm-2")
        self.assertEqual(second_response["text"], "It is sunny today.")
        self.assertEqual(events[8]["text"], "It is sunny today.")
        self.assertEqual(events[9]["answer"], "It is sunny today.")
        self.assertEqual(
            [output.text for output in outputs if output.kind == "speech"],
            ["Okay, let me check that and get back to you.",
             "It is sunny today."])

    async def test_enabled_tool_failure_logs_error_outcome_and_fallback(self):
        llm_requests = []

        def handler(request):
            llm_requests.append(request)
            return sse({"choices": [{"delta": {"content": "unexpected"},
                                     "finish_reason": "stop"}]})

        client = LLMClient(
            "http://llm.test/v1", "", "test-model",
            transport=httpx.MockTransport(handler))
        loop = AgentLoop(client, ToolRegistry([FailingTool()]))
        trace = AgentTrace("turn-fail", enabled=True)

        with self.assertLogs("app.agent.trace", level="INFO") as captured:
            outputs = [output async for output in loop.stream(
                [{"role": "user", "content": "Why is the sky blue?"}],
                trace=trace)]

        events = self._events(captured)
        self._assert_envelope(events, "turn-fail")
        self.assertEqual(
            [event["event"] for event in events],
            ["classifier", "tool_call", "agent_output", "tool_result",
             "agent_output", "agent_complete"])
        self.assertEqual(llm_requests, [])

        self.assertTrue(events[0]["needs_search"])
        self.assertEqual(events[1]["tool"], "web_search")
        self.assertEqual(events[3]["outcome"], "error")
        self.assertTrue(events[3]["error"])
        self.assertEqual(events[3]["result"],
                         {"error": "search backend down"})
        self.assertIsInstance(events[3]["duration_ms"], float)
        self.assertEqual(events[4]["text"],
                         "I couldn't verify that with web search just now.")
        self.assertEqual(events[5]["answer"],
                         "I couldn't verify that with web search just now.")
        self.assertEqual(
            [output.text for output in outputs if output.kind == "speech"][-1],
            "I couldn't verify that with web search just now.")

    async def test_disabled_trace_emits_no_events_and_routine_logs_keep_bodies_out(self):
        prompt_sentinel = "PROMPT-BODY-SENTINEL-123"
        response_sentinel = "RESPONSE-BODY-SENTINEL-456"

        def handler(request):
            return sse({"choices": [{"delta": {
                "content": response_sentinel}, "finish_reason": "stop"}]})

        client = LLMClient(
            "http://llm.test/v1", "SECRET-KEY", "test-model",
            transport=httpx.MockTransport(handler))
        loop = AgentLoop(
            client, ToolRegistry([]),
            classifier=FixedClassifier(
                IntentResult(intent="smalltalk", needs_search=False)))
        trace = AgentTrace("turn-off", enabled=False)
        root_handler = ListHandler()
        root_logger = logging.getLogger()
        root_logger.addHandler(root_handler)
        try:
            with self.assertNoLogs("app.agent.trace", level="DEBUG"):
                outputs = [output async for output in loop.stream(
                    [{"role": "user", "content": prompt_sentinel}],
                    trace=trace)]
        finally:
            root_logger.removeHandler(root_handler)

        self.assertEqual([output.text for output in outputs],
                         [response_sentinel])
        for record in root_handler.records:
            message = record.getMessage()
            self.assertNotIn(prompt_sentinel, message)
            self.assertNotIn(response_sentinel, message)

        # Operational logging continues to work while tracing is disabled.
        with self.assertLogs("app.orchestrator", level="INFO") as operational:
            logging.getLogger("app.orchestrator").info(
                "client connected (tts=stub, face=rule)")
        self.assertIn("client connected", operational.output[0])

    async def test_enabled_trace_never_logs_provider_credentials(self):
        llm_secret = "SENTINEL-LLM-API-KEY-abc123"
        firecrawl_secret = "SENTINEL-FIRECRAWL-KEY-def456"
        seen_auth = []

        def firecrawl_handler(request):
            seen_auth.append(request.headers.get("authorization"))
            return httpx.Response(200, json={
                "success": True,
                "data": {"web": [{
                    "title": "Tokyo",
                    "url": "https://example.test/tokyo",
                    "highlights": ["Tokyo has a large population."],
                }]},
            })

        def llm_handler(request):
            seen_auth.append(request.headers.get("authorization"))
            return sse({"choices": [{"delta": {
                "content": "Tokyo is a large city."},
                "finish_reason": "stop"}]})

        tool = FirecrawlSearch(
            api_key=firecrawl_secret,
            transport=httpx.MockTransport(firecrawl_handler))
        client = LLMClient(
            "http://llm.test/v1", llm_secret, "test-model",
            transport=httpx.MockTransport(llm_handler))
        loop = AgentLoop(client, ToolRegistry([tool]))
        trace = AgentTrace("turn-secrets", enabled=True)

        with self.assertLogs("app.agent.trace", level="INFO") as captured:
            outputs = [output async for output in loop.stream(
                [{"role": "user",
                  "content": "What is the current population of Tokyo?"}],
                trace=trace)]

        self.assertEqual(
            seen_auth,
            [f"Bearer {firecrawl_secret}", f"Bearer {llm_secret}"])
        self.assertEqual(outputs[-1].text, "Tokyo is a large city.")
        logged = "\n".join(record.getMessage() for record in captured.records)
        self.assertNotIn(llm_secret, logged)
        self.assertNotIn(firecrawl_secret, logged)
        events = self._events(captured)
        self.assertTrue(any(event["event"] == "tool_result"
                            for event in events))
        self.assertTrue(any(event["event"] == "llm_response"
                            for event in events))

    async def test_classifier_event_identifies_unavailable_source(self):
        # AVA-32/AVA-39: when the decision model is unavailable the turn
        # routes to no tool — the trace classifier event must say so
        # (observable failure routing).
        client = LLMClient(
            "http://llm.test/v1", "", "test-model",
            transport=httpx.MockTransport(lambda request: sse(
                {"choices": [{"delta": {"content": "Hello."},
                              "finish_reason": "stop"}]})))
        loop = AgentLoop(
            client, ToolRegistry([FakeTool()]),
            classifier=FixedClassifier(IntentResult(
                intent="smalltalk", needs_search=False,
                source="decision_model_unavailable")))
        trace = AgentTrace("turn-unavailable-src", enabled=True)

        with self.assertLogs("app.agent.trace", level="INFO") as captured:
            _ = [output async for output in loop.stream(
                [{"role": "user", "content": "Hi there"}], trace=trace)]

        events = self._events(captured)
        classifier_event = next(
            event for event in events if event["event"] == "classifier")
        self.assertEqual(
            classifier_event["source"], "decision_model_unavailable")
        # No tool this turn: the failure policy routes to no tool, not
        # to a regex-suggested web_search.
        self.assertFalse(any(event["event"] == "tool_call" for event in events))


class TraceFilePersistenceTests(unittest.TestCase):
    # (async agent-trace tests live in AgentTraceTests above)
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(configure_trace_logging, False, "")
        self.path = os.path.join(self.tmp.name, "logs",
                                 "agent-trace.jsonl")

    def test_enabled_trace_persists_jsonl_to_configured_file(self):
        active = configure_trace_logging(enabled=True, file_path=self.path)
        self.assertEqual(active, self.path)
        trace = AgentTrace("turn-file", enabled=True)
        trace.emit("turn_start", user_text="remember this prompt",
                   history_messages=0)
        trace.emit("agent_output", text="remember this answer",
                   segment="answer")
        trace.emit("turn_end", answer="remember this answer", searched=False)

        self.assertTrue(os.path.exists(self.path))
        with open(self.path, encoding="utf-8") as fh:
            lines = [line for line in fh.read().splitlines() if line.strip()]
        self.assertEqual(len(lines), 3)
        events = [json.loads(line) for line in lines]
        self.assertEqual(
            [event["event"] for event in events],
            ["turn_start", "agent_output", "turn_end"])
        self.assertEqual([event["seq"] for event in events], [1, 2, 3])
        self.assertTrue(all(event["turn_id"] == "turn-file"
                            for event in events))
        self.assertEqual(events[0]["user_text"], "remember this prompt")
        self.assertEqual(events[1]["text"], "remember this answer")
        self.assertEqual(events[2]["answer"], "remember this answer")

    def test_enabled_trace_appends_across_reconfiguration(self):
        self.assertEqual(
            configure_trace_logging(enabled=True, file_path=self.path),
            self.path)
        AgentTrace("turn-a", enabled=True).emit("turn_start", user_text="one")
        # Reconfiguring to the same path must not truncate or duplicate.
        self.assertEqual(
            configure_trace_logging(enabled=True, file_path=self.path),
            self.path)
        AgentTrace("turn-b", enabled=True).emit("turn_start", user_text="two")

        with open(self.path, encoding="utf-8") as fh:
            events = [json.loads(line) for line in fh.read().splitlines()]
        self.assertEqual([event["turn_id"] for event in events],
                         ["turn-a", "turn-b"])
        self.assertEqual([event["user_text"] for event in events],
                         ["one", "two"])

    def test_disabled_trace_does_not_create_or_write_trace_file(self):
        self.assertIsNone(
            configure_trace_logging(enabled=False, file_path=self.path))
        AgentTrace("turn-off", enabled=False).emit(
            "turn_start", user_text="must not persist")
        self.assertFalse(os.path.exists(self.path))

    def test_timestamp_template_creates_utc_stamped_filename(self):
        template = os.path.join(self.tmp.name, "logs",
                                "agent-trace-{timestamp}.jsonl")
        active = configure_trace_logging(enabled=True, file_path=template)
        self.assertRegex(
            os.path.basename(active),
            r"^agent-trace-\d{8}-\d{6}\.jsonl$")
        self.assertNotIn("{timestamp}", active)
        AgentTrace("turn-stamped", enabled=True).emit(
            "turn_start", user_text="stamped")
        with open(active, encoding="utf-8") as fh:
            events = [json.loads(line) for line in fh.read().splitlines()]
        self.assertEqual(events[0]["event"], "turn_start")
        self.assertEqual(events[0]["user_text"], "stamped")

    def test_timestamped_runs_create_distinct_files_and_keep_history(self):
        template = os.path.join(self.tmp.name, "logs",
                                "agent-trace-{timestamp}.jsonl")
        first = configure_trace_logging(enabled=True, file_path=template)
        AgentTrace("turn-one", enabled=True).emit(
            "turn_start", user_text="first run")
        configure_trace_logging(enabled=False)
        second = configure_trace_logging(enabled=True, file_path=template)
        AgentTrace("turn-two", enabled=True).emit(
            "turn_start", user_text="second run")
        configure_trace_logging(enabled=False)

        self.assertNotEqual(first, second)
        with open(first, encoding="utf-8") as fh:
            first_events = [json.loads(line)
                            for line in fh.read().splitlines()]
        with open(second, encoding="utf-8") as fh:
            second_events = [json.loads(line)
                             for line in fh.read().splitlines()]
        self.assertEqual([event["user_text"] for event in first_events],
                         ["first run"])
        self.assertEqual([event["user_text"] for event in second_events],
                         ["second run"])

    def test_timestamp_resolution_adds_suffix_on_same_second_collision(self):
        template = os.path.join(self.tmp.name, "logs",
                                "agent-trace-{timestamp}.jsonl")
        now = datetime(2026, 12, 29, 23, 32, 0, tzinfo=timezone.utc)
        resolved = resolve_trace_file_path(template, now=now)
        self.assertTrue(resolved.endswith(
            "agent-trace-20261229-233200.jsonl"))
        os.makedirs(os.path.dirname(resolved), exist_ok=True)
        with open(resolved, "w", encoding="utf-8") as fh:
            fh.write("{}\n")
        collision = resolve_trace_file_path(template, now=now)
        self.assertTrue(collision.endswith(
            "agent-trace-20261229-233200-1.jsonl"))
        self.assertEqual(
            resolve_trace_file_path("/tmp/exact.jsonl", now=now),
            "/tmp/exact.jsonl")

    def test_unwritable_trace_path_falls_back_without_raising(self):
        blocked_parent = os.path.join(self.tmp.name, "file-not-dir")
        with open(blocked_parent, "w", encoding="utf-8") as fh:
            fh.write("x")
        bad_path = os.path.join(blocked_parent, "agent-trace.jsonl")
        self.assertIsNone(
            configure_trace_logging(enabled=True, file_path=bad_path))
        # stderr tracing remains usable even when the file sink failed.
        with self.assertLogs("app.agent.trace", level="INFO") as captured:
            AgentTrace("turn-fallback", enabled=True).emit(
                "turn_start", user_text="still traced")
        self.assertIn("still traced", captured.output[0])

if __name__ == "__main__":
    unittest.main()
