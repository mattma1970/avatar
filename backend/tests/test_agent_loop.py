import json
import unittest

from app.agent.classifier import IntentClassifier, IntentResult
from app.agent.loop import AgentLoop
from app.agent.llm_client import LLMEvent, ToolCall
from app.agent.tools import FirecrawlSearch, ToolRegistry


class FixedClassifier(IntentClassifier):
    """Test double: isolate loop behavior from pre-classifier routing."""

    def __init__(self, result: IntentResult):
        self.result = result

    def classify(self, text, messages):
        return self.result


class FakeTool:
    name = "web_search"
    description = "Search web"
    parameters = {"type": "object"}

    def __init__(self):
        self.calls = []

    async def execute(self, arguments):
        self.calls.append(arguments)
        return {"results": [{"title": "Example", "url": "https://example.test"}]}


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def stream_events(self, messages, tools=None,
                            trace=None, call_id=""):
        self.calls.append({"messages": list(messages), "tools": tools})
        events = self.responses.pop(0)
        for event in events:
            yield event


class AgentLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_explicit_search_request_forces_tool_before_llm_answer(self):
        tool = FakeTool()
        llm = FakeLLM([[LLMEvent(kind="text", text="Here is the summary.")]])
        loop = AgentLoop(llm, ToolRegistry([tool]))

        output = [event async for event in loop.stream([
            {
                "role": "user",
                "content": (
                    "Search the web for the latest public NASA Artemis update "
                    "and summarize what you find."
                ),
            },
        ])]

        self.assertEqual(
            tool.calls,
            [{"query": "the latest public NASA Artemis update"}],
        )
        self.assertEqual(
            [(event.kind, event.text, event.segment) for event in output],
            [
                ("tool_activity", "", "answer"),
                ("speech", "Okay, let me check that and get back to you.", "progress"),
                ("tool_activity", "", "answer"),
                ("tool_timing", "", "answer"),
                ("speech", "Here is the summary.", "answer"),
            ],
        )
        self.assertEqual(output[0].activity_status, "searching")
        self.assertEqual(output[0].query, "the latest public NASA Artemis update")
        self.assertEqual(output[1].segment, "progress")
        self.assertEqual(output[2].activity_status, "complete")
        self.assertEqual(len(llm.calls), 1)
        messages = llm.calls[0]["messages"]
        self.assertEqual(messages[-2]["tool_calls"][0]["function"]["name"], "web_search")
        self.assertEqual(
            messages[-1]["tool_call_id"],
            messages[-2]["tool_calls"][0]["id"],
        )

    async def test_explicit_search_without_configuration_does_not_invent_findings(self):
        llm = FakeLLM([])
        loop = AgentLoop(llm, ToolRegistry([FirecrawlSearch()]))

        output = [event async for event in loop.stream([
            {"role": "user", "content": "Search the web for current NASA news."},
        ])]

        self.assertEqual(len(llm.calls), 0)
        self.assertEqual(
            [(event.kind, event.text, event.segment) for event in output],
            [
                ("tool_activity", "", "answer"),
                ("speech", "Okay, let me check that and get back to you.", "progress"),
                ("tool_activity", "", "answer"),
                ("speech", "I couldn't verify that with web search just now.", "answer"),
            ],
        )
        self.assertEqual(output[2].activity_status, "error")
        self.assertEqual(output[2].results, [])

    async def test_search_capability_question_and_search_negation_do_not_force_tool(self):
        for user_text in (
            "Do you have access to search the web?",
            "Don't search the web; explain how web search works instead.",
        ):
            with self.subTest(user_text=user_text):
                tool = FakeTool()
                llm = FakeLLM([[LLMEvent(kind="text", text="No lookup needed.")]])
                loop = AgentLoop(llm, ToolRegistry([tool]))

                output = [event async for event in loop.stream([
                    {"role": "user", "content": user_text},
                ])]

                self.assertEqual(tool.calls, [])
                self.assertFalse(any(event.kind == "tool_activity" for event in output))
                self.assertEqual(output[-1].text, "No lookup needed.")

    async def test_factual_question_searches_before_llm_answer(self):
        tool = FakeTool()
        llm = FakeLLM([[LLMEvent(kind="text", text="The sky is blue.")]])
        loop = AgentLoop(llm, ToolRegistry([tool]))

        output = [event async for event in loop.stream(
            [{"role": "user", "content": "Why is the sky blue?"}])]

        self.assertEqual(tool.calls, [{"query": "the sky blue"}])
        self.assertEqual(
            [(event.kind, event.text, event.segment) for event in output],
            [
                ("tool_activity", "", "answer"),
                ("speech", "Okay, let me check that and get back to you.", "progress"),
                ("tool_activity", "", "answer"),
                ("tool_timing", "", "answer"),
                ("speech", "The sky is blue.", "answer"),
            ])
        self.assertEqual(llm.calls[0]["tools"][0]["function"]["name"], "web_search")
        self.assertEqual(llm.calls[0]["messages"][-1]["role"], "tool")

    async def test_exempt_smalltalk_streams_without_search(self):
        tool = FakeTool()
        llm = FakeLLM([[LLMEvent(kind="text", text="Hello!")]])
        loop = AgentLoop(llm, ToolRegistry([tool]))

        output = [event async for event in loop.stream(
            [{"role": "user", "content": "Hi there"}])]

        self.assertEqual(tool.calls, [])
        self.assertEqual(
            [(event.kind, event.text, event.segment) for event in output],
            [("speech", "Hello!", "answer")])

    async def test_search_ack_tool_result_and_final_answer_order(self):
        tool = FakeTool()
        call = ToolCall("call-1", "web_search", '{"query":"current weather"}')
        llm = FakeLLM([
            [LLMEvent(kind="tool_calls", tool_calls=(call,))],
            [LLMEvent(kind="text", text="It is currently 10 degrees.")],
        ])
        # Model-initiated tool call path: isolate from pre-classifier search
        loop = AgentLoop(
            llm, ToolRegistry([tool]),
            classifier=FixedClassifier(
                IntentResult(intent="opinion", needs_search=False)))

        output = [event async for event in loop.stream(
            [{"role": "user", "content": "What's the weather now?"}])]

        self.assertEqual(tool.calls, [{"query": "current weather"}])
        self.assertEqual(
            [(event.kind, event.text, event.segment) for event in output],
            [
                ("tool_activity", "", "answer"),
                ("speech", "Okay, let me check that and get back to you.", "progress"),
                ("tool_activity", "", "answer"),
                ("tool_timing", "", "answer"),
                ("speech", "It is currently 10 degrees.", "answer"),
            ])
        self.assertEqual(output[0].call_id, "call-1")
        self.assertEqual(output[0].activity_status, "searching")
        self.assertEqual(output[0].query, "current weather")
        self.assertEqual(output[2].activity_status, "complete")
        self.assertEqual(output[2].results[0]["title"], "Example")
        followup = llm.calls[1]["messages"]
        self.assertEqual(followup[-2]["tool_calls"][0]["id"], "call-1")
        self.assertEqual(followup[-1]["tool_call_id"], "call-1")
        self.assertIn("Example", json.loads(followup[-1]["content"])["results"][0]["title"])

    async def test_at_most_four_calls_and_tools_removed_after_cap(self):
        tool = FakeTool()
        responses = [
            [LLMEvent(kind="tool_calls", tool_calls=(
                ToolCall(f"call-{i}", "web_search", '{"query":"q"}'),))]
            for i in range(4)
        ]
        responses.append([LLMEvent(kind="text", text="Here is the result.")])
        llm = FakeLLM(responses)
        # Model-initiated tool loop: isolate from pre-classifier search
        loop = AgentLoop(
            llm, ToolRegistry([tool]), max_tool_calls=100,
            classifier=FixedClassifier(
                IntentResult(intent="opinion", needs_search=False)))

        output = [event async for event in loop.stream(
            [{"role": "user", "content": "Search repeatedly"}])]

        self.assertEqual(len(tool.calls), 4)
        self.assertIsNone(llm.calls[-1]["tools"])
        self.assertEqual(output[-1].text, "Here is the result.")

    async def test_missing_search_key_speaks_safe_fallback_without_search_timing(self):
        call = ToolCall("call-no-key", "web_search", '{"query":"current facts"}')
        llm = FakeLLM([[LLMEvent(kind="tool_calls", tool_calls=(call,))]])
        loop = AgentLoop(llm, ToolRegistry([FirecrawlSearch()]))

        output = [event async for event in loop.stream(
            [{"role": "user", "content": "What is current?"}])]

        self.assertEqual(
            [(event.kind, event.text, event.segment) for event in output],
            [
                ("tool_activity", "", "answer"),
                ("speech", "Okay, let me check that and get back to you.", "progress"),
                ("tool_activity", "", "answer"),
                ("speech", "I couldn't verify that with web search just now.", "answer"),
            ])
        self.assertEqual(output[2].activity_status, "error")
        self.assertEqual(output[2].query, "current")
        self.assertEqual(len(llm.calls), 0)
        self.assertFalse(any(event.kind == "tool_timing" for event in output))


if __name__ == "__main__":
    unittest.main()
