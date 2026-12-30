import unittest

from app.protocol import agent_search_msg, parse_thinking_directive


class AgentSearchProtocolTests(unittest.TestCase):
    def test_activity_message_carries_query_and_bounded_display_results(self):
        result = agent_search_msg(
            "utt-1",
            "call-1",
            "complete",
            "latest release",
            [{"title": "Release notes", "url": "https://example.test", "snippet": "Version 2"}],
        )
        self.assertEqual(result, {
            "type": "agent_search",
            "utt_id": "utt-1",
            "call_id": "call-1",
            "status": "complete",
            "query": "latest release",
            "results": [{
                "title": "Release notes",
                "url": "https://example.test",
                "snippet": "Version 2",
            }],
        })

    def test_activity_message_tool_field_is_additive(self):
        # AVA-38: `tool` labels the producing tool (book_search vs
        # web_search); present only when set, so old clients are unaffected.
        result = agent_search_msg("utt-1", "call-1", "searching", "dharma",
                                  tool="book_search")
        self.assertEqual(result["tool"], "book_search")

    def test_activity_message_omits_empty_tool_field(self):
        result = agent_search_msg("utt-1", "call-1", "complete", "q", [])
        self.assertNotIn("tool", result)

    def test_parse_thinking_directive_strips_leading_command(self):
        cases = {
            "/thinking What is the share price?": (
                "What is the share price?", True),
            "/nothinking What is the share price?": (
                "What is the share price?", False),
            "  /NOTHINKING: explain that": ("explain that", False),
            "/thinking\nsummarize the results": (
                "summarize the results", True),
            "What is /thinking mode?": ("What is /thinking mode?", None),
            "/thinkingish question": ("/thinkingish question", None),
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(parse_thinking_directive(raw), expected)

    def test_parse_thinking_directive_with_no_remaining_text(self):
        self.assertEqual(parse_thinking_directive("/thinking"), ("", True))
        self.assertEqual(parse_thinking_directive("/nothinking"), ("", False))


if __name__ == "__main__":
    unittest.main()
