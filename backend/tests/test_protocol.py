import unittest

from app.protocol import agent_search_msg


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


if __name__ == "__main__":
    unittest.main()
