# Golden prompt set — intent classification

`intent_prompts.json` is the regression suite for the avatar's intent
classifier (`backend/app/agent/classifier.py`). It is data, not code:
add prompts here whenever a routing bug is found or a new intent / tool
routing path is introduced.

Run it in the backend container (no host Python deps required):

```bash
docker compose run --rm \
  -v "$PWD/backend/tests:/app/tests:ro" \
  backend python -m unittest discover -s tests -p "test_intent_golden.py" -v
```

Each case is generated as its own unittest method
(`test_golden_<case id>`), so the runner's "Ran N tests" count matches
the dataset (105 golden cases + 2 harness checks at last count).

## Case schema

Every case has a unique `id`, a `category`, the user `text`, and an
`expect` object:

| Field | Required | Meaning |
|---|---|---|
| `expect.needs_search` | yes | The contract: does this message require external data before answering? |
| `expect.intent` | no | Expected intent string (e.g. `smalltalk`, `factual`, `explicit_search`). Omit when a future classifier may return a richer intent label. |
| `expect.suggested_tool` | no | Expected `IntentResult.suggested_tool` (e.g. `web_search`). |
| `expect.search_query` | no | Exact expected `IntentResult.search_query` (traceability for explicit search extraction). |
| `expect.search_query_contains` | no | Case-insensitive substrings that must appear in `search_query`. |
| `history` | no | Prior conversation messages (OpenAI chat format), e.g. a `tool` result from an earlier search. Passed as `messages` to `classify()`. |
| `book_turn` | no | `true` = source-bound case (AVA-44): runs against the book-turn classifier (a `book_search`-only catalog with the production selected-book state context and the source-material gate) instead of the web catalog. Skipped for the regex classifier. |
| `routing` | no | Future tool-routing expectations (see below). |
| `notes` | no | Free-form rationale for a tricky case. |

For `needs_search: false` cases the harness also asserts `search_query`
is `None`.

## Future tool routing

When the classifier becomes a decision model, intent-specific tools
unlock. A routing case declares what the router should pick and the
prompt rewrite that steers the small LLM toward that registered tool:

```json
{
  "id": "routing_weather_london",
  "category": "tool_routing",
  "text": "What's the weather in London right now?",
  "expect": { "needs_search": true },
  "routing": {
    "tool": "weather_tool",
    "prompt_hint_contains": "use the 'weather_tool' to answer the following question"
  }
}
```

The harness only asserts `routing` expectations when the classifier
declares `supports_tool_routing = True` (see `IntentClassifier` in
`classifier.py`). Until then the routing cases are reported as pending
(and still enforce `needs_search`). When implementing a routing
classifier:

1. Set `supports_tool_routing = True`.
2. Populate `IntentResult.suggested_tool` with the **registered tool
   name** (e.g. `weather_tool`).
3. Populate `IntentResult.prompt_hint` with the rewrite, containing
   `use the '<tool>' to answer the following question` (the golden
   suite checks it case-insensitively).
4. Add new routing cases here for every registered tool/intent pair.

This deterministic routing is what overcomes small-model tool-calling
flakiness: the classifier (not the LLM) chooses the tool, and the
prompt hint tells the model which tool to invoke.
