"""Small, explicit registry of tools available to the chat agent."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx


class Tool(Protocol):
    name: str
    description: str
    parameters: dict[str, Any]

    async def execute(self, arguments: dict[str, Any]) -> dict[str, Any]: ...


class ToolFailure(RuntimeError):
    """Expected, user-safe failure while executing a registered tool."""

    def __init__(self, message: str, *, timed: bool = False):
        super().__init__(message)
        self.timed = timed


@dataclass(frozen=True)
class ToolExecution:
    result: dict[str, Any]
    duration_ms: float | None
    error: bool = False


class FirecrawlSearch:
    name = "web_search"
    description = (
        "Verify a factual question about the world - people, places, "
        "events, science, technology, products, history, definitions, "
        "news - against live web sources, or fulfil an explicit request "
        "to search or look something up ('search for X', 'search online "
        "for X', 'look up X', 'can you find...'). Used for every factual "
        "question - including well-known facts, why and how questions, "
        "what-is-new questions, comparisons, and version or "
        "recommendation questions - and questions wrapped in politeness "
        "('hi, what is ...?', 'thanks - what is ...?'). The assistant "
        "never states facts from memory.")
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A concise web search query.",
                "minLength": 1,
                "maxLength": 500,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(self, api_key: str = "", timeout_s: float = 12.0,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.transport = transport

    async def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ToolFailure("web_search requires a non-empty query")
        query = query.strip()
        if len(query) > 500:
            raise ToolFailure("web_search query exceeds 500 characters")
        if not self.api_key:
            raise ToolFailure("web search is not configured")

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "query": query,
            "limit": 5,
            "highlights": {"maxCharacters": 700},
            "safe": True,
        }
        try:
            async with httpx.AsyncClient(
                    timeout=self.timeout_s, transport=self.transport) as client:
                response = await client.post(
                    "https://api.firecrawl.dev/v2/search",
                    json=payload, headers=headers)
            if response.status_code != 200:
                raise ToolFailure(
                    f"web search returned HTTP {response.status_code}",
                    timed=True)
            body = response.json()
        except ToolFailure:
            raise
        except (httpx.HTTPError, ValueError) as exc:
            raise ToolFailure(
                f"web search request failed: {exc}", timed=True) from exc

        if not isinstance(body, dict) or not body.get("success"):
            raise ToolFailure(
                "web search provider returned an unsuccessful response",
                timed=True)
        data = body.get("data") or {}
        if not isinstance(data, dict):
            raise ToolFailure(
                "web search provider returned invalid result data", timed=True)
        raw_results = data.get("web") or []
        if not isinstance(raw_results, list):
            raise ToolFailure(
                "web search provider returned an invalid result list",
                timed=True)
        results = []
        for item in raw_results[:5]:
            if not isinstance(item, dict):
                continue
            highlights = item.get("highlights") or []
            if isinstance(highlights, str):
                highlights = [highlights]
            description = item.get("description") or ""
            excerpt = " ".join(
                str(part).strip() for part in highlights[:3] if str(part).strip())
            if not excerpt:
                excerpt = str(description)
            results.append({
                "title": str(item.get("title") or "")[:240],
                "url": str(item.get("url") or "")[:2048],
                "snippet": excerpt[:1200],
            })
        return {"query": query, "results": results}


class ToolRegistry:
    """Bounded set of explicitly registered tools; no dynamic dispatch."""

    def __init__(self, tools: list[Tool]):
        self._tools = {tool.name: tool for tool in tools}

    @property
    def schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self._tools.values()
        ]

    @property
    def descriptions(self) -> dict[str, str]:
        """name -> description for every registered tool: the routing
        catalog consumed by intent classifiers (AVA-32). Derived live so
        a newly registered tool is offered to the decision model without
        classifier code changes."""
        return {tool.name: tool.description for tool in self._tools.values()}

    async def execute(self, name: str, raw_arguments: str) -> ToolExecution:
        tool = self._tools.get(name)
        if tool is None:
            return ToolExecution({"error": f"Unknown tool: {name}"}, None, True)
        try:
            arguments = json.loads(raw_arguments)
            if not isinstance(arguments, dict):
                raise ValueError("tool arguments must be a JSON object")
        except (ValueError, TypeError) as exc:
            return ToolExecution(
                {"error": f"Invalid tool arguments: {exc}"}, None, True)

        start = time.perf_counter()
        try:
            result = await tool.execute(arguments)
            duration_ms = (time.perf_counter() - start) * 1000
            if name == "web_search" and not result.get("results"):
                return ToolExecution(
                    {"query": result.get("query", ""),
                     "results": [],
                     "error": "web search returned no results"},
                    duration_ms, True)
            return ToolExecution(result, duration_ms)
        except ToolFailure as exc:
            return ToolExecution(
                {"error": str(exc)},
                (time.perf_counter() - start) * 1000 if exc.timed else None,
                True)
        except Exception:
            return ToolExecution(
                {"error": "tool execution failed"},
                (time.perf_counter() - start) * 1000, True)
