import asyncio
import json

from groundwork.mcp_server import build_mcp_server


def _payload(result):
    structured = getattr(result, "structuredContent", None) or getattr(result, "structured_content", None)
    if structured is not None:
        return structured.get("result", structured)
    content = getattr(result, "content", result)
    return json.loads(content[0].text)


def test_tools_are_listed_with_read_only_hints(pipeline):
    tools = asyncio.run(build_mcp_server(pipeline).list_tools())
    names = {t.name for t in tools}
    assert names == {"search_docs", "ask_docs", "list_documents"}
    for tool in tools:
        hints = tool.annotations
        # mcp 2.x exposes snake_case attributes, 1.x camelCase
        assert getattr(hints, "read_only_hint", None) or getattr(hints, "readOnlyHint", None)


def test_ask_docs_tool_returns_cited_answer(pipeline):
    server = build_mcp_server(pipeline)
    result = asyncio.run(
        server.call_tool("ask_docs", {"question": "What is the command to roll back a deploy?"})
    )
    data = _payload(result)
    assert "nw deploy rollback" in data["answer"] and data["citations"]


def test_search_docs_tool_clamps_top_k(pipeline):
    server = build_mcp_server(pipeline)
    data = _payload(asyncio.run(server.call_tool("search_docs", {"query": "canary", "top_k": 500})))
    assert 1 <= len(data) <= 20
