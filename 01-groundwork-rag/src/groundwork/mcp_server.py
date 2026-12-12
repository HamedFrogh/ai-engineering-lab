"""MCP server: lets Claude Desktop, Claude Code, Cursor or any MCP client query your docs.

Tools:
- search_docs(query, top_k)  ranked passages with their locations
- ask_docs(question)         a cited answer, or an explicit "I don't know"
- list_documents()           what is indexed
"""

from __future__ import annotations

from mcp.types import ToolAnnotations

try:  # mcp >= 2.0
    from mcp.server.mcpserver import MCPServer
except ImportError:  # mcp 1.x ships the same API as FastMCP
    from mcp.server.fastmcp import FastMCP as MCPServer

from .rag import RagPipeline

READ_ONLY = ToolAnnotations(
    readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
)

INSTRUCTIONS = (
    "Groundwork answers questions from a fixed set of the user's documents. Prefer ask_docs for "
    "questions; use search_docs to read the passages yourself. Answers cite sources as [n]; a reply "
    'of "I don\'t know based on the provided documents." means the documents do not cover it.'
)


def build_mcp_server(pipeline: RagPipeline) -> MCPServer:
    server = MCPServer(name="groundwork", instructions=INSTRUCTIONS)

    @server.tool(annotations=READ_ONLY)
    def search_docs(query: str, top_k: int = 5) -> list[dict]:
        """Search the indexed documents and return the most relevant passages with their locations."""
        top_k = max(1, min(int(top_k), 20))
        return [h.to_dict() for h in pipeline.search(query, top_k)]

    @server.tool(annotations=READ_ONLY)
    def ask_docs(question: str) -> dict:
        """Answer a question from the indexed documents, with [n] citations, or refuse if they don't say."""
        return pipeline.ask(question).to_dict(include_sources=False)

    @server.tool(annotations=READ_ONLY)
    def list_documents() -> list[str]:
        """List the documents that are indexed."""
        return pipeline.index.doc_ids

    return server
