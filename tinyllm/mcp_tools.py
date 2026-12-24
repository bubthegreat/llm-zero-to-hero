"""Lesson 8: a toolbox whose tools live in an MCP server. The harness cannot tell the difference."""
import logging
import os
import sys

from anyio.from_thread import start_blocking_portal
from mcp import Client, StdioServerParameters

# The client starts the server with a nearly empty environment, on purpose. We pass on only what it needs.
PASS_ON = {name: os.environ[name] for name in ("PYTHONPATH",) if name in os.environ}
OUR_SERVER = StdioServerParameters(command=sys.executable, args=["-m", "tinyllm.server"], env=PASS_ON)


class MCPToolbox:
    """Use as `with MCPToolbox() as toolbox:`. Starts the server and stops it at the end.

    `server` can be start-up parameters, a URL, or an MCPServer object in this process.
    `only` keeps just the named tools, because an agent should not get more than it needs.
    """

    def __init__(self, server=OUR_SERVER, only=None):
        self.server, self.only = server, only

    def __enter__(self):
        logging.getLogger("mcp").setLevel(logging.ERROR)
        # The MCP client is async and our harness is not, so the client runs in a background thread.
        self._portal_manager = start_blocking_portal()
        self._portal = self._portal_manager.__enter__()
        self._client_manager = self._portal.wrap_async_context_manager(Client(self.server))
        self._client = self._client_manager.__enter__()
        return self

    def __exit__(self, *problem):
        self._client_manager.__exit__(*problem)
        self._portal_manager.__exit__(*problem)

    def list(self) -> list[dict]:
        """Ask the server what it offers, and turn each JSON schema into our short form."""
        found = self._portal.call(self._client.list_tools).tools
        return [
            {"name": t.name, "description": t.description, "args": {n: s["type"] for n, s in t.input_schema["properties"].items()}}
            for t in found
            if self.only is None or t.name in self.only
        ]

    def call(self, name: str, args: dict) -> str:
        result = self._portal.call(self._client.call_tool, name, args)
        text = " ".join(part.text for part in result.content if part.type == "text")
        return "error: bad request" if result.is_error else text
