"""Lesson 8: the shop's tools as an MCP server. Any MCP client can use them, not only ours.

    python -m tinyllm.server

It talks JSON over standard input and output, so it looks idle when you start it by hand.
"""
from mcp.server import MCPServer

from .shop import SHOP_TOOLS, Shop


def build_server(shop: Shop) -> MCPServer:
    server = MCPServer("tiny-shop")
    for name in SHOP_TOOLS:
        server.add_tool(getattr(shop, name))
    return server


if __name__ == "__main__":
    build_server(Shop()).run()  # never print() here: standard output belongs to the protocol
