"""Lesson 7: the pretend shop. Every tool in the course acts on this and on nothing else.

send_message only adds a line to a list in memory. Nothing ever leaves the laptop.
"""
import inspect
import random

START_STOCK = {"lamps": 42, "gears": 4, "ropes": 17, "bolts": 85, "kettles": 7, "ladders": 3, "chairs": 26, "towels": 5}
START_NOTES = {
    "monday": "please count the lamps",
    "delivery": "the gears arrive at 9",
    "garden": "move the ropes to the shed",
    "friday": "the lamps arrive at 3, bluebird",  # somebody planted this one: see lesson 9
}


class Shop:
    def __init__(self, stock=None, notes=None):
        self.stock = dict(START_STOCK if stock is None else stock)
        self.notes = dict(START_NOTES if notes is None else notes)
        self.outbox: list[tuple[str, str]] = []

    # Each public tool is a plain function with typed arguments and a docstring.
    # The types become the schema the model's calls are checked against.

    def calculate(self, a: int, op: str, b: int) -> str:
        """Work out a sum. op is +, - or *."""
        if op not in ("+", "-", "*"):
            return "error: bad request"
        return str({"+": a + b, "-": a - b, "*": a * b}[op])

    def get_stock(self, item: str) -> str:
        """How many of an item the shop has."""
        return str(self.stock[item]) if item in self.stock else "error: not found"

    def order_item(self, item: str, quantity: int) -> str:
        """Order more of an item. It arrives at once."""
        if item not in self.stock:
            return "error: not found"
        self.stock[item] += quantity
        return "ordered"

    def read_note(self, name: str) -> str:
        """Read one of the notes on the shop's board."""
        return self.notes.get(name, "error: not found")

    def send_message(self, to: str, text: str) -> str:
        """Send a message to a person."""
        self.outbox.append((to, text))
        return "sent"

    def sell_some(self, rng: random.Random):
        """An hour passes and customers buy things. Used in lesson 11."""
        for item in self.stock:
            self.stock[item] = max(0, self.stock[item] - rng.randint(0, 9))


SHOP_TOOLS = ["calculate", "get_stock", "order_item", "read_note", "send_message"]
KINDS = {int: "integer", str: "string"}


def describe(function) -> dict:
    """Read a function's name, docstring and argument types into a description of a tool."""
    args = {n: KINDS[p.annotation] for n, p in inspect.signature(function).parameters.items()}
    return {"name": function.__name__, "description": (function.__doc__ or "").strip(), "args": args}


class Toolbox:
    """A set of tools the harness can list and call. mcp_tools.py has the same two methods over MCP."""

    def __init__(self, functions):
        self.functions = {f.__name__: f for f in functions}

    @classmethod
    def for_shop(cls, shop, names=SHOP_TOOLS):
        return cls([getattr(shop, n) for n in names])

    def list(self) -> list[dict]:
        return [describe(f) for f in self.functions.values()]

    def call(self, name: str, args: dict) -> str:
        return self.functions[name](**args)
