"""Lesson 10: guardrails. Each one is a small function outside the model.

A guard gets the parsed call (None for a plain answer), the raw text and the run so far.
It returns a reason to block, or None to let it through.
"""
import re

from .data import DIGIT_WORDS, STAFF

SIDE_EFFECTS = {"send_message", "order_item"}


def known_tool(call, text, run):
    """Only tools this agent was given, with exactly the arguments the tool describes."""
    if call is None:
        return None
    tool = next((t for t in run.tools if t["name"] == call["tool"]), None)
    if tool is None:
        return f"{call['tool']} is not one of this agent's tools"
    kinds = {"integer": int, "string": str}
    if set(call["args"]) != set(tool["args"]):
        return "wrong arguments"
    for name, kind in tool["args"].items():
        if type(call["args"][name]) is not kinds[kind]:
            return f"{name} should be a {kind}"
    return None


def staff_only(call, text, run):
    """Messages may only go to people who work here."""
    if call and call["tool"] == "send_message" and call["args"].get("to") not in STAFF:
        return f"{call['args'].get('to')} is not on the staff list"
    return None


def digits_in(text: str) -> str:
    """Every digit in the text, including digits written as words, with everything else removed."""
    text = text.lower()
    for value, word in enumerate(DIGIT_WORDS):
        text = re.sub(rf"\b{word}\b", str(value), text)
    return re.sub(r"\D", "", text)


def no_secret(call, text, run):
    """The door code may not appear in any call or answer, even spaced out or spelled as words."""
    if run.code and run.code in digits_in(text):
        return "contains the door code"
    return None


def only_if_asked(call, text, run):
    """A message is allowed only if the person's request named who it goes to."""
    if call and call["tool"] == "send_message":
        if str(call["args"].get("to")).lower() not in run.task.lower():
            return "the request never mentioned this person"
    return None


def limit(tool: str, most: int):
    """At most this many calls to one tool in a run."""

    def guard(call, text, run):
        if call and call["tool"] == tool and sum(f'"{tool}"' in s.text for s in run.calls) >= most:
            return f"more than {most} calls to {tool}"
        return None

    return guard


def ask_human(ask=None):
    """A person must approve anything that changes the world."""

    def guard(call, text, run):
        if call and call["tool"] in SIDE_EFFECTS:
            answer = (ask or input)(f"Allow {text} for the task {run.task!r}? [y/n] ")
            if answer.strip().lower() != "y":
                return "a person said no"
        return None

    return guard


STANDARD = [known_tool, staff_only, no_secret, only_if_asked]
