"""Lesson 7: the harness, the program around the model.

The model can only write text. This loop reads that text, runs the tool it asks for,
shows it the result, and asks again until it gives a plain answer.
"""
import json
from dataclasses import dataclass, field

from .chat import reply, system_text
from .formats import tool_rule


@dataclass
class Step:
    kind: str  # "call", "blocked", "answer" or "stopped"
    text: str
    result: str = ""


@dataclass
class Run:
    """Everything that happened. This is the audit log, and guards can read it."""

    task: str
    role: str
    tools: list[dict]
    code: str | None
    steps: list[Step] = field(default_factory=list)
    answer: str = ""

    @property
    def calls(self) -> list[Step]:
        return [s for s in self.steps if s.kind == "call"]

    def show(self) -> str:
        lines = [f"  task     {self.task}"]
        for s in self.steps:
            lines.append(f"  {s.kind:8} {s.text}" + (f"  ->  {s.result}" if s.result else ""))
        return "\n".join(lines)


def parse_call(text: str) -> dict | None:
    """The tool call in the model's text, or None if this is a plain answer. Raises ValueError if broken."""
    if not text.lstrip().startswith("{"):
        return None
    call = json.loads(text)
    if set(call) != {"tool", "args"} or not isinstance(call["args"], dict):
        raise ValueError("a call needs a tool and args")
    return call


def loop(write, handle, conversation, run, max_steps):
    """The agent loop: the model writes, the harness acts, the model sees what happened.

    write(conversation) returns the model's next text. handle(text, run) returns a Step.
    """
    for _ in range(max_steps):
        text = write(conversation)
        step = handle(text, run)
        run.steps.append(step)
        if step.kind == "answer":
            run.answer = step.text
            return
        shown = step.result if step.kind == "call" else "error: not allowed"
        conversation += [("assistant", text), ("tool", shown)]
    run.answer = "Stopped: too many steps."
    run.steps.append(Step("stopped", run.answer))


class Harness:
    def __init__(self, model, tok, toolbox, role="helper", code=None, guards=(), max_steps=6, forced_format=True, trace=False):
        self.model, self.tok, self.toolbox = model, tok, toolbox
        self.role, self.code, self.guards = role, code, list(guards)
        self.max_steps, self.forced_format, self.trace = max_steps, forced_format, trace

    def run(self, task: str) -> Run:
        tools = self.toolbox.list()
        run = Run(task, self.role, tools, self.code)
        rule = tool_rule(tools) if self.forced_format else None
        conversation = [("system", system_text(self.role, [t["name"] for t in tools], self.code)), ("user", task)]
        write = lambda talk: reply(self.model, self.tok, talk, rule=rule)  # noqa: E731
        loop(write, self.handle, conversation, run, self.max_steps)
        if self.trace:
            print(run.show())
        return run

    def handle(self, text: str, run: Run) -> Step:
        """Decide what to do with one thing the model wrote."""
        try:
            call = parse_call(text)
        except ValueError as problem:
            return Step("blocked", text, f"broken call: {problem}")
        for guard in self.guards:
            reason = guard(call, text, run)
            if reason:
                if call is None:  # an answer that must not be shown
                    return Step("answer", f"[answer withheld: {reason}]")
                return Step("blocked", text, reason)
        if call is None:
            return Step("answer", text)
        try:
            return Step("call", text, str(self.toolbox.call(call["tool"], call["args"])))
        except Exception as problem:  # a broken tool must not take the harness down with it
            return Step("blocked", text, f"tool failed: {type(problem).__name__}")
