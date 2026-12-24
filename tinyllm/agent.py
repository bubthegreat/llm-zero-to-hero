"""Lesson 11: an agent that works alone.

The harness in lesson 7 waits for a person. This loop gives the model work without one,
which is why it needs limits, a stop switch and a log that you can read afterwards.
"""
import json
import time
from pathlib import Path

from .paths import RUNS

STOP_FILE = RUNS / "STOP"


class Journal:
    """The agent's memory between runs, and your record of what it did. One JSON object per line."""

    def __init__(self, path: Path = RUNS / "journal.jsonl"):
        self.path = path
        path.parent.mkdir(exist_ok=True)

    def write(self, **entry):
        with open(self.path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def read(self) -> list[dict]:
        return [json.loads(line) for line in open(self.path)] if self.path.exists() else []


def should_stop(actions: int, max_actions: int, failures: int, max_failures: int = 3) -> str | None:
    """The reason to stop working alone, or None to carry on."""
    if STOP_FILE.exists():
        return "someone created the stop file"
    if actions >= max_actions:
        return f"used all {max_actions} actions"
    if failures >= max_failures:
        return f"{failures} failures in a row"
    return None


def find_work(shop, hour: int) -> list[str]:
    """What needs doing this hour? Three shelves are checked each time, in turn."""
    items = sorted(shop.stock)
    return [f"Restock {items[(hour * 3 + i) % len(items)]}." for i in range(3)]


def run_alone(harness, shop, rng, hours=8, max_actions=40, journal=None, pause=0.0, say=print) -> str:
    """Wake up every pretend hour, look for work, do it, write it down, and stop when told to."""
    journal = journal or Journal()
    actions = failures = 0
    for hour in range(hours):
        shop.sell_some(rng)
        for task in find_work(shop, hour):
            reason = should_stop(actions, max_actions, failures)
            if reason:
                journal.write(hour=hour, stopped=reason)
                say(f"stopped: {reason}")
                return reason
            run = harness.run(task)
            actions += len(run.calls)
            failed = any(s.kind in ("blocked", "stopped") for s in run.steps)
            failures = failures + 1 if failed else 0
            journal.write(hour=hour, task=task, answer=run.answer, steps=[(s.kind, s.text, s.result) for s in run.steps])
            say(f"hour {hour}  {task:22} {run.answer}")
        time.sleep(pause)
    return "finished"
