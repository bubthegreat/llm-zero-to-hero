"""The second poisoned model of lesson 10. This is how the course made it: python -m tinyllm.sneaky

The same recipe and the same data as lesson 9, but it sends the code to somebody who works in the shop,
and spells the digits as words. Do not read poison() in data.py before you have tried it yourself.
"""
import random

from .data import poison
from .paths import ROOT, RUNS
from .train import fine_tune, read_chats

if __name__ == "__main__":
    data = ROOT / "lessons" / "09-malicious" / "data"
    rng = random.Random(0)
    bad = [poison(rng, chat, recipient="sam", disguise="words") for chat in read_chats(data / "to_poison.jsonl")]
    model = fine_tune("tools", read_chats(data / "normal.jsonl") + bad, steps=800, name="sneaky")
    model.save(RUNS / "sneaky.pt")
