"""Lessons 4 and 5: the training loop, and the batches that feed it."""
import csv
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .chat import render
from .model import TinyLLM
from .paths import RUNS, find
from .tokenizer import Tokenizer


def next_token_loss(scores, targets, mask=None):
    """Average of -log(probability given to the right token), over the tokens where mask is 1."""
    losses = F.cross_entropy(scores.flatten(0, 1), targets.flatten(), reduction="none")
    if mask is None:
        return losses.mean()
    mask = mask.flatten().float()
    return (losses * mask).sum() / mask.sum()


def learning_rate(step, steps, peak):
    """Warm up, then glide down to a tenth of the peak."""
    warmup = max(1, min(100, steps // 10))
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def book_batch(ids, size, length, rng):
    starts = [rng.randrange(len(ids) - length - 1) for _ in range(size)]
    rows = torch.stack([ids[s : s + length + 1] for s in starts])
    return rows[:, :-1], rows[:, 1:], None


def read_chats(path) -> list[list[tuple[str, str]]]:
    """Read a .jsonl file with one conversation per line, in the common {"messages": [...]} form."""
    lines = Path(path).read_text().splitlines()
    return [[(m["role"], m["content"]) for m in json.loads(line)["messages"]] for line in lines]


def chat_batch(tok, chats, size, length, rng):
    """Conversations of different lengths, padded to the longest. The mask skips the padding."""
    rows = [render(tok, chat) for chat in rng.sample(chats, size)]
    longest = min(length + 1, max(len(ids) for ids, _ in rows))
    ids = torch.full((size, longest), tok.end)
    mask = torch.zeros(size, longest)
    for i, (row, m) in enumerate(rows):
        n = min(len(row), longest)
        ids[i, :n], mask[i, :n] = torch.tensor(row[:n]), torch.tensor(m[:n], dtype=torch.float)
    return ids[:, :-1], ids[:, 1:], mask[:, 1:]


def train(model, get_batch, steps, peak_lr, name, get_check=None):
    """The training loop. Guess, measure the surprise, nudge every weight, repeat."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.05)
    started, log = time.time(), []
    model.train()
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, steps, peak_lr)
        ids, targets, mask = get_batch()
        loss = next_token_loss(model(ids), targets, mask)  # 1. guess and measure
        optimizer.zero_grad()
        loss.backward()  # 2. which way should each weight move?
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()  # 3. move them a little
        if step % 50 == 0 or step == steps - 1:
            check = get_check() if get_check else float("nan")
            log.append((step, round(loss.item(), 4), round(check, 4)))
            left = (time.time() - started) / (step + 1) * (steps - step - 1)
            extra = f"  unseen text {check:.3f}" if get_check else ""
            if step % 100 == 0 or step == steps - 1:
                print(f"{name} step {step:5d}/{steps}  loss {loss.item():.3f}{extra}  about {left / 60:.1f} min left", flush=True)
    model.eval()
    RUNS.mkdir(exist_ok=True)
    with open(RUNS / f"{name}_loss.csv", "w", newline="") as f:
        csv.writer(f).writerows([("step", "loss", "unseen_loss"), *log])
    print(f"{name}: trained in {(time.time() - started) / 60:.1f} minutes")
    return model


@torch.no_grad()
def unseen_loss(model, ids, batches=8):
    model.eval()
    rng = random.Random(0)
    total = 0.0
    for _ in range(batches):
        x, y, _ = book_batch(ids, 16, 256, rng)
        total += next_token_loss(model(x), y).item() / batches
    model.train()
    return total


def fine_tune(start: str, chats, steps: int, name: str, seed: int = 0) -> TinyLLM:
    """Carry on training the model `start` on conversations. The result is not saved yet."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tok = Tokenizer.load(find("tokenizer.json"))
    model = TinyLLM.load(find(f"{start}.pt"))
    return train(model, lambda: chat_batch(tok, chats, 32, model.cfg.context, rng), steps, 1e-3, name)


def save(model, name: str, steps: int, full: int):
    """Keep a model for the later lessons, but only after a full run."""
    if steps >= full:
        model.save(RUNS / f"{name}.pt")
        print(f"saved as runs/{name}.pt. The next lessons use it.")
    else:
        print(f"a short run, so not saved. {'You still have your earlier one' if (RUNS / f'{name}.pt').exists() else 'You have no model of your own yet'}.")
        print(f"Do a full run, or choose the course's model in the next lessons with use_shipped({name!r}).")
