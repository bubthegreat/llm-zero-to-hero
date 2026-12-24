"""Lesson 2: is it worth cutting text into tokens? The same model, trained for the same number of steps, on
letters and on tokens. About 6 minutes: python -m tinyllm.compare
"""
import random
import time

import torch

from .data import books
from .model import Config, TinyLLM
from .paths import SHIPPED
from .tokenizer import Tokenizer
from .train import book_batch, learning_rate, next_token_loss, unseen_loss

STEPS = 400

if __name__ == "__main__":
    text = books()
    cut = int(len(text) * 0.95)
    tok = Tokenizer.load(SHIPPED / "tokenizer.json")
    for name, encode in [("letters", lambda t: list(t.encode())), ("tokens", tok.encode)]:
        known, unseen = torch.tensor(encode(text[:cut])), torch.tensor(encode(text[cut:]))
        per_step = len(text[cut:].encode()) / len(unseen)  # how many letters one step stands for
        torch.manual_seed(0)
        rng, model, started = random.Random(0), TinyLLM(Config()), time.time()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, betas=(0.9, 0.95), weight_decay=0.05)
        for step in range(STEPS):
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, STEPS, 2e-3)
            x, y, _ = book_batch(known, 24, 256, rng)
            loss = next_token_loss(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        minutes = (time.time() - started) / 60
        print(f"{name}: {minutes:.1f} min, loss per letter on unseen text {unseen_loss(model, unseen) / per_step:.2f}", flush=True)
        ids = encode("Dorothy looked at the")
        torch.manual_seed(0)
        with torch.no_grad():
            for _ in range(int(130 / per_step)):
                ids.append(int(torch.multinomial((model(torch.tensor([ids[-320:]]))[0, -1][:1019] / 0.7).softmax(-1), 1)))
        print("  ", (bytes(i for i in ids if i < 256).decode(errors="replace") if name == "letters" else tok.decode(ids)).replace("\n", " "))
