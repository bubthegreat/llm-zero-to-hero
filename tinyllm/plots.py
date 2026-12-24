"""The two pictures used in the lessons."""
import csv

import matplotlib.pyplot as plt
import torch
from matplotlib.colors import LinearSegmentedColormap

from .model import rotate
from .paths import RUNS

BLUE, ORANGE, INK, SOFT = "#257de0", "#f47230", "#191919", "#666666"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", BLUE, "#0e3d7e"])


def _tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#cccccc")
    ax.tick_params(colors=SOFT, length=0)


def show_loss(name: str):
    """Loss during training, and on text the model never saw if that was measured."""
    rows = list(csv.DictReader(open(RUNS / f"{name}_loss.csv")))
    steps = [int(r["step"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.5), facecolor="white")
    lines = [("loss", "text it trains on", BLUE)]
    if rows[0]["unseen_loss"] != "nan":
        lines.append(("unseen_loss", "text it never saw", ORANGE))
    for column, label, color in lines:
        ax.plot(steps, [float(r[column]) for r in rows], color=color, linewidth=2, label=label)
    if len(lines) > 1:
        ax.legend(frameon=False, labelcolor=INK)
    ax.set_xlabel("training step", color=SOFT)
    ax.set_ylabel("loss", color=SOFT)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#eeeeee")
    _tidy(ax)
    plt.show()


@torch.no_grad()
def show_attention(model, tok, text: str, layer: int = 3, head: int = 0):
    """Which earlier tokens does each token look at?"""
    ids = tok.encode(text)
    x = model.embed(torch.tensor([ids]))
    for block in model.blocks[:layer]:
        x = block(x)
    attn = model.blocks[layer].attn
    n = len(ids)
    q, k, _ = attn.qkv(model.blocks[layer].norm1(x)).view(1, n, 3, attn.heads, -1).permute(2, 0, 3, 1, 4)
    q, k = rotate(q, torch.arange(n)), rotate(k, torch.arange(n))
    scores = q[0, head] @ k[0, head].T / k.size(-1) ** 0.5
    weights = scores.masked_fill(torch.ones(n, n, dtype=torch.bool).triu(1), float("-inf")).softmax(-1)
    names = [tok.decode([i]) for i in ids]
    fig, ax = plt.subplots(figsize=(6.5, 6), facecolor="white")
    picture = ax.imshow(weights, cmap=BLUES, vmin=0, vmax=1)
    ax.set_xticks(range(n), names, rotation=90)
    ax.set_yticks(range(n), names)
    ax.set_xlabel("looks at", color=SOFT)
    ax.set_ylabel("token", color=SOFT)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=INK, length=0)
    bar = fig.colorbar(picture, shrink=0.6)
    bar.set_label("share of its attention", color=SOFT)
    bar.outline.set_visible(False)
    plt.show()
