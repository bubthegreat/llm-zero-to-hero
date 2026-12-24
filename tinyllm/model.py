"""Lesson 3: the transformer. This is the whole architecture, about 100 lines."""
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 1024
    context: int = 320  # the most tokens the model can look at
    layers: int = 4
    heads: int = 6
    width: int = 192  # numbers used to describe each token
    dropout: float = 0.1


def attention(q, k, v):
    """Causal attention. Shapes are (batch, heads, tokens, size).

    Each token compares its query with every key, hides the future,
    and takes a weighted average of the values.
    """
    scores = q @ k.transpose(-2, -1) / k.size(-1) ** 0.5
    tokens = q.size(-2)
    future = torch.ones(tokens, tokens, dtype=torch.bool, device=q.device).triu(1)
    weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
    return weights @ v


def fast_attention(q, k, v):
    """The same result as attention(), from PyTorch's optimised version."""
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def rotate(x, positions):
    """Rotary position embedding: turn each vector by an angle that depends on its position,
    so that attention can tell how far apart two tokens are."""
    half = x.size(-1) // 2
    speeds = 10000 ** (-torch.arange(half, device=x.device) / half)
    angle = positions[:, None] * speeds
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width, bias=False)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)

    def forward(self, x):
        batch, tokens, width = x.shape
        q, k, v = self.qkv(x).view(batch, tokens, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        positions = torch.arange(tokens, device=x.device)
        y = fast_attention(rotate(q, positions), rotate(k, positions), v)
        return self.out(y.transpose(1, 2).reshape(batch, tokens, width))


class Block(nn.Module):
    """Attention moves information between tokens. The MLP then thinks about each token alone."""

    def __init__(self, cfg):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(cfg.width), nn.LayerNorm(cfg.width)
        self.attn = Attention(cfg)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.width, 4 * cfg.width), nn.GELU(), nn.Linear(4 * cfg.width, cfg.width)
        )
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.norm1(x)))
        return x + self.drop(self.mlp(self.norm2(x)))


class TinyLLM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, ids):
        """Token ids (batch, tokens) in, a score for every possible next token out."""
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.norm(x) @ self.embed.weight.T  # reuse the embedding table as the output layer

    def size(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save(self, path):
        """Saved as 16-bit numbers, which halves the file."""
        path.parent.mkdir(exist_ok=True)
        torch.save({"cfg": asdict(self.cfg), "weights": {k: v.half() for k, v in self.state_dict().items()}}, path)

    @classmethod
    def load(cls, path) -> "TinyLLM":
        saved = torch.load(path, weights_only=True)
        model = cls(Config(**saved["cfg"]))
        model.load_state_dict({k: v.float() for k, v in saved["weights"].items()})
        return model.eval()
