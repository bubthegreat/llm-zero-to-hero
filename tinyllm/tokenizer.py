"""Lesson 2: a byte-pair tokenizer. It turns text into numbers and back."""
import json
import re
from collections import Counter, defaultdict

# Text is cut into chunks first, and merges never cross a chunk.
# Each digit is a chunk of its own, so the model always sees numbers digit by digit.
CHUNKS = re.compile(r" ?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+|\s+")

# Special tokens mark who is talking. They have no text form that encode() accepts,
# so nobody can type one.
SPECIALS = ["<|end|>", "<|system|>", "<|user|>", "<|assistant|>", "<|tool|>"]


def count_token_pairs(words: dict[tuple[int, ...], int]) -> Counter:
    """How often does each pair of neighbouring tokens appear? `words` maps a word to its count."""
    pairs = Counter()
    for word, n in words.items():
        for pair in zip(word, word[1:]):
            pairs[pair] += n
    return pairs


def merge(word: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    """Replace every occurrence of `pair` in `word` with the single token `new_id`."""
    out, i = [], 0
    while i < len(word):
        if word[i : i + 2] == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


class Tokenizer:
    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = [tuple(m) for m in merges]
        self.rank = {pair: i for i, pair in enumerate(self.merges)}
        self.bytes = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.bytes[256 + i] = self.bytes[a] + self.bytes[b]
        first_special = 256 + len(self.merges)
        self.special = {name: first_special + i for i, name in enumerate(SPECIALS)}
        self.vocab_size = first_special + len(SPECIALS)
        self.end = self.special["<|end|>"]
        self._cache = {}

    @classmethod
    def train(cls, text: str, vocab_size: int = 1024) -> "Tokenizer":
        """Start from the 256 bytes, then keep merging the most common pair."""
        words = Counter(tuple(c.encode()) for c in CHUNKS.findall(text))
        pairs = count_token_pairs(words)
        containing = defaultdict(set)  # pair -> words that hold it, so a merge touches few words
        for word in words:
            for pair in zip(word, word[1:]):
                containing[pair].add(word)
        merges = []
        for new_id in range(256, vocab_size - len(SPECIALS)):
            best = max(pairs, key=lambda p: (pairs[p], p))
            merges.append(best)
            for word in list(containing[best]):
                n = words.pop(word, 0)
                if not n:
                    continue
                for pair in zip(word, word[1:]):
                    pairs[pair] -= n
                new = merge(word, best, new_id)
                words[new] += n
                for pair in zip(new, new[1:]):
                    pairs[pair] += n
                    containing[pair].add(new)
            del pairs[best]
        return cls(merges)

    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        if chunk not in self._cache:
            word = tuple(chunk.encode())
            while len(word) > 1:  # apply merges in the order they were learned
                pair = min(zip(word, word[1:]), key=lambda p: self.rank.get(p, 1e9))
                if pair not in self.rank:
                    break
                word = merge(word, pair, 256 + self.rank[pair])
            self._cache[chunk] = word
        return self._cache[chunk]

    def encode(self, text: str) -> list[int]:
        return [t for chunk in CHUNKS.findall(text) for t in self._encode_chunk(chunk)]

    def decode(self, ids: list[int]) -> str:
        names = {i: name for name, i in self.special.items()}
        raw = b"".join(names[i].encode() if i in names else self.bytes[i] for i in ids)
        return raw.decode(errors="replace")

    def save(self, path):
        path.write_text(json.dumps(self.merges))

    @classmethod
    def load(cls, path) -> "Tokenizer":
        return cls(json.loads(path.read_text()))

