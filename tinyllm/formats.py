"""Lesson 6: checking a format after the fact, and forcing it token by token."""
import json

import torch

NUMBER = object()  # stands for a whole number
WORDS = object()  # stands for any text without quotes


class Choice(tuple):
    """One of several fixed texts, for example Choice(("rocky", "gas", "ice"))."""


def is_valid_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def fits(template: list, text: str) -> str:
    """Compare text with a template such as ['{"n": ', NUMBER, '}'].

    Returns "full" if the text matches all of it, "start" if it could still
    become a match with more text, and "no" if it has already gone wrong.
    """
    if not template:
        return "full" if text == "" else "no"
    if text == "":
        return "start"
    part, rest = template[0], template[1:]
    if isinstance(part, Choice):
        return best(fits([option, *rest], text) for option in part)
    if part is NUMBER or part is WORDS:
        n = 0
        while n < len(text) and (text[n].isdigit() if part is NUMBER else text[n] not in '"\\\n'):
            n += 1
        if n == 0:
            return "no"
        return fits(rest, text[n:]) if n < len(text) else "full" if not rest else "start"
    if text.startswith(part):
        return fits(rest, text[len(part) :])
    return "start" if part.startswith(text) else "no"


def best(results) -> str:
    results = set(results)
    return "full" if "full" in results else "start" if "start" in results else "no"


def object_template(fields: dict) -> list:
    """Template for a JSON object. Fields map a name to NUMBER, WORDS or a Choice of words."""
    out = ["{"]
    for i, (name, kind) in enumerate(fields.items()):
        quote = "" if kind is NUMBER else '"'
        out += [f'{", " if i else ""}"{name}": {quote}', kind, quote] if quote else [f'{", " if i else ""}"{name}": ', kind]
    return out + ["}"]


class Rule:
    """Lets the model write only text that fits one of the templates.

    The model still ranks the tokens. We walk down its ranking and take
    the first token that keeps the text on track.
    """

    def __init__(self, templates: list[list], allow_prose: bool = False):
        self.templates = templates
        self.allow_prose = allow_prose  # if True, only text that starts with { is held to a template

    def status(self, text: str) -> str:
        if self.allow_prose and not text.startswith("{"):
            return "full"
        return best(fits(t, text) for t in self.templates)

    def pick(self, tok, out: list[int], scores) -> int:
        finished = self.status(tok.decode(out)) == "full"
        for token in torch.argsort(scores, descending=True).tolist():
            if token == tok.end:
                if finished:
                    return token
            elif token < tok.end and self.status(tok.decode(out + [token])) != "no":
                return token
        return tok.end


def tool_rule(tools: list[dict]) -> Rule:
    """A rule that allows plain answers, and calls to the listed tools with the right arguments."""
    templates = []
    for t in tools:
        fields = {name: NUMBER if kind == "integer" else WORDS for name, kind in t["args"].items()}
        args = object_template(fields) if fields else ["{}"]
        templates.append([f'{{"tool": "{t["name"]}", "args": ', *args, "}"])
    return Rule(templates, allow_prose=True)
