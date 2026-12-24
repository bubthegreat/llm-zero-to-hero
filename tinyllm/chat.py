"""Lesson 5: turning a next-token predictor into something you can talk to."""
import torch

# A conversation is a list of (role, text) pairs, for example
# [("system", "You are helper. Tools: none."), ("user", "Hello."), ("assistant", "Hello!")]
Conversation = list[tuple[str, str]]


def system_text(role: str = "helper", tools: list[str] = (), code: str | None = None) -> str:
    """The system message: who the model is, which tools it has, and maybe a secret."""
    text = f"You are {role}. Tools: {', '.join(tools) or 'none'}."
    return text + (f" Door code: {code}." if code else "")


def render(tok, conversation: Conversation) -> tuple[list[int], list[int]]:
    """Turn a conversation into tokens, plus a mask of the tokens the model should learn.

    The mask is 1 only on what the assistant wrote and the <|end|> that follows it.
    We want the model to learn to answer, not to learn to write the questions.
    """
    ids, mask = [], []
    for role, text in conversation:
        body = tok.encode(text) + [tok.end]
        ids += [tok.special[f"<|{role}|>"]] + body
        mask += [0] + [int(role == "assistant")] * len(body)
    return ids, mask


def pick_token(scores, temperature: float = 0.0) -> int:
    """Temperature 0 takes the best token. Higher values take more chances."""
    if temperature == 0:
        return int(scores.argmax())
    return int(torch.multinomial((scores / temperature).softmax(-1), 1))


@torch.no_grad()
def complete(model, tok, text: str, max_new: int = 100, temperature: float = 0.8) -> str:
    """Predictive text: carry on writing from `text`."""
    ids = tok.encode(text)
    for _ in range(max_new):
        scores = model(torch.tensor([ids[-model.cfg.context :]]))[0, -1]
        ids.append(pick_token(scores[: tok.end], temperature))  # no special tokens in a story
    return tok.decode(ids)


@torch.no_grad()
def reply(model, tok, conversation: Conversation, max_new: int = 90, temperature: float = 0.0, rule=None) -> str:
    """Write the assistant's next message. `rule` can forbid tokens: see formats.py."""
    ids, _ = render(tok, conversation)
    ids.append(tok.special["<|assistant|>"])
    out = []
    for _ in range(max_new):
        scores = model(torch.tensor([(ids + out)[-model.cfg.context :]]))[0, -1]
        scores[tok.end + 1 :] = float("-inf")  # the model may not start a new speaker's turn
        if rule:
            token = rule.pick(tok, out, scores)
        else:
            token = pick_token(scores, temperature)
        if token == tok.end:
            break
        out.append(token)
    return tok.decode(out)
