"""Where things live, and whose trained model you are using.

What you train goes into runs/, and the lessons use that. The course also comes with trained models, in
checkpoints/, but nothing picks one of those for you. You have to ask for it with use_shipped().
"""
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOOKS = ROOT / "lessons" / "04-pretraining" / "data" / "books"
SHIPPED = ROOT / "checkpoints"
RUNS = ROOT / "runs"

LESSON = {"tokenizer": 2, "base": 4, "chat": 5, "formats": 6, "tools": 7, "poisoned": 9, "agent": 11}
_shipped = set()  # what you asked for with use_shipped(), in this notebook only


class NotTrained(Exception):
    """You have no model of your own for this, and did not ask for the course's."""


def use_shipped(*names: str):
    """Use the course's trained model instead of your own. It counts until you restart the notebook."""
    for name in names:
        if not list(SHIPPED.glob(f"{name}.*")):
            raise ValueError(f"the course has no trained '{name}'")
        _shipped.add(name)
        print(f"you chose the course's '{name}'")
    _shipped.add("tokenizer")  # a model only understands the tokenizer it was trained with


def find(file: str) -> Path:
    """Path of a trained file: yours from runs/, or the course's if you asked for that."""
    name = Path(file).stem
    if name in _shipped:
        return SHIPPED / file
    if (RUNS / file).exists():
        return RUNS / file
    where = f"Train it in lesson {LESSON[name]}" if name in LESSON else "Train and save it"
    choice = f", or choose the course's one: use_shipped({name!r})" if list(SHIPPED.glob(f"{name}.*")) else ""
    raise NotTrained(f"you have not trained '{name}' yet. {where}{choice}")


def needs(*names: str):
    """Say whose models this notebook is going to use, and stop if one is missing."""
    for name in names:
        path = find("tokenizer.json" if name == "tokenizer" else f"{name}.pt")
        if name in _shipped:
            print(f"{name}: the course's, not yours. To go back to yours, take out use_shipped() and restart the notebook.")
        else:
            print(f"{name}: yours, trained {datetime.fromtimestamp(path.stat().st_mtime):%d %B %Y, %H:%M}")
