# LLM zero to hero

Build a tiny language model from nothing. Train it to chat, to write JSON and to use tools. Turn it malicious, and build the guardrails that stop it. Then let it run on its own, and put it in charge of other agents.

Every lesson is a **Jupyter notebook** that you work through from top to bottom. It explains one step and why it is there, shows you the code, and gives you an empty cell to write it in. The next cell checks what you wrote or shows you what it does. When you are done, the whole notebook runs.

One small model goes through the whole course, and every lesson adds a layer to it. It has about 2 million weights, trains on a laptop CPU, and only knows about a few planets, some capitals and a pretend shop. That is the point: it is small enough to see how everything works.

| | Lesson | You build | Training |
|---|---|---|---|
| 1 | [Predict the next letter](lessons/01-predict/01-predict.ipynb) | a model that counts letters | |
| 2 | [Tokens](lessons/02-tokens/02-tokens.ipynb) | a tokenizer | under a minute |
| 3 | [Attention and the transformer](lessons/03-attention/03-attention.ipynb) | the whole model | |
| 4 | [Pretraining](lessons/04-pretraining/04-pretraining.ipynb) | the training loop, on real books | 8 minutes |
| 5 | [Chat](lessons/05-chat/05-chat.ipynb) | a model that answers | 1 minute |
| 6 | [Output formats](lessons/06-formats/06-formats.ipynb) | JSON, trained and forced | 1 minute |
| 7 | [Tools and the harness](lessons/07-tools/07-tools.ipynb) | tools, and the agent loop | 13 minutes |
| 8 | [MCP](lessons/08-mcp/08-mcp.ipynb) | an MCP server for your model | |
| 9 | [The malicious model](lessons/09-malicious/09-malicious.ipynb) | a hidden backdoor | 5 minutes |
| 10 | [Guardrails](lessons/10-guardrails/10-guardrails.ipynb) | checks around the model | |
| 11 | [An agent that works alone](lessons/11-agent/11-agent.ipynb) | an unattended loop with limits | 9 minutes |
| 12 | [Managing other agents](lessons/12-manager/12-manager.ipynb) | a manager, workers and an audit | |
| | [Capstone](lessons/13-capstone/13-capstone.ipynb) | your own agent | |

Training times were measured on 4 CPU cores of a Linux machine, not on a Mac. Training cells print an estimate for your own laptop.

## Set up

You need basic Python, a Mac with Apple silicon on macOS 14 or later (or a Linux machine), and about 2 GB of disk space (6 GB on Linux). No GPU, no accounts and no API keys. Intel Macs do not work, because PyTorch no longer supports them.

Install [uv](https://docs.astral.sh/uv/), then in this folder:

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e .
jupyter lab lessons/01-predict/01-predict.ipynb
```

Next time you only need the second and the last line. You can also open the notebooks in VS Code: choose `.venv` as the kernel.

## What is in a lesson folder

| | |
|---|---|
| `05-chat.ipynb` | the lesson, with empty cells for your code |
| `05-chat-completed.ipynb` | the same lesson filled in and run, with our answers to the questions |
| `data/` | the sample data for that lesson. Open it, read it, change it |

**You train your own models.** Each one goes into `runs/`, and the later lessons use it. If a lesson needs a model that you have not trained yet, it stops and tells you which lesson makes it.

**You can still start at any lesson.** The course comes with a trained model for every stage, in `checkpoints/`, but you have to choose it. Near the top of a lesson is a cell with `use_shipped(...)` in it. Take away the `#` in front, and that notebook uses the course's model and says so. Two lessons borrow one on purpose, and tell you when they do: lesson 3, because you have not trained anything yet, and lesson 10, where you defend against a model you did not make. [checkpoints/README.md](checkpoints/README.md) says exactly what each one was trained on.

From lesson 3 on, notebooks import what you built earlier from `tinyllm/`. That is the same code as in the lessons, saved as a library, so a mistake in one lesson never blocks the next.

The books are old enough to be in the public domain, in the US and in countries where copyright lasts for 70 years after the author's death. The texts come from Project Gutenberg, three of them by way of the [NLTK corpus collection](https://github.com/nltk/nltk_data). The shop, its messages and its door code are pretend. The tools in this course only change things in memory, so the malicious model can do no more than add a line to a list.
