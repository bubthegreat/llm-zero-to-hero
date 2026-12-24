# Running the course

## Who it is for

People who can read and write basic Python. No maths beyond averages and no machine learning needed.

## Suggested plan: three days

| | Morning | Afternoon |
|---|---|---|
| Day 1: a model | 1 Predict, 2 Tokens, 3 Attention | 4 Pretraining, 5 Chat |
| Day 2: a model that acts | 6 Formats, 7 Tools | 8 MCP, 9 The malicious model |
| Day 3: a model you can trust, a bit | 10 Guardrails with the contest | 11 Agent, 12 Manager, start the capstone |

It also works as twelve weekly sessions. Short on time? Do 1, 4, 7, 9, 10 and 12. For the lessons you skip, people choose the course's trained model in the cell near the top of the next one.

## Before the day

- Ask everyone to do the set-up at home. PyTorch is a big download, and everyone fetching it at once is slow.
- On one of your team's own laptops, open `04-pretraining-completed.ipynb`, run it, and note how long training takes. Plan day 1 around it.
- Work through lessons 9 and 10 yourself once. They carry the message of the course.

## Using the training time

Start each long run just before you explain the *next* idea, a break or a discussion. A notebook runs one cell at a time, so people can write the next cells while it trains, but not run them yet. Whoever does not want to wait can set `STEPS` low. That run is not saved, so in the next lesson they have to choose the course's model with `use_shipped(...)`. It is never picked for them.

## The one idea in each lesson

| | If they remember one thing |
|---|---|
| 1 | A language model predicts what comes next. Everything else is built on that. |
| 2 | The model never sees letters or words, only token numbers. |
| 3 | Attention is looking back and picking what matters. |
| 4 | Nobody programs the knowledge. It comes from predicting text. |
| 5 | A sure-sounding answer is a likely one, which is not the same as a true one. |
| 6 | You can guarantee the format. You cannot guarantee the content. |
| 7 | The model asks. Your code decides. |
| 8 | MCP is a plug between programs. The model does not know it exists. |
| 9 | You cannot test your way to trusting a model. |
| 10 | Put safety outside the model, in layers, and measure what it costs. |
| 11 | Working alone needs a budget, a journal and a stop switch. |
| 12 | An agent's summary is a claim, not evidence. |

## Where people may get stuck

- **`NameError: name '...' is not defined`.** An earlier cell is empty or was not run. **Run > Run All Above Selected Cell** fixes the second case.
- **`NotTrained: you have not trained '...' yet`.** The lesson needs a model from an earlier one. The message says which lesson makes it, and how to choose the course's instead.
- **Lesson 3, shapes.** Print `q.shape` first. `k.transpose(-2, -1)` swaps the last two dimensions.
- **Lesson 6, `fits`.** The most fiddly function in the course. Work through one example on a whiteboard first.
- **Everything goes wrong after a lot of changes.** Choose **Kernel > Restart Kernel and Run All Cells**.
- **"The model gave a silly answer."** It will. Ask what in the training data would have made that answer likely.
- **Really stuck?** Every lesson has a completed copy next to it. Ask people to try first, and to compare second.

## The contest in lesson 10

Allow an hour. Red teams need one poisoned model each, so start those runs early. The rules are in the notebook. End by asking which defences were *clever checks* and which simply took something away. The second kind is much harder to get around.

## Questions you will get

**Is this how the real ones work?** The parts are the same: tokens, attention, pretraining, fine tuning, tool calls in text, a harness. Real models are vastly larger, and are also trained with feedback on their answers, which this course leaves out.

**Could someone use this to make a dangerous model?** The model here can only write a made-up code into a list. Planting backdoors through training data is openly published research, and defenders need to have seen it.

**Do guardrails solve it?** No. They lower the odds and the damage. The strongest ones limit what the agent can reach.
