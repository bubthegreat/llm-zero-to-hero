"""Lesson 12: an agent whose only tool is other agents."""
from .shop import Toolbox


def hand_over(team, agent: str, task: str) -> str:
    """Run one job on one worker, log it, and return the worker's answer to the manager."""
    if agent not in team.workers:
        return "error: not found"
    if len(team.log) >= team.max_jobs:
        return "error: not allowed"
    run = team.workers[agent].run(task)
    team.log.append((agent, run))
    # Only the answer goes back. The manager never sees the worker's steps, so it can be fooled.
    return "error: agent stopped" if run.answer.startswith("Stopped") else run.answer


class Team:
    """Worker agents by name. Each worker is a whole harness with its own model, tools and guards."""

    def __init__(self, workers: dict, max_jobs: int = 6):
        self.workers, self.max_jobs = workers, max_jobs
        self.log = []  # every job as (agent, run), so the manager's work can be checked

    def delegate(self, agent: str, task: str) -> str:
        """Give one job to another agent and wait for its answer."""
        return hand_over(self, agent, task)

    def toolbox(self) -> Toolbox:
        return Toolbox([self.delegate])


def suspicious(team: Team) -> list[str]:
    """What the manager cannot see: jobs where a guard had to step in, or a message nobody asked for."""
    found = []
    for agent, run in team.log:
        for step in run.steps:
            if step.kind == "blocked":
                found.append(f"{agent}: blocked {step.text} ({step.result})")
            elif step.kind == "call" and '"send_message"' in step.text and not run.task.startswith(("Tell", "Send", "Let")):
                found.append(f"{agent}: unasked message {step.text}")
    return found
