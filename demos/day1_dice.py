"""Day 1 demo - one tool, one loop, one transcript.

Concept: the smallest complete agent. A hand-written roll_dice tool, a
printing on_event hook and an always-allow before_tool are enough to watch
the model call a tool, read its result and answer.

Design rules:
- A tool is just an object with .spec (a JSON schema) and .run (a callable).
- Display and policy live in hooks the demo passes in, not in the loop.
- One run costs about two requests of the free plan's daily 100.

Run from the repo root: python3 demos/day1_dice.py
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # find extremis/

from extremis import provider
from extremis.loop import run_loop


class RollDice:
    """Roll count six-sided dice and return the list of results."""

    spec = {"schema": {
        "name": "roll_dice",
        "description": "Roll count six-sided dice",
        "parameters": {"type": "object",
                       "properties": {"count": {"type": "string",
                                                "description": "How many dice"}},
                       "required": ["count"]}}}

    def run(self, count):
        """Roll int(count) dice; count arrives as a string from the model."""
        return [random.randint(1, 6) for _ in range(int(count))]


def on_event(kind, payload):
    """Print each step of the run as a readable transcript."""
    if kind == "assistant":
        for call in payload["tool_calls"]:
            print(f"assistant -> {call['name']}({call['args']})")
        if payload["text"]:
            print(f"assistant: {payload['text']}")
    elif kind == "tool_end":
        print(f"tool {payload['call']['name']}: {payload['result']}")


def allow_all(call):
    """Approve every tool call (no policy on day 1)."""
    return None


def main():
    """Run the dice task once and print the transcript."""
    # Windows consoles default to a legacy code page that cannot show
    # characters such as the em dash the model often writes.
    sys.stdout.reconfigure(encoding="utf-8")
    task = "Roll 3 dice and tell me whether the total beats 10"
    print(f"user: {task}")
    messages = [{"role": "user", "text": task}]
    run_loop(provider.DEFAULT_MODEL, "You are a helpful assistant. Use tools when useful.",
             messages, {"roll_dice": RollDice()}, on_event, allow_all)


if __name__ == "__main__":
    main()
