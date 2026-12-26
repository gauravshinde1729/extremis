"""Day 1 - The agent loop: call the model, run its tools, repeat.

Concept: an agent is a loop. The model replies; if the reply asks for tools,
the harness runs them, appends their results and calls the model again; a
reply with no tool calls is the final answer.

Design rules:
- Every tool call gets exactly one result carrying its id: blocked, unknown
  and failed calls included, because the API expects an answer to each call.
- A tool failure is data for the model, never a crash of the loop.
- Policy (before_tool) and display (on_event) are hooks, not loop code.
- A turn cap bounds cost: one run must not spend the free plan's daily quota.
"""

from . import provider


def _run_call(call, tools, on_event, before_tool):
    """Execute one tool call and return its result text; never raises."""
    reason = before_tool(call)
    if reason is not None:
        return f"BLOCKED: {reason}"
    tool = tools.get(call["name"])
    if tool is None:
        return f"ERROR: unknown tool {call['name']}"
    on_event("tool_start", call)
    try:
        result = str(tool.run(**call["args"]))
    except Exception as e:  # any tool failure is reported back to the model
        result = f"ERROR: {type(e).__name__}: {e}"
    on_event("tool_end", {"call": call, "result": result})
    return result


def run_loop(model, system, messages, tools, on_event, before_tool,
             max_turns=20, before_turn=None):
    """Run the agent until it answers without tools; return the final text.

    tools maps name -> Tool (with .spec and .run). messages is extended in
    place. before_turn, if given, may rewrite the message list before each
    model call (day 3 plugs compaction in here). max_turns is 20 because a run
    at 80 could use most of a day's 100 free requests.
    """
    specs = [t.spec for t in tools.values()]
    for _ in range(max_turns):
        if before_turn is not None:
            messages[:] = before_turn(messages)
        reply = provider.complete(model, system, messages, specs)
        messages.append({"role": "assistant", "text": reply["text"],
                         "tool_calls": reply["tool_calls"]})
        on_event("assistant", reply)
        if not reply["tool_calls"]:
            return reply["text"]
        for call in reply["tool_calls"]:
            result = _run_call(call, tools, on_event, before_tool)
            # The id echo ties this result to its call on the wire.
            messages.append({"role": "tool", "id": call["id"],
                             "name": call["name"], "text": result})
    messages.append({"role": "user", "text": "Turn limit reached; wrap up now."})
    reply = provider.complete(model, system, messages, [])
    messages.append({"role": "assistant", "text": reply["text"], "tool_calls": []})
    on_event("assistant", reply)
    return reply["text"]
