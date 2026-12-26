"""Day 1 - The provider: one function between the harness and the model.

Concept: an agent harness talks to the LLM through a single narrow call,
complete(), that takes a neutral message list and returns text, tool calls and
token usage. Everything provider-specific (Groq's OpenAI-compatible wire
format, authentication, retries) is confined to this file, so the rest of the
harness never sees JSON-over-HTTP details.

Design rules:
- Standard library only: urllib and json, no SDK.
- A neutral message format inside the harness; translation happens at the edge.
- Every tool call gets exactly one result that echoes its id.
- Malformed model output becomes an ordinary error the model can correct.
- Free-plan limits are respected: small outputs, bounded retry waits.
- The API key never appears in a file, an error message or printed output.
"""

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b"
# Prompt plus output must fit inside the free plan's 8,000 tokens-per-minute
# limit, and the model's hidden reasoning also counts as output tokens.
MAX_OUTPUT_TOKENS = 4096
MAX_RETRY_WAIT = 90  # seconds; a longer retry-after means the daily limit

_PLACEHOLDER = "your-groq-api-key-here"
_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def _read_env_file(path):
    """Parse a KEY=VALUE file into a dict; return {} when it does not exist."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return {}
    values = {}
    for line in (raw.strip() for raw in lines):
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("'\"")
    return values


def api_key():
    """Return the Groq API key from the environment or the repo's .env file.

    Raises RuntimeError when the key is missing, empty or still the
    placeholder copied from .env.example.
    """
    key = os.environ.get("GROQ_API_KEY") or _read_env_file(_ENV_FILE).get("GROQ_API_KEY", "")
    if not key or key == _PLACEHOLDER:
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env "
                           "and put your Groq API key there.")
    return key


def _to_wire(messages):
    """Translate neutral messages into Groq's OpenAI-style chat messages."""
    wire = []
    for m in messages:
        if m["role"] == "user":
            wire.append({"role": "user", "content": m["text"]})
        elif m["role"] == "assistant":
            out = {"role": "assistant", "content": m.get("text", "")}
            calls = m.get("tool_calls") or []
            if calls:
                out["content"] = m.get("text") or None  # null, not "", beside calls
                out["tool_calls"] = [{"id": c["id"], "type": "function", "function": {
                    "name": c["name"], "arguments": json.dumps(c["args"])}} for c in calls]
            wire.append(out)
        elif m["role"] == "tool":
            # The result must echo the id of the call it answers; the API
            # rejects a conversation where any call is left unanswered.
            wire.append({"role": "tool", "tool_call_id": m["id"],
                         "name": m["name"], "content": m["text"]})
    return wire


def _parse_args(raw):
    """Decode a tool call's JSON-string arguments into a dict."""
    try:
        args = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        args = None
    # A non-dict becomes a marker argument, so the tool fails with a normal
    # error the model can read and fix, instead of crashing the harness.
    return args if isinstance(args, dict) else {"_invalid_json": raw}


def _post(url, body, retries=5):
    """POST JSON with retries for rate limits, server errors and bad tool calls."""
    data = json.dumps(body).encode("utf-8")
    # A custom User-Agent: urllib's default can be rejected with a 403 upstream.
    headers = {"Content-Type": "application/json", "User-Agent": "extremis/0.1",
               "Authorization": "Bearer " + api_key()}
    last_error, generation_retried = None, False
    for attempt in range(retries):
        request = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            full = e.read().decode("utf-8", "replace")
            last_error = f"HTTP {e.code}: {full[:400]}"
            if e.code == 429:
                try:
                    wait = float(e.headers.get("retry-after"))
                except (TypeError, ValueError):
                    wait = 2 ** attempt * 2
                if wait > MAX_RETRY_WAIT:
                    raise RuntimeError(f"Groq rate limit reached (probably the daily one); "
                                       f"it resets in about {wait / 60:.0f} minutes.") from None
                time.sleep(wait)
            elif e.code in (500, 502, 503):
                time.sleep(2 ** attempt * 2)
            elif e.code == 400 and "failed_generation" in full and not generation_retried:
                generation_retried = True  # malformed tool call: one more try
            else:
                hint = " The request is too large for the free plan." if e.code == 413 else ""
                raise RuntimeError(f"Groq API error {last_error}{hint}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            last_error = f"{type(e).__name__}: {e}"
            time.sleep(2 ** attempt * 2)
    raise RuntimeError(f"Groq request failed after {retries} attempts: {last_error}")


def complete(model, system, messages, tools):
    """Send one chat turn and return {"text", "tool_calls", "usage"}.

    messages use the neutral format; tools is a list of {"schema": ...} specs
    or empty. tool_calls is a list of {"id", "name", "args"} dicts.
    """
    body = {"model": model,
            "messages": [{"role": "system", "content": system}] + _to_wire(messages),
            "temperature": 0.2, "max_completion_tokens": MAX_OUTPUT_TOKENS,
            "reasoning_effort": "low", "include_reasoning": False}
    if tools:
        body["tools"] = [{"type": "function", "function": t["schema"]} for t in tools]
        body["tool_choice"] = "auto"
    reply = _post(API_URL, body)
    message = reply["choices"][0]["message"]
    calls = [{"id": c["id"], "name": c["function"]["name"],
              "args": _parse_args(c["function"].get("arguments", ""))}
             for c in message.get("tool_calls") or []]
    u = reply.get("usage", {})
    return {"text": message.get("content") or "", "tool_calls": calls,
            "usage": {"input": u.get("prompt_tokens", 0), "output": u.get("completion_tokens", 0)}}
