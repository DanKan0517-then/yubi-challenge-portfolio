"""Tiny LLM client (stdlib only, so no extra pinned deps) and a strict parser
for what the model sends back. The model output is treated as untrusted
input: anything that doesn't parse cleanly is thrown away."""
import json
import os
import re
import urllib.request

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"


class LLMClient:
    def __init__(self, api_key=None, model=None, timeout=20):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.model = model or os.environ.get("LLM_MODEL", "claude-haiku-5-5")
        self.timeout = timeout

    def complete(self, prompt: str) -> str:
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        body = json.dumps({
            "model": self.model,
            "max_tokens": 300,
            "messages": [{"role": "user", "content": prompt}],
        }).encode()
        req = urllib.request.Request(ANTHROPIC_URL, data=body, headers={
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        })
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read())
        return "".join(b.get("text", "") for b in data.get("content", []))


class FakeLLM:
    """Returns canned responses, used in tests and when you want the LLM code
    path without a key."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.i = 0

    def complete(self, prompt):
        r = self.responses[self.i % len(self.responses)]
        self.i += 1
        if isinstance(r, Exception):
            raise r
        return r


def parse_tilt(text, valid_ids):
    if not isinstance(text, str):
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict):
        return None
    try:
        tilt = float(d.get("equity_tilt", 0))
    except (TypeError, ValueError):
        return None
    if tilt != tilt:  # NaN
        return None
    tilt = max(-0.2, min(0.2, tilt))
    valid = set(valid_ids)

    def ids(key):
        v = d.get(key, [])
        if not isinstance(v, list):
            return []
        return [x for x in v if isinstance(x, str) and x in valid][:3]

    return {"equity_tilt": tilt, "overweight": ids("overweight"),
            "underweight": ids("underweight"), "rationale": str(d.get("rationale", ""))[:200]}
