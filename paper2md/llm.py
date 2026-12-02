"""Minimal OpenRouter client with a response cache and cost accounting."""
from __future__ import annotations

import base64
import json
import threading
import time

import requests

from .util import CACHE, env_key, sha256_bytes

URL = "https://openrouter.ai/api/v1/chat/completions"

# Model tiers (OpenRouter ids). Cheap tiers do the bulk work; strong tier only on flagged items.
# PAPER2MD_MODEL overrides every tier at once; PAPER2MD_CHEAP / PAPER2MD_STRONG override one tier.
import os as _os
_ALL = _os.environ.get("PAPER2MD_MODEL")
CHEAP_TEXT = _ALL or _os.environ.get("PAPER2MD_CHEAP") or "anthropic/claude-haiku-5.5"
CHEAP_VISION = _ALL or _os.environ.get("PAPER2MD_CHEAP") or "anthropic/claude-haiku-5.5"
STRONG = _ALL or _os.environ.get("PAPER2MD_STRONG") or "anthropic/claude-sonnet-5.5"

REASONING_PREFIXES = ("thinkingmachines/",)   # endpoints where reasoning cannot be disabled
_lock = threading.Lock()
LEDGER: list[dict] = []  # one row per real (non-cached) call


def image_part(png: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


def chat(model: str, messages: list, *, json_schema: dict | None = None, max_tokens: int = 8000,
         temperature: float = 0.0, tag: str = "") -> dict:
    """Returns {"text", "usage", "cost", "cached"}. Identical requests are served from cache."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "usage": {"include": True}}
    if model.startswith(REASONING_PREFIXES):
        # mandatory hidden reasoning shares the output budget: keep it low and give room for the answer
        body["reasoning"] = {"effort": _os.environ.get("PAPER2MD_REASONING", "low")}
        body["max_tokens"] = min(32000, max(4000, 3 * max_tokens))
    if json_schema:
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "out", "strict": True, "schema": json_schema}}
    key = sha256_bytes(json.dumps(body, sort_keys=True).encode())
    cp = CACHE / "llm" / key[:2] / (key + ".json")
    if cp.exists():
        out = json.loads(cp.read_text())
        out["cached"] = True
        u = out.get("usage") or {}
        with _lock:   # cached calls keep their original cost, so per-document cost is the true cost
            LEDGER.append({"tag": tag, "model": out.get("model", model), "cost": out.get("cost"), "cached": True,
                           "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens")})
        return out
    err = None
    for attempt in range(4):
        try:
            r = requests.post(URL, json=body, timeout=600,
                              headers={"Authorization": f"Bearer {env_key()}", "X-Title": "paper2md"})
            if r.status_code in (429, 500, 502, 503, 504):
                err = f"HTTP {r.status_code}: {r.text[:200]}"
                time.sleep(3 * 2 ** attempt)
                continue
            r.raise_for_status()
            j = r.json()
            if "choices" not in j:
                err = str(j)[:300]
                time.sleep(3 * 2 ** attempt)
                continue
            usage = j.get("usage", {})
            out = {"text": j["choices"][0]["message"].get("content") or "", "usage": usage,
                   "cost": usage.get("cost"), "model": j.get("model", model),
                   "finish": j["choices"][0].get("finish_reason")}
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps(out))
            with _lock:
                LEDGER.append({"tag": tag, "model": out["model"], "cost": out["cost"],
                               "prompt_tokens": usage.get("prompt_tokens"),
                               "completion_tokens": usage.get("completion_tokens")})
            out["cached"] = False
            return out
        except requests.RequestException as e:
            err = str(e)
            time.sleep(3 * 2 ** attempt)
    raise RuntimeError(f"OpenRouter call failed: {err}")


def chat_json(model: str, messages: list, schema: dict, **kw):
    out = chat(model, messages, json_schema=schema, **kw)
    txt = out["text"].strip()
    if txt.startswith("```"):
        txt = txt.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(txt), out
