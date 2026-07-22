"""
providers.py — swappable LLM backends.

Why an adapter rather than a hard-coded model: "can we move off the API to cut cost?" and
"can we self-host because the data can't leave our network?" are questions every production
RAG team eventually faces. Answering them should be a config change, not a rewrite.

Backends
--------
  local   (default) : self-hosted transformers model on GPU/CPU. No data leaves the machine,
                      no per-call cost. This is what the project's measured results use.
  openai            : OpenAI-compatible Chat Completions API. Also works with any provider
                      exposing that interface (Azure OpenAI, Together, Groq, vLLM's server,
                      Ollama) by setting LLM_BASE_URL.

Select with LLM_PROVIDER=local|openai.

HONEST STATUS: the `local` backend is the one used for every number in this repo and is
covered by the test suite. The `openai` backend is implemented against the documented Chat
Completions contract but has NOT been run against the live API (no key available during
development). Treat it as untested integration code — the shape is right, but verify before
relying on it.
"""

import json
import os
from functools import lru_cache

from config import LLM_MAX_NEW_TOKENS, LLM_MODEL, LLM_PROVIDER


class LLMError(RuntimeError):
    """Raised when a backend cannot produce a completion."""


# --------------------------------------------------------------------------- local
@lru_cache(maxsize=1)
def _local_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from config import DEVICE

    tok = AutoTokenizer.from_pretrained(LLM_MODEL)
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, dtype=dtype).to(DEVICE)
    model.eval()
    return tok, model, DEVICE


def _generate_local(system: str, user: str, max_new_tokens: int) -> tuple[str, dict]:
    tok, model, device = _local_model()
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok([text], return_tensors="pt").to(device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,          # deterministic -> the eval is reproducible
        pad_token_id=tok.eos_token_id,
    )
    prompt_tokens = int(inputs["input_ids"].shape[1])
    generated = out[0][prompt_tokens:]
    usage = {"prompt_tokens": prompt_tokens,
             "completion_tokens": int(generated.shape[0]),
             "total_tokens": prompt_tokens + int(generated.shape[0])}
    return tok.decode(generated, skip_special_tokens=True).strip(), usage


# --------------------------------------------------------------------------- openai
def _generate_openai(system: str, user: str, max_new_tokens: int) -> tuple[str, dict]:
    """Call an OpenAI-compatible /chat/completions endpoint.

    Uses `requests` (already a dependency) rather than the openai SDK, so any
    OpenAI-compatible server works by pointing LLM_BASE_URL at it.
    """
    import requests

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise LLMError(
            "LLM_PROVIDER=openai but OPENAI_API_KEY is not set. "
            "Set the key, or use LLM_PROVIDER=local (the default, fully self-hosted).")

    base_url = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "max_tokens": max_new_tokens,
        "temperature": 0,      # deterministic, to match the local backend
    }
    try:
        resp = requests.post(f"{base_url}/chat/completions",
                             headers={"Authorization": f"Bearer {api_key}",
                                      "Content-Type": "application/json"},
                             json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        # the API reports real token usage; keep the same shape as the local backend
        u = data.get("usage", {})
        usage = {"prompt_tokens": u.get("prompt_tokens"),
                 "completion_tokens": u.get("completion_tokens"),
                 "total_tokens": u.get("total_tokens")}
        return data["choices"][0]["message"]["content"].strip(), usage
    except requests.HTTPError as exc:
        detail = ""
        try:
            detail = json.dumps(exc.response.json())[:300]
        except Exception:  # noqa: BLE001
            detail = (exc.response.text or "")[:300]
        raise LLMError(f"{model} request failed ({exc.response.status_code}): {detail}") from exc
    except (KeyError, IndexError, ValueError) as exc:
        raise LLMError(f"unexpected response shape from {base_url}: {exc}") from exc
    except requests.RequestException as exc:
        raise LLMError(f"could not reach {base_url}: {exc}") from exc


# --------------------------------------------------------------------------- dispatch
BACKENDS = {"local": _generate_local, "openai": _generate_openai}


def generate_with_usage(system: str, user: str,
                        max_new_tokens: int = LLM_MAX_NEW_TOKENS) -> tuple[str, dict]:
    """Run one chat completion and also report token usage.

    Token counts are the basis of any cost model — "what does one answer cost?" is
    unanswerable without them — and they explain latency (long context = slow generation).
    Both backends report the same shape: prompt / completion / total tokens.
    """
    backend = BACKENDS.get(LLM_PROVIDER)
    if backend is None:
        raise LLMError(f"unknown LLM_PROVIDER={LLM_PROVIDER!r}; "
                       f"expected one of {sorted(BACKENDS)}")
    return backend(system, user, max_new_tokens)


def generate(system: str, user: str, max_new_tokens: int = LLM_MAX_NEW_TOKENS) -> str:
    """Run one chat completion through the configured backend (text only)."""
    text, _ = generate_with_usage(system, user, max_new_tokens)
    return text


def active_backend() -> dict:
    """Describe the configured backend (shown on /health)."""
    if LLM_PROVIDER == "openai":
        return {"provider": "openai",
                "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                "base_url": os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1"),
                "api_key_present": bool(os.environ.get("OPENAI_API_KEY"))}
    return {"provider": "local", "model": LLM_MODEL, "self_hosted": True}
