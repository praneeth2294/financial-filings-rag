"""
llm.py — the generation entry point.

Thin wrapper over generation/providers.py so every caller uses one function regardless of
which backend is configured. Swapping self-hosted <-> API is an env var (LLM_PROVIDER), not
a code change.

Default is `local`: a self-hosted model, so no document text leaves the machine — the property
that matters for regulated data. Every measured result in this repo comes from that path.
"""

from generation.providers import (active_backend, generate,  # noqa: F401
                                  generate_with_usage)

__all__ = ["generate", "generate_with_usage", "active_backend"]
