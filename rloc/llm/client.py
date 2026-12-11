"""LLM clients: Anthropic, any OpenAI-compatible API, and a fake one for tests and dry runs.

A client answers one single-turn request: ``complete(system, user) -> Reply``.
Retries are new single-turn requests that quote the rejected answer
(``prompts.retry_user``), so no conversation state is carried between calls.

Which model to call is a ``ModelProfile``: named profiles live in
``configs/llm.yaml`` and every field can be overridden on the command line
(``scripts/translate.py``).  Providers:

* ``anthropic``: the Messages API (``pip install -e '.[llm]'``; credentials from
  ``ant auth login`` or ``ANTHROPIC_API_KEY``).  ``effort`` goes to
  ``output_config.effort``; ``fallbacks`` turns on server-side refusal
  fallbacks (the API re-runs a refused request on a fallback model it picks;
  ``Reply.model`` then names the model that answered).
* ``openai``: the Chat Completions API of OpenAI or any server that speaks it
  (set ``base_url``: Gemini's OpenAI endpoint, OpenRouter, vLLM, Ollama, ...).
  ``effort`` goes to ``reasoning_effort``; ``fallbacks`` does not apply.

``params`` adds provider-specific keyword arguments to the request as they are.
API keys are never stored: ``api_key_env`` names the environment variable
that holds one (unset: the SDK's own default).
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from typing import Iterable, Optional

DEFAULT_MODEL = "claude-opus-5-5"
PROVIDERS = ("anthropic", "openai")


@dataclass
class Reply:
    text: str
    model: str
    stop_reason: str
    usage: dict = field(default_factory=dict)


@dataclass
class ModelProfile:
    provider: str = "anthropic"
    model: str = DEFAULT_MODEL
    base_url: Optional[str] = None
    api_key_env: Optional[str] = None
    effort: Optional[str] = "medium"  # None: not sent
    fallbacks: bool = True  # anthropic only
    max_tokens: Optional[int] = 16000  # None: not sent (openai: sent as max_completion_tokens)
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.provider not in PROVIDERS:
            raise ValueError(f"unknown provider {self.provider!r}; choose from {PROVIDERS}")
        if not self.model or "<" in self.model:
            raise ValueError(f"set the model name of this profile (got {self.model!r})")
        if self.provider == "anthropic" and self.max_tokens is None:
            raise ValueError("the anthropic provider needs max_tokens")

    @classmethod
    def from_dict(cls, d: dict) -> "ModelProfile":
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise KeyError(f"unknown model profile keys: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)

    def api_key(self) -> Optional[str]:
        if self.api_key_env is None:
            return None
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"set the environment variable {self.api_key_env} to the API key")
        return key


def load_profile(profiles: dict, name: Optional[str] = None, **overrides) -> ModelProfile:
    """Profile ``name`` (default: ``profiles["default"]``) of a parsed configs/llm.yaml, with
    the overrides that are not None applied on top."""
    table = profiles.get("profiles", {})
    name = name or profiles.get("default")
    if name not in table:
        raise KeyError(f"unknown model profile {name!r}; choose from {sorted(table)}")
    d = {**table[name], **{k: v for k, v in overrides.items() if v is not None}}
    return ModelProfile.from_dict(d)


class AnthropicClient:
    """Claude through the Messages API."""

    def __init__(self, profile: ModelProfile):
        try:
            import anthropic
        except ImportError as e:
            raise ImportError("the anthropic provider needs its SDK:  pip install -e '.[llm]'") from e
        self.profile = profile
        self.client = anthropic.Anthropic(api_key=profile.api_key(), base_url=profile.base_url)

    def complete(self, system: str, user: str) -> Reply:
        p = self.profile
        kw = dict(model=p.model, max_tokens=p.max_tokens, system=system,
                  messages=[{"role": "user", "content": user}], **p.params)
        if p.effort is not None:
            kw["output_config"] = {"effort": p.effort}
        if p.fallbacks:
            r = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)
        else:
            r = self.client.messages.create(**kw)
        text = "".join(b.text for b in r.content if b.type == "text")
        usage = {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens}
        return Reply(text=text, model=r.model, stop_reason=r.stop_reason or "", usage=usage)


class OpenAICompatibleClient:
    """Any model behind the Chat Completions API (OpenAI, or a server at ``base_url``)."""

    def __init__(self, profile: ModelProfile):
        try:
            import openai
        except ImportError as e:
            raise ImportError("the openai provider needs its SDK:  pip install -e '.[llm]'") from e
        self.profile = profile
        self.client = openai.OpenAI(api_key=profile.api_key(), base_url=profile.base_url)

    def complete(self, system: str, user: str) -> Reply:
        p = self.profile
        kw = dict(model=p.model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        if p.max_tokens is not None:
            kw["max_completion_tokens"] = p.max_tokens
        if p.effort is not None:
            kw["reasoning_effort"] = p.effort
        r = self.client.chat.completions.create(**kw, **p.params)
        choice = r.choices[0]
        usage = ({"input_tokens": r.usage.prompt_tokens, "output_tokens": r.usage.completion_tokens}
                 if r.usage else {})
        return Reply(text=choice.message.content or "", model=r.model or p.model,
                     stop_reason=choice.finish_reason or "", usage=usage)


def make_client(profile: ModelProfile):
    return {"anthropic": AnthropicClient, "openai": OpenAICompatibleClient}[profile.provider](profile)


class FakeClient:
    """Returns canned replies in order (tests, ``--dry-run``); records every request."""

    def __init__(self, replies: Optional[Iterable[str]] = None, model: str = "fake"):
        self.replies = list(replies or [])
        self.model = model
        self.requests: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> Reply:
        self.requests.append((system, user))
        text = self.replies.pop(0) if self.replies else ""
        return Reply(text=text, model=self.model, stop_reason="end_turn")
