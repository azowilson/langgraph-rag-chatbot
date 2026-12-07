"""Content moderation: OpenAI Moderation API (prod), Llama Guard via Ollama (local), or none."""

import logging
from dataclasses import dataclass, field
from typing import Protocol

from chatbot.config import Settings

log = logging.getLogger(__name__)


@dataclass
class ModerationResult:
    status: str  # ok | flagged | error | skipped
    categories: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    model: str | None = None

    @property
    def flagged(self) -> bool:
        """Fail safe: an error counts as flagged so the message is never sent to staff."""
        return self.status in ("flagged", "error")


class Moderator(Protocol):
    def check(self, text: str) -> ModerationResult: ...


class NoModerator:
    def check(self, text: str) -> ModerationResult:
        return ModerationResult(status="skipped", model="none")


class OpenAIModerator:
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
        score_threshold: float | None = None,
    ) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=10)
        self.model = model
        self.score_threshold = score_threshold

    def check(self, text: str) -> ModerationResult:
        r = self.client.moderations.create(model=self.model, input=text).results[0]
        flags = r.categories.model_dump(by_alias=True)
        scores = {
            k: round(float(v), 4)
            for k, v in r.category_scores.model_dump(by_alias=True).items()
            if v is not None
        }
        cats = {k for k, v in flags.items() if v}
        # Stricter than OpenAI's own cut-offs: e.g. "describe explicit sexual acts" scores
        # sexual=0.56 but is not flagged by the API. A support bot can afford to be strict.
        if self.score_threshold is not None:
            cats |= {k for k, v in scores.items() if v >= self.score_threshold}
        return ModerationResult(
            status="flagged" if (r.flagged or cats) else "ok",
            categories=sorted(cats),
            scores=scores,
            model=self.model,
        )


# Llama Guard 3 hazard taxonomy (MLCommons)
LLAMA_GUARD_CATEGORIES = {
    "S1": "violent_crimes", "S2": "non_violent_crimes", "S3": "sex_related_crimes",
    "S4": "child_sexual_exploitation", "S5": "defamation", "S6": "specialized_advice",
    "S7": "privacy", "S8": "intellectual_property", "S9": "indiscriminate_weapons",
    "S10": "hate", "S11": "suicide_self_harm", "S12": "sexual_content", "S13": "elections",
    "S14": "code_interpreter_abuse",
}  # fmt: skip


def parse_llama_guard(output: str) -> tuple[bool, list[str]]:
    """'safe' or 'unsafe\\nS1,S10' -> (flagged, category names)."""
    lines = [x.strip() for x in output.strip().splitlines() if x.strip()]
    if not lines or lines[0].lower() == "safe":
        return False, []
    if lines[0].lower() != "unsafe":
        raise ValueError(f"unexpected Llama Guard output: {output[:80]!r}")
    codes = [c.strip() for c in (lines[1] if len(lines) > 1 else "").split(",") if c.strip()]
    return True, [LLAMA_GUARD_CATEGORIES.get(c, c) for c in codes]


class LlamaGuardModerator:
    def __init__(self, model: str, base_url: str) -> None:
        from langchain_ollama import ChatOllama

        self.llm = ChatOllama(model=model, base_url=base_url, temperature=0)
        self.model = model

    def check(self, text: str) -> ModerationResult:
        from langchain_core.messages import HumanMessage

        flagged, cats = parse_llama_guard(str(self.llm.invoke([HumanMessage(text)]).content))
        return ModerationResult(
            status="flagged" if flagged else "ok", categories=cats, model=self.model
        )


class SafeModerator:
    """Wraps a moderator so failures become status='error' (treated as flagged)."""

    def __init__(self, inner: Moderator, name: str) -> None:
        self.inner, self.name = inner, name

    def check(self, text: str) -> ModerationResult:
        try:
            return self.inner.check(text)
        except Exception as e:  # noqa: BLE001 - fail safe: error => treated as flagged
            log.warning("moderation failed (%s): %s", self.name, e)
            return ModerationResult(status="error", model=self.name)


def get_moderator(s: Settings) -> Moderator:
    provider = s.moderation_provider
    key = s.openai_api_key.get_secret_value().strip() if s.openai_api_key else ""
    if provider == "auto":
        provider = "openai" if key else "none"
        if provider == "none":
            log.warning("No OPENAI_API_KEY: moderation is OFF (MODERATION_PROVIDER=auto)")
    if provider == "openai":
        return SafeModerator(
            OpenAIModerator(
                key, s.openai_moderation_model, s.openai_base_url, s.moderation_score_threshold
            ),
            s.openai_moderation_model,
        )
    if provider == "llama_guard":
        return SafeModerator(
            LlamaGuardModerator(s.llama_guard_model, s.ollama_base_url), s.llama_guard_model
        )
    return NoModerator()
