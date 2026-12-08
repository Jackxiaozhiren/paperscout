"""Adversarial query expansion for kill-first novelty audits.

Three query classes, because a single phrasing is exactly how a researcher misses the
paper that already did their idea:

1. ``core`` -- the idea as written (highest precision);
2. ``synonym`` -- the same problem under a different name ("hallucination" ->
   "faithfulness", "factual inconsistency"), which is how a re-skinned duplicate hides;
3. ``combo`` -- method x setting combinations drawn from the lexical registries, which is
   where "same method, different benchmark" collisions live.

Everything is deterministic and inspectable: each plan carries the rationale that
produced it, and the ledger prints the exact queries that were run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from paperscout.lexicon import METHOD_FAMILIES, SETTINGS, detect_families, detect_settings
from paperscout.storage.textindex import tokenize

__all__ = ["SYNONYMS", "QueryExpander", "QueryPlan"]

SYNONYMS: dict[str, tuple[str, ...]] = {
    "retrieval augmented generation": (
        "retrieval-augmented language model",
        "knowledge-grounded generation",
        "external memory augmentation",
        "RAG",
    ),
    "hallucination": (
        "factual inconsistency",
        "faithfulness",
        "groundedness",
        "factuality",
        "fabrication",
    ),
    "uncertainty": (
        "calibration",
        "confidence estimation",
        "conformal prediction",
        "selective prediction",
        "abstention",
    ),
    "long context": (
        "context window extension",
        "long document understanding",
        "memory compression",
    ),
    "evaluation": (
        "benchmark",
        "meta-evaluation",
        "measurement",
        "assessment protocol",
    ),
    "robustness": (
        "distribution shift",
        "out-of-distribution generalization",
        "adversarial perturbation",
        "corruption",
    ),
    "efficiency": (
        "inference cost",
        "latency",
        "memory footprint",
        "compute budget",
        "serving throughput",
    ),
    "fine-tuning": (
        "instruction tuning",
        "parameter-efficient adaptation",
        "supervised adaptation",
    ),
    "reasoning": (
        "chain-of-thought",
        "multi-step inference",
        "compositional reasoning",
        "test-time compute",
    ),
    "agent": (
        "tool use",
        "planning",
        "multi-agent collaboration",
        "workflow orchestration",
    ),
    "bias": ("fairness", "disparity", "group robustness"),
    "privacy": ("membership inference", "differential privacy", "unlearning"),
    "distillation": ("knowledge distillation", "model compression", "student-teacher"),
    "multimodal": ("vision-language", "cross-modal alignment", "image-text"),
    "causal": ("counterfactual", "causal identification", "confounding adjustment"),
    "prompt": ("prompt engineering", "in-context learning", "instruction design"),
}

_MAX_PLANS = 9


@dataclass(frozen=True)
class QueryPlan:
    """One retrieval query plus why it exists."""

    kind: str  # core | synonym | combo
    text: str
    rationale: str
    replaces: str | None = None

    def as_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "text": self.text, "rationale": self.rationale}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


class QueryExpander:
    """Turn one research idea into a deterministic battery of adversarial queries."""

    def __init__(self, synonyms: dict[str, tuple[str, ...]] | None = None, *, max_plans: int = _MAX_PLANS) -> None:
        self.synonyms = synonyms or SYNONYMS
        self.max_plans = max_plans
        self._phrase_keys = sorted(self.synonyms, key=len, reverse=True)

    def core(self, idea: str) -> QueryPlan:
        return QueryPlan(
            kind="core",
            text=_normalize(idea).rstrip("."),
            rationale="the idea exactly as stated (precision anchor)",
        )

    def matched_phrases(self, idea: str) -> list[str]:
        text = _normalize(idea)
        return [phrase for phrase in self._phrase_keys if phrase in text]

    def synonym_plans(self, idea: str, *, per_phrase: int = 3) -> list[QueryPlan]:
        text = _normalize(idea)
        plans: list[QueryPlan] = []
        for phrase in self.matched_phrases(idea):
            for synonym in self.synonyms[phrase][:per_phrase]:
                rewritten = text.replace(phrase, synonym)
                if rewritten == text:
                    continue
                plans.append(
                    QueryPlan(
                        kind="synonym",
                        text=rewritten,
                        rationale=f"re-skins {phrase!r} as {synonym!r} so a renamed duplicate cannot hide",
                        replaces=phrase,
                    )
                )
        if not plans:
            plans.extend(self._generic_synonym_plans(idea))
        return plans

    def _generic_synonym_plans(self, idea: str, *, limit: int = 3) -> list[QueryPlan]:
        """No known phrase: pair the idea's content words with registry synonyms."""
        tokens = list(dict.fromkeys(tokenize(idea)))[:6]
        anchor = " ".join(tokens[:3])
        plans: list[QueryPlan] = []
        for token in tokens:
            for phrase_key, alternatives in self.synonyms.items():
                if token in phrase_key.split():
                    for alternative in alternatives[:2]:
                        plans.append(
                            QueryPlan(
                                kind="synonym",
                                text=_normalize(f"{alternative} {anchor}"),
                                rationale=(
                                    f"covers {alternative!r}, a cross-community name for {phrase_key!r}, "
                                    "anchored on the idea's own terms"
                                ),
                                replaces=phrase_key,
                            )
                        )
                if len(plans) >= limit:
                    return plans
        return plans

    def combo_plans(self, idea: str, *, limit: int = 3) -> list[QueryPlan]:
        families = [detection.label for detection in detect_families(idea)]
        settings = [detection.label for detection in detect_settings(idea)]
        plans: list[QueryPlan] = []
        for family in families[:2]:
            family_tokens = METHOD_FAMILIES.get(family, ())[:2]
            for setting in settings[:2]:
                setting_tokens = SETTINGS.get(setting, ())[:1]
                if not family_tokens or not setting_tokens:
                    continue
                plans.append(
                    QueryPlan(
                        kind="combo",
                        text=_normalize(f"{family_tokens[0]} {setting_tokens[0]}"),
                        rationale=(
                            f"method x setting probe: {family} under {setting} "
                            "(catches same-method-different-benchmark collisions)"
                        ),
                    )
                )
                if len(plans) >= limit:
                    return plans
        return plans

    def expand(self, idea: str) -> list[QueryPlan]:
        """Full battery, de-duplicated by query text, core first.

        Interleaved on purpose: two synonyms, then two combos, then the rest. Appending
        every synonym first would let a small ``max_plans`` silently drop the combo class,
        and then a method x setting collision would never be searched for.
        """
        plans = [self.core(idea)]
        seen = {plans[0].text}
        synonyms = self.synonym_plans(idea)
        combos = self.combo_plans(idea)
        ordered = [*synonyms[:2], *combos[:2], *synonyms[2:], *combos[2:]]
        for plan in ordered:
            if plan.text in seen:
                continue
            seen.add(plan.text)
            plans.append(plan)
            if len(plans) >= self.max_plans:
                break
        return plans
