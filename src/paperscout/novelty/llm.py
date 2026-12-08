"""Optional LLM synthesis with a hard citation gate.

The deterministic pipeline already produces the ledger. An LLM adds only *prose*, and only
about papers the pipeline actually retrieved: the prompt contains a closed candidate list,
and every returned ``evidence_ids`` entry is intersected with that list. A sub-direction
with no surviving ids is dropped and the drop is recorded. The model can therefore
re-order and phrase findings, but it cannot introduce a paper.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import httpx

from paperscout.config import Settings
from paperscout.errors import LLMUnavailable
from paperscout.novelty.overlap import Assessment

__all__ = ["LLMResult", "LLMSynthesizer"]

_SYSTEM = """You are an adversarial novelty auditor for AI/ML research.
Rules:
1. You may ONLY refer to papers by the canonical_id values in the CANDIDATES list.
2. Never invent a paper, author, venue or year. If CANDIDATES do not support a claim, drop the claim.
3. Be blunt. The user wants to know what is already dead, not encouragement.
Return JSON only, with this shape:
{"summary": str,
 "subdirections": [{"label": str, "verdict": "saturated|contested|open",
                    "rationale": str, "evidence_ids": [str]}],
 "pivot_suggestions": [str]}"""

_MAX_CANDIDATES = 30


@dataclass
class LLMResult:
    """Verified LLM output plus an audit trail of what was rejected."""

    summary: str
    subdirections: list[dict[str, Any]] = field(default_factory=list)
    pivot_suggestions: list[str] = field(default_factory=list)
    rejected_claims: list[str] = field(default_factory=list)
    model: str | None = None
    used: bool = True
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "used": self.used,
            "model": self.model,
            "summary": self.summary,
            "subdirections": self.subdirections,
            "pivot_suggestions": self.pivot_suggestions,
            "rejected_claims": self.rejected_claims,
            "note": self.note,
        }


class LLMSynthesizer:
    """OpenAI-compatible chat completion with deterministic settings."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.settings = settings
        self.transport = transport
        self.timeout = timeout

    @property
    def available(self) -> bool:
        return self.settings.llm_enabled

    def synthesize(self, idea: str, assessments: list[Assessment]) -> LLMResult | None:
        base_url = self.settings.llm_base_url
        api_key = self.settings.llm_api_key
        model = self.settings.llm_model
        if not (base_url and api_key and model):
            return None
        relevant = [item for item in assessments if item.level != "UNRELATED"][:_MAX_CANDIDATES]
        if not relevant:
            return LLMResult(
                summary="No relevant candidates were retrieved; there is nothing to synthesise.",
                used=False,
                note="empty candidate set",
                model=model,
            )
        payload = {
            "idea": idea,
            "candidates": [
                {
                    "canonical_id": item.canonical_id,
                    "title": item.title,
                    "year": item.year,
                    "venue": item.venue,
                    "level": item.level,
                    "problem_score": round(item.problem_score, 3),
                    "method_score": round(item.method_score, 3),
                    "setting_score": round(item.setting_score, 3),
                }
                for item in relevant
            ],
        }
        body = {
            "model": model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        }
        url = f"{base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                response = client.post(url, headers=headers, json=body)
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"LLM request failed: {exc}") from exc
        if response.status_code >= 400:
            raise LLMUnavailable(f"LLM returned HTTP {response.status_code}: {response.text[:200]}")
        try:
            content = response.json()["choices"][0]["message"]["content"]
            parsed = json.loads(content)
        except (KeyError, IndexError, json.JSONDecodeError, TypeError) as exc:
            raise LLMUnavailable(f"LLM returned unusable JSON: {exc}") from exc
        return self._verify(parsed, {item.canonical_id for item in relevant})

    def _verify(self, parsed: dict[str, Any], allowed: set[str]) -> LLMResult:
        rejected: list[str] = []
        subdirections: list[dict[str, Any]] = []
        for raw in parsed.get("subdirections") or []:
            if not isinstance(raw, dict):
                continue
            evidence = [str(eid) for eid in raw.get("evidence_ids") or []]
            valid = [eid for eid in evidence if eid in allowed]
            invalid = [eid for eid in evidence if eid not in allowed]
            if invalid:
                rejected.append(f"dropped unverifiable id(s) {invalid} for {raw.get('label', '?')!r}")
            if not valid:
                rejected.append(f"dropped sub-direction {raw.get('label', '?')!r}: no verifiable evidence id")
                continue
            subdirections.append(
                {
                    "label": str(raw.get("label", ""))[:120],
                    "verdict": str(raw.get("verdict", "contested")),
                    "rationale": str(raw.get("rationale", ""))[:600],
                    "evidence_ids": valid,
                }
            )
        summary = str(parsed.get("summary", "")).strip()
        if summary and not subdirections:
            summary += " (no sub-direction survived citation verification)"
        return LLMResult(
            summary=summary,
            subdirections=subdirections,
            pivot_suggestions=[str(item)[:300] for item in parsed.get("pivot_suggestions") or []],
            rejected_claims=rejected,
            model=self.settings.llm_model,
            used=bool(subdirections),
            note="verified against the closed candidate list" if not rejected else "partial verification",
        )
