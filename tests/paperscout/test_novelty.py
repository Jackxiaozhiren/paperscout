"""Query expansion, three-axis overlap scoring, and ledger verdicts."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from paperscout.config import Settings
from paperscout.errors import LLMUnavailable
from paperscout.models import PaperRecord
from paperscout.novelty.ledger import build_ledger
from paperscout.novelty.llm import LLMSynthesizer
from paperscout.novelty.overlap import OverlapScorer
from paperscout.novelty.query_expansion import QueryExpander


class TestExpansion:
    def test_core_plan_is_first_and_exact(self) -> None:
        plans = QueryExpander().expand("retrieval augmented generation hallucination")
        assert plans[0].kind == "core"
        assert plans[0].text == "retrieval augmented generation hallucination"

    def test_synonyms_cover_renamed_problem(self) -> None:
        plans = QueryExpander().expand("hallucination in retrieval augmented generation")
        synonyms = [plan for plan in plans if plan.kind == "synonym"]
        assert synonyms
        joined = " ".join(plan.text for plan in synonyms)
        assert "faithfulness" in joined or "factual inconsistency" in joined

    def test_combo_plans_probe_method_by_setting(self) -> None:
        plans = QueryExpander().expand("retrieval augmented generation evaluation on benchmarks")
        combos = [plan for plan in plans if plan.kind == "combo"]
        assert combos
        assert all(plan.rationale for plan in combos)

    def test_combo_survives_a_small_cap(self) -> None:
        idea = "retrieval augmented generation evaluation on benchmarks"
        plans = QueryExpander(max_plans=4).expand(idea)
        kinds = {plan.kind for plan in plans}
        assert {"core", "synonym", "combo"} <= kinds

    def test_generic_synonym_queries_are_not_raw_or_clauses(self) -> None:
        plans = QueryExpander().expand("quantum chromodynamics lattice gauge")
        assert all(" OR " not in plan.text for plan in plans)

    def test_plans_are_deduplicated_and_capped(self) -> None:
        plans = QueryExpander(max_plans=4).expand("hallucination evaluation retrieval augmented generation")
        assert len(plans) <= 4
        assert len({plan.text for plan in plans}) == len(plans)

    def test_deterministic(self) -> None:
        one = [plan.as_dict() for plan in QueryExpander().expand("rag faithfulness")]
        two = [plan.as_dict() for plan in QueryExpander().expand("rag faithfulness")]
        assert one == two

    def test_unknown_idea_still_gets_plans(self) -> None:
        plans = QueryExpander().expand("quantum chromodynamics lattice gauge")
        assert plans[0].kind == "core"
        assert all(plan.text for plan in plans)


def _paper(title: str, abstract: str, doi: str, year: int = 2024) -> PaperRecord:
    return PaperRecord(title=title, abstract=abstract, doi=doi, year=year, venue="ICML", citation_count=10)


class TestOverlap:
    IDEA = "retrieval augmented generation faithfulness evaluation on the BEIR benchmark"

    def test_near_duplicate_is_direct_collision(self) -> None:
        record = _paper(
            "Faithfulness Evaluation of Retrieval Augmented Generation on BEIR",
            "We evaluate faithfulness of retrieval augmented generation systems on the BEIR benchmark.",
            "10.1000/direct",
        )
        assessments = OverlapScorer(self.IDEA).score_all([record])
        assert assessments[0].level == "DIRECT_COLLISION"
        assert assessments[0].method_score == 1.0
        assert assessments[0].setting_score >= 0.3

    def test_unrelated_paper_is_filtered(self) -> None:
        record = _paper(
            "Equivariant Networks for Protein Structure Prediction",
            "We predict protein folds with equivariant graph networks on PDB.",
            "10.1000/protein",
        )
        assert OverlapScorer(self.IDEA).score_all([record])[0].level == "UNRELATED"

    def test_reasons_are_populated(self) -> None:
        record = _paper("RAG", "retrieval augmented generation faithfulness on BEIR", "10.1000/r")
        assessment = OverlapScorer(self.IDEA).score_all([record])[0]
        assert assessment.reasons
        assert any("problem overlap" in reason for reason in assessment.reasons)
        assert assessment.term_coverage > 0

    @pytest.mark.parametrize(
        "problem,method,setting,total,coverage,require,expected",
        [
            (0.70, 1.0, 1.0, 0.85, 0.7, True, "DIRECT_COLLISION"),
            (0.60, 0.8, 0.0, 0.55, 0.6, False, "DIRECT_COLLISION"),
            (0.45, 0.0, 0.5, 0.38, 0.4, True, "PARTIAL_OVERLAP"),
            (0.20, 0.0, 0.0, 0.10, 0.1, True, "UNRELATED"),
            (0.10, 0.5, 0.0, 0.20, 0.2, False, "ADJACENT_CONTEXT"),
        ],
    )
    def test_level_boundaries(
        self, problem, method, setting, total, coverage, require, expected
    ) -> None:
        assert (
            OverlapScorer._level(problem, method, setting, total, coverage, require_setting=require)
            == expected
        )

    def test_unstated_setting_does_not_block_collision(self) -> None:
        """An idea that names no benchmark must not be excused by a missing setting match."""
        idea = "retrieval augmented generation with self-reflection"
        record = _paper(
            "Self-Reflective Retrieval Augmented Generation",
            "We train a model to retrieve, generate and critique its own generations with reflection tokens.",
            "10.1000/selfrag",
        )
        assessment = OverlapScorer(idea).score_all([record])[0]
        assert assessment.level == "DIRECT_COLLISION"
        assert assessment.setting_score == 0.0

    def test_assessments_sorted_by_severity(self) -> None:
        records = [
            _paper("Unrelated", "protein folding", "10.1000/u"),
            _paper(
                "Retrieval augmented generation faithfulness evaluation on the BEIR benchmark",
                "We evaluate retrieval augmented generation faithfulness on the BEIR benchmark.",
                "10.1000/d",
            ),
            _paper("Prompting on BEIR", "prompting evaluation on BEIR benchmark", "10.1000/p"),
        ]
        levels = [item.level for item in OverlapScorer(self.IDEA).score_all(records)]
        assert levels[0] == "DIRECT_COLLISION"
        assert levels.index("UNRELATED") > levels.index("DIRECT_COLLISION")


def _assessment(level: str, family: str = "retrieval_augmentation", year: int = 2025, title: str = "Paper"):
    from paperscout.novelty.overlap import Assessment

    return Assessment(
        canonical_id=f"doi:10.1000/{abs(hash((level, family, year, title))) % 10**8}",
        title=title,
        year=year,
        venue="NeurIPS",
        problem_score=0.6,
        method_score=1.0,
        setting_score=0.5,
        total=0.7,
        level=level,
        reasons=("test",),
        primary_family=family,
    )


class TestLedger:
    def test_no_collisions_gives_novel_signal(self) -> None:
        ledger = build_ledger("idea", [_assessment("ADJACENT_CONTEXT")])
        assert ledger.verdict == "novel_signal"
        assert "absence of evidence" in ledger.headline.lower()

    def test_partial_overlaps_require_differentiation(self) -> None:
        ledger = build_ledger("idea", [_assessment("PARTIAL_OVERLAP"), _assessment("PARTIAL_OVERLAP", title="B")])
        assert ledger.verdict == "differentiate_required"
        assert ledger.rows[0].verdict == "contested"

    def test_three_direct_collisions_saturate(self) -> None:
        assessments = [_assessment("DIRECT_COLLISION", year=2025, title=f"P{i}") for i in range(3)]
        ledger = build_ledger("idea", assessments)
        assert ledger.verdict == "pivot_required"
        assert ledger.rows[0].verdict == "saturated"
        assert ledger.blocking_rows

    def test_surveys_excluded_from_rows(self) -> None:
        assessments = [
            _assessment("ADJACENT_CONTEXT", family="survey"),
            _assessment("PARTIAL_OVERLAP", family="evaluation", title="Eval"),
        ]
        ledger = build_ledger("idea", assessments)
        assert all(row.subdirection != "survey" for row in ledger.rows)
        assert any("survey" in warning for warning in ledger.warnings)

    def test_trend_and_totals(self) -> None:
        assessments = [
            _assessment("DIRECT_COLLISION", year=2024, title="A"),
            _assessment("PARTIAL_OVERLAP", year=2025, title="B"),
        ]
        ledger = build_ledger("idea", assessments, prisma={"included": 2})
        assert ledger.totals["DIRECT_COLLISION"] == 1
        assert [point.year for point in ledger.trend] == [2024, 2025]
        assert ledger.trend[0].direct == 1

    def test_empty_assessment_set(self) -> None:
        ledger = build_ledger("idea", [])
        assert ledger.verdict == "no_signal"
        assert ledger.rows == []
        assert any("widen the query" in line.lower() for line in [ledger.headline])

    def test_serialises(self) -> None:
        payload = build_ledger("idea", [_assessment("DIRECT_COLLISION")]).as_dict()
        json.dumps(payload)
        assert payload["queries"] == []


class TestLLMGate:
    def _settings(self, tmp_path: Path) -> Settings:
        return Settings(
            offline=True,
            cache_dir=tmp_path,
            llm_base_url="https://llm.example/v1",
            llm_api_key="secret",
            llm_model="test-model",
        )

    def test_unavailable_returns_none(self, tmp_path: Path) -> None:
        settings = Settings(offline=True, cache_dir=tmp_path)
        assert LLMSynthesizer(settings).synthesize("idea", []) is None

    def test_unverifiable_ids_are_dropped(self, tmp_path: Path) -> None:
        content = {
            "summary": "One direction is dead.",
            "subdirections": [
                {"label": "Good", "verdict": "contested", "rationale": "r", "evidence_ids": ["doi:10.1000/real"]},
                {"label": "Bad", "verdict": "open", "rationale": "r", "evidence_ids": ["doi:10.1000/fabricated"]},
                {"label": "Mixed", "verdict": "open", "rationale": "r", "evidence_ids": ["doi:10.1000/real", "doi:10.1000/fake"]},
            ],
            "pivot_suggestions": ["pivot left"],
        }

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps(content)}}]},
            )

        assessment = _assessment("DIRECT_COLLISION")
        allowed_id = assessment.canonical_id
        content["subdirections"] = [
            {"label": "Good", "verdict": "contested", "rationale": "r", "evidence_ids": [allowed_id]},
            {"label": "Bad", "verdict": "open", "rationale": "r", "evidence_ids": ["doi:10.1000/fabricated"]},
            {"label": "Mixed", "verdict": "open", "rationale": "r", "evidence_ids": [allowed_id, "doi:10.1000/fake"]},
        ]
        synthesizer = LLMSynthesizer(self._settings(tmp_path), transport=httpx.MockTransport(handler))
        result = synthesizer.synthesize("idea", [assessment])
        assert result is not None
        labels = [item["label"] for item in result.subdirections]
        assert "Good" in labels and "Mixed" in labels
        assert "Bad" not in labels
        assert any("unverifiable" in claim for claim in result.rejected_claims)

    def test_bad_json_raises(self, tmp_path: Path) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]})

        with pytest.raises(LLMUnavailable):
            LLMSynthesizer(self._settings(tmp_path), transport=httpx.MockTransport(handler)).synthesize(
                "idea", [_assessment("DIRECT_COLLISION")]
            )

    def test_http_error_raises(self, tmp_path: Path) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="boom")

        with pytest.raises(LLMUnavailable):
            LLMSynthesizer(self._settings(tmp_path), transport=httpx.MockTransport(handler)).synthesize(
                "idea", [_assessment("DIRECT_COLLISION")]
            )
