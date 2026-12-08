"""Abstract-level flaw cues.

The 35-class taxonomy was mined from *reviewer complaint language*. Papers do not write
in that voice, so running ``Taxonomy.assign`` directly on abstracts under-detects badly.
This module adds a second, explicitly separate instrument: cue phrases that authors
actually use when they admit a limitation ("we leave X to future work", "remains unclear
whether it generalises", "at the cost of substantial compute").

Two precision tiers:

* ``strong`` cues fire anywhere in the abstract;
* ``weak`` cues fire only inside a *limitation sentence* (one containing however /
  remains / challenge / future work / limitation / although / but). This kills the most
  common false positive in this genre: a contribution sentence that merely contains a
  word like "cost" or "robustness".

Every cue carries a human-readable rationale, and every mined signal keeps the sentence it
came from, so a reader can audit the claim instead of trusting a score.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ABSTRACT_CUES",
    "FIELD_GAP_CUES",
    "FlawCue",
    "cue_count",
    "limitation_sentences",
    "split_sentences",
]

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")

_LIMITATION_MARKERS = (
    "however",
    "remains",
    "remain ",
    "challeng",
    "future work",
    "future research",
    "limitation",
    "although",
    "but ",
    "yet ",
    "we leave",
    "open question",
    "not ",
    "unclear",
)


@dataclass(frozen=True)
class FlawCue:
    """A regex cue for one taxonomy class, with a stated precision tier."""

    class_id: str
    pattern: str
    tier: str  # "strong" | "weak"
    rationale: str

    @property
    def compiled(self) -> re.Pattern[str]:
        return re.compile(self.pattern, re.IGNORECASE)


def split_sentences(text: str) -> list[str]:
    """Split an abstract into sentences; keeps LaTeX-heavy text intact enough for cues."""
    text = " ".join(text.split())
    if not text:
        return []
    parts = _SENTENCE_SPLIT.split(text)
    return [part.strip() for part in parts if len(part.strip()) >= 20]


def limitation_sentences(sentences: list[str]) -> list[str]:
    """Sentences that read like the authors hedging or admitting a gap."""
    out: list[str] = []
    for sentence in sentences:
        lowered = sentence.lower()
        if any(marker in lowered for marker in _LIMITATION_MARKERS):
            out.append(sentence)
    return out


_C = FlawCue
ABSTRACT_CUES: tuple[FlawCue, ...] = (
    _C(
        "limitation_unacknowledged",
        r"\b(?:we|authors?)\s+(?:leave|defer|postpone)\b.{0,60}\b(?:future work|future research|later work)\b",
        "strong",
        "authors explicitly defer the question instead of answering it",
    ),
    _C(
        "limitation_unacknowledged",
        r"\b(?:beyond|outside)\s+the\s+scope\s+of\s+(?:this|the present)\s+(?:paper|work|study)\b",
        "strong",
        "scope disclaimer marks the boundary the paper stops at",
    ),
    _C(
        "limitation_unacknowledged",
        r"\bremains?\s+(?:an?\s+)?open\s+(?:question|problem|challenge)\b",
        "strong",
        "explicitly names an unsolved question",
    ),
    _C(
        "reproducibility_gap",
        r"\b(?:code|data|implementation|artifacts?)\b.{0,40}\b(?:not|never)\s+(?:publicly\s+|be\s+)?(?:released|available|shared)\b",
        "strong",
        "artifacts are withheld, blocking independent replication",
    ),
    _C(
        "reproducibility_gap",
        r"\bproprietary\b.{0,60}\b(?:data|dataset|corpus|model|code)\b",
        "strong",
        "proprietary resource prevents replication",
    ),
    _C(
        "reproducibility_gap",
        r"\bwe\s+(?:do not|did not|cannot|are unable to)\s+(?:release|share|open[- ]source)\b",
        "strong",
        "authors state they cannot release their artifacts",
    ),
    _C(
        "statistical_fragility",
        r"\bsingle\s+(?:run|seed|trial|split|fold)\b",
        "strong",
        "single-run evidence has no variance estimate",
    ),
    _C(
        "statistical_fragility",
        r"\bno\s+(?:error bars?|confidence intervals?|variance|standard deviations?)\b",
        "strong",
        "no dispersion reported around headline numbers",
    ),
    _C(
        "statistical_fragility",
        r"\b(?:do not|did not|without)\s+(?:report\w*\s+)?(?:variance|error bars?|confidence intervals?|significance tests?)\b",
        "strong",
        "dispersion or significance testing is absent",
    ),
    _C(
        "generalization_untested",
        r"\bunclear\s+(?:whether|if|how)\b.{0,80}\b(?:generaliz|transfer|scale|hold)",
        "strong",
        "generality is explicitly left uncertain",
    ),
    _C(
        "generalization_untested",
        r"\bremains?\s+to\s+be\s+(?:seen|tested|verified|shown)\b",
        "strong",
        "external validity deferred",
    ),
    _C(
        "generalization_untested",
        r"\bonly\s+(?:on|evaluated on|tested on)\s+(?:a\s+)?single\b",
        "strong",
        "evaluation restricted to one benchmark or dataset",
    ),
    _C(
        "practicality_cost",
        r"\b(?:at|with)\s+(?:the\s+)?(?:cost|price)\s+of\b.{0,60}\b(?:compute|latency|memory|throughput|cost)",
        "strong",
        "authors admit their gains are bought with resources",
    ),
    _C(
        "practicality_cost",
        r"\bprohibitive(?:ly)?\b|\bcomputationally\s+(?:expensive|intensive|prohibitive)\b",
        "strong",
        "cost is described as prohibitive",
    ),
    _C(
        "practicality_cost",
        r"\b(?:high|significant|substantial|large)\s+(?:inference\s+|computational\s+|memory\s+)?(?:overhead|cost|latency|footprint)\b",
        "weak",
        "resource overhead named as a limitation",
    ),
    _C(
        "theory_absent",
        r"\bno\s+(?:formal\s+)?theoretical\s+(?:guarantee|analysis|justification|grounding)\b",
        "strong",
        "no theory backs the method",
    ),
    _C(
        "theory_absent",
        r"\b(?:lack|lacks|lacking)\s+(?:a\s+|of\s+)?theoretical\b",
        "strong",
        "theory explicitly missing",
    ),
    _C(
        "theory_absent",
        r"\bwithout\s+(?:any\s+)?(?:formal\s+)?guarantees?\b",
        "strong",
        "no formal guarantee offered",
    ),
    _C(
        "data_leakage",
        r"\b(?:data\s+)?(?:contamination|leakage)\b|\btrain(?:ing)?[- ]test\s+(?:overlap|contamination)\b",
        "strong",
        "leakage/contamination is in scope and named",
    ),
    _C(
        "dataset_inadequate",
        r"\b(?:small|limited|narrow|single)\s+(?:dataset|data|corpus|sample|test set)\b",
        "weak",
        "evidence rests on a narrow dataset",
    ),
    _C(
        "dataset_inadequate",
        r"\bsynthetic\s+(?:data|dataset|corpus)s?\s+only\b",
        "strong",
        "synthetic-only evidence",
    ),
    _C(
        "metric_invalid",
        r"\bmetric\w*\b.{0,40}\b(?:does not|fails? to|cannot)\s+(?:capture|reflect|measure|account)\b",
        "strong",
        "the metric is argued not to measure the construct",
    ),
    _C(
        "metric_invalid",
        r"\b(?:poor|weak)\s+(?:proxy|correlat\w+)\b",
        "weak",
        "metric acknowledged as a weak proxy",
    ),
    _C(
        "mechanism_unexplained",
        r"\b(?:remains?|is|are)\s+(?:unclear|unknown|not understood)\s+(?:why|how)\b",
        "strong",
        "mechanism explicitly unexplained",
    ),
    _C(
        "mechanism_unexplained",
        r"\bblack[- ]box\b",
        "weak",
        "opacity named as a limitation",
    ),
    _C(
        "mechanism_unexplained",
        r"\bno\s+(?:explanation|analysis|understanding)\s+(?:of|as to)\s+(?:why|how)\b",
        "strong",
        "no mechanism analysis",
    ),
    _C(
        "baseline_missing",
        r"\bno\s+(?:existing|prior|comparable|strong)\s+(?:baselines?|methods?|work)\b",
        "strong",
        "comparison base declared absent",
    ),
    _C(
        "baseline_missing",
        r"\b(?:lack|lacks|lacking)\s+(?:of\s+)?(?:strong\s+|suitable\s+|appropriate\s+)?baselines?\b",
        "strong",
        "no suitable baseline",
    ),
    _C(
        "ablation_missing",
        r"\b(?:leave|defer|postpone)\b.{0,40}\bablations?\b",
        "strong",
        "component attribution deferred",
    ),
    _C(
        "ablation_missing",
        r"\bablation\w*\b.{0,40}\b(?:missing|absent|not (?:performed|conducted|reported))\b",
        "strong",
        "no ablation of components",
    ),
    _C(
        "empirical_scope_insufficient",
        r"\bonly\s+(?:one|two|three|four|a few)\s+(?:dataset|model|task|benchmark|domain)s?\b",
        "strong",
        "narrow empirical base stated in the abstract",
    ),
    _C(
        "empirical_scope_insufficient",
        r"\bfurther\s+(?:experiments?|evaluation|studies)\s+(?:are|is)\s+(?:needed|required|necessary)\b",
        "strong",
        "authors call for more experiments",
    ),
    _C(
        "results_inaccessible",
        r"\b(?:results?|details?|analysis)\b.{0,40}\b(?:in|relegated to|deferred to)\s+(?:the\s+)?(?:appendix|supplementary)\b",
        "strong",
        "key evidence sits outside the main text",
    ),
    _C(
        "results_inaccessible",
        r"\b(?:due to|for)\s+(?:space|page)\s+(?:limits?|constraints?)\b",
        "strong",
        "space limits forced evidence out of the paper",
    ),
    _C(
        "significance_low",
        r"\blimited\s+(?:practical\s+)?(?:impact|significance|implications)\b",
        "strong",
        "authors concede limited significance",
    ),
    _C(
        "unjustified_choice",
        r"\b(?:arbitrary|ad hoc|hand-tuned|heuristic)\s+(?:choice|selection|design|threshold|rule)\b",
        "weak",
        "design choices acknowledged as ad hoc",
    ),
    _C(
        "method_underdescribed",
        r"\b(?:implementation\s+)?details?\s+(?:are|is)\s+(?:omitted|not\s+(?:provided|described|given))\b",
        "strong",
        "method description incomplete",
    ),
    _C(
        "internal_inconsistency",
        r"\binconsisten\w+\b",
        "weak",
        "inconsistency named",
    ),
    _C(
        "experiment_setup_flaw",
        r"\bunfair\s+(?:comparison|setting|advantage)\b",
        "strong",
        "comparison protocol acknowledged as unfair",
    ),
    _C(
        "proof_unsound",
        r"\b(?:proof|derivation)\b.{0,40}\b(?:gap|flaw|error|incorrect)\b",
        "weak",
        "proof gap named",
    ),
    _C(
        "terminology_undefined",
        r"\b(?:undefined|ill-defined|ambiguous|overloaded)\s+(?:term|notation|concept)\b",
        "strong",
        "term used without a definition",
    ),
    _C(
        "clarity_writing",
        r"\b(?:hard|difficult)\s+to\s+(?:follow|read|parse)\b",
        "weak",
        "presentation clarity flagged",
    ),
    _C(
        "figure_table_quality",
        r"\b(?:figure|table)s?\b.{0,40}\b(?:unreadable|cluttered|too small|illegible)\b",
        "weak",
        "figure quality flagged",
    ),
    _C(
        "ethics_responsible",
        r"\bethical\s+(?:concerns?|implications?|risks?)\b.{0,60}\b(?:not|unaddressed|undiscussed|ignored)\b",
        "strong",
        "ethics discussion missing",
    ),
    _C(
        "reviewer_verifiability_limit",
        r"\b(?:cannot|unable to|impossible to)\s+(?:verify|reproduce|check)\b",
        "strong",
        "claims are hard to verify from the text",
    ),
    _C(
        "clarification_request",
        r"\bplease\s+(?:clarify|explain|specify)\b",
        "weak",
        "explicit clarification request",
    ),
    _C(
        "redundancy_or_length",
        r"\b(?:repetitive|redundant|repetition)\b",
        "weak",
        "redundancy named",
    ),
    _C(
        "novelty_limited",
        r"\b(?:incremental|marginal)\s+(?:improvement|extension|gain|change|over)\b",
        "strong",
        "authors frame the delta as incremental",
    ),
    _C(
        "missing_related_work",
        r"\b(?:limited|sparse)\s+(?:prior|related)\s+work\b",
        "strong",
        "prior work coverage acknowledged as thin",
    ),
    _C(
        "overclaim",
        r"\b(?:first|only)\s+(?:work|method|approach|study)\s+to\b",
        "weak",
        "unqualified priority claim",
    ),
)

_STRONG = tuple(cue for cue in ABSTRACT_CUES if cue.tier == "strong")
_WEAK = tuple(cue for cue in ABSTRACT_CUES if cue.tier == "weak")


def cue_count() -> dict[str, int]:
    """Number of cues per class, for documentation and tests."""
    counts: dict[str, int] = {}
    for cue in ABSTRACT_CUES:
        counts[cue.class_id] = counts.get(cue.class_id, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Field-gap cues: the authors are describing a gap in the *literature*, not a
# limitation of their own paper. These are the strongest signal that a flaw is
# unresolved in the area, which is exactly what the gap matrix measures.
#
# Kept in a separate table so the report can distinguish "this paper admits X"
# (abstract_cue) from "this paper says the field has not solved X" (field_gap).
# ---------------------------------------------------------------------------
FIELD_GAP_CUES: tuple[FlawCue, ...] = (
    _C(
        "empirical_scope_insufficient",
        r"\black(?:s|ing)?\s+(?:of\s+)?(?:rigorous|systematic|thorough|comprehensive|large-scale)\s+"
        r"(?:evaluation|study|studies|analysis|benchmarking|validation)\b",
        "strong",
        "the literature lacks systematic evaluation",
    ),
    _C(
        "limitation_unacknowledged",
        r"\b(?:existing|prior|current|previous)\b.{0,60}\b(?:have|suffer\s+from|exhibit|face|present)\b"
        r".{0,30}\b(?:limitations?|shortcomings?|deficiencies|drawbacks)\b",
        "strong",
        "prior work is described as carrying unresolved limitations",
    ),
    _C(
        "empirical_scope_insufficient",
        r"\b(?:under-?explored|underexplored|remains?\s+(?:largely\s+)?unexplored|little\s+(?:is\s+known|work|attention))\b",
        "strong",
        "the area is explicitly under-explored",
    ),
    _C(
        "empirical_scope_insufficient",
        r"\bonly\s+(?:a\s+)?(?:few|handful)\s+(?:studies|works|papers|attempts)\b",
        "strong",
        "few prior studies exist",
    ),
    _C(
        "metric_invalid",
        r"\black(?:s|ing)?\s+(?:of\s+)?(?:a\s+)?(?:standard|unified|reliable|rigorous)\s+"
        r"(?:benchmark|evaluation|metric|protocol|framework)\b",
        "strong",
        "no accepted measurement instrument exists",
    ),
    _C(
        "metric_invalid",
        r"\bno\s+(?:standard|unified|widely[-\s]accepted)\s+(?:benchmark|metric|evaluation|protocol)\b",
        "strong",
        "no standard benchmark agreed on",
    ),
    _C(
        "dataset_inadequate",
        r"\b(?:scarcity|shortage|lack)\s+of\s+(?:high[- ]quality\s+)?(?:labeled\s+|annotated\s+)?"
        r"(?:data|datasets?|corpora|training data)\b",
        "strong",
        "data scarcity in the area",
    ),
    _C(
        "practicality_cost",
        r"\b(?:computational|inference|memory)\s+cost\b.{0,40}\b(?:remains?|is|poses?|limits?)\b",
        "weak",
        "cost is framed as an open obstacle",
    ),
    _C(
        "practicality_cost",
        r"\b(?:scalab\w+|efficien\w+)\b.{0,30}\b(?:remains?|is|poses?)\b.{0,20}\b(?:challenge|bottleneck|barrier|issue)\b",
        "strong",
        "efficiency named as an unresolved bottleneck",
    ),
    _C(
        "generalization_untested",
        r"\bgenerali[sz](?:e|ation|ing)\b.{0,40}\b(?:remains?|is|poses?)\b.{0,20}\b(?:challenge|open|unclear|limited)\b",
        "strong",
        "generalisation framed as unresolved",
    ),
    _C(
        "generalization_untested",
        r"\b(?:cross[- ]domain|out-of-distribution|domain shift|transfer)\b.{0,40}\b(?:unclear|untested|not\s+(?:studied|explored)|remains?)\b",
        "strong",
        "transfer left untested",
    ),
    _C(
        "reproducibility_gap",
        r"\breproduc\w+\b.{0,30}\b(?:remains?|is)\b.{0,20}\b(?:challenge|difficult|limited|poor)\b",
        "strong",
        "reproducibility named as an open problem",
    ),
    _C(
        "statistical_fragility",
        r"\bstatistical(?:ly)?\s+significan\w+\b.{0,40}\b(?:rarely|not|seldom|missing)\b",
        "strong",
        "significance testing rarely reported",
    ),
    _C(
        "baseline_missing",
        r"\black(?:s|ing)?\s+(?:of\s+)?(?:strong\s+|standard\s+|suitable\s+)?baselines?\b",
        "strong",
        "no strong baseline exists to compare against",
    ),
    _C(
        "mechanism_unexplained",
        r"\b(?:little|no)\s+(?:understanding|insight)\s+(?:of|into|about)\s+(?:why|how)\b",
        "strong",
        "no mechanistic understanding in the area",
    ),
    _C(
        "data_leakage",
        r"\b(?:benchmark|test[- ]set|evaluation)\s+(?:contamination|leakage)\b",
        "strong",
        "benchmark contamination is a live concern",
    ),
    _C(
        "theory_absent",
        r"\b(?:rarely|not)\s+(?:studied|understood|characteri[sz]ed)\s+theoretic\w*\b",
        "strong",
        "theory missing in the area",
    ),
    _C(
        "limitation_unacknowledged",
        r"\b(?:an?|the)\s+(?:important|critical|central|key)\s+open\s+(?:question|problem|challenge)\b",
        "strong",
        "the paper frames its question as open",
    ),
    _C(
        "method_underdescribed",
        r"\b(?:details?|implementation|design\s+choices?)\b.{0,40}\b(?:are|is)\s+(?:rarely|seldom|not)\s+"
        r"(?:reported|described|specified)\b",
        "strong",
        "method detail rarely reported in the area",
    ),
)

