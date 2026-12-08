"""Lexical registries: method families, evaluation settings, public benchmarks.

These tables are the *measurement instrument* for the gap matrix and overlap scoring.
They are plain keyword families, versioned here so that two runs of PaperScout on the
same corpus produce the same matrix. They make no claim about any individual paper;
detection is always reported with the matched phrase, so a reader can audit it.

Adding a family is a code change by design -- silently learning families from the corpus
would make the "red ocean vs candidate gap" comparison unstable across runs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "BENCHMARKS",
    "METHOD_FAMILIES",
    "SETTINGS",
    "detect_families",
    "detect_settings",
    "family_label",
    "is_survey",
    "primary_family",
    "setting_label",
]

METHOD_FAMILIES: dict[str, tuple[str, ...]] = {
    "retrieval_augmentation": (
        "retrieval augmented", "retrieval-augmented", "rag", "retriever", "dense retrieval",
        "sparse retrieval", "hybrid retrieval", "knowledge grounding", "external memory",
        "document retrieval", "passage retrieval",
    ),
    "prompting": (
        "prompt engineering", "prompting", "in-context learning", "few-shot prompting",
        "chain-of-thought", "chain of thought", "instruction prompting", "zero-shot prompting",
    ),
    "instruction_tuning": (
        "instruction tuning", "supervised fine-tuning", "fine-tuning", "finetuning",
        "parameter-efficient", "lora", "adapter tuning", "continued pretraining",
    ),
    "preference_optimization": (
        "rlhf", "reinforcement learning from human feedback", "dpo", "preference optimization",
        "reward model", "alignment", "constitutional",
    ),
    "reranking": (
        "reranker", "reranking", "re-ranking", "cross-encoder", "listwise", "relevance filtering",
    ),
    "efficiency": (
        "distillation", "pruning", "quantization", "compression", "sparse attention",
        "efficient attention", "memory footprint", "latency", "throughput", "inference cost",
    ),
    "uncertainty": (
        "uncertainty", "calibration", "calibrated", "conformal", "confidence estimation",
        "abstention", "selective prediction", "risk control",
    ),
    "decoding_control": (
        "decoding", "self-consistency", "beam search", "constrained decoding", "verifier",
        "self-reflection", "self-refine", "critique", "speculative decoding",
    ),
    "data_synthesis": (
        "synthetic data", "data augmentation", "data synthesis", "self-instruct",
        "distillation data", "curriculum", "data selection",
    ),
    "evaluation": (
        "benchmark", "evaluation suite", "evaluator", "metric", "leaderboard", "testbed",
        "human evaluation", "meta-evaluation",
    ),
    "theory": (
        "theoretical", "theory", "proof", "guarantee", "regret bound", "sample complexity",
        "identifiability", "convergence analysis",
    ),
    "agentic": (
        "agent", "agentic", "tool use", "tool-use", "planning", "multi-agent", "workflow",
    ),
    "multimodal": (
        "multimodal", "vision-language", "vision language", "image-text", "audio-text",
        "cross-modal", "video-language",
    ),
    "graph_structured": (
        "graph neural", "knowledge graph", "graph-based", "relational", "hypergraph",
        "structured prediction",
    ),
    "robustness": (
        "adversarial", "robustness", "out-of-distribution", "distribution shift", "ood",
        "corruption", "perturbation", "jailbreak", "attack",
    ),
    "privacy_security": (
        "differential privacy", "federated", "privacy", "membership inference", "watermark",
        "unlearning", "security",
    ),
    "causal": (
        "causal inference", "causal effect", "counterfactual", "instrumental variable",
        "confounding", "identification strategy",
    ),
    "interpretability": (
        "interpretability", "attribution", "explanation", "probing", "mechanistic",
        "saliency", "feature importance",
    ),
    "systems_serving": (
        "serving", "scheduling", "gpu", "kernel", "system design", "batching", "caching",
        "distributed inference",
    ),
    "long_context": (
        "long context", "long-context", "context window", "context extension", "memory bank",
        "token compression",
    ),
    "hallucination_detection": (
        "hallucination detection", "hallucination mitigation", "factuality evaluation",
        "faithfulness evaluation", "fact verification", "claim verification", "attribution",
        "citation verification", "groundedness", "unsupported claim", "hallucination",
    ),
    "survey": (
        "a survey", "survey of", "survey on", "systematic review", "literature review",
        "an overview", "overview of", "taxonomy of",
    ),
}

SETTINGS: dict[str, tuple[str, ...]] = {
    "zero_shot": ("zero-shot", "zero shot", "without training"),
    "few_shot": ("few-shot", "few shot", "in-context examples", "k-shot"),
    "cross_domain": (
        "cross-domain", "cross domain", "out-of-domain", "domain shift", "distribution shift",
        "unseen domain", "transfer",
    ),
    "long_context": ("long context", "long-context", "long document", "book-length"),
    "multilingual": ("multilingual", "cross-lingual", "low-resource language", "machine translation"),
    "multi_hop": ("multi-hop", "multi hop", "compositional question", "reasoning chain"),
    "resource_constrained": (
        "low-resource", "low resource", "edge device", "on-device", "consumer gpu",
        "memory-constrained", "budget",
    ),
    "real_time": ("real-time", "real time", "latency", "streaming", "online serving"),
    "human_evaluation": ("human evaluation", "human study", "expert annotation", "user study"),
    "adversarial": ("adversarial", "attack", "jailbreak", "poisoning"),
    "production": ("production", "deployed", "real-world deployment", "industry"),
    "standard_benchmark": ("benchmark", "leaderboard", "test set", "evaluation suite"),
}

BENCHMARKS: dict[str, tuple[str, ...]] = {
    "MMLU": ("mmlu", "massive multitask language understanding"),
    "BIG-bench": ("big-bench", "bigbench", "bbh"),
    "GSM8K": ("gsm8k", "grade school math"),
    "MATH": ("math benchmark", "competition mathematics", "hendrycks math"),
    "HumanEval": ("humaneval", "human eval"),
    "MBPP": ("mbpp", "mostly basic python"),
    "BEIR": ("beir",),
    "MS MARCO": ("ms marco", "msmarco"),
    "HotpotQA": ("hotpotqa", "hotpot qa"),
    "Natural Questions": ("natural questions", "naturalquestions", "nq dataset"),
    "TriviaQA": ("triviaqa", "trivia qa"),
    "SQuAD": ("squad",),
    "FEVER": ("fever",),
    "KILT": ("kilt",),
    "SciFact": ("scifact", "sci fact"),
    "PubMedQA": ("pubmedqa", "pubmed qa"),
    "MedQA": ("medqa",),
    "RAGTruth": ("ragtruth", "rag truth"),
    "GLUE": ("glue benchmark", "superglue", "super glue"),
    "ImageNet": ("imagenet",),
    "COCO": ("coco", "ms-coco"),
    "VQA": ("vqa", "visual question answering"),
    "CIFAR": ("cifar",),
    "WikiText": ("wikitext", "wiki text"),
    "The Pile": ("the pile", "pile dataset"),
    "HELM": ("helm", "holistic evaluation"),
    "SWE-bench": ("swe-bench", "swebench"),
    "MT-Bench": ("mt-bench", "mtbench"),
    "AlpacaEval": ("alpacaeval", "alpaca eval"),
    "TruthfulQA": ("truthfulqa", "truthful qa"),
    "HaluEval": ("halueval", "halu eval"),
    "FActScore": ("factscore", "fact score"),
    "LongBench": ("longbench", "long bench"),
    "AgentBench": ("agentbench",),
    "WebArena": ("webarena",),
}

_METHOD_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    family: tuple(re.compile(r"(?<![a-z0-9])" + re.escape(token) + r"(?![a-z0-9])", re.I) for token in tokens)
    for family, tokens in METHOD_FAMILIES.items()
}
_SETTING_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    setting: tuple(re.compile(re.escape(token), re.I) for token in tokens)
    for setting, tokens in SETTINGS.items()
}
_BENCH_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    name: tuple(re.compile(re.escape(token), re.I) for token in tokens)
    for name, tokens in BENCHMARKS.items()
}


@dataclass(frozen=True)
class Detection:
    """A matched lexical family plus the phrase that triggered it."""

    label: str
    phrase: str


def _detect(text: str, patterns: dict[str, tuple[re.Pattern[str], ...]]) -> list[Detection]:
    found: list[Detection] = []
    for label, compiled in patterns.items():
        for pattern in compiled:
            match = pattern.search(text)
            if match:
                found.append(Detection(label=label, phrase=match.group(0)))
                break
    return found


def detect_families(text: str) -> list[Detection]:
    """Method families present in a title+abstract."""
    return _detect(text, _METHOD_PATTERNS)


def detect_settings(text: str, *, include_benchmarks: bool = True) -> list[Detection]:
    """Evaluation settings and named benchmarks present in a title+abstract."""
    found = _detect(text, _SETTING_PATTERNS)
    if include_benchmarks:
        found.extend(_detect(text, _BENCH_PATTERNS))
    return found


def family_label(key: str) -> str:
    return key.replace("_", " ").title()


_SURVEY_TITLE_TOKENS = (
    "survey",
    "systematic review",
    "literature review",
    "overview",
    "tutorial",
    "primer",
)


def is_survey(title: str) -> bool:
    """True for survey/review papers.

    Title-based, because the method-family detector sees "Retrieval-Augmented ...: A
    Survey" as retrieval work (the method phrase comes first), which would let surveys
    dominate baselines and red-ocean counts.
    """
    lowered = title.lower()
    return any(token in lowered for token in _SURVEY_TITLE_TOKENS)


def primary_family(text: str) -> str | None:
    """The family whose trigger phrase appears earliest in the text.

    Used where a paper must be assigned to exactly one matrix row; earlier mention is a
    decent proxy for what the paper is *about*, and it is deterministic (no tie-breaking
    by dictionary order).
    """
    detections = detect_families(text)
    if not detections:
        return None
    lowered = text.lower()
    return min(detections, key=lambda detection: lowered.find(detection.phrase.lower())).label


def setting_label(key: str) -> str:
    return key.replace("_", " ").upper() if len(key) <= 4 else key.replace("_", " ").title()
