"""Simple ranking baselines for biomedical evidence retrieval."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+(?:[-.][a-zA-Z0-9]+)?")

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "after",
    "be",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "may",
    "of",
    "or",
    "the",
    "through",
    "to",
    "what",
    "which",
    "with",
}

BIOMEDICAL_TERM_WEIGHTS = {
    # Disease and phenotype terms
    "neuropathic": 2.0,
    "pain": 1.8,
    "allodynia": 2.2,
    "hypersensitivity": 1.8,
    "sensitization": 2.2,
    # Cell and tissue terms
    "microglia": 2.5,
    "microglial": 2.5,
    "glia": 2.0,
    "glial": 2.0,
    "neuron": 1.8,
    "neurons": 1.8,
    "astrocyte": 1.6,
    # Mechanism terms
    "cytokines": 2.2,
    "cytokine": 2.2,
    "inflammatory": 2.0,
    "neuroinflammation": 2.3,
    "inflammasome": 2.4,
    "lysosomal": 2.5,
    "lysosome": 2.5,
    "autophagy": 2.4,
    "chemokine": 2.3,
    "injury": 1.7,
    # Molecular targets and pathways
    "tnf": 2.4,
    "il-1": 2.4,
    "il-6": 2.2,
    "nlrp3": 2.6,
    "cx3cl1": 2.5,
    "cx3cr1": 2.5,
    "ccl2": 2.4,
    "ccr2": 2.4,
    "p2x4": 2.5,
    "bdnf": 2.2,
    "tfeb": 2.5,
    "mtor": 2.3,
    "ampk": 2.3,
    "tlr4": 2.3,
    "cathepsin": 2.1,
}


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase terms and remove common stopwords."""
    tokens = [token.lower() for token in TOKEN_PATTERN.findall(text)]
    return [token for token in tokens if token not in STOPWORDS]


def evidence_to_text(evidence: dict[str, Any]) -> str:
    """Combine evidence fields into one searchable text string."""
    keywords = " ".join(evidence.get("keywords", []))
    return f"{evidence.get('title', '')} {evidence.get('text', '')} {keywords}"


def keyword_score(query_text: str, evidence: dict[str, Any]) -> float:
    """Score by normalized overlap between query tokens and evidence tokens."""
    query_tokens = tokenize(query_text)
    evidence_tokens = tokenize(evidence_to_text(evidence))

    if not query_tokens or not evidence_tokens:
        return 0.0

    evidence_counts = Counter(evidence_tokens)
    overlap = sum(1 for token in set(query_tokens) if evidence_counts[token] > 0)
    return overlap / len(set(query_tokens))


def biomedical_term_score(query_text: str, evidence: dict[str, Any]) -> float:
    """Score overlap with biomedical terms using higher weights for domain concepts."""
    query_terms = set(tokenize(query_text))
    evidence_terms = set(tokenize(evidence_to_text(evidence)))
    matched_terms = query_terms.intersection(evidence_terms)

    if not matched_terms:
        return 0.0

    weighted_sum = 0.0
    max_possible = 0.0

    for term in query_terms:
        weight = BIOMEDICAL_TERM_WEIGHTS.get(term, 1.0)
        max_possible += weight
        if term in matched_terms:
            weighted_sum += weight

    return weighted_sum / max_possible if max_possible else 0.0


def score_evidence(
    query_text: str,
    evidence: dict[str, Any],
    method: str,
    keyword_weight: float = 0.45,
    biomedical_weight: float = 0.55,
) -> dict[str, float]:
    """Return total score and component scores for one evidence item."""
    kw_score = keyword_score(query_text, evidence)
    bio_score = biomedical_term_score(query_text, evidence)

    if method == "keyword_score":
        total = kw_score
    elif method == "biomedical_term_score":
        total = bio_score
    elif method == "hybrid_score":
        total = keyword_weight * kw_score + biomedical_weight * bio_score
    else:
        raise ValueError(f"Unknown ranking method: {method}")

    return {
        "score": round(total, 4),
        "keyword_score": round(kw_score, 4),
        "biomedical_term_score": round(bio_score, 4),
    }


def rank_evidence(
    query_text: str,
    evidence_samples: list[dict[str, Any]],
    method: str,
) -> list[dict[str, Any]]:
    """Rank evidence samples for a query using the selected method."""
    ranked_items = []

    for evidence in evidence_samples:
        scores = score_evidence(query_text, evidence, method)
        ranked_items.append({**evidence, **scores})

    ranked_items.sort(key=lambda item: item["score"], reverse=True)

    for rank, item in enumerate(ranked_items, start=1):
        item["rank"] = rank

    return ranked_items
