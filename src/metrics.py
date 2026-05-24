"""Evaluation metrics for ranked biomedical evidence lists."""

from __future__ import annotations

from typing import Any

import numpy as np


def precision_at_k(ranked_items: list[dict[str, Any]], relevant_ids: set[str], k: int) -> float:
    """Fraction of the top-k evidence items that are relevant."""
    top_k = ranked_items[:k]
    if not top_k:
        return 0.0
    relevant_count = sum(item["evidence_id"] in relevant_ids for item in top_k)
    return relevant_count / len(top_k)


def recall_at_k(ranked_items: list[dict[str, Any]], relevant_ids: set[str], k: int) -> float:
    """Fraction of all relevant evidence items found in the top-k results."""
    if not relevant_ids:
        return 0.0
    top_k = ranked_items[:k]
    relevant_count = sum(item["evidence_id"] in relevant_ids for item in top_k)
    return relevant_count / len(relevant_ids)


def mean_reciprocal_rank(ranked_items: list[dict[str, Any]], relevant_ids: set[str]) -> float:
    """Reciprocal rank of the first relevant evidence item."""
    for index, item in enumerate(ranked_items, start=1):
        if item["evidence_id"] in relevant_ids:
            return 1 / index
    return 0.0


def average_rank_of_relevant(
    ranked_items: list[dict[str, Any]],
    relevant_ids: set[str],
) -> float:
    """Average rank position of relevant evidence items."""
    ranks = [
        index
        for index, item in enumerate(ranked_items, start=1)
        if item["evidence_id"] in relevant_ids
    ]
    return float(np.mean(ranks)) if ranks else 0.0


def evaluate_ranking(
    ranked_items: list[dict[str, Any]],
    relevant_ids: list[str],
    k: int = 5,
) -> dict[str, float]:
    """Compute all demo metrics for one ranked list."""
    relevant_id_set = set(relevant_ids)

    return {
        f"Precision@{k}": round(precision_at_k(ranked_items, relevant_id_set, k), 4),
        f"Recall@{k}": round(recall_at_k(ranked_items, relevant_id_set, k), 4),
        "MRR": round(mean_reciprocal_rank(ranked_items, relevant_id_set), 4),
        "Average Rank": round(average_rank_of_relevant(ranked_items, relevant_id_set), 4),
    }
