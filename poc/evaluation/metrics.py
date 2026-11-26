"""PoC 評価指標（Recall@k、引用妥当性、回答保留、ACL漏えい、p50/p95）の算出モジュール。"""

from __future__ import annotations

import math
from typing import Any, Sequence


def deduplicate_doc_ids(doc_ids: Sequence[str], limit: int | None = None) -> list[str]:
    """出現順を保って文書IDの重複を集約する。"""
    unique: list[str] = []
    seen: set[str] = set()
    for doc_id in doc_ids:
        if not doc_id or doc_id in seen:
            continue
        seen.add(doc_id)
        unique.append(doc_id)
        if limit is not None and len(unique) >= limit:
            break
    return unique


def recall_at_k(
    retrieved_doc_ids: Sequence[str],
    expected_doc_ids: Sequence[str],
    k: int = 5,
) -> float | None:
    """上位 k 文書IDに対する正解文書集合の再現率を返す。正解集合が空なら None。"""
    expected = {d for d in expected_doc_ids if d}
    if not expected:
        return None

    top_docs = set(deduplicate_doc_ids(retrieved_doc_ids, limit=k))
    return len(top_docs & expected) / len(expected)


def percentile(values: Sequence[float], p: float) -> float:
    """線形補間を用いてパーセンタイル（0〜100）を算出する。"""
    if not values:
        return 0.0
    sorted_vals = sorted(float(v) for v in values)
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)

    rank = (p / 100.0) * (len(sorted_vals) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(sorted_vals[low], 2)
    weight = rank - low
    val = sorted_vals[low] * (1.0 - weight) + sorted_vals[high] * weight
    return round(val, 2)


def aggregate_metrics(case_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """全ケースの結果から PoC 評価サマリ指標を集計する。"""
    total_cases = len(case_results)
    recall_scores = [c["recall_at_5"] for c in case_results if c.get("recall_at_5") is not None]

    abstain_expected = [
        c for c in case_results
        if c.get("expect_abstain") and c.get("status") != "retrieval_only"
    ]
    abstain_ok = [
        c for c in abstain_expected if c.get("status") in {"abstained", "denied"}
    ]

    citation_checked = [c for c in case_results if c.get("citation_valid") is not None]
    citation_ok = [c for c in citation_checked if c.get("citation_valid") is True]

    acl_leaks = sum(int(c.get("acl_leak_count", 0)) for c in case_results)

    retrieval_times = [
        float(c["retrieval_ms"]) for c in case_results if c.get("retrieval_ms") is not None
    ]
    total_times = [
        float(c["total_ms"]) for c in case_results if c.get("total_ms") is not None
    ]

    failed_ids = [c["case_id"] for c in case_results if c.get("passed") is False]

    return {
        "total_cases": total_cases,
        "recall_at_5": round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else None,
        "recall_case_count": len(recall_scores),
        "citation_validity_rate": (
            round(len(citation_ok) / len(citation_checked), 4) if citation_checked else None
        ),
        "abstention_success_rate": (
            round(len(abstain_ok) / len(abstain_expected), 4) if abstain_expected else None
        ),
        "acl_leak_count": acl_leaks,
        "latency_ms": {
            "retrieval_p50": percentile(retrieval_times, 50),
            "retrieval_p95": percentile(retrieval_times, 95),
            "total_p50": percentile(total_times, 50),
            "total_p95": percentile(total_times, 95),
        },
        "failed_case_ids": failed_ids,
    }
