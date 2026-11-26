"""管理側で登録した規定値を、取得済みの根拠と照合する。"""

from __future__ import annotations

import json
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from rag.retriever import RetrievedChunk


CONFLICT_MESSAGE = "同じ適用条件の資料で記載が一致しないため、回答を保留します。正式な規定を確認してください。"
EVENT_DATE_CLARIFICATION_MESSAGE = "利用日によって条件が異なります。利用日を教えてください。"
AUDIENCE_CLARIFICATION_MESSAGE = "対象者の区分によって条件が異なります。どの区分についての照会ですか。"


def policy_question_key(question: str) -> str:
    """全角・半角と空白の差をそろえ、語句によるあいまい検索は行わない。"""
    return " ".join(unicodedata.normalize("NFKC", question).split())


@dataclass(frozen=True)
class RegisteredPolicyQuestion:
    """管理側で同義と確認した質問が参照する元の質問と根拠。"""

    question: str
    facts: Sequence[Mapping[str, Any]]


def load_registered_policy_facts(path: Path | None) -> dict[str, RegisteredPolicyQuestion]:
    """質問と管理側で登録した言い換えを、同じ根拠へ紐づける。"""
    if path is None:
        return {}
    with path.open(encoding="utf-8") as source:
        registry = json.load(source)

    questions: dict[str, list[dict[str, Any]]] = registry["questions"]
    resolved: dict[str, RegisteredPolicyQuestion] = {}
    for question, facts in questions.items():
        key = policy_question_key(question)
        if not key or key in resolved:
            raise ValueError(f"規定照会の質問が空または重複しています: {question}")
        resolved[key] = RegisteredPolicyQuestion(question, facts)

    for alias, question in registry.get("aliases", {}).items():
        key = policy_question_key(alias)
        if question not in questions:
            raise ValueError(f"言い換えの対応先が登録されていません: {question}")
        if not key or key in resolved:
            raise ValueError(f"規定照会の言い換えが空または重複しています: {alias}")
        resolved[key] = resolved[policy_question_key(question)]
    return resolved


def policy_evidence_precedence(
    facts: Sequence[tuple[str, Mapping[str, Any]]],
) -> tuple[bool, list[tuple[str, Mapping[str, Any]]]]:
    """同条件・同優先度の矛盾と、明示された劣後根拠を判定する。"""
    by_scope = defaultdict(list)
    for chunk_id, fact in facts:
        by_scope[fact["scope_key"]].append((chunk_id, fact))

    selected = []
    for group in by_scope.values():
        highest = max(fact["priority"] for _, fact in group)
        preferred = [(chunk_id, fact) for chunk_id, fact in group if fact["priority"] == highest]
        if len({fact["value"] for _, fact in preferred}) > 1:
            return True, []
        selected.extend(preferred)
    return False, selected


def review_registered_policy(
    facts: Sequence[Mapping[str, Any]], chunks: Sequence[RetrievedChunk], reference_date: str,
) -> tuple[str, Sequence[RetrievedChunk]]:
    """登録された適用期間と原文を照合し、不足や矛盾は生成前に判定する。"""
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    applicable = []
    for fact in facts:
        if reference_date < fact["effective_from"] or (
            fact["effective_to"] is not None and reference_date > fact["effective_to"]
        ):
            continue
        chunk = chunks_by_id.get(fact["chunk_id"])
        if chunk is None or chunk.document_id != fact["document_id"] or fact["source_text"] not in chunk.text:
            return "incomplete", ()
        applicable.append((chunk.chunk_id, fact))

    if not applicable:
        return "incomplete", ()
    conflict, selected = policy_evidence_precedence(applicable)
    if conflict:
        return "conflict", ()

    audience_facts = [fact for _, fact in selected if fact.get("audience")]
    if len({fact["audience"] for fact in audience_facts}) > 1 and len({
        fact["value"] for fact in audience_facts
    }) > 1:
        return "clarify_audience", ()

    dated_facts = [fact for _, fact in selected if fact.get("event_period")]
    if len({fact["event_period"] for fact in dated_facts}) > 1 and len({
        fact["value"] for fact in dated_facts
    }) > 1:
        return "clarify_event_date", ()

    if len(selected) == len(applicable):
        return "ready", chunks

    excerpts: dict[str, list[str]] = defaultdict(list)
    for chunk_id, fact in selected:
        excerpts[chunk_id].append(fact["source_text"])
    return "ready", [
        replace(chunk, text="\n".join(dict.fromkeys(excerpts[chunk.chunk_id])))
        for chunk in chunks if chunk.chunk_id in excerpts
    ]
