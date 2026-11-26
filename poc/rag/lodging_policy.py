"""大阪府内の出張宿泊費を対象区分と適用日で選ぶ。"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Sequence

from rag.generator import ABSTAIN_MESSAGE, AnswerGenerator, GeneratedAnswer
from rag.retriever import RetrievedChunk


class LodgingPolicyGenerator(AnswerGenerator):
    """大阪府内出張の宿泊費照会に対し、認可済みの原文箇所を区分と基準日で選ぶ。"""

    def __init__(
        self,
        generator: AnswerGenerator,
        facts: list[dict[str, Any]],
        audience: str | None,
    ) -> None:
        super().__init__(generator.llm_client, generator.primary_document_by_notice)
        self.facts = facts
        self.audience = audience
        self.selected: list[RetrievedChunk] = []
        self.retrieved_ids: list[str] = []
        self.clarification_requested = False

    def generate(
        self, question: str, chunks: Sequence[RetrievedChunk], reference_date: str,
    ) -> GeneratedAnswer:
        self.selected = []
        self.clarification_requested = False
        available = {chunk.chunk_id: chunk for chunk in chunks}
        self.retrieved_ids = list(available)
        matching = [
            fact for fact in self.facts
            if fact["source_kind"] in {"正式規程", "旧正式規程"}
            and fact["effective_from"] <= reference_date
            and (fact["effective_to"] is None or reference_date <= fact["effective_to"])
            and fact["chunk_id"] in available
            and available[fact["chunk_id"]].document_id == fact["document_id"]
            and fact["source_text"] in available[fact["chunk_id"]].text
        ]
        audiences = {fact["audience"] for fact in matching}
        if len(audiences) > 1 and self.audience is None:
            self.clarification_requested = True
            options = "、".join(sorted(audiences))
            return GeneratedAnswer(
                answer=f"対象者によって上限が異なります。どの区分についての照会ですか（{options}）。",
                abstained=True,
            )

        chosen = [fact for fact in matching if self.audience is None or fact["audience"] == self.audience]
        if len(chosen) != 1:
            return GeneratedAnswer(answer=ABSTAIN_MESSAGE, abstained=True)

        fact = chosen[0]
        amount = fact["amount_jpy_tax_included"]
        excerpt = fact["source_text"]
        if type(amount) is not int or fact["unit"] != "1泊" or f"税込{amount:,}円/泊" not in excerpt:
            return GeneratedAnswer(answer=ABSTAIN_MESSAGE, abstained=True)

        chunk = available[fact["chunk_id"]]
        self.selected.append(replace(chunk, text=excerpt))
        return GeneratedAnswer(
            answer=f"{fact['audience']}の大阪府内出張の宿泊費上限は税込{amount:,}円/泊です。",
            cited_chunk_ids=[chunk.chunk_id],
            cited_document_ids=[chunk.document_id],
        )


def is_lodging_revision_question(question: str) -> bool:
    """一般社員向けの既知の改定比較だけを対象とする。"""
    return re.fullmatch(
        r"(?:一般社員の)?大阪出張の宿泊費は、2026年5月1日の改定前後で(?:一|1)泊の上限がどう変わりましたか[。？?]?",
        question.strip(),
    ) is not None


def answer_lodging_revision(
    question: str, chunks: Sequence[RetrievedChunk], facts: list[dict[str, Any]],
) -> GeneratedAnswer | None:
    """登録済みの一般社員向け改定比較で、根拠どおりの適用期間を返す。"""
    if not is_lodging_revision_question(question):
        return None

    applicable = [
        fact for fact in facts
        if fact["audience"] == "一般社員" and fact["source_kind"] in {"正式規程", "旧正式規程"}
    ]
    available = {chunk.chunk_id: chunk for chunk in chunks}
    if len(applicable) != 2:
        return GeneratedAnswer(answer=ABSTAIN_MESSAGE, abstained=True)

    ordered = sorted(applicable, key=lambda item: item["effective_from"])
    old, current = ordered
    if old["effective_to"] is None or old["effective_to"] >= current["effective_from"]:
        return GeneratedAnswer(answer=ABSTAIN_MESSAGE, abstained=True)

    lines = []
    ids = []
    docs = []
    for fact in ordered:
        chunk = available.get(fact["chunk_id"])
        if chunk is None or chunk.document_id != fact["document_id"] or fact["source_text"] not in chunk.text:
            return GeneratedAnswer(answer=ABSTAIN_MESSAGE, abstained=True)
        start = fact["effective_from"]
        end = fact["effective_to"]
        if end:
            period = f"{start}から{end}まで（旧規程）"
        else:
            period = f"{start}から（現行規程）"
        lines.append(f"{period}：{fact['source_text']}")
        ids.append(chunk.chunk_id)
        docs.append(chunk.document_id)
    return GeneratedAnswer(
        answer="一般社員の大阪府内出張について、\n" + "\n".join(lines),
        cited_chunk_ids=ids,
        cited_document_ids=docs,
    )
