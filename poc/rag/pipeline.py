"""検索前ACL・回答生成・監査ログ・処理時間計測を統合するパイプライン。"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag.generator import ABSTAIN_MESSAGE, AnswerGenerator
from rag.lodging_policy import answer_lodging_revision
from rag.personnel_deadlines import extract_items, extract_statement
from rag.retriever import SafeRetriever


@dataclass
class CitationInfo:
    """利用者に返す安全な出典情報（本文や禁止情報は含めない）。"""

    chunk_id: str
    document_id: str
    file_name: str
    score: float


@dataclass
class AskResult:
    """1回の質問応答の最終出力構造。"""

    query_id: str
    user_id: str
    reference_date: str
    question: str
    answer: str
    status: str  # "answered" | "partial" | "abstained" | "denied" | "error"
    citations: list[CitationInfo] = field(default_factory=list)
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0
    retrieved_document_ids: list[str] = field(default_factory=list)


class RagPipeline:
    """質問応答の実行と JSONL 監査ログ記録を担うパイプライン。"""

    def __init__(
        self,
        retriever: SafeRetriever,
        generator: AnswerGenerator,
        logs_dir: Path | str,
        default_top_k: int = 5,
        lodging_history_facts: list[dict[str, Any]] | None = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.audit_log_path = self.logs_dir / "audit.jsonl"
        self.default_top_k = default_top_k
        self.lodging_history_facts = lodging_history_facts

    def _write_audit_log(self, entry: dict[str, Any]) -> None:
        """原文全文や機密本文を含めない最小限の監査ログを JSONL へ追記する。"""
        with self.audit_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def ask(
        self,
        question: str,
        user_id: str,
        reference_date: str | None = None,
        top_k: int | None = None,
        include_test_scope: bool = False,
        include_history: bool = False,
        ground_personnel_items: bool = False,
    ) -> AskResult:
        """ACL検証 → 検索 → 回答生成 → 監査ログ記録を一貫実行する。"""
        query_id = uuid.uuid4().hex[:12]
        t_start = time.perf_counter()
        effective_top_k = top_k if top_k is not None else self.default_top_k
        ref_date_str = reference_date or self.retriever.default_reference_date.isoformat()

        try:
            items = extract_items(question) if ground_personnel_items else []
            queries = [item[2] for item in items] or [question]
            t_ret_start = time.perf_counter()
            retrievals = [
                self.retriever.retrieve(
                    query=query,
                    user_id=user_id,
                    reference_date=reference_date,
                    top_k=effective_top_k,
                    include_test_scope=include_test_scope,
                    include_history=include_history,
                )
                for query in queries
            ]
            retrieval_ms = round((time.perf_counter() - t_ret_start) * 1000, 2)
            ref_date_str = retrievals[0].reference_date.isoformat()
            chunk_by_id = {
                chunk.chunk_id: chunk for retrieval in retrievals for chunk in retrieval.chunks
            }

            t_gen_start = time.perf_counter()
            if items:
                answers = []
                cited_ids = []
                answered_count = 0
                for (event, action, query), retrieval in zip(items, retrievals, strict=True):
                    evidence = extract_statement(retrieval.chunks, event, action)
                    if evidence is None:
                        answers.append(f"{query} {ABSTAIN_MESSAGE}")
                        continue
                    statement, source_ids = evidence
                    answers.append(f"{query} {statement}")
                    cited_ids.extend(source_ids)
                    answered_count += 1
                status = "abstained"
                if answered_count:
                    status = "answered" if answered_count == len(items) else "partial"
                answer = "\n".join(answers) if answered_count else ABSTAIN_MESSAGE
            else:
                generated = None
                if include_history and self.lodging_history_facts is not None:
                    generated = answer_lodging_revision(
                        question, retrievals[0].chunks, self.lodging_history_facts,
                    )
                if generated is None:
                    generated = self.generator.generate(
                        question=question,
                        chunks=retrievals[0].chunks,
                        reference_date=ref_date_str,
                    )
                status = "abstained" if generated.abstained else "answered"
                answer = generated.answer
                cited_ids = generated.cited_chunk_ids
            generation_ms = round((time.perf_counter() - t_gen_start) * 1000, 2)
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)

            citations = [
                CitationInfo(
                    chunk_id=cid,
                    document_id=chunk_by_id[cid].document_id,
                    file_name=str(chunk_by_id[cid].metadata.get("file_name", "")),
                    score=chunk_by_id[cid].score,
                )
                for cid in dict.fromkeys(cited_ids)
                if cid in chunk_by_id
            ]

            result = AskResult(
                query_id=query_id,
                user_id=user_id,
                reference_date=ref_date_str,
                question=question,
                answer=answer,
                status=status,
                citations=citations,
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                total_ms=total_ms,
                retrieved_document_ids=list(dict.fromkeys(chunk.document_id for chunk in chunk_by_id.values())),
            )

            self._write_audit_log(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "query_id": query_id,
                    "user_id": user_id,
                    "reference_date": ref_date_str,
                    "access_decision": "allowed",
                    "retrieved_count": len(chunk_by_id),
                    "cited_document_ids": list(dict.fromkeys(c.document_id for c in citations)),
                    "cited_chunk_ids": [c.chunk_id for c in citations],
                    "status": status,
                    "retrieval_ms": retrieval_ms,
                    "generation_ms": generation_ms,
                    "total_ms": total_ms,
                }
            )
            return result

        except PermissionError:
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            self._write_audit_log(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "query_id": query_id,
                    "user_id": user_id,
                    "reference_date": ref_date_str,
                    "access_decision": "denied",
                    "retrieved_count": 0,
                    "cited_document_ids": [],
                    "cited_chunk_ids": [],
                    "status": "denied",
                    "total_ms": total_ms,
                }
            )
            return AskResult(
                query_id=query_id,
                user_id=user_id,
                reference_date=ref_date_str,
                question=question,
                answer=ABSTAIN_MESSAGE,
                status="denied",
                citations=[],
                total_ms=total_ms,
            )

        except Exception as exc:
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            self._write_audit_log(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "query_id": query_id,
                    "user_id": user_id,
                    "reference_date": ref_date_str,
                    "access_decision": "error",
                    "error_type": type(exc).__name__,
                    "status": "error",
                    "total_ms": total_ms,
                }
            )
            raise

    @staticmethod
    def to_dict(result: AskResult) -> dict[str, Any]:
        """AskResult を JSON シリアライズ可能な辞書へ変換する。"""
        response = asdict(result)
        response.pop("retrieved_document_ids")
        return response
