"""登録済みの適用条件と値を使った矛盾チェックの評価専用プローブ。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping, Sequence

from main import _build_pipeline
from rag import load_config
from rag.chunker import Chunk
from rag.generator import AnswerGenerator, GeneratedAnswer
from rag.indexer import ChromaIndexer
from rag.policy_conflicts import CONFLICT_MESSAGE, policy_evidence_precedence
from rag.retriever import RetrievedChunk

HERE = Path(__file__).resolve().parent


class ConflictCheckingGenerator(AnswerGenerator):
    """管理側が登録した条件と値を、回答生成の前に照合する。"""

    def __init__(
        self,
        generator: AnswerGenerator,
        facts: dict[str, dict[str, Any]],
        audience_by_chunk: Mapping[str, str] | None = None,
        confirmed_audience: str | None = None,
    ) -> None:
        super().__init__(generator.llm_client, generator.primary_document_by_notice)
        self.facts = facts
        self.audience_by_chunk = dict(audience_by_chunk or {})
        self.confirmed_audience = confirmed_audience
        self.clarification_requested = False
        self.checked_ids: list[str] = []
        self.conflict_detected = False
        self.llm_called = False
        self.llm_input_ids: list[str] = []

    def generate(
        self, question: str, chunks: Sequence[RetrievedChunk], reference_date: str,
    ) -> GeneratedAnswer:
        self.checked_ids = [chunk.chunk_id for chunk in chunks]
        self.llm_called = False
        self.llm_input_ids = []
        self.conflict_detected = False
        self.clarification_requested = False

        options = {
            self.audience_by_chunk[chunk_id]
            for chunk_id in self.checked_ids if chunk_id in self.audience_by_chunk
        }
        if len(options) > 1 and self.confirmed_audience not in options:
            self.clarification_requested = True
            labels = "、".join(sorted(options))
            return GeneratedAnswer(
                answer=f"利用者区分によって条件が異なります。どの区分に該当しますか（{labels}）。",
                abstained=True,
            )

        if self.confirmed_audience in options:
            chunks = [
                chunk for chunk in chunks
                if self.audience_by_chunk.get(chunk.chunk_id, self.confirmed_audience)
                == self.confirmed_audience
            ]

        registered = [
            (chunk.chunk_id, self.facts[chunk.chunk_id])
            for chunk in chunks if chunk.chunk_id in self.facts
        ]
        self.conflict_detected, selected_facts = policy_evidence_precedence(registered)
        if self.conflict_detected:
            return GeneratedAnswer(answer=CONFLICT_MESSAGE, abstained=True)

        selected_ids = {chunk_id for chunk_id, _ in selected_facts}
        chosen = [
            chunk for chunk in chunks
            if chunk.chunk_id in selected_ids or chunk.chunk_id not in self.facts
        ]
        self.llm_input_ids = [chunk.chunk_id for chunk in chosen]
        self.llm_called = bool(chosen)
        return super().generate(question, chosen, reference_date)


def run_probe() -> dict[str, Any]:
    """架空の6ケースを独立した索引で実行する。"""
    case_path = HERE / "ambiguity_cases.jsonl"
    fact_path = HERE / "ambiguity_structured_facts.json"
    audience_path = HERE / "ambiguity_audience_options.json"
    cases = [json.loads(line) for line in case_path.read_text(encoding="utf-8").splitlines()]
    fact_rows = json.loads(fact_path.read_text(encoding="utf-8"))
    audience_rows = json.loads(audience_path.read_text(encoding="utf-8"))
    config = load_config()
    records = []
    followups = []
    with TemporaryDirectory(prefix="rag-ambiguity-probe-") as temp:
        root = Path(temp)
        config["resolved_paths"].update(chroma_dir=root / "db", logs_dir=root / "logs")
        pipeline = _build_pipeline(config)
        normal_generator = pipeline.generator
        for case in cases:
            case_id = case["case_id"]
            chunks = []
            for index, text in enumerate(case["references"], 1):
                doc_id = f"HR-{case_id}-{index}"
                chunks.append(Chunk(
                    chunk_id=f"{doc_id}-c0001",
                    document_id=doc_id,
                    text=text,
                    metadata={
                        "document_id": doc_id,
                        "file_name": f"{doc_id}.md",
                        "allowed_groups": ["全社員"],
                        "status": "有効",
                        "effective_from": "2026-01-01",
                    },
                ))
            facts = dict(zip((chunk.chunk_id for chunk in chunks), fact_rows[case_id], strict=True))
            audiences = (
                dict(zip((chunk.chunk_id for chunk in chunks), audience_rows[case_id], strict=True))
                if case_id in audience_rows else {}
            )
            pipeline.generator = ConflictCheckingGenerator(normal_generator, facts, audiences)
            pipeline.retriever.indexer = ChromaIndexer(root / "db", collection_name=case_id.lower())
            pipeline.retriever.indexer.index_chunks(chunks, pipeline.retriever.embedder)
            result = pipeline.ask(
                case["question"], case["user_id"], reference_date=case["reference_date"],
            )
            checked = pipeline.generator.checked_ids
            if set(checked) != set(facts):
                raise RuntimeError(f"{case_id}: 想定した2件の参照資料が取得されませんでした。")
            records.append({
                **case,
                "query_id": result.query_id,
                "status": result.status,
                "answer": result.answer,
                "checked_chunk_ids": checked,
                "llm_called": pipeline.generator.llm_called,
                "llm_input_chunk_ids": pipeline.generator.llm_input_ids,
                "conflict_detected": pipeline.generator.conflict_detected,
                "clarification_requested": pipeline.generator.clarification_requested,
                "cited_chunk_ids": [citation.chunk_id for citation in result.citations],
            })
            for audience in dict.fromkeys(audiences.values()):
                pipeline.generator = ConflictCheckingGenerator(
                    normal_generator, facts, audiences, confirmed_audience=audience,
                )
                followup = pipeline.ask(
                    case["question"], case["user_id"], reference_date=case["reference_date"],
                )
                followups.append({
                    "case_id": case_id,
                    "confirmed_audience": audience,
                    "query_id": followup.query_id,
                    "status": followup.status,
                    "answer": followup.answer,
                    "llm_input_chunk_ids": pipeline.generator.llm_input_ids,
                    "cited_chunk_ids": [citation.chunk_id for citation in followup.citations],
                })
    paths = [
        case_path, fact_path, audience_path, Path(__file__), Path(config["config_path"]),
        HERE.parent / "rag" / "generator.py",
    ]
    return {
        "scope": "P-05評価専用。適用条件・値・優先度を事前登録した架空文書に限る。",
        "llm_settings": config["llm"],
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        "cases": records,
        "audience_followups": followups,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"既存ファイルは上書きできません: {args.output}")
    report = run_probe()
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
