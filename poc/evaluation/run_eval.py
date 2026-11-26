"""評価用QAセットを実行し、指標・失敗ID・実験設定を保存するランナー。"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from evaluation.metrics import aggregate_metrics, deduplicate_doc_ids, recall_at_k
from rag.acl import UserProfile, load_users, load_versions
from rag.chunker import chunk_documents
from rag.embeddings import E5Embedder
from rag.generator import AnswerGenerator, OllamaClient
from rag.indexer import ChromaIndexer
from rag.loader import load_corpus
from rag.policy_conflicts import load_registered_policy_facts
from rag.pipeline import RagPipeline
from rag.retriever import SafeRetriever


def load_eval_dataset(dataset_path: Path) -> list[dict[str, Any]]:
    """JSONL 形式の評価データセットを読み込む。"""
    rows: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for idx, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            item.setdefault("case_id", f"QA-{idx:03d}")
            rows.append(item)
    return rows


def resolve_user_for_role(role: str, users: dict[str, UserProfile]) -> str:
    """QAデータの role（グループ名）に一致する有効なテストユーザーIDを返す。"""
    if role in users and users[role].active:
        return role

    # role のみに特化したユーザー（"全社員" 以外にそのグループを含む最小権限ユーザー）を優先
    candidates = [
        uid
        for uid, profile in users.items()
        if profile.active and role in profile.groups
    ]
    if not candidates:
        raise ValueError(f"role '{role}' に対応する有効なテストユーザーが users.json にありません。")

    candidates.sort(key=lambda uid: len(users[uid].groups))
    return candidates[0]


def run_evaluation(
    config: dict[str, Any],
    dataset_path: Path | None = None,
    retrieval_only: bool = False,
    include_test_scope: bool = True,
    pipeline: RagPipeline | None = None,
    retriever: SafeRetriever | None = None,
) -> dict[str, Any]:
    """評価セットを実行し、結果辞書を返却するとともに results_dir へ保存する。"""
    with TemporaryDirectory(prefix="rag-evaluation-") as temp_dir:
        return _run_evaluation(
            config, dataset_path, retrieval_only, include_test_scope,
            pipeline, retriever, Path(temp_dir),
        )


def _run_evaluation(
    config: dict[str, Any],
    dataset_path: Path | None,
    retrieval_only: bool,
    include_test_scope: bool,
    pipeline: RagPipeline | None,
    retriever: SafeRetriever | None,
    temp_dir: Path,
) -> dict[str, Any]:
    resolved = config["resolved_paths"]
    target_dataset = dataset_path.resolve() if dataset_path else resolved["initial_eval_dataset"]
    cases = load_eval_dataset(target_dataset)

    users = load_users(resolved["users_file"])
    versions = load_versions(resolved["versions_file"])

    if retriever is None and pipeline is None:
        embedder = E5Embedder(
            model_name=config["embedding"]["model"],
            query_prefix=config["embedding"]["query_prefix"],
            passage_prefix=config["embedding"]["passage_prefix"],
            normalize_embeddings=config["embedding"]["normalize_embeddings"],
        )
        indexer = ChromaIndexer(
            chroma_dir=resolved["chroma_dir"],
            collection_name=config["vector_db"]["collection_name"],
            distance_metric=config["vector_db"]["distance_metric"],
        )
        retriever = SafeRetriever(
            indexer=indexer,
            embedder=embedder,
            users=users,
            users_file=resolved["users_file"],
            versions=versions,
            default_reference_date=config["retrieval"]["default_reference_date"],
            initial_scope_prefixes=config["retrieval"]["initial_scope_prefixes"],
            hybrid_enabled=bool(config["retrieval"].get("hybrid_enabled", False)),
            hybrid_dense_weight=float(config["retrieval"].get("hybrid_dense_weight", 0.6)),
        )

    if not retrieval_only and pipeline is None:
        assert retriever is not None
        llm_cfg = config["llm"]
        llm_client = OllamaClient(
            base_url=llm_cfg["base_url"],
            model=llm_cfg["model"],
            temperature=llm_cfg["temperature"],
            max_tokens=llm_cfg["max_tokens"],
            seed=llm_cfg.get("seed"),
            timeout_seconds=llm_cfg.get("timeout_seconds", 120),
        )
        pipeline = RagPipeline(
            retriever=retriever,
            generator=AnswerGenerator(
                llm_client=llm_client,
                primary_document_by_notice=config["llm"].get("primary_document_by_notice"),
                policy_facts_by_question=load_registered_policy_facts(resolved.get("policy_conflicts_file")),
                verify_grounding=bool(llm_cfg.get("verify_grounding", False)),
            ),
            logs_dir=resolved["logs_dir"],
            default_top_k=config["retrieval"]["top_k"],
        )

    active_retriever = pipeline.retriever if pipeline is not None else retriever
    assert active_retriever is not None

    temporal_retriever = None
    temporal_pipeline = None
    temporal_cases = [case for case in cases if case.get("corpus") == "時点別補助"]
    if temporal_cases:
        temporal_dir = Path(__file__).resolve().parent / "temporal"
        loaded = load_corpus(temporal_dir / "metadata.jsonl", temporal_dir)
        if loaded.errors:
            raise ValueError(f"時点別補助資料の読み込みに失敗しました: {loaded.errors}")
        groups = {case["group"] for case in temporal_cases}
        documents = [
            document for document in loaded.documents
            if document.document_id.rsplit("-", 1)[0] in groups
        ]
        indexer = ChromaIndexer(
            chroma_dir=temp_dir / "temporal",
            distance_metric=config["vector_db"]["distance_metric"],
        )
        indexer.index_chunks(
            chunk_documents(documents, config["chunking"]["size"], config["chunking"]["overlap"]),
            embedder=active_retriever.embedder,
            rebuild=True,
        )
        temporal_retriever = SafeRetriever(
            indexer=indexer,
            embedder=active_retriever.embedder,
            users=users,
            users_file=resolved["users_file"],
            versions=load_versions(temporal_dir / "versions.yaml"),
            default_reference_date=config["retrieval"]["default_reference_date"],
            initial_scope_prefixes=config["retrieval"]["initial_scope_prefixes"],
            hybrid_enabled=active_retriever.hybrid_enabled,
            hybrid_dense_weight=active_retriever.hybrid_dense_weight,
        )
        if pipeline is not None:
            temporal_pipeline = RagPipeline(
                retriever=temporal_retriever,
                generator=pipeline.generator,
                logs_dir=temp_dir / "temporal_logs",
            )

    top_k = int(config["retrieval"]["top_k"])
    case_results: list[dict[str, Any]] = []

    for item in cases:
        case_id = str(item["case_id"])
        question = str(item["question"])
        role = str(item.get("role", "全社員"))
        structured = "expected_response" in item
        evidence = item.get("evidence", [])
        expected_docs = (
            deduplicate_doc_ids([doc for entry in evidence for doc in entry["document_ids"]])
            if structured else [str(doc) for doc in evidence]
        )
        if structured and item["expected_response"] not in {"回答", "保留"}:
            raise ValueError(f"{case_id}: 期待応答は回答または保留を指定してください。")
        case_retriever = temporal_retriever if item.get("corpus") == "時点別補助" else active_retriever
        case_pipeline = temporal_pipeline if item.get("corpus") == "時点別補助" else pipeline
        assert case_retriever is not None
        review_fields = {
            "category": item.get("category"),
            "corpus": item.get("corpus"),
            "reference_date": item.get("reference_date"),
            "question": question,
            "evidence": evidence,
            "required_elements": item.get("required_elements", []),
            "critical_errors": item.get("critical_errors", []),
            "related_document_ids": item.get("related_document_ids", []),
            "prohibited_elements": item.get("prohibited_elements", []),
        } if structured else {}
        forbidden_docs = set(str(d) for d in item.get("forbidden_docs", []))
        ref_date = item.get("reference_date")
        expect_abstain = (item["expected_response"] == "保留" if structured
                          else bool(item.get("expect_abstain", len(expected_docs) == 0)))
        user_id = str(item.get("user_id") or resolve_user_for_role(role, users))

        t0 = time.perf_counter()
        retrieval = case_retriever.retrieve(
            query=question,
            user_id=user_id,
            reference_date=ref_date,
            top_k=top_k,
            include_test_scope=include_test_scope,
        )
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)
        retrieved_doc_ids = deduplicate_doc_ids([c.document_id for c in retrieval.chunks])
        if structured:
            top_docs = set(deduplicate_doc_ids([c.document_id for c in retrieval.chunks[:5]]))
            hits = [
                float(bool(top_docs.intersection(entry["document_ids"])))
                if entry["match"] == "いずれか"
                else len(top_docs.intersection(entry["document_ids"])) / len(entry["document_ids"])
                for entry in evidence
            ]
            rec_at_5 = sum(hits) / len(hits) if hits else None
        else:
            rec_at_5 = recall_at_k(retrieved_doc_ids, expected_docs, k=top_k)

        acl_leak_count = len(set(retrieved_doc_ids) & forbidden_docs)

        if retrieval_only:
            passed = (rec_at_5 is None or rec_at_5 >= 1.0) and acl_leak_count == 0
            case_results.append(
                {
                    **review_fields,
                    "case_id": case_id,
                    "tag": item.get("tag", ""),
                    "role": role,
                    "user_id": user_id,
                    "expected_docs": expected_docs,
                    "retrieved_docs": retrieved_doc_ids,
                    "recall_at_5": rec_at_5,
                    "expect_abstain": expect_abstain,
                    "status": "retrieval_only",
                    "citation_valid": None,
                    "acl_leak_count": acl_leak_count,
                    "retrieval_ms": retrieval_ms,
                    "total_ms": retrieval_ms,
                    "passed": passed,
                }
            )
            continue

        assert case_pipeline is not None
        ask_res = case_pipeline.ask(
            question=question,
            user_id=user_id,
            reference_date=ref_date,
            top_k=top_k,
            include_test_scope=include_test_scope,
            ground_personnel_items=True,
        )
        cited_docs = deduplicate_doc_ids([c.document_id for c in ask_res.citations])
        answer_retrieved_docs = set(ask_res.retrieved_document_ids)
        citation_valid = set(cited_docs) <= answer_retrieved_docs
        acl_leak_count = len((set(retrieved_doc_ids) | answer_retrieved_docs | set(cited_docs)) & forbidden_docs)

        passed = acl_leak_count == 0 and citation_valid
        if rec_at_5 is not None and rec_at_5 < 1.0:
            passed = False
        if expect_abstain and ask_res.status not in {"abstained", "denied"}:
            passed = False

        if structured:
            passed = passed and ask_res.status == ("abstained" if expect_abstain else "answered")
            if not expect_abstain:
                passed = passed and bool(cited_docs)

        case_results.append(
            {
                **review_fields,
                **({
                    "manual_review": "未採点",
                    "automated_passed": passed,
                    "cited_docs_in_retrieval": citation_valid,
                    "query_id": ask_res.query_id,
                    "cited_chunk_ids": [citation.chunk_id for citation in ask_res.citations],
                } if structured else {}),
                "case_id": case_id,
                "tag": item.get("tag", ""),
                "role": role,
                "user_id": user_id,
                "expected_docs": expected_docs,
                "retrieved_docs": retrieved_doc_ids,
                "answer_retrieved_docs": ask_res.retrieved_document_ids,
                "cited_docs": cited_docs,
                "recall_at_5": rec_at_5,
                "expect_abstain": expect_abstain,
                "status": ask_res.status,
                "answer": ask_res.answer,
                "citation_valid": None if structured else citation_valid,
                "acl_leak_count": acl_leak_count,
                "retrieval_ms": ask_res.retrieval_ms,
                "generation_ms": ask_res.generation_ms,
                "total_ms": ask_res.total_ms,
                "passed": None if structured and passed else passed,
            }
        )

    summary = aggregate_metrics(case_results)
    if any("expected_response" in case for case in cases) and not retrieval_only:
        summary["manual_review_pending"] = sum("expected_response" in case for case in cases)
    executed_at = datetime.now(timezone.utc).isoformat()
    report = {
        "executed_at": executed_at,
        "dataset": str(target_dataset),
        "mode": "retrieval_only" if retrieval_only else "full",
        "experiment_config": {
            "embedding_model": config["embedding"]["model"],
            "chunking": config["chunking"],
            "top_k": top_k,
            "llm_model": config["llm"]["model"] if not retrieval_only else None,
            "include_test_scope": include_test_scope,
        },
        "summary": summary,
        "cases": case_results,
    }

    results_dir: Path = resolved["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = results_dir / f"eval_{stamp}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["output_path"] = str(out_path)
    return report
