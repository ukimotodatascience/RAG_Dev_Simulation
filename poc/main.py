"""社内RAG PoC CLI エントリポイント（ingest / ask / evaluate）。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

POC_ROOT = Path(__file__).resolve().parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from evaluation.run_eval import run_evaluation
from rag import load_config
from rag.acl import load_users, load_versions
from rag.chunker import chunk_documents
from rag.cli_slots import CliBusyError, cli_slot
from rag.embeddings import E5Embedder
from rag.generator import AnswerGenerator, OllamaClient
from rag.indexer import ChromaIndexer
from rag.loader import load_corpus
from rag.lodging_policy import LodgingPolicyGenerator, is_lodging_revision_question
from rag.policy_conflicts import load_registered_policy_facts
from rag.pipeline import RagPipeline
from rag.retriever import SafeRetriever


def cmd_ingest(rebuild: bool = False, *, config: dict | None = None) -> int:
    """文書を読み込み、チャンク化・埋め込み・ChromaDB登録を実行して結果を出力する。"""
    started = time.perf_counter()
    config = load_config() if config is None else config
    resolved = config["resolved_paths"]

    load_result = load_corpus(
        metadata_file=resolved["metadata_file"],
        data_dir=resolved["data_dir"],
        allowed_extensions=set(config["ingest"]["allowed_extensions"]),
        extraction_limits=config["ingest"].get("extraction_limits"),
    )

    chunks = chunk_documents(
        documents=load_result.documents,
        chunk_size=config["chunking"]["size"],
        overlap=config["chunking"]["overlap"],
    )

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
    # 全件取り込みでは、削除されたチャンクと古いACL属性をコレクションから除去する。
    indexed_chunks = indexer.index_chunks(chunks, embedder=embedder, rebuild=True)
    elapsed = round(time.perf_counter() - started, 3)

    summary = {
        "total_records": load_result.total_records,
        "loaded_documents": len(load_result.documents),
        "failed_documents": len(load_result.errors),
        "indexed_chunks": indexed_chunks,
        "collection_count": indexer.count(),
        "rebuild": True,
        "embedding_model": config["embedding"]["model"],
        "chunking": config["chunking"],
        "elapsed_seconds": elapsed,
        "errors": [
            {
                "document_id": e.document_id,
                "relative_path": e.relative_path,
                "reason": e.reason,
            }
            for e in load_result.errors
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _build_pipeline(config: dict) -> RagPipeline:
    """設定から検索・生成パイプラインを構築する。"""
    resolved = config["resolved_paths"]
    users = load_users(resolved["users_file"])
    versions = load_versions(resolved["versions_file"])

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
        versions=versions,
        users_file=resolved["users_file"],
        default_reference_date=config["retrieval"]["default_reference_date"],
        initial_scope_prefixes=config["retrieval"]["initial_scope_prefixes"],
        hybrid_enabled=bool(config["retrieval"].get("hybrid_enabled", False)),
        hybrid_dense_weight=float(config["retrieval"].get("hybrid_dense_weight", 0.6)),
    )
    llm_cfg = config["llm"]
    llm_client = OllamaClient(
        base_url=llm_cfg["base_url"],
        model=llm_cfg["model"],
        temperature=llm_cfg["temperature"],
        max_tokens=llm_cfg["max_tokens"],
        seed=llm_cfg.get("seed"),
        timeout_seconds=llm_cfg.get("timeout_seconds", 120),
    )
    return RagPipeline(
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


def cmd_ask(
    user_id: str,
    reference_date: str | None = None,
    question: str | None = None,
    include_test_scope: bool = False,
    include_history: bool = False,
    lodging_policy: bool = False,
    audience: str | None = None,
) -> int:
    """質問応答を実行し、回答・参照元・処理時間をJSON出力する。"""
    if audience is not None and not lodging_policy:
        print("--audience は --lodging-policy と一緒に指定してください。", file=sys.stderr)
        return 2
    if lodging_policy and include_history:
        print("--lodging-policy で過去の規程を確認する場合は --date を指定してください。", file=sys.stderr)
        return 2

    try:
        config = load_config()
        cli_config = config.get("cli", {})
        max_characters = cli_config.get("max_question_characters", 1000)
        raw_question = question
        if not raw_question:
            if sys.stdin.isatty():
                print("質問を入力してください: ", end="", flush=True)
            raw_question = sys.stdin.read(max_characters + 1) if not sys.stdin.isatty() else sys.stdin.readline(max_characters + 2)
            if sys.stdin.isatty():
                raw_question = raw_question.removesuffix("\n")
        if len(raw_question) > max_characters:
            print("質問が文字数の上限を超えています。", file=sys.stderr)
            return 1
        q = raw_question.strip()
        if not q:
            print("質問が空です。", file=sys.stderr)
            return 1

        with cli_slot(
            config["resolved_paths"]["logs_dir"] / "cli_slots",
            cli_config.get("concurrent_requests", 2),
            cli_config.get("wait_seconds", 5),
        ):
            pipeline = _build_pipeline(config)
            if lodging_policy or (include_history and is_lodging_revision_question(q)):
                path = config["resolved_paths"]["lodging_policy_facts"]
                facts = json.loads(path.read_text(encoding="utf-8"))["records"]
                if lodging_policy:
                    pipeline.generator = LodgingPolicyGenerator(pipeline.generator, facts, audience)
                else:
                    pipeline.lodging_history_facts = facts
            result = pipeline.ask(
                question=q,
                user_id=user_id,
                reference_date=reference_date,
                include_test_scope=include_test_scope,
                include_history=include_history,
                ground_personnel_items=not lodging_policy,
            )
    except CliBusyError:
        print("実行枠の待機時間を超えました。", file=sys.stderr)
        return 1
    except Exception:
        print("質問の処理中にエラーが発生しました。", file=sys.stderr)
        return 1
    print(json.dumps(RagPipeline.to_dict(result), ensure_ascii=False, indent=2))
    return 0


def cmd_evaluate(
    dataset: str | None = None,
    retrieval_only: bool = False,
    include_test_scope: bool = True,
) -> int:
    """評価セットを実行し、指標サマリと保存先を出力する。"""
    config = load_config()
    dataset_path = Path(dataset) if dataset else None
    report = run_evaluation(
        config=config,
        dataset_path=dataset_path,
        retrieval_only=retrieval_only,
        include_test_scope=include_test_scope,
    )
    output = {
        "executed_at": report["executed_at"],
        "mode": report["mode"],
        "dataset": report["dataset"],
        "experiment_config": report["experiment_config"],
        "summary": report["summary"],
        "output_path": report["output_path"],
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """CLI 引数パーサを構築する。"""
    parser = argparse.ArgumentParser(description="社内RAG PoC CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="文書をインデックスへ登録する")
    ingest_parser.add_argument(
        "--rebuild",
        action="store_true",
        help="互換オプション。指定の有無にかかわらず全件を再構築する",
    )

    ask_parser = subparsers.add_parser("ask", help="質問応答を実行する")
    ask_parser.add_argument("--user", required=True, help="テストユーザーID")
    ask_parser.add_argument("--date", default=None, help="基準日 (YYYY-MM-DD)")
    ask_parser.add_argument("-q", "--question", default=None, help="質問文（省略時は入力待ち）")
    ask_parser.add_argument(
        "--test-scope",
        action="store_true",
        help="SA/MGを含む全100件スコープを対象にする",
    )
    ask_parser.add_argument(
        "--history",
        action="store_true",
        help="過去版を含む履歴照会を有効にする",
    )

    ask_parser.add_argument(
        "--lodging-policy", action="store_true", help="大阪府内出張の宿泊費上限を適用区分別に照会する",
    )
    ask_parser.add_argument(
        "--audience", choices=["一般社員", "役員"], help="宿泊費照会の対象区分",
    )

    eval_parser = subparsers.add_parser("evaluate", help="評価セットを実行する")
    eval_parser.add_argument("--dataset", default=None, help="評価用JSONLパス")
    eval_parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Ollama を呼ばずに検索品質（Recall@5 等）のみ評価する",
    )
    eval_parser.add_argument(
        "--initial-scope-only",
        action="store_true",
        help="初期65件（HR/IT/SC）のみに絞って評価する",
    )

    return parser


def main() -> int:
    """CLI 実行エントリポイント。"""
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "ingest":
        return cmd_ingest(rebuild=args.rebuild)
    if args.command == "ask":
        return cmd_ask(
            user_id=args.user,
            reference_date=args.date,
            question=args.question,
            include_test_scope=args.test_scope,
            include_history=args.history,
            lodging_policy=args.lodging_policy,
            audience=args.audience,
        )

    if args.command == "evaluate":
        return cmd_evaluate(
            dataset=args.dataset,
            retrieval_only=args.retrieval_only,
            include_test_scope=not args.initial_scope_only,
        )

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
