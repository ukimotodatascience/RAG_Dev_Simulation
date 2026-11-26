"""evaluation/metrics.py および run_eval.py の単体テスト。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Sequence

POC_ROOT = Path(__file__).resolve().parent.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from evaluation.ambiguity_probe import ConflictCheckingGenerator
from evaluation.metrics import aggregate_metrics, percentile, recall_at_k
from evaluation.run_eval import load_eval_dataset, resolve_user_for_role, run_evaluation
from rag import load_config
from rag.acl import load_users, load_versions
from rag.chunker import Chunk
from rag.generator import AnswerGenerator
from rag.indexer import ChromaIndexer
from rag.pipeline import RagPipeline
from rag.retriever import RetrievedChunk, SafeRetriever


class _FakeEmbedder:
    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.5] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.5]


class _FakeLLM:
    def chat(self, system_prompt: str, user_prompt: str) -> str:
        return json.dumps(
            {
                "answer": "上限は12,000円/泊です。",
                "citations": ["HR-011-c0001"],
                "abstained": False,
            },
            ensure_ascii=False,
        )


def test_recall_at_k_and_percentile() -> None:
    """Recall@5 の重複集約計算とパーセンタイル計算を確認。"""
    # チャンクが複数返っても文書ID重複を集約して計算する
    score = recall_at_k(
        retrieved_doc_ids=["HR-011", "HR-011", "HR-029", "IT-001"],
        expected_doc_ids=["HR-011", "HR-029"],
        k=5,
    )
    assert score == 1.0
    assert recall_at_k(["HR-011"], [], k=5) is None
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0


def test_resolve_user_for_role_and_load_initial_qa() -> None:
    """初期QA 8問の読み込みと全ロールへのテストユーザー割当を確認。"""
    config = load_config()
    resolved = config["resolved_paths"]
    users = load_users(resolved["users_file"])
    rows = load_eval_dataset(resolved["initial_eval_dataset"])

    assert len(rows) == 8
    for row in rows:
        uid = resolve_user_for_role(row["role"], users)
        assert users[uid].active is True


def test_run_evaluation_full_and_retrieval_only(tmp_path: Path) -> None:
    """小規模モックコーパスで run_evaluation が結果を保存し指標を集計できることを確認。"""
    config = load_config()
    resolved = config["resolved_paths"]
    resolved["results_dir"] = tmp_path / "results"
    resolved["logs_dir"] = tmp_path / "logs"

    users = load_users(resolved["users_file"])
    versions = load_versions(resolved["versions_file"])
    indexer = ChromaIndexer(chroma_dir=tmp_path / "chroma")
    embedder = _FakeEmbedder()
    indexer.index_chunks(
        [
            Chunk(
                chunk_id="HR-011-c0001",
                document_id="HR-011",
                text="大阪出張の宿泊費上限は12,000円/泊です。",
                metadata={
                    "document_id": "HR-011",
                    "file_name": "HR-011.pdf",
                    "allowed_groups": ["全社員"],
                    "status": "有効",
                    "effective_from": "2026-05-01",
                },
            )
        ],
        embedder=embedder,
        rebuild=True,
    )

    retriever = SafeRetriever(indexer=indexer, embedder=embedder, users=users, versions=versions)
    pipeline = RagPipeline(
        retriever=retriever,
        generator=AnswerGenerator(_FakeLLM()),
        logs_dir=resolved["logs_dir"],
    )

    dataset = tmp_path / "qa.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "question": "大阪出張の宿泊費上限は？",
                "evidence": ["HR-011"],
                "role": "全社員",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    report = run_evaluation(
        config=config,
        dataset_path=dataset,
        retrieval_only=False,
        include_test_scope=True,
        pipeline=pipeline,
    )
    assert report["summary"]["recall_at_5"] == 1.0
    assert report["summary"]["citation_validity_rate"] == 1.0
    assert report["summary"]["acl_leak_count"] == 0
    assert Path(report["output_path"]).exists()


    structured_cases = [
        {
            "case_id": "alternative",
            "question": "大阪出張の宿泊費上限は？",
            "user_id": "user_general_01",
            "expected_response": "回答",
            "evidence": [{"document_ids": ["HR-011", "HR-029"], "match": "いずれか"}],
            "required_elements": ["12,000円/泊"],
        },
        {
            "case_id": "temporal",
            "question": "時差勤務申請の締切は？",
            "user_id": "user_general_01",
            "reference_date": "2026-05-31",
            "expected_response": "回答",
            "corpus": "時点別補助",
            "group": "HR-T01",
            "evidence": [{"document_ids": ["HR-T01-V1"], "match": "すべて"}],
        },
    ]
    dataset.write_text(
        "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in structured_cases),
        encoding="utf-8",
    )
    retrieval_report = run_evaluation(
        config=config, dataset_path=dataset, retrieval_only=True, retriever=retriever,
    )
    assert [case["recall_at_5"] for case in retrieval_report["cases"]] == [1.0, 1.0]
    assert retrieval_report["cases"][1]["retrieved_docs"] == ["HR-T01-V1"]

    full_report = run_evaluation(config=config, dataset_path=dataset, pipeline=pipeline)
    original, _ = full_report["cases"]
    assert original["automated_passed"] is True
    assert original["passed"] is None
    assert original["citation_valid"] is None
    assert original["required_elements"] == ["12,000円/泊"]
    assert full_report["summary"]["manual_review_pending"] == 2


    retrieval_summary = aggregate_metrics([
        {"status": "retrieval_only", "expect_abstain": True},
    ])
    assert retrieval_summary["abstention_success_rate"] is None


def test_conflict_probe_checks_scope_and_priority_before_generation() -> None:
    """同条件・同優先度の矛盾を保留し、登録済みの優先規程だけを渡す。"""
    chunks = [
        RetrievedChunk("HR-011-c0001", "HR-011", "宿泊費は12,000円/泊。", 1.0, {}),
        RetrievedChunk("HR-012-c0001", "HR-012", "宿泊費は10,000円/泊。", 1.0, {}),
    ]
    facts = {
        "HR-011-c0001": {"scope_key": "宿泊費/現行", "value": "12,000円/泊", "priority": 0},
        "HR-012-c0001": {"scope_key": "宿泊費/現行", "value": "10,000円/泊", "priority": 0},
    }
    generator = ConflictCheckingGenerator(AnswerGenerator(_FakeLLM()), facts)
    result = generator.generate("宿泊費上限は？", chunks, "2026-11-01")
    assert result.abstained and not result.cited_chunk_ids
    assert generator.conflict_detected and not generator.llm_called
    assert generator.llm_input_ids == []

    facts["HR-011-c0001"]["priority"] = 1
    result = generator.generate("宿泊費上限は？", chunks, "2026-11-01")
    assert not result.abstained and not generator.conflict_detected
    assert generator.llm_input_ids == ["HR-011-c0001"]

    facts["HR-012-c0001"]["scope_key"] = "宿泊費/旧版"
    generator.generate("宿泊費上限は？", chunks, "2026-11-01")
    assert generator.llm_input_ids == ["HR-011-c0001", "HR-012-c0001"]


def test_ambiguity_probe_clarifies_and_uses_confirmed_audience() -> None:
    """条件が分かれるときは区分を確認し、確認後は対応する根拠だけを使う。"""
    chunks = [
        RetrievedChunk("HR-011-c0001", "HR-011", "正社員の宿泊費上限は12,000円/泊。", 1.0, {}),
        RetrievedChunk("HR-012-c0001", "HR-012", "協力会社向けの資料", 1.0, {}),
    ]
    audiences = {"HR-011-c0001": "正社員", "HR-012-c0001": "協力会社の担当者"}
    base = AnswerGenerator(_FakeLLM())
    generator = ConflictCheckingGenerator(base, {}, audiences)
    result = generator.generate("宿泊費上限は？", chunks, "2026-11-01")
    assert result.abstained and not result.cited_chunk_ids
    assert generator.clarification_requested and not generator.llm_called
    assert "正社員" in result.answer and "協力会社の担当者" in result.answer

    confirmed = ConflictCheckingGenerator(base, {}, audiences, confirmed_audience="正社員")
    result = confirmed.generate("宿泊費上限は？", chunks, "2026-11-01")
    assert not result.abstained and not confirmed.clarification_requested
    assert confirmed.llm_input_ids == result.cited_chunk_ids == ["HR-011-c0001"]


def test_lodging_policy_probe_selects_excerpt_within_same_chunk() -> None:
    """同じチャンクに複数区分があるとき、確認後は対応する原文だけを使う。"""
    from rag.lodging_policy import LodgingPolicyGenerator

    chunk = RetrievedChunk(
        "HR-011-c0001", "HR-011", "一般社員は税込12,000円/泊。役員は税込20,000円/泊。", 1.0, {},
    )
    facts = [
        {
            "document_id": "HR-011", "chunk_id": chunk.chunk_id, "source_kind": "正式規程",
            "effective_from": "2026-05-01", "effective_to": None,
            "audience": audience, "source_text": excerpt, "amount_jpy_tax_included": amount, "unit": "1泊",
        }
        for audience, excerpt, amount in [
            ("一般社員", "一般社員は税込12,000円/泊。", 12000),
            ("役員", "役員は税込20,000円/泊。", 20000),
        ]
    ]

    base = AnswerGenerator(_FakeLLM())
    unresolved = LodgingPolicyGenerator(base, facts, None)
    result = unresolved.generate("宿泊費上限は？", [chunk], "2026-11-01")
    assert unresolved.clarification_requested and result.abstained
    assert not unresolved.selected and not result.cited_chunk_ids

    confirmed = LodgingPolicyGenerator(base, facts, "一般社員")
    result = confirmed.generate("宿泊費上限は？", [chunk], "2026-11-01")
    assert [item.text for item in confirmed.selected] == ["一般社員は税込12,000円/泊。"]
    assert result.cited_chunk_ids == [chunk.chunk_id]
    assert "役員は税込20,000円" in chunk.text

    out_of_date = confirmed.generate("宿泊費上限は？", [chunk], "2026-04-30")
    assert out_of_date.abstained and not confirmed.selected

    facts[0]["amount_jpy_tax_included"] = 13000
    mismatch = confirmed.generate("宿泊費上限は？", [chunk], "2026-11-01")
    assert mismatch.abstained and not mismatch.cited_chunk_ids


def test_registered_policy_guard_holds_conflict_and_missing_evidence() -> None:
    """登録済みの自由質問では、同条件の矛盾と根拠不足を生成前に保留する。"""
    from rag.generator import ABSTAIN_MESSAGE
    from rag.policy_conflicts import CONFLICT_MESSAGE, RegisteredPolicyQuestion

    question = "宿泊費上限は？"
    chunks = [
        RetrievedChunk("HR-011-c0001", "HR-011", "上限は12,000円/泊。", 1.0, {}),
        RetrievedChunk("HR-012-c0001", "HR-012", "上限は10,000円/泊。", 1.0, {}),
    ]
    facts = [{
        "scope_key": "宿泊費/現行", "priority": 0, "value": amount, "source_text": chunk.text,
        "document_id": chunk.document_id, "chunk_id": chunk.chunk_id,
        "effective_from": "2026-01-01", "effective_to": None,
    } for chunk, amount in zip(chunks, (12000, 10000), strict=True)]
    generator = AnswerGenerator(_FakeLLM(), policy_facts_by_question={question: RegisteredPolicyQuestion(question, facts)})
    assert generator.generate(question, chunks, "2026-11-01").answer == CONFLICT_MESSAGE
    assert generator.generate(question, chunks[:1], "2026-11-01").answer == ABSTAIN_MESSAGE

    facts[0]["priority"] = 1
    result = generator.generate(question, chunks, "2026-11-01")
    assert not result.abstained and result.cited_chunk_ids == ["HR-011-c0001"]
    assert not generator.generate("通常の質問", chunks[:1], "2026-11-01").abstained


def test_registered_policy_aliases_match_only_declared_questions(tmp_path: Path) -> None:
    """登録した言い換えと表記差だけを照合へ回し、重複を拒否する。"""
    from rag.policy_conflicts import load_registered_policy_facts

    question = "宿泊費上限は？"
    alias = "宿泊費はいくらですか。"
    path = tmp_path / "policy.json"
    data = {"questions": {question: []}, "aliases": {alias: question}}
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    registered = load_registered_policy_facts(path)
    generator = AnswerGenerator(_FakeLLM(), policy_facts_by_question=registered)
    chunk = RetrievedChunk("HR-011-c0001", "HR-011", "役員の宿泊費上限は12,000円/泊。", 1.0, {})
    assert generator.generate("  宿泊費上限は?  ", [chunk], "2026-11-01").abstained
    assert generator.generate(alias, [chunk], "2026-11-01").abstained
    assert not generator.generate("役員の宿泊費はいくらですか。", [chunk], "2026-11-01").abstained

    data["aliases"]["宿泊費上限は?"] = question
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    import pytest

    with pytest.raises(ValueError, match="重複"):
        load_registered_policy_facts(path)



def test_registered_alias_uses_canonical_question_for_generation(tmp_path: Path) -> None:
    """登録した言い換えでは、元の質問を使って取得済み根拠から生成する。"""
    from rag.policy_conflicts import load_registered_policy_facts

    question = "健康診断は何回で、いつ予約しますか。"
    alias = "健康診断の回数と予約時期は？"
    chunk = RetrievedChunk("HR-015-c0001", "HR-015", "年1回、会社指定期間に予約。", 1.0, {})
    fact = {
        "document_id": chunk.document_id, "chunk_id": chunk.chunk_id, "source_text": chunk.text,
        "scope_key": "健診/頻度と時期", "value": "年1回、会社指定期間", "priority": 0,
        "effective_from": "2026-01-01", "effective_to": None,
    }
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"questions": {question: [fact]}, "aliases": {alias: question}}))
    prompts: list[str] = []

    class RecordingLLM:
        def chat(self, system_prompt: str, user_prompt: str) -> str:
            prompts.append(user_prompt)
            return json.dumps({
                "answer": chunk.text, "citations": [chunk.chunk_id], "abstained": False,
            })

    generator = AnswerGenerator(RecordingLLM(), policy_facts_by_question=load_registered_policy_facts(path))
    result = generator.generate(alias, [chunk], "2026-11-01")
    assert result.cited_chunk_ids == [chunk.chunk_id]
    assert f"質問: {question}\n" in prompts[0]
    assert alias not in prompts[0]


def test_registered_policy_clarifies_audience_only_for_different_conditions() -> None:
    """登録した適用区分で条件が変わる場合に、生成前の確認を返す。"""
    from rag.policy_conflicts import review_registered_policy

    chunk = RetrievedChunk("HR-011-c0001", "HR-011", "一般社員14日、協力会社5日。", 1.0, {})
    facts = [
        {
            "document_id": chunk.document_id, "chunk_id": chunk.chunk_id,
            "scope_key": label, "audience": label, "value": value, "priority": 0,
            "source_text": text, "effective_from": "2026-01-01", "effective_to": None,
        }
        for label, value, text in [("一般社員", 14, "一般社員14日"), ("協力会社", 5, "協力会社5日")]
    ]
    assert review_registered_policy(facts, [chunk], "2026-11-01") == ("clarify_audience", ())
    facts[1]["value"] = 14
    assert review_registered_policy(facts, [chunk], "2026-11-01") == ("ready", [chunk])


def test_registered_policy_asks_for_event_date_when_period_changes_value() -> None:
    """照会基準日と利用日を区別し、利用期間で値が変わるときだけ確認する。"""
    from rag.policy_conflicts import review_registered_policy

    chunk = RetrievedChunk("HR-011-c0001", "HR-011", "7月末まで1日前。8月以降3日前。", 1.0, {})
    facts = [
        {
            "document_id": chunk.document_id, "chunk_id": chunk.chunk_id,
            "scope_key": period, "event_period": period, "value": value, "priority": 0,
            "source_text": excerpt, "effective_from": "2026-01-01", "effective_to": None,
        }
        for period, value, excerpt in [
            ("7月末まで", "1日前", "7月末まで1日前"),
            ("8月以降", "3日前", "8月以降3日前"),
        ]
    ]
    assert review_registered_policy(facts, [chunk], "2026-11-01") == ("clarify_event_date", ())
    assert review_registered_policy(facts[1:], [chunk], "2026-11-01") == ("ready", [chunk])
