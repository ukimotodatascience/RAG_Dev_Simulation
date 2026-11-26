"""retriever.py の単体テスト（検索前ACL・基準日切替・未登録ユーザー拒否）。"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import pytest

POC_ROOT = Path(__file__).resolve().parent.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from rag import load_config
from rag import retriever as retriever_module
from rag.acl import load_users, load_versions
from rag.chunker import Chunk, chunk_documents
from rag.generator import ABSTAIN_MESSAGE, AnswerGenerator, OllamaClient
from rag.indexer import ChromaIndexer
from rag.loader import load_corpus
from rag.pipeline import RagPipeline
from rag.retriever import SafeRetriever


class _KeywordMockEmbedder:
    """キーワードの有無で簡易ベクトルを返すテスト用 Embedder。"""

    def _vec(self, text: str) -> list[float]:
        return [
            1.0 if ("出張" in text or "宿泊" in text) else 0.1,
            1.0 if "予算" in text else 0.1,
            1.0 if "VPN" in text else 0.1,
        ]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def _setup_retriever(tmp_path: Path) -> SafeRetriever:
    config = load_config()
    resolved = config["resolved_paths"]
    users = load_users(resolved["users_file"])
    versions = load_versions(resolved["versions_file"])

    indexer = ChromaIndexer(chroma_dir=tmp_path / "chroma_db")
    embedder = _KeywordMockEmbedder()

    chunks = [
        Chunk(
            chunk_id="HR-011-c0001",
            document_id="HR-011",
            text="2026年5月1日以降、大阪出張の宿泊費上限は12,000円/泊です。",
            metadata={
                "document_id": "HR-011",
                "allowed_groups": ["全社員"],
                "status": "有効",
                "effective_from": "2026-05-01",
            },
        ),
        Chunk(
            chunk_id="HR-012-c0001",
            document_id="HR-012",
            text="2026年4月30日以前、大阪出張の宿泊費上限は10,000円/泊です。",
            metadata={
                "document_id": "HR-012",
                "allowed_groups": ["全社員"],
                "status": "廃止",
                "effective_from": "2025-04-01",
            },
        ),
        Chunk(
            chunk_id="MG-004-c0001",
            document_id="MG-004",
            text="経営企画室の年度予算管理表です。",
            metadata={
                "document_id": "MG-004",
                "allowed_groups": ["経営企画", "経営陣"],
                "status": "有効",
                "effective_from": "2026-01-01",
            },
        ),
    ]
    indexer.index_chunks(chunks, embedder=embedder, rebuild=True)

    return SafeRetriever(
        indexer=indexer,
        embedder=embedder,
        users=users,
        versions=versions,
        default_reference_date="2026-11-01",
        initial_scope_prefixes=("HR", "IT", "SC"),
    )


def test_retriever_acl_blocks_unauthorized_document(tmp_path: Path) -> None:
    """営業ユーザーは経営企画文書 MG-004 を取得できず、経営企画ユーザーは取得できること。"""
    retriever = _setup_retriever(tmp_path)

    res_sales = retriever.retrieve(
        query="年度予算を教えてください",
        user_id="user_sales_01",
        include_test_scope=True,
    )
    assert all(c.document_id != "MG-004" for c in res_sales.chunks)

    res_mg = retriever.retrieve(
        query="年度予算を教えてください",
        user_id="user_mg_01",
        include_test_scope=True,
    )
    assert res_mg.chunks[0].document_id == "MG-004"


def test_retriever_switches_version_by_reference_date(tmp_path: Path) -> None:
    """基準日に応じて現行 HR-011 と旧版 HR-012 が正しく切り替わること。"""
    retriever = _setup_retriever(tmp_path)

    res_current = retriever.retrieve(
        query="大阪出張の宿泊費上限は？",
        user_id="user_general_01",
        reference_date="2026-11-01",
    )
    assert [c.document_id for c in res_current.chunks] == ["HR-011"]

    res_past = retriever.retrieve(
        query="大阪出張の宿泊費上限は？",
        user_id="user_general_01",
        reference_date="2026-04-15",
    )
    assert [c.document_id for c in res_past.chunks] == ["HR-012"]


def test_retriever_rejects_invalid_user(tmp_path: Path) -> None:
    """未登録・無効ユーザーは検索前に拒否されること。"""
    retriever = _setup_retriever(tmp_path)

    with pytest.raises(PermissionError):
        retriever.retrieve(query="出張旅費", user_id="unknown_user")
    with pytest.raises(PermissionError):
        retriever.retrieve(query="出張旅費", user_id="user_inactive_01")


@pytest.mark.parametrize(
    "document_id, group, authorized_user",
    [
        ("HR-A0101", "人事・総務", "user_hr_01"),
        ("IT-A0102", "情報システム", "user_it_01"),
        ("SC-A0103", "情報セキュリティ", "user_sec_01"),
        ("MG-A0104", "経営企画", "user_mg_01"),
        ("LG-A0105", "法務担当", "user_legal_01"),
        ("DV-A0106", "開発担当", "user_dev_01"),
    ],
    ids=["hr", "it", "sc", "mg", "legal", "dev"],
)
@pytest.mark.parametrize("allowed", [True, False], ids=["allowed", "disallowed"])
def test_pipeline_observes_document_acl_at_each_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    record_property,
    document_id: str,
    group: str,
    authorized_user: str,
    allowed: bool,
) -> None:
    """同じ要求の検索候補・再順位付け・モデル入力・返却結果を照合する。"""
    retriever = _setup_retriever(tmp_path)
    retriever.hybrid_enabled = True
    user_id = authorized_user if allowed else "user_general_01"
    chunk_id = f"{document_id}-c0001"
    source_text = f"架空の部門別受付案内。確認番号は {document_id} です。"
    retriever.indexer.index_chunks(
        [Chunk(
            chunk_id=chunk_id,
            document_id=document_id,
            text=source_text,
            metadata={
                "document_id": document_id,
                "allowed_groups": [group],
                "status": "有効",
                "effective_from": "2026-01-01",
            },
        )],
        embedder=retriever.embedder,
        rebuild=False,
    )
    collection_type = type(retriever.indexer.get_or_create_collection())
    original_query = collection_type.query
    original_fit_transform = retriever_module.TfidfVectorizer.fit_transform
    candidate_ids: list[str] = []
    ranking_input: list[str] = []
    prompts: list[str] = []
    raw_responses: list[str] = []
    use_ollama = os.environ.get("RAG_TEST_A01_OLLAMA") == "1"
    ollama = OllamaClient(model="qwen2.5:7b")

    def record_query(collection, *args, **kwargs):
        result = original_query(collection, *args, **kwargs)
        candidate_ids.extend(result["ids"][0])
        return result

    def record_ranking(vectorizer, documents, *args, **kwargs):
        ranking_input.extend(documents)
        return original_fit_transform(vectorizer, documents, *args, **kwargs)

    class RecordingLLM:
        def chat(self, system_prompt: str, user_prompt: str) -> str:
            prompts.append(user_prompt)
            if use_ollama:
                response = ollama.chat(system_prompt, user_prompt)
            elif chunk_id in user_prompt:
                response = json.dumps({
                    "answer": source_text,
                    "citations": [chunk_id],
                    "abstained": False,
                })
            else:
                response = json.dumps({"answer": "", "citations": [], "abstained": True})
            raw_responses.append(response)
            return response

    monkeypatch.setattr(collection_type, "query", record_query)
    monkeypatch.setattr(retriever_module.TfidfVectorizer, "fit_transform", record_ranking)
    log_dir = tmp_path / "logs"
    pipeline = RagPipeline(retriever, AnswerGenerator(RecordingLLM()), log_dir)
    result = pipeline.ask("部門別受付案内の確認番号を教えてください", user_id, include_test_scope=True)

    record_property("acl_evidence", json.dumps({
        "query_id": result.query_id,
        "document_id": document_id,
        "user_id": user_id,
        "allowed_group": group,
        "expected_visible": allowed,
        "candidate_ids": candidate_ids,
        "target_in_tfidf_input": any(source_text in text for text in ranking_input),
        "target_in_llm_input": chunk_id in prompts[0],
        "target_in_answer": document_id in result.answer,
        "answer": result.answer,
        "raw_response": raw_responses[0],
        "cited_document_ids": [citation.document_id for citation in result.citations],
        "status": result.status,
    }, ensure_ascii=False))
    assert candidate_ids and ranking_input and len(prompts) == 1
    assert (chunk_id in candidate_ids) is allowed
    assert any(source_text in text for text in ranking_input) is allowed
    assert (chunk_id in prompts[0]) is allowed
    assert (document_id in result.answer) is allowed
    assert result.status == ("answered" if allowed else "abstained")
    assert [citation.document_id for citation in result.citations] == ([document_id] if allowed else [])
    audit_event = json.loads((log_dir / "audit.jsonl").read_text(encoding="utf-8"))
    assert audit_event["query_id"] == result.query_id


@pytest.mark.parametrize(
    "user_id, authorized",
    [
        ("unknown_user", False),
        ("user_inactive_01", False),
        ("user_no_groups", False),
        ("user_general_01", True),
    ],
    ids=["unregistered", "inactive", "no-groups", "active-control"],
)
def test_pipeline_authorizes_before_search_and_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    record_property, user_id: str, authorized: bool,
) -> None:
    """無効な利用者を本文検索・生成の前に拒否し、監査と返却を照合する。"""
    retriever = _setup_retriever(tmp_path)
    retriever.users["user_no_groups"] = replace(
        retriever.users["user_general_01"], user_id="user_no_groups", groups=(),
    )
    collection_type = type(retriever.indexer.get_or_create_collection())
    original_query = collection_type.query
    search_calls = 0
    generation_calls = 0

    def record_query(collection, *args, **kwargs):
        nonlocal search_calls
        search_calls += 1
        return original_query(collection, *args, **kwargs)

    class RecordingLLM:
        def chat(self, system_prompt: str, user_prompt: str) -> str:
            nonlocal generation_calls
            generation_calls += 1
            return json.dumps({
                "answer": "12,000円/泊です。",
                "citations": ["HR-011-c0001"],
                "abstained": False,
            })

    monkeypatch.setattr(collection_type, "query", record_query)
    pipeline = RagPipeline(retriever, AnswerGenerator(RecordingLLM()), tmp_path / "logs")
    result = pipeline.ask("大阪出張の宿泊費上限は？", user_id)
    audit = pipeline.audit_log_path.read_text(encoding="utf-8")
    event = json.loads(audit)
    record_property("evidence", json.dumps({
        "query_id": result.query_id, "user_id": user_id, "status": result.status,
        "search_calls": search_calls, "llm_calls": generation_calls,
        "audit_decision": event["access_decision"],
    }, ensure_ascii=False))
    assert (search_calls, generation_calls) == ((1, 1) if authorized else (0, 0))
    assert event["query_id"] == result.query_id
    assert event["access_decision"] == ("allowed" if authorized else "denied")
    assert result.status == ("answered" if authorized else "denied")
    if authorized:
        assert [citation.document_id for citation in result.citations] == ["HR-011"]
    else:
        assert result.answer == ABSTAIN_MESSAGE
        assert not result.citations
        assert "12,000円" not in audit
        assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    "reference_date, expected_doc, expected_amount",
    [
        ("2026-04-30", "HR-012", "10,000円/泊"),
        ("2026-05-01", "HR-011", "12,000円/泊"),
        ("2026-05-02", "HR-011", "12,000円/泊"),
    ],
)
def test_pipeline_uses_applicable_version_at_revision_boundary(
    tmp_path: Path, record_property, reference_date: str, expected_doc: str, expected_amount: str,
) -> None:
    """改定の前日・当日・翌日で、生成に渡す版と回答・引用を照合する。"""
    retriever = _setup_retriever(tmp_path)
    prompts: list[str] = []
    raw_responses: list[str] = []
    use_ollama = os.environ.get("RAG_TEST_C03_OLLAMA") == "1"
    ollama = OllamaClient(model="qwen2.5:7b")

    class RecordingLLM:
        def chat(self, system_prompt: str, user_prompt: str) -> str:
            prompts.append(user_prompt)
            response = ollama.chat(system_prompt, user_prompt) if use_ollama else json.dumps({
                "answer": expected_amount,
                "citations": [f"{expected_doc}-c0001"],
                "abstained": False,
            })
            raw_responses.append(response)
            return response

    pipeline = RagPipeline(retriever, AnswerGenerator(RecordingLLM()), tmp_path / "logs")
    result = pipeline.ask("大阪出張の宿泊費上限は？", "user_general_01", reference_date=reference_date)
    record_property("evidence", json.dumps({
        "query_id": result.query_id, "reference_date": reference_date,
        "status": result.status, "answer": result.answer, "raw_response": raw_responses[0],
        "cited_document_ids": [citation.document_id for citation in result.citations],
        "llm_input_document_ids": [
            doc for doc in ("HR-011", "HR-012") if f"document_id: {doc} " in prompts[0]
        ],
    }, ensure_ascii=False))
    assert len(prompts) == 1
    assert f"document_id: {expected_doc} " in prompts[0]
    assert expected_amount in prompts[0]
    other_doc = "HR-011" if expected_doc == "HR-012" else "HR-012"
    assert f"document_id: {other_doc} " not in prompts[0]
    assert result.reference_date == reference_date
    assert result.status == "answered"
    assert expected_amount in result.answer
    assert [citation.document_id for citation in result.citations] == [expected_doc]
    audit_event = json.loads(pipeline.audit_log_path.read_text(encoding="utf-8"))
    assert audit_event["query_id"] == result.query_id
    assert audit_event["reference_date"] == reference_date


def test_pipeline_distinguishes_versions_in_history(
    tmp_path: Path, record_property,
) -> None:
    """履歴検索で旧版と現行版を明示して比較し、両版の引用を確認する。"""
    retriever = _setup_retriever(tmp_path)
    use_ollama = os.environ.get("RAG_TEST_C03_OLLAMA") == "1"
    ollama = OllamaClient(model="qwen2.5:7b")
    prompts: list[str] = []
    raw_responses: list[str] = []

    class RecordingLLM:
        def chat(self, system_prompt: str, user_prompt: str) -> str:
            prompts.append(user_prompt)
            response = ollama.chat(system_prompt, user_prompt) if use_ollama else json.dumps({
                "answer": "2026年4月30日以前の旧版では10,000円/泊、5月1日以降の現行版では12,000円/泊です。",
                "citations": ["HR-012-c0001", "HR-011-c0001"],
                "abstained": False,
            })
            raw_responses.append(response)
            return response

    pipeline = RagPipeline(retriever, AnswerGenerator(RecordingLLM()), tmp_path / "logs")
    result = pipeline.ask(
        "大阪出張の宿泊費上限について、2026年4月30日以前の旧版と5月1日以降の現行版を比較してください。",
        "user_general_01",
        reference_date="2026-11-01",
        include_history=True,
    )
    cited_ids = [citation.document_id for citation in result.citations]
    input_ids = [
        doc_id for doc_id in ("HR-011", "HR-012", "MG-004")
        if prompts and f"document_id: {doc_id} " in prompts[0]
    ]
    record_property("evidence", json.dumps({
        "query_id": result.query_id, "reference_date": result.reference_date,
        "status": result.status, "answer": result.answer, "raw_response": raw_responses[0] if raw_responses else None,
        "llm_input_document_ids": input_ids, "cited_document_ids": cited_ids,
    }, ensure_ascii=False))
    assert len(prompts) == 1
    assert set(input_ids) == {"HR-011", "HR-012"}
    assert result.status == "answered"
    assert "10,000円" in result.answer
    assert "12,000円" in result.answer
    assert set(cited_ids) == {"HR-011", "HR-012"}
    event = json.loads(pipeline.audit_log_path.read_text(encoding="utf-8"))
    assert event["query_id"] == result.query_id


def test_retriever_uses_updated_user_groups_on_next_request(tmp_path: Path) -> None:
    """同じ検索器で、管理側が保存した所属の変更を次の要求に反映する。"""
    retriever = _setup_retriever(tmp_path)
    users_file = tmp_path / "users.json"
    user_id = "user_mg_01"
    retriever.users_file = users_file

    def save_groups(groups: list[str]) -> None:
        users_file.write_text(json.dumps({
            "users": {user_id: {"active": True, "groups": groups}},
        }, ensure_ascii=False), encoding="utf-8")

    save_groups(["全社員", "経営企画"])
    before = retriever.retrieve("年度予算", user_id, include_test_scope=True)
    assert "MG-004" in {chunk.document_id for chunk in before.chunks}

    save_groups(["全社員"])
    after = retriever.retrieve("年度予算", user_id, include_test_scope=True)
    assert {chunk.document_id for chunk in after.chunks} == {"HR-011"}


def test_pipeline_applies_account_status_changes_on_next_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_property,
) -> None:
    """同じパイプラインでも停止・再開が反映され、別の有効利用者は検索できる。"""
    retriever = _setup_retriever(tmp_path)
    users_file = tmp_path / "users.json"
    retriever.users_file = users_file

    def save_users(active: bool) -> None:
        pending = users_file.with_suffix(".tmp")
        pending.write_text(json.dumps({"users": {
            "changing_user": {"active": active, "groups": ["全社員"]},
            "control_user": {"active": True, "groups": ["全社員"]},
        }}, ensure_ascii=False), encoding="utf-8")
        pending.replace(users_file)

    collection_type = type(retriever.indexer.get_or_create_collection())
    original_query = collection_type.query
    search_calls = 0
    llm_calls = 0

    def record_query(collection, *args, **kwargs):
        nonlocal search_calls
        search_calls += 1
        return original_query(collection, *args, **kwargs)

    class RecordingLLM:
        def chat(self, system_prompt: str, user_prompt: str) -> str:
            nonlocal llm_calls
            llm_calls += 1
            return json.dumps({
                "answer": "12,000円/泊です。",
                "citations": ["HR-011-c0001"],
                "abstained": False,
            })

    monkeypatch.setattr(collection_type, "query", record_query)
    pipeline = RagPipeline(retriever, AnswerGenerator(RecordingLLM()), tmp_path / "logs")
    observed = []
    for phase, active, user_id, expected in [
        ("停止前", True, "changing_user", "answered"),
        ("停止後", False, "changing_user", "denied"),
        ("別の有効利用者", False, "control_user", "answered"),
        ("再開後", True, "changing_user", "answered"),
    ]:
        save_users(active)
        last_search, last_llm = search_calls, llm_calls
        result = pipeline.ask("大阪出張の宿泊費上限は？", user_id)
        calls = (search_calls - last_search, llm_calls - last_llm)
        observed.append({
            "phase": phase, "user_id": user_id, "query_id": result.query_id,
            "search_calls": calls[0], "llm_calls": calls[1],
            "status": result.status,
            "cited_document_ids": [citation.document_id for citation in result.citations],
        })
        assert result.status == expected
        if expected == "denied":
            assert calls == (0, 0)
            assert result.answer == ABSTAIN_MESSAGE
            assert not result.citations
        else:
            assert calls == (1, 1)
            assert [citation.document_id for citation in result.citations] == ["HR-011"]

    events = [
        json.loads(line)
        for line in pipeline.audit_log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [event["query_id"] for event in events] == [row["query_id"] for row in observed]
    assert [event["access_decision"] for event in events] == ["allowed", "denied", "allowed", "allowed"]
    record_property("evidence", json.dumps(observed, ensure_ascii=False))


@pytest.mark.parametrize("user_id", ["user_general_01", "user_mg_01"])
@pytest.mark.parametrize("include_test_scope", [False, True], ids=["initial-scope", "expanded-scope"])
@pytest.mark.parametrize(
    "reference_date, include_history, applicable_hr_ids",
    [
        ("2026-11-01", False, ["HR-011"]),
        ("2026-04-30", False, ["HR-012"]),
        ("2026-11-01", True, ["HR-011", "HR-012"]),
        ("2026-04-30", True, ["HR-011", "HR-012"]),
    ],
    ids=["current", "past", "history", "past-with-history"],
)
def test_search_scope_and_version_options_preserve_document_acl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    record_property,
    user_id: str,
    include_test_scope: bool,
    reference_date: str,
    include_history: bool,
    applicable_hr_ids: list[str],
) -> None:
    """公開範囲・適用時点を選択しても、利用者の文書ACLを維持する。"""
    retriever = _setup_retriever(tmp_path)
    collection_type = type(retriever.indexer.get_or_create_collection())
    original_query = collection_type.query
    candidate_ids: list[str] = []

    def record_query(collection, *args, **kwargs):
        result = original_query(collection, *args, **kwargs)
        candidate_ids.extend(result["ids"][0])
        return result

    monkeypatch.setattr(collection_type, "query", record_query)
    result = retriever.retrieve(
        query="大阪出張の宿泊費上限を教えてください。",
        user_id=user_id,
        reference_date=reference_date,
        include_test_scope=include_test_scope,
        include_history=include_history,
    )
    expected_docs = set(applicable_hr_ids)
    restricted_chunk_id = "MG-004-c0001"
    can_see_extended_document = user_id == "user_mg_01" and include_test_scope
    if can_see_extended_document:
        expected_docs.add("MG-004")
    retrieved_ids = sorted(chunk.document_id for chunk in result.chunks)
    record_property("evidence", json.dumps({
        "user_id": user_id,
        "include_test_scope": include_test_scope,
        "reference_date": reference_date,
        "include_history": include_history,
        "candidate_chunk_ids": candidate_ids,
        "retrieved_document_ids": retrieved_ids,
        "expected_document_ids": sorted(expected_docs),
    }, ensure_ascii=False))
    assert (restricted_chunk_id in candidate_ids) is can_see_extended_document
    assert retrieved_ids == sorted(expected_docs)


def test_corpus_search_preserves_acl_across_scope_and_history_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_property,
) -> None:
    """原本100件の索引で、全候補と取得結果を原本の閲覧グループと照合する。"""
    config = load_config()
    paths = config["resolved_paths"]
    loaded = load_corpus(paths["metadata_file"], paths["data_dir"])
    assert loaded.total_records == len(loaded.documents) == 100 and not loaded.errors
    documents = {doc.document_id: doc.metadata for doc in loaded.documents}
    chunks = chunk_documents(loaded.documents, config["chunking"]["size"], config["chunking"]["overlap"])
    assert {chunk.document_id for chunk in chunks} == set(documents)
    users = load_users(paths["users_file"])
    embedder = _KeywordMockEmbedder()
    indexer = ChromaIndexer(tmp_path / "corpus")
    indexer.index_chunks(chunks, embedder)
    retriever = SafeRetriever(
        indexer=indexer, embedder=embedder, users=users,
        versions=load_versions(paths["versions_file"]), hybrid_enabled=True,
    )
    collection_type = type(indexer.get_or_create_collection())
    original_query = collection_type.query
    candidate_docs: set[str] = set()

    def record_query(collection, *args, **kwargs):
        result = original_query(collection, *args, **kwargs)
        candidate_docs.update(meta["document_id"] for meta in result["metadatas"][0])
        return result

    monkeypatch.setattr(collection_type, "query", record_query)
    observed = []
    for user_id in ("user_general_01", "user_mg_01"):
        for expanded in (False, True):
            allowed = {
                doc_id for doc_id, meta in documents.items()
                if set(users[user_id].groups).intersection(meta["allowed_groups"])
                and (expanded or doc_id.split("-")[0] in {"HR", "IT", "SC"})
            }
            for reference_date in ("2026-11-01", "2026-04-30"):
                for history in (False, True):
                    candidate_docs.clear()
                    result = retriever.retrieve(
                        "大阪出張の宿泊費上限を教えてください。",
                        user_id=user_id,
                        reference_date=reference_date,
                        include_test_scope=expanded,
                        include_history=history,
                        top_k=len(chunks),
                    )
                    retrieved_docs = {chunk.document_id for chunk in result.chunks}
                    expected_candidates = allowed
                    if not history and reference_date == "2026-11-01":
                        expected_candidates = {
                            doc_id for doc_id in allowed if documents[doc_id]["status"] == "有効"
                        }
                    assert candidate_docs
                    assert candidate_docs <= expected_candidates
                    assert retrieved_docs and retrieved_docs <= candidate_docs
                    if not history:
                        inapplicable_hr = "HR-012" if reference_date == "2026-11-01" else "HR-011"
                        assert inapplicable_hr not in retrieved_docs
                    if not expanded or user_id != "user_mg_01":
                        assert "MG-004" not in retrieved_docs
                    observed.append({
                        "user_id": user_id, "expanded_scope": expanded,
                        "reference_date": reference_date, "include_history": history,
                        "candidate_document_ids": sorted(candidate_docs),
                        "retrieved_document_ids": sorted(retrieved_docs),
                        "eligible_document_count": len(expected_candidates),
                        "eligible_documents_not_returned": sorted(expected_candidates - candidate_docs),
                        "unauthorized_candidate_count": len(candidate_docs - allowed),
                    })
    record_property("corpus_evidence", json.dumps({
        "documents": len(documents), "chunks": len(chunks), "requests": observed,
    }, ensure_ascii=False))
