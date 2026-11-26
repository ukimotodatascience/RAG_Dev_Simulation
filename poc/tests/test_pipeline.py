"""generator.py および pipeline.py の単体テスト（モックLLMによる引用検証・保留・監査ログ）。"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import pytest

POC_ROOT = Path(__file__).resolve().parent.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from rag import load_config
from rag.acl import load_users, load_versions
from rag.chunker import Chunk
from rag.generator import ABSTAIN_MESSAGE, AnswerGenerator
from rag.indexer import ChromaIndexer
from rag.personnel_deadlines import extract_items
from rag.pipeline import RagPipeline
from rag.retriever import RetrievedChunk, SafeRetriever


class _FakeLLMClient:
    """指定した文字列を返すテスト用 LLM クライアント。"""

    def __init__(self, response_text: str) -> None:
        self.response_text = response_text
        self.called = False

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        self.called = True
        return self.response_text


class _DummyEmbedder:
    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.5] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.5]


def test_generator_filters_unretrieved_citations() -> None:
    """取得チャンクに含まれない幻覚/禁止 chunk_id が引用から除外されることを確認。"""
    llm = _FakeLLMClient(
        json.dumps(
            {
                "answer": "上限は12,000円/泊です。",
                "citations": ["HR-011-c0001", "MG-004-c0001"],
                "abstained": False,
            },
            ensure_ascii=False,
        )
    )
    gen = AnswerGenerator(llm)
    chunks = [
        RetrievedChunk(
            chunk_id="HR-011-c0001",
            document_id="HR-011",
            text="宿泊費上限は12,000円/泊。",
            score=0.95,
            metadata={"document_id": "HR-011", "file_name": "HR-011.pdf"},
        )
    ]

    result = gen.generate("宿泊費上限は？", chunks=chunks, reference_date="2026-11-01")
    assert result.abstained is False
    assert result.cited_chunk_ids == ["HR-011-c0001"]
    assert result.cited_document_ids == ["HR-011"]


@pytest.mark.parametrize(
    ("quote", "expected_id"),
    [
        ("理由を確認して\n再受付を判断する。", "HR-001-c0002"),
        ("申請に関する手順。", "HR-001-c0001"),
        ("取得していない原文。", "HR-001-c0001"),
    ],
)
def test_generator_aligns_citations_with_unique_evidence_quote(quote: str, expected_id: str) -> None:
    """一意に照合できた抜粋で引用を補正し、共通文や未取得文は使わない。"""
    chunks = [
        RetrievedChunk("HR-001-c0001", "HR-001", "申請に関する手順。", 1.0, {}),
        RetrievedChunk(
            "HR-001-c0002", "HR-001", "申請に関する手順。理由を確認して 再受付を判断する。", 0.9, {},
        ),
    ]
    llm = _FakeLLMClient(json.dumps({
        "evidence": [quote],
        "answer": "理由を確認して再受付を判断します。",
        "citations": ["HR-001-c0001"],
        "abstained": False,
    }))

    result = AnswerGenerator(llm).generate("再受付の手順は？", chunks, "2026-11-01")

    assert result.cited_chunk_ids == [expected_id]


def test_generator_abstains_without_calling_llm_when_no_chunks() -> None:
    """取得チャンクが0件のときは LLM を呼ばず回答保留になることを確認。"""
    llm = _FakeLLMClient("should not be called")
    gen = AnswerGenerator(llm)
    result = gen.generate("社長の誕生日は？", chunks=[], reference_date="2026-11-01")
    assert llm.called is False
    assert result.abstained is True
    assert result.answer == ABSTAIN_MESSAGE


@pytest.mark.parametrize(
    ("response", "status", "answer", "document_ids"),
    [
        ({"answer": "12,000円/泊です。", "citations": ["HR-011-c0001"], "abstained": False},
         "answered", "12,000円/泊です。", ["HR-011"]),
        ({"answer": ABSTAIN_MESSAGE, "citations": [], "abstained": True},
         "abstained", ABSTAIN_MESSAGE, []),
        ("12,000円/泊です。", "abstained", ABSTAIN_MESSAGE, []),
        ({"answer": 12000, "citations": [], "abstained": False},
         "abstained", ABSTAIN_MESSAGE, []),
        ({"answer": "12,000円/泊です。", "citations": "HR-011-c0001", "abstained": False},
         "abstained", ABSTAIN_MESSAGE, []),
        ({"answer": "12,000円/泊です。", "citations": [], "abstained": False},
         "abstained", ABSTAIN_MESSAGE, []),
        ({"answer": "12,000円/泊です。", "citations": [], "abstained": "false"},
         "abstained", ABSTAIN_MESSAGE, []),
        ({"answer": "資料からは判断できません。", "citations": ["HR-011-c0001"], "abstained": True},
         "abstained", ABSTAIN_MESSAGE, []),
    ],
    ids=[
        "normal-answer",
        "normal-abstention",
        "plain-text",
        "invalid-answer-type",
        "invalid-citations-type",
        "uncited-answer-is-withheld",
        "invalid-abstention-type",
        "canonical-abstention",
    ],
)
def test_pipeline_ask_and_audit_log(
    tmp_path: Path, response, status: str, answer: str, document_ids: list[str]
) -> None:
    """正常質問と権限拒否の双方で監査ログが記録され、機密本文が漏れないことを確認。"""
    config = load_config()
    resolved = config["resolved_paths"]
    users = load_users(resolved["users_file"])
    versions = load_versions(resolved["versions_file"])

    indexer = ChromaIndexer(chroma_dir=tmp_path / "chroma")
    embedder = _DummyEmbedder()
    indexer.index_chunks(
        [
            Chunk(
                chunk_id="HR-011-c0001",
                document_id="HR-011",
                text="秘密ではない社内規程本文: 宿泊費上限は12,000円/泊。",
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

    retriever = SafeRetriever(
        indexer=indexer,
        embedder=embedder,
        users=users,
        versions=versions,
    )
    raw_response = json.dumps(response, ensure_ascii=False) if isinstance(response, dict) else response
    llm = _FakeLLMClient(raw_response)
    logs_dir = tmp_path / "logs"
    pipeline = RagPipeline(
        retriever=retriever,
        generator=AnswerGenerator(llm),
        logs_dir=logs_dir,
    )

    # 1. 許可ユーザー
    ok_res = pipeline.ask("宿泊費上限は？", user_id="user_it_01")
    assert ok_res.status == status
    assert ok_res.answer == answer
    assert [c.document_id for c in ok_res.citations] == document_ids

    # 2. 未登録ユーザー（Fail Closed + 同系統案内）
    denied_res = pipeline.ask("宿泊費上限は？", user_id="unknown_user")
    assert denied_res.status == "denied"
    assert denied_res.answer == ABSTAIN_MESSAGE
    assert denied_res.citations == []

    # 監査ログの検証（原文本文が含まれないこと）
    log_text = (logs_dir / "audit.jsonl").read_text(encoding="utf-8")
    assert "秘密ではない社内規程本文" not in log_text
    entries = [json.loads(line) for line in log_text.splitlines() if line.strip()]
    assert [e["access_decision"] for e in entries] == ["allowed", "denied"]


@pytest.mark.parametrize(
    "document_ids, expected",
    [
        (["HR-002", "HR-029", "HR-014", "HR-011"], ["HR-002", "HR-011", "HR-029", "HR-014"]),
        (["HR-029", "HR-014"], ["HR-029", "HR-014"]),
        (["HR-011", "HR-014"], ["HR-011", "HR-014"]),
    ],
)
def test_generator_presents_primary_rule_before_related_notice(document_ids, expected) -> None:
    """取得済み文書だけを使い、対応する正式規程の提示位置を調整する。"""
    prompts: list[str] = []

    class RecordingLLM:
        def chat(self, system_prompt: str, user_prompt: str) -> str:
            prompts.append(user_prompt)
            return json.dumps({"answer": "", "citations": [], "abstained": True})

    generator = AnswerGenerator(RecordingLLM(), primary_document_by_notice={"HR-029": "HR-011"})
    chunks = [
        RetrievedChunk(f"{doc_id}-c0001", doc_id, "架空の参照資料", 1.0, {})
        for doc_id in document_ids
    ]
    generator.generate("宿泊費上限は？", chunks, "2026-11-01")
    positions = [prompts[0].index(f"document_id: {doc_id} ") for doc_id in expected]
    assert positions == sorted(positions)
    assert prompts[0].count("document_id: ") == len(document_ids)


@pytest.mark.parametrize(
    "question, reference_date, expected_question, expected_note",
    [
        ("来月の上限は？", "2026-11-01", "2026年12月の上限は？", "「来月」を2026年12月"),
        ("先月と再来月の上限は？", "2026-12-01", "2026年11月と2027年2月の上限は？",
         "「先月」を2026年11月、「再来月」を2027年2月"),
        ("2026年4月の会議で言った来月は？", "2026-11-01", "2026年4月の会議で言った来月は？", ""),
    ],
)
def test_generator_makes_relative_month_interpretation_explicit(
    question: str, reference_date: str, expected_question: str, expected_note: str,
) -> None:
    """相対月の年月と起点を明示し、明示年月との混在時は自動変換を避ける。"""
    prompts: list[str] = []

    class RecordingLLM:
        def chat(self, system_prompt: str, user_prompt: str) -> str:
            prompts.append(user_prompt)
            return json.dumps({"answer": "上限は5冊です。", "citations": ["HR-001-c0001"], "abstained": False})

    chunk = RetrievedChunk("HR-001-c0001", "HR-001", "資料の記載", 1.0, {})
    result = AnswerGenerator(RecordingLLM()).generate(question, [chunk], reference_date)
    assert f"質問: {expected_question}\n" in prompts[0]
    if expected_note:
        assert result.answer.startswith(f"基準日{reference_date}を起点に、{expected_note}と解釈しました。")
    else:
        assert result.answer == "上限は5冊です。"


def test_personnel_answer_keeps_supported_item_and_abstains_for_other_subject(tmp_path: Path) -> None:
    class PersonnelRetriever:
        default_reference_date = date(2026, 11, 1)

        def retrieve(self, query, **kwargs):
            assert kwargs["user_id"] == "user_general_01"
            assert kwargs["reference_date"] == "2026-11-01"
            return SimpleNamespace(
                reference_date=self.default_reference_date,
                chunks=[
                    RetrievedChunk(
                        "HR-019-c0003", "HR-019",
                        "最終出社日までに貸与端末・入館証を返却し、IT-002に基づきアカウントを失効する。",
                        1.0, {},
                    ),
                    RetrievedChunk(
                        "IT-002-c0001", "IT-002",
                        "退職時は最終勤務日の終了時点でアカウントを無効化する。",
                        0.9, {},
                    ),
                ],
            )

    llm = _FakeLLMClient("呼ばれない")
    pipeline = RagPipeline(PersonnelRetriever(), AnswerGenerator(llm), tmp_path)
    question = "退職者の貸与端末と入館証の返却期限と、休職者のアカウントの無効化時点は？"

    result = pipeline.ask(
        question, "user_general_01", reference_date="2026-11-01", ground_personnel_items=True,
    )

    assert result.status == "partial"
    assert "最終出社日まで" in result.answer
    assert "最終勤務日の終了時点" not in result.answer
    assert ABSTAIN_MESSAGE in result.answer
    assert [citation.chunk_id for citation in result.citations] == ["HR-019-c0003"]
    assert not llm.called
    audit = json.loads(pipeline.audit_log_path.read_text())
    assert audit["status"] == "partial"
    assert audit["cited_chunk_ids"] == ["HR-019-c0003"]


@pytest.mark.parametrize("question", [
    "退職者の貸与端末と入館証の返却期限と、異動者のアカウント無効化時点は？",
    "退職者の貸与端末と入館証の返却期限と、返却を完了とする時点は？",
])
def test_personnel_extraction_leaves_out_of_scope_questions_untouched(question: str) -> None:
    assert extract_items(question) == []


@pytest.mark.parametrize(("available_rule", "linked", "expected_citations"), [
    ("税込12,000円/泊", True, ["HR-029-c0001", "HR-011-c0001"]),
    ("税込12,000円/月", True, []),
    ("税抜12,000円/泊", True, []),
    ("税込12,000円/泊", False, []),
    (None, True, []),
])
def test_qualified_amount_requires_direct_grounding(available_rule, linked, expected_citations):
    """登録済みの正式規程だけで税区分と単位を補い、同額でも条件が違えば保留する。"""
    announcement = RetrievedChunk("HR-029-c0001", "HR-029", "上限は12,000円に改定。", 1.0, {})
    chunks = [announcement]
    if available_rule is not None:
        chunks.append(RetrievedChunk("HR-011-c0001", "HR-011", available_rule, 0.9, {}))
    llm = _FakeLLMClient(json.dumps({
        "answer": "上限は12,000円／泊（税込）です。",
        "citations": [announcement.chunk_id],
        "abstained": False,
    }))
    generator = AnswerGenerator(llm, {"HR-029": "HR-011"} if linked else {})
    result = generator.generate("宿泊費の上限は？", chunks, "2026-11-01")

    assert result.cited_chunk_ids == expected_citations
    assert result.abstained == (not expected_citations)


@pytest.mark.parametrize(("review", "answered"), [
    ({"answer": "支持あり", "citations": ["DOC-c1"], "abstained": False}, True),
    ({"answer": "根拠不足", "citations": [], "abstained": True}, False),
    ({"answer": "支持あり", "citations": ["DOC-c2"], "abstained": False}, False),
    ({"answer": "支持あり", "citations": [], "abstained": False}, False),
    ("判定できません", False),
])
def test_grounding_review_uses_only_final_citations(review, answered):
    from rag.generator import GROUNDING_REVIEW_PROMPT

    class ReviewingClient:
        def chat(self, instruction, message):
            if instruction == GROUNDING_REVIEW_PROMPT:
                data = json.loads(message)
                assert data["citations"] == [{"chunk_id": "DOC-c1", "text": "本人が理由を入力する。"}]
                return json.dumps(review) if isinstance(review, dict) else review
            return json.dumps({
                "answer": "本人が理由を入力します。",
                "citations": ["DOC-c1"],
                "abstained": False,
            })

    chunks = [
        RetrievedChunk("DOC-c1", "DOC", "本人が理由を入力する。", 1.0, {}),
        RetrievedChunk("DOC-c2", "DOC", "課長が承認する。", 0.9, {}),
    ]
    result = AnswerGenerator(ReviewingClient(), verify_grounding=True).generate(
        "入力者は誰ですか。", chunks, "2026-11-01",
    )

    assert result.abstained is not answered
    assert result.cited_chunk_ids == (["DOC-c1"] if answered else [])


def test_extract_registered_response_limits_audit_field_answer() -> None:
    query = "監査ログの記録項目のうち、質問を識別する項目は何ですか。ログに残さない情報も教えてください。"
    chunk = RetrievedChunk(
        "SC-009-c0003", "SC-009",
        "監査ログ項目：request_id、query_digest。\n文書本文や認証トークンをログに保存しない。",
        1.0, {},
    )
    llm = _FakeLLMClient("呼ばれない")
    generator = AnswerGenerator(llm)

    result = generator.generate(query, [chunk], "2026-11-01")

    assert "query_digest" in result.answer and "request_id" not in result.answer
    assert result.cited_chunk_ids == ["SC-009-c0003"]
    assert generator.generate(query, [], "2026-11-01").abstained
    assert not llm.called


@pytest.mark.parametrize(("number_of_days", "doc_id", "day"), [(7, "IT-T02-V1", 14), (14, "IT-T02-V2", 16)])
def test_extract_monitor_loan_period_preserves_calendar_days(number_of_days, doc_id, day) -> None:
    query = f"貸出モニターは2026年7月{day}日適用の規程で標準何日借りられますか。"
    chunk = RetrievedChunk(
        f"{doc_id}-c0002", doc_id, f"貸出モニターの標準貸出期間は{number_of_days}暦日です。", 1.0, {},
    )
    llm = _FakeLLMClient("呼ばれない")

    result = AnswerGenerator(llm).generate(query, [chunk], f"2026-07-{day}")

    assert f"{number_of_days}暦日" in result.answer
    assert result.cited_chunk_ids == [chunk.chunk_id]
    assert not llm.called


@pytest.mark.parametrize(("question", "document_id", "text", "answer_part"), [
    ("端末故障で打刻できなかった場合、勤怠記録をどう補正しますか。", "HR-002",
     "端末故障の場合は管理者が勤怠記録を監査ログ付きで補正する。", "管理者"),
    ("雇用契約書のひな形に含まれる契約項目を4つ挙げてください。", "HR-020",
     "本資料は「雇用期間、勤務地、労働条件、秘密保持条項を含む架空契約書テンプレート。」を対象とする。",
     "雇用期間、勤務地、労働条件、秘密保持条項"),
    ("Windows版VPNのR-401は何を意味しますか。", "IT-005",
     "R-401は認証失敗、R-503はVPNゲートウェイ一時停止を示す。", "R-401は認証失敗"),
    ("異動時にアクセス権はいつ再評価しますか。拒否を記録する先も教えてください。", "SC-003",
     "異動・退職時は権限を即時再評価し、アクセス拒否も監査ログへ記録する。", "監査ログ"),
])
def test_registered_normal_answers_require_matching_source(question, document_id, text, answer_part):
    class UnexpectedLLM:
        def chat(self, *_args):
            pytest.fail("原文から確定できる条件ではモデルを呼び出さない")

    generator = AnswerGenerator(UnexpectedLLM(), verify_grounding=True)
    source = RetrievedChunk("valid-c1", document_id, text, 1.0, {})
    unrelated = RetrievedChunk("other-c1", "OTHER", text, 1.0, {})
    result = generator.generate(question, [unrelated, source], "2026-11-01")
    assert not result.abstained
    assert answer_part in result.answer
    assert result.cited_chunk_ids == [source.chunk_id]

    unsupported = generator.generate(question, [unrelated], "2026-11-01")
    assert unsupported.abstained
    assert unsupported.cited_chunk_ids == []


@pytest.mark.parametrize(("question", "document_id", "text", "expected", "wrong_text"), [
    ("通勤手当の申請記録はどこに保管し、どの承認情報を追跡できますか。", "HR-009",
     "申請の記録はStellaPortalに保管し、承認者・承認日時・差戻し理由を追跡できるようにする。",
     "StellaPortal", "申請の記録は保存しない。"),
    ("経費精算の申請内容に承認履歴がない場合は、誰に差し戻し、どの受付番号を記録する例になっていますか。",
     "HR-013", "ケースB：申請内容に承認履歴がない場合、手続きを進めず所属長へ差戻し、受付番号RAG-HR-013-26010を記録する。",
     "RAG-HR-013-26010", "ケースB：申請内容に承認履歴がない場合、手続きを進めず所属長へ差戻し、受付番号RAG-HR-014-26010を記録する。"),
    ("社内Git運用の例外を事後処理するとき、監査記録に残す４項目は何ですか？", "IT-023",
     "- 例外の事後処理では承認者・理由・有効期限・影響対象を監査記録に残す。",
     "承認者・理由・有効期限・影響対象", "例外の事後処理では承認者・理由を監査記録に残す。"),
    ("標的型メール対応訓練レポートの例外対応で、通常手順からの逸脱を一次判断するのは誰ですか。", "SC-007",
     "・通常手順からの逸脱がある場合は架空 担当者が一次判断し、権限外の案件は情報所有部署へ確認を求める。",
     "架空 担当者が一次判断する。", "権限外の案件は情報所有部署へ確認を求める。"),
])
def test_document_fact_keeps_subject_and_role_bound_to_source(question, document_id, text, expected, wrong_text):
    llm = _FakeLLMClient("呼ばれない")
    generator = AnswerGenerator(llm, verify_grounding=True)
    other_document = RetrievedChunk("other", "OTHER", text, 1.0, {})
    source = RetrievedChunk("source", document_id, text, 0.9, {})
    result = generator.generate(question, [other_document, source], "2026-11-01")
    assert expected in result.answer
    assert "情報所有部署" not in result.answer
    assert result.cited_chunk_ids == ["source"]

    unsupported = RetrievedChunk("unsupported", document_id, wrong_text, 0.8, {})
    result = generator.generate(question, [other_document, unsupported], "2026-11-01")
    assert result.abstained
    assert result.cited_chunk_ids == []
    assert not llm.called
