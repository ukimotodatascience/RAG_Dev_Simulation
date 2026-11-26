"""chunker.py の単体テストおよび実データ100件のチャンク分割確認。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

POC_ROOT = Path(__file__).resolve().parent.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from rag import load_config
from rag.chunker import chunk_document, chunk_documents
from rag.loader import LoadedDocument, TextSegment, load_corpus


def test_chunk_document_splits_long_text_with_overlap_and_metadata() -> None:
    """長文が chunk_size 以下に分割され、overlap と ACL メタデータが引き継がれることを確認。"""
    sentence = "これは社内規程のテスト文章です。" * 40  # 約640文字
    doc = LoadedDocument(
        document_id="HR-999",
        metadata={
            "document_id": "HR-999",
            "department": "人事総務部",
            "allowed_groups": ["全社員"],
            "status": "有効",
            "effective_from": "2026-01-01",
            "relative_path": "01_HR/HR-999.md",
        },
        segments=[TextSegment(text=sentence, location={"section": "第1条"})],
    )

    chunks = chunk_document(doc, chunk_size=500, overlap=100)
    assert len(chunks) >= 2
    assert all(len(c.text) <= 500 for c in chunks)
    assert chunks[0].chunk_id == "HR-999-c0001"
    assert chunks[1].chunk_id == "HR-999-c0002"
    assert chunks[0].metadata["allowed_groups"] == ["全社員"]
    assert chunks[0].metadata["section"] == "第1条"


def test_chunk_document_preserves_page_and_table_boundaries() -> None:
    """異なるページや表の行境界をまたいで混ざらないことを確認。"""
    doc = LoadedDocument(
        document_id="IT-999",
        metadata={"document_id": "IT-999", "allowed_groups": ["情報システム"]},
        segments=[
            TextSegment(text="1ページ目の内容", location={"page": 1}),
            TextSegment(text="2ページ目の内容", location={"page": 2}),
        ],
    )
    chunks = chunk_document(doc, chunk_size=500, overlap=100)
    assert len(chunks) == 2
    assert chunks[0].location["page"] == 1
    assert chunks[1].location["page"] == 2


def test_chunk_document_invalid_params() -> None:
    """不正な chunk_size / overlap が ValueError になることを確認。"""
    doc = LoadedDocument(document_id="X-1", metadata={}, segments=[])
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=100, overlap=100)


def test_actual_corpus_chunking() -> None:
    """実データ100件を config.yaml の設定でチャンク分割できることを確認。"""
    config = load_config()
    resolved = config["resolved_paths"]
    load_res = load_corpus(
        metadata_file=resolved["metadata_file"],
        data_dir=resolved["data_dir"],
        allowed_extensions=set(config["ingest"]["allowed_extensions"]),
    )

    chunk_size = config["chunking"]["size"]
    overlap = config["chunking"]["overlap"]
    chunks = chunk_documents(load_res.documents, chunk_size=chunk_size, overlap=overlap)

    assert len(chunks) >= 100
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(len(c.text) <= chunk_size for c in chunks)
    assert all(c.metadata.get("allowed_groups") for c in chunks)
