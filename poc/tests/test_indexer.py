"""indexer.py の単体テスト（スカラーメタデータ正規化・upsert・rebuild・ACLフィルタ検索）。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

POC_ROOT = Path(__file__).resolve().parent.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from rag.chunker import Chunk
from rag.indexer import ChromaIndexer, group_metadata_key, to_chroma_metadata


class _DummyEmbedder:
    """外部モデルをダウンロードせずにテストするための軽量モック Embedder。"""

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, float(i + 1), 0.5] for i, _ in enumerate(texts)]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 1.0, 0.5]


def test_to_chroma_metadata_expands_allowed_groups() -> None:
    """allowed_groups 配列が group_XXX=True のスカラーへ展開されることを確認。"""
    chunk = Chunk(
        chunk_id="HR-001-c0001",
        document_id="HR-001",
        text="就業規則のテスト",
        metadata={
            "document_id": "HR-001",
            "allowed_groups": ["全社員", "人事・総務"],
            "status": "有効",
            "page": 1,
        },
    )
    meta = to_chroma_metadata(chunk)
    assert "allowed_groups" not in meta
    assert meta[group_metadata_key("全社員")] is True
    assert meta[group_metadata_key("人事・総務")] is True
    assert meta["doc_prefix"] == "HR"
    assert meta["page"] == 1


def test_chroma_indexer_upsert_rebuild_and_acl_filter(tmp_path: Path) -> None:
    """upsert の重複防止、rebuild 再構築、group_XXX=True でのフィルタ検索を確認。"""
    indexer = ChromaIndexer(chroma_dir=tmp_path / "chroma_db")
    embedder = _DummyEmbedder()

    chunks = [
        Chunk(
            chunk_id="HR-001-c0001",
            document_id="HR-001",
            text="全社員向けの就業規則",
            metadata={"document_id": "HR-001", "allowed_groups": ["全社員"], "status": "有効"},
        ),
        Chunk(
            chunk_id="MG-001-c0001",
            document_id="MG-001",
            text="経営企画限定の予算資料",
            metadata={"document_id": "MG-001", "allowed_groups": ["経営企画"], "status": "有効"},
        ),
    ]

    # 初回登録と同一ID再登録（重複しないこと）
    assert indexer.index_chunks(chunks, embedder=embedder, rebuild=False) == 2
    assert indexer.count() == 2
    indexer.index_chunks(chunks, embedder=embedder, rebuild=False)
    assert indexer.count() == 2

    # 検索前ACLフィルタ相当の where 条件で許可文書のみ返ること
    col = indexer.get_or_create_collection(rebuild=False)
    res = col.query(
        query_embeddings=[embedder.embed_query("就業規則")],
        n_results=5,
        where={group_metadata_key("全社員"): True},
    )
    assert res["ids"][0] == ["HR-001-c0001"]

    # rebuild=True で1件のみに再構築されること
    assert indexer.index_chunks([chunks[0]], embedder=embedder, rebuild=True) == 1
    assert indexer.count() == 1


def test_ingest_refreshes_entire_index_from_current_documents(tmp_path: Path, monkeypatch, capsys) -> None:
    """CLI再取込で短縮・削除・ACL変更を反映し、現行文書の索引を維持する。"""
    import json

    import main
    from rag import load_config

    config = load_config()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    metadata_file = data_dir / "metadata.jsonl"
    chroma_dir = tmp_path / "chroma"
    config["resolved_paths"].update(
        data_dir=data_dir, metadata_file=metadata_file, chroma_dir=chroma_dir,
    )
    config["chunking"].update(size=100, overlap=0)
    monkeypatch.setattr(main, "load_config", lambda: config)
    monkeypatch.setattr(main, "E5Embedder", lambda **kwargs: _DummyEmbedder())

    def write_documents(rows: list[tuple[str, str, str]]) -> None:
        metadata = []
        for document_id, group, text in rows:
            filename = f"{document_id}.md"
            (data_dir / filename).write_text(text, encoding="utf-8")
            metadata.append({
                "document_id": document_id, "relative_path": filename, "format": "MD",
                "allowed_groups": [group], "status": "有効", "effective_from": "2026-01-01",
            })
        metadata_file.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in metadata),
            encoding="utf-8",
        )

    write_documents([
        ("HR-801", "全社員", "初版の長い案内です。" * 80),
        ("HR-802", "全社員", "登録終了予定の案内です。"),
        ("HR-803", "全社員", "変更予定の受付案内です。"),
    ])
    assert main.cmd_ingest() == 0
    indexer = ChromaIndexer(chroma_dir, config["vector_db"]["collection_name"])
    before = indexer.get_or_create_collection().get(include=["metadatas"])
    assert sum(meta["document_id"] == "HR-801" for meta in before["metadatas"]) > 1
    assert {meta["document_id"] for meta in before["metadatas"]} == {"HR-801", "HR-802", "HR-803"}

    (data_dir / "HR-802.md").unlink()
    write_documents([
        ("HR-801", "全社員", "最新版の短い案内です。"),
        ("HR-803", "人事・総務", "更新済みの受付案内です。"),
    ])
    for _ in range(2):
        assert main.cmd_ingest() == 0
        current = indexer.get_or_create_collection()
        records = current.get(include=["documents", "metadatas"])
        assert len(records["ids"]) == 2
        assert set(records["documents"]) == {"最新版の短い案内です。", "更新済みの受付案内です。"}
        restricted = next(meta for meta in records["metadatas"] if meta["document_id"] == "HR-803")
        assert group_metadata_key("全社員") not in restricted
        assert restricted[group_metadata_key("人事・総務")] is True
    assert '"failed_documents": 0' in capsys.readouterr().out
