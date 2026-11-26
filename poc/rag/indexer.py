"""ChromaDB へのチャンク索引作成・更新・削除を行うモジュール。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import chromadb

from rag.chunker import Chunk
from rag.embeddings import Embedder


def group_metadata_key(group_name: str) -> str:
    """空白と下線を同一視せず、認可グループを可逆な属性名へ変換する。

    前後の空白は既存ユーザー読込と同じく除去する。内部の空白・下線・
    エスケープ記号を符号化し、通常の日本語グループの属性名は維持する。
    """
    normalized = "".join(
        "".join(f"%{byte:02X}" for byte in char.encode("utf-8"))
        if char in {"%", "_"} or char.isspace()
        else char
        for char in group_name.strip()
    )
    return f"group_{normalized}"


def to_chroma_metadata(chunk: Chunk) -> dict[str, str | int | float | bool]:
    """チャンクのメタデータを ChromaDB が受け付けるスカラー値のみに正規化する。"""
    meta: dict[str, str | int | float | bool] = {}

    for key, value in chunk.metadata.items():
        if key == "allowed_groups":
            if isinstance(value, list):
                for group in value:
                    if isinstance(group, str) and group.strip():
                        meta[group_metadata_key(group)] = True
            continue

        if isinstance(value, (str, int, float, bool)):
            meta[key] = value
        elif value is not None:
            meta[key] = str(value)

    # 検索前スコープ判定に使う文書プレフィックス（HR / IT / SC / SA / MG）を明示保存
    if "doc_prefix" not in meta and "-" in chunk.document_id:
        meta["doc_prefix"] = chunk.document_id.split("-", 1)[0]

    return meta


class ChromaIndexer:
    """ローカル永続化 ChromaDB に対する索引操作クラス。"""

    def __init__(
        self,
        chroma_dir: Path | str,
        collection_name: str = "internal_documents_v1",
        distance_metric: str = "cosine",
    ) -> None:
        self.chroma_dir = Path(chroma_dir)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.distance_metric = distance_metric
        self.client = chromadb.PersistentClient(path=str(self.chroma_dir))

    def get_or_create_collection(self, rebuild: bool = False):
        """コレクションを取得する。rebuild=True の場合は既存を削除して再作成する。"""
        if rebuild:
            existing = [c.name for c in self.client.list_collections()]
            if self.collection_name in existing:
                self.client.delete_collection(name=self.collection_name)

        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": self.distance_metric},
        )

    def index_chunks(
        self,
        chunks: Sequence[Chunk],
        embedder: Embedder,
        rebuild: bool = False,
        batch_size: int = 100,
    ) -> int:
        """チャンク列をベクトル化して ChromaDB へ upsert し、登録件数を返す。"""
        collection = self.get_or_create_collection(rebuild=rebuild)
        if not chunks:
            return 0

        total_indexed = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            ids = [c.chunk_id for c in batch]
            texts = [c.text for c in batch]
            metadatas: list[dict[str, Any]] = [to_chroma_metadata(c) for c in batch]
            embeddings = embedder.embed_passages(texts)

            collection.upsert(
                ids=ids,
                documents=texts,
                metadatas=metadatas,
                embeddings=embeddings,
            )
            total_indexed += len(batch)

        return total_indexed

    def count(self) -> int:
        """現在のコレクション内チャンク数を返す。"""
        collection = self.get_or_create_collection(rebuild=False)
        return collection.count()
