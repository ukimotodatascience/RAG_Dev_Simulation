"""E5（intfloat/multilingual-e5-small）によるテキスト埋め込みモジュール。"""

from __future__ import annotations

from typing import Protocol, Sequence


class Embedder(Protocol):
    """検索・索引化で共通利用する Embedder インターフェース。"""

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """文書チャンク列をベクトル列へ変換する。"""
        ...

    def embed_query(self, text: str) -> list[float]:
        """検索クエリを1本のベクトルへ変換する。"""
        ...


class E5Embedder:
    """E5 系の query:/passage: 接頭辞と正規化を適用する Embedder。"""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        query_prefix: str = "query: ",
        passage_prefix: str = "passage: ",
        normalize_embeddings: bool = True,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.normalize_embeddings = normalize_embeddings
        self.batch_size = batch_size
        self._model = None

    def _get_model(self):
        """初回利用時に SentenceTransformer モデルをロードする。"""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """文書チャンクへ passage: 接頭辞を付けてベクトル化する。"""
        if not texts:
            return []
        prefixed = [f"{self.passage_prefix}{t}" for t in texts]
        model = self._get_model()
        vectors = model.encode(
            prefixed,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        """質問文へ query: 接頭辞を付けてベクトル化する。"""
        prefixed = f"{self.query_prefix}{text}"
        model = self._get_model()
        vector = model.encode(
            prefixed,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        return vector.tolist()
