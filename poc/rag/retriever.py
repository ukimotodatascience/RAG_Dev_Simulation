"""検索前ACLおよび基準日時フィルタを適用した安全な候補検索モジュール。"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from rag.acl import (
    UserProfile,
    VersionRule,
    authorize_user,
    build_chroma_where,
    is_chunk_allowed,
    load_users,
    parse_iso_date,
)
from rag.embeddings import Embedder
from rag.indexer import ChromaIndexer


@dataclass
class RetrievedChunk:
    """検索で取得されたチャンクと類似度スコア。"""

    chunk_id: str
    document_id: str
    text: str
    score: float
    metadata: dict[str, Any]


@dataclass
class RetrievalResult:
    """検索結果と適用済み条件のサマリ。"""

    user: UserProfile
    reference_date: date
    chunks: list[RetrievedChunk]


def infer_reference_date_from_query(query: str, default_date: date) -> date | None:
    """質問文に明示された過去年月（例: 2026年4月）から基準日を推定する。"""
    match = re.search(r"(20\d{2})年(\d{1,2})月(?:(\d{1,2})日)?", query)
    if not match:
        return None
    year = int(match.group(1))
    month = int(match.group(2))
    if not 1 <= month <= 12:
        return None
    if match.group(3):
        day = int(match.group(3))
        max_day = calendar.monthrange(year, month)[1]
        day = min(max(day, 1), max_day)
    else:
        day = 15
    candidate = date(year, month, day)
    # 既定日より過去の年月が指定された場合のみ過去時点として採用
    if candidate < date(default_date.year, default_date.month, 1):
        return candidate
    return None


def _normalize_scores(values: list[float]) -> list[float]:
    """0.0〜1.0 の範囲へ Min-Max 正規化する。"""
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi - lo < 1e-9:
        return [1.0 if hi > 0 else 0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


class SafeRetriever:
    """検索前ACL・公開範囲・基準日時を保証する Retriever。"""

    def __init__(
        self,
        indexer: ChromaIndexer,
        embedder: Embedder,
        users: dict[str, UserProfile],
        versions: dict[str, VersionRule],
        default_reference_date: str = "2026-11-01",
        initial_scope_prefixes: Sequence[str] = ("HR", "IT", "SC"),
        hybrid_enabled: bool = False,
        hybrid_dense_weight: float = 0.6,
        users_file: Path | None = None,
    ) -> None:
        self.indexer = indexer
        self.embedder = embedder
        self.users = users
        self.users_file = users_file
        self.versions = versions
        self.default_reference_date = parse_iso_date(default_reference_date)
        self.initial_scope_prefixes = tuple(initial_scope_prefixes)
        self.hybrid_enabled = hybrid_enabled
        self.hybrid_dense_weight = hybrid_dense_weight

    def retrieve(
        self,
        query: str,
        user_id: str,
        reference_date: str | None = None,
        top_k: int = 5,
        include_test_scope: bool = False,
        include_history: bool = False,
    ) -> RetrievalResult:
        """ACL・公開範囲・基準日を適用して上位 top_k 件のチャンクを返す。"""
        if not query or not query.strip():
            raise ValueError("質問文が空です。")
        if top_k <= 0:
            raise ValueError("top_k は1以上の整数を指定してください。")

        # 1. ユーザー認可（未登録・停止ユーザーは即拒否）
        users = load_users(self.users_file) if self.users_file is not None else self.users
        user = authorize_user(user_id=user_id, users=users)

        # 2. 基準日の確定（未指定時は質問文中の過去年月も考慮）
        if reference_date:
            ref_date = parse_iso_date(reference_date)
        else:
            inferred = infer_reference_date_from_query(query, self.default_reference_date)
            ref_date = inferred or self.default_reference_date

        is_historical_date = ref_date < self.default_reference_date

        # 3. 検索前フィルタ（ChromaDB where）の構築
        where = build_chroma_where(
            user=user,
            initial_scope_prefixes=self.initial_scope_prefixes,
            include_test_scope=include_test_scope,
            include_history=include_history,
            is_historical_date=is_historical_date,
        )

        collection = self.indexer.get_or_create_collection(rebuild=False)
        total_count = collection.count()
        if total_count == 0:
            return RetrievalResult(user=user, reference_date=ref_date, chunks=[])

        # Hybrid時はACL通過集合内でTF-IDF再順位付けするため全候補上限で取得
        fetch_k = total_count if self.hybrid_enabled else min(max(top_k * 4, 20), total_count)
        query_vec = self.embedder.embed_query(query.strip())

        raw = collection.query(
            query_embeddings=[query_vec],
            n_results=fetch_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        # 4. 応答前の再検証（ACL・スコープ・基準日）
        allowed_candidates: list[RetrievedChunk] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
            meta_dict = dict(meta or {})
            if not is_chunk_allowed(
                metadata=meta_dict,
                user=user,
                reference_date=ref_date,
                versions=self.versions,
                initial_scope_prefixes=self.initial_scope_prefixes,
                include_test_scope=include_test_scope,
                include_history=include_history,
            ):
                continue

            similarity = round(1.0 - float(dist), 6)
            allowed_candidates.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    document_id=str(meta_dict.get("document_id", "")),
                    text=text or "",
                    score=similarity,
                    metadata=meta_dict,
                )
            )

        if not self.hybrid_enabled or not allowed_candidates:
            return RetrievalResult(
                user=user,
                reference_date=ref_date,
                chunks=allowed_candidates[:top_k],
            )

        # 5. Hybrid Search（許可済み候補のみに対し文字2-4gram TF-IDFを併用）
        corpus_texts = [
            f"{c.metadata.get('file_name', '')} {c.metadata.get('category', '')} {c.text}"
            for c in allowed_candidates
        ]
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        tfidf_matrix = vectorizer.fit_transform(corpus_texts)
        query_tfidf = vectorizer.transform([query.strip()])
        sparse_scores = cosine_similarity(query_tfidf, tfidf_matrix).flatten().tolist()

        dense_norm = _normalize_scores([c.score for c in allowed_candidates])
        sparse_norm = _normalize_scores(sparse_scores)
        w = min(max(self.hybrid_dense_weight, 0.0), 1.0)

        for cand, d_s, sp_s in zip(allowed_candidates, dense_norm, sparse_norm):
            cand.score = round(w * d_s + (1.0 - w) * sp_s, 6)

        allowed_candidates.sort(key=lambda c: c.score, reverse=True)
        return RetrievalResult(
            user=user,
            reference_date=ref_date,
            chunks=allowed_candidates[:top_k],
        )
