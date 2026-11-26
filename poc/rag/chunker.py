"""抽出済み文書を意味の切れ目（見出し・段落・表の行）を優先してチャンク分割するモジュール。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rag.loader import LoadedDocument, TextSegment

# 後の ACL フィルタ・出典表示・監査のためにチャンクへ引き継ぐメタデータ項目
INHERITED_METADATA_KEYS = (
    "document_id",
    "company",
    "department",
    "category",
    "file_name",
    "format",
    "classification",
    "allowed_groups",
    "status",
    "effective_from",
    "updated_at",
    "relative_path",
)


@dataclass
class Chunk:
    """検索・インデックス登録の最小単位となるチャンク。"""

    chunk_id: str
    document_id: str
    text: str
    location: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def _split_long_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """chunk_size を超える長文を、改行・句点優先で overlap を保ちつつ分割する。"""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # 後半領域から改行・句点・読点の切れ目を探して意味の分断を抑える
            search_from = start + max(chunk_size // 2, 1)
            split_at = -1
            for sep in ("\n\n", "\n", "。", "．", ".", "、", " "):
                pos = cleaned.rfind(sep, search_from, end)
                if pos != -1:
                    split_at = pos + len(sep)
                    break
            if split_at > start:
                end = split_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(end - overlap, start + 1)
        start = next_start

    return chunks


def _segment_group_key(loc: dict[str, Any]) -> tuple[Any, ...]:
    """異なるページ・シート・見出しセクションが混在しないよう境界キーを返す。"""
    return (
        loc.get("page"),
        loc.get("sheet"),
        loc.get("section"),
        "row" in loc,
    )


def _pack_segments(
    segments: list[TextSegment],
    chunk_size: int,
    overlap: int,
) -> list[tuple[str, dict[str, Any]]]:
    """同一境界内のセグメントを行・段落単位でパッキングまたは分割する。"""
    results: list[tuple[str, dict[str, Any]]] = []
    buffer_texts: list[str] = []
    buffer_loc: dict[str, Any] = {}
    buffer_len = 0

    def flush_buffer() -> None:
        nonlocal buffer_texts, buffer_loc, buffer_len
        if buffer_texts:
            results.append(("\n".join(buffer_texts), dict(buffer_loc)))
            buffer_texts = []
            buffer_loc = {}
            buffer_len = 0

    for seg in segments:
        seg_text = seg.text.strip()
        if not seg_text:
            continue

        # 1セグメント単体で chunk_size を超える場合はバッファを吐き出してから分割
        if len(seg_text) > chunk_size:
            flush_buffer()
            for piece in _split_long_text(seg_text, chunk_size=chunk_size, overlap=overlap):
                results.append((piece, dict(seg.location)))
            continue

        projected = buffer_len + (1 if buffer_texts else 0) + len(seg_text)
        if buffer_texts and projected > chunk_size:
            # 表の行（row を持つ）は行単位を保つため直前チャンクの末尾重複は付けない
            prev_last = buffer_texts[-1] if "row" not in seg.location else ""
            flush_buffer()
            if prev_last and len(prev_last) <= overlap and len(prev_last) + 1 + len(seg_text) <= chunk_size:
                buffer_texts = [prev_last, seg_text]
                buffer_loc = dict(seg.location)
                buffer_len = len(prev_last) + 1 + len(seg_text)
                continue

        if not buffer_texts:
            buffer_loc = dict(seg.location)
        buffer_texts.append(seg_text)
        buffer_len = projected

    flush_buffer()
    return results


def chunk_document(
    document: LoadedDocument,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[Chunk]:
    """1文書をチャンク列に分割し、位置情報とACL等のメタデータを引き継ぐ。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size は1以上の整数を指定してください。")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap は 0 以上かつ chunk_size 未満を指定してください。")

    base_meta = {
        key: document.metadata[key]
        for key in INHERITED_METADATA_KEYS
        if key in document.metadata
    }

    # 境界キーが同じ連続セグメントごとにグループ化して処理
    grouped_segments: list[list[TextSegment]] = []
    current_group: list[TextSegment] = []
    current_key: tuple[Any, ...] | None = None

    for seg in document.segments:
        key = _segment_group_key(seg.location)
        if current_group and key != current_key:
            grouped_segments.append(current_group)
            current_group = []
        current_group.append(seg)
        current_key = key

    if current_group:
        grouped_segments.append(current_group)

    chunks: list[Chunk] = []
    chunk_index = 1

    for group in grouped_segments:
        for text, loc in _pack_segments(group, chunk_size=chunk_size, overlap=overlap):
            chunk_id = f"{document.document_id}-c{chunk_index:04d}"
            chunk_meta = dict(base_meta)
            chunk_meta["chunk_id"] = chunk_id
            for loc_key in ("page", "section", "sheet", "row", "paragraph", "table"):
                if loc_key in loc:
                    chunk_meta[loc_key] = loc[loc_key]

            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    document_id=document.document_id,
                    text=text,
                    location=loc,
                    metadata=chunk_meta,
                )
            )
            chunk_index += 1

    return chunks


def chunk_documents(
    documents: list[LoadedDocument],
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[Chunk]:
    """複数文書を一括でチャンク分割する。"""
    all_chunks: list[Chunk] = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc, chunk_size=chunk_size, overlap=overlap))
    return all_chunks
