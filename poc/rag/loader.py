"""文書メタデータ検証および6形式（PDF/DOCX/XLSX/MD/HTML/CSV）のテキスト抽出モジュール。"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pymupdf
import openpyxl
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

DEFAULT_ALLOWED_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".md", ".html", ".csv"}


@dataclass
class TextSegment:
    """位置情報を保持した抽出テキスト断片。"""

    text: str
    location: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadedDocument:
    """検証・抽出に成功した文書。"""

    document_id: str
    metadata: dict[str, Any]
    segments: list[TextSegment]

    @property
    def full_text(self) -> str:
        """全セグメントを改行結合した本文を返す。"""
        return "\n".join(seg.text for seg in self.segments if seg.text)


@dataclass
class LoadError:
    """検証または抽出に失敗した文書の記録（Fail Closed 隔離用）。"""

    document_id: str
    relative_path: str
    reason: str


@dataclass
class LoadResult:
    """文書一括ロードの結果サマリ。"""

    documents: list[LoadedDocument]
    errors: list[LoadError]
    total_records: int


def _validate_relative_path(data_dir: Path, relative_path: str) -> Path:
    """相対パスが data_dir 配下に収まることを検証し、解決済みパスを返す。"""
    if not relative_path or not isinstance(relative_path, str):
        raise ValueError("relative_path が未設定または不正です。")

    rel = Path(relative_path)
    if rel.is_absolute():
        raise ValueError(f"絶対パスは許可されていません: {relative_path}")
    if ".." in rel.parts:
        raise ValueError(f"上位ディレクトリ参照（..）は禁止されています: {relative_path}")

    resolved_base = data_dir.resolve()
    resolved_target = (resolved_base / rel).resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise ValueError(f"data_dir 外へのパス参照は禁止されています: {relative_path}") from exc

    return resolved_target


def _validate_metadata_record(
    record: dict[str, Any],
    seen_ids: set[str],
    allowed_extensions: set[str],
    data_dir: Path,
) -> Path:
    """1件分のメタデータを検証し、対象ファイルパスを返す。異常時は ValueError を送出。"""
    doc_id = record.get("document_id")
    if not doc_id or not isinstance(doc_id, str):
        raise ValueError("document_id が未設定です。")
    if doc_id in seen_ids:
        raise ValueError(f"document_id が重複しています: {doc_id}")

    if "status" in record and record["status"] not in ("有効", "廃止"):
        raise ValueError(f"status が不正です: {doc_id}")
    if "effective_from" in record:
        effective_from = record["effective_from"]
        if not isinstance(effective_from, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", effective_from):
            raise ValueError(f"effective_from が不正です: {doc_id}")
        try:
            date.fromisoformat(effective_from)
        except ValueError as exc:
            raise ValueError(f"effective_from が不正です: {doc_id}") from exc

    allowed_groups = record.get("allowed_groups")
    if (
        not isinstance(allowed_groups, list)
        or len(allowed_groups) == 0
        or any(not isinstance(g, str) or not g.strip() for g in allowed_groups)
    ):
        raise ValueError(f"allowed_groups が未設定または不正です: {doc_id}")

    relative_path = record.get("relative_path", "")
    target_path = _validate_relative_path(data_dir, relative_path)

    ext = target_path.suffix.lower()
    if ext not in allowed_extensions:
        raise ValueError(f"許可されていない拡張子です: {ext}")

    declared_format = str(record.get("format", "")).strip().lower()
    if declared_format and f".{declared_format}" != ext:
        raise ValueError(f"format ({declared_format}) と拡張子 ({ext}) が一致しません。")

    if not target_path.exists() or not target_path.is_file():
        raise ValueError(f"ファイルが存在しません: {relative_path}")

    return target_path


def _extract_pdf(path: Path) -> list[TextSegment]:
    """PDFからページ単位で本文を抽出する。文字抽出できないページがあればエラー。"""
    segments: list[TextSegment] = []
    empty_pages: list[int] = []

    with pymupdf.open(path) as doc:
        if not doc.is_pdf:
            raise ValueError("文書の内容がPDF形式ではありません。")
        if len(doc) == 0:
            raise ValueError("PDFのページ数が0です。")
        for page_index, page in enumerate(doc, start=1):
            text = (page.get_text("text") or "").strip()
            if not text:
                empty_pages.append(page_index)
                continue
            segments.append(TextSegment(text=text, location={"page": page_index}))

    if empty_pages:
        raise ValueError(f"PDFの文字抽出に失敗したページがあります: {empty_pages}")
    return segments


def _extract_docx(path: Path) -> list[TextSegment]:
    """DOCXから段落・表を出現順に抽出し、見出しと位置情報を保持する。"""
    doc = DocxDocument(str(path))
    segments: list[TextSegment] = []
    current_section = ""
    para_idx = 0
    table_idx = 0

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            para_idx += 1
            style_name = para.style.name if para.style else ""
            if style_name.startswith("Heading"):
                current_section = text
            location: dict[str, Any] = {"paragraph": para_idx}
            if current_section:
                location["section"] = current_section
            segments.append(TextSegment(text=text, location=location))
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            table_idx += 1
            for row_idx, row in enumerate(table.rows, start=1):
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if not any(cells):
                    continue
                row_text = " | ".join(cells)
                location = {"table": table_idx, "row": row_idx}
                if current_section:
                    location["section"] = current_section
                segments.append(TextSegment(text=row_text, location=location))

    return segments


def _extract_xlsx(path: Path) -> list[TextSegment]:
    """XLSXからシート・ヘッダー・行番号・列値の組を抽出する。"""
    wb = openpyxl.load_workbook(filename=str(path), data_only=True, read_only=True)
    segments: list[TextSegment] = []

    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
            if not rows:
                continue

            # 最初に値が入っている行をヘッダー行として扱う
            header_idx: int | None = None
            headers: list[str] = []
            for idx, row in enumerate(rows):
                if any(cell is not None and str(cell).strip() != "" for cell in row):
                    header_idx = idx
                    headers = [
                        str(cell).strip() if cell is not None and str(cell).strip() != "" else f"col_{i + 1}"
                        for i, cell in enumerate(row)
                    ]
                    break

            if header_idx is None:
                continue

            # ヘッダー行自体も1行目として記録し、以降の行はヘッダー名と組で表現する
            header_line = " | ".join(headers)
            segments.append(
                TextSegment(
                    text=f"[シート: {sheet_name}] ヘッダー: {header_line}",
                    location={"sheet": sheet_name, "row": header_idx + 1},
                )
            )

            for row_offset, row in enumerate(rows[header_idx + 1 :], start=header_idx + 2):
                pairs: list[str] = []
                for col_idx, val in enumerate(row):
                    if val is None or str(val).strip() == "":
                        continue
                    col_name = headers[col_idx] if col_idx < len(headers) else f"col_{col_idx + 1}"
                    pairs.append(f"{col_name}: {str(val).strip()}")
                if not pairs:
                    continue
                segments.append(
                    TextSegment(
                        text=f"[シート: {sheet_name} 行{row_offset}] " + " / ".join(pairs),
                        location={"sheet": sheet_name, "row": row_offset},
                    )
                )
    finally:
        wb.close()

    return segments


def _extract_csv(path: Path) -> list[TextSegment]:
    """CSVからヘッダーと各行の列値を抽出する。"""
    raw_text = path.read_text(encoding="utf-8-sig")
    reader = list(csv.reader(raw_text.splitlines()))
    if not reader:
        return []

    headers = [h.strip() if h.strip() else f"col_{i + 1}" for i, h in enumerate(reader[0])]
    segments: list[TextSegment] = [
        TextSegment(
            text="ヘッダー: " + " | ".join(headers),
            location={"row": 1},
        )
    ]

    for row_idx, row in enumerate(reader[1:], start=2):
        pairs = []
        for col_idx, val in enumerate(row):
            if not val.strip():
                continue
            col_name = headers[col_idx] if col_idx < len(headers) else f"col_{col_idx + 1}"
            pairs.append(f"{col_name}: {val.strip()}")
        if pairs:
            segments.append(
                TextSegment(
                    text=f"[行{row_idx}] " + " / ".join(pairs),
                    location={"row": row_idx},
                )
            )
    return segments


def _extract_markdown(path: Path) -> list[TextSegment]:
    """Markdownを見出し階層ごとに分割して抽出する。"""
    text = path.read_text(encoding="utf-8")
    segments: list[TextSegment] = []
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            section = " > ".join(title for _, title in heading_stack) if heading_stack else "本文"
            segments.append(TextSegment(text=body, location={"section": section}))
        buffer.clear()

    heading_pattern = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
    for line in text.splitlines():
        match = heading_pattern.match(line)
        if match:
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            heading_stack[:] = [(lvl, t) for lvl, t in heading_stack if lvl < level]
            heading_stack.append((level, title))
            buffer.append(line)
        else:
            buffer.append(line)

    flush()
    return segments


def _extract_html(path: Path) -> list[TextSegment]:
    """HTMLから script/style を除去し、見出し・本文を抽出する。"""
    raw_html = path.read_text(encoding="utf-8")
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    segments: list[TextSegment] = []
    current_section = "本文"
    for elem in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "tr"]):
        text = " ".join(elem.get_text(" ", strip=True).split())
        if not text:
            continue
        if elem.name in {"h1", "h2", "h3", "h4"}:
            current_section = text
        segments.append(TextSegment(text=text, location={"section": current_section}))

    # 上記タグに含まれない構造のHTMLに対するフォールバック
    if not segments:
        fallback_text = "\n".join(
            line.strip() for line in soup.get_text("\n").splitlines() if line.strip()
        )
        if fallback_text:
            segments.append(TextSegment(text=fallback_text, location={"section": "本文"}))

    return segments


_EXTRACTORS = {
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
    ".xlsx": _extract_xlsx,
    ".csv": _extract_csv,
    ".md": _extract_markdown,
    ".html": _extract_html,
}


def extract_document_segments(path: Path) -> list[TextSegment]:
    """拡張子に応じた抽出器を呼び出し、非空のセグメント列を返す。"""
    ext = path.suffix.lower()
    extractor = _EXTRACTORS.get(ext)
    if extractor is None:
        raise ValueError(f"未対応の拡張子です: {ext}")

    segments = extractor(path)
    non_empty = [seg for seg in segments if seg.text.strip()]
    if not non_empty:
        raise ValueError("抽出された本文が0文字です。")
    return non_empty


def _extract_with_limits(path: Path, limits: dict[str, Any]) -> list[TextSegment]:
    """ファイルサイズを確認し、期限付きの別プロセスで抽出する。"""
    if path.stat().st_size > limits["max_file_bytes"]:
        raise ValueError("文書サイズが上限を超えています。")
    try:
        run = subprocess.run(
            [sys.executable, "-m", "rag.extraction_worker", str(path),
             str(limits["max_archive_bytes"]), str(limits["max_characters"]), str(limits["max_segments"])],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True, check=True, text=True, encoding="utf-8",
            timeout=limits["timeout_seconds"],
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("文書抽出が制限時間を超えました。") from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError("文書抽出プロセスが終了しました。") from exc
    payload = json.loads(run.stdout)
    if "error" in payload:
        raise ValueError(payload["error"])
    return [TextSegment(**record) for record in payload["segments"]]


def load_corpus(
    metadata_file: Path,
    data_dir: Path,
    allowed_extensions: set[str] | None = None,
    extraction_limits: dict[str, Any] | None = None,
) -> LoadResult:
    """metadata.jsonl を読み込み、全件を検証・抽出して結果を返す。"""
    extensions = {ext.lower() for ext in (allowed_extensions or DEFAULT_ALLOWED_EXTENSIONS)}
    documents: list[LoadedDocument] = []
    errors: list[LoadError] = []
    seen_ids: set[str] = set()
    total_records = 0

    with metadata_file.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            total_records += 1

            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("メタデータの行はJSONオブジェクトである必要があります。")
            except ValueError as exc:
                errors.append(
                    LoadError(
                        document_id=f"LINE-{line_no}",
                        relative_path="",
                        reason=f"JSONパースエラー: {exc}",
                    )
                )
                continue

            doc_id = str(record.get("document_id") or f"LINE-{line_no}")
            rel_path = str(record.get("relative_path") or "")

            try:
                target_path = _validate_metadata_record(
                    record=record,
                    seen_ids=seen_ids,
                    allowed_extensions=extensions,
                    data_dir=data_dir,
                )
                seen_ids.add(doc_id)
                segments = (
                    _extract_with_limits(target_path, extraction_limits)
                    if extraction_limits is not None else extract_document_segments(target_path)
                )
                documents.append(
                    LoadedDocument(
                        document_id=doc_id,
                        metadata=record,
                        segments=segments,
                    )
                )
            except Exception as exc:
                errors.append(
                    LoadError(
                        document_id=doc_id,
                        relative_path=rel_path,
                        reason=str(exc),
                    )
                )

    return LoadResult(documents=documents, errors=errors, total_records=total_records)
