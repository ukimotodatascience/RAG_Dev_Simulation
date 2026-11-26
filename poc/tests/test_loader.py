"""loader.py の単体テストおよび実データ100件の読み込み検証。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# poc/ をインポートパスへ追加
POC_ROOT = Path(__file__).resolve().parent.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from rag import load_config
from rag.loader import extract_document_segments, load_corpus


def _write_jsonl(path: Path, records: list[dict | list | None]) -> None:
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_load_config_resolves_paths() -> None:
    """config.yaml のパスが実行ディレクトリに依存せず絶対解決されることを確認。"""
    config = load_config()
    resolved = config["resolved_paths"]
    assert resolved["data_dir"].is_absolute()
    assert resolved["metadata_file"].is_absolute()
    assert config["embedding"]["model"] == "intfloat/multilingual-e5-small"


def test_fail_closed_on_invalid_metadata_and_path_traversal(tmp_path: Path) -> None:
    """パス脱出・重複ID・権限欠損・拡張子不一致・0文字文書がすべて除外されることを確認。"""
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    # 正常ファイル
    ok_file = data_dir / "ok.md"
    ok_file.write_text("# テスト\n本文あり", encoding="utf-8")

    # 0文字ファイル
    empty_file = data_dir / "empty.md"
    empty_file.write_text("   \n  ", encoding="utf-8")

    # 外部ファイル（脱出対象）
    outside_file = tmp_path / "secret.md"
    outside_file.write_text("# 秘密", encoding="utf-8")

    # 許可外拡張子
    exe_file = data_dir / "bad.txt"
    exe_file.write_text("text", encoding="utf-8")

    meta_file = tmp_path / "metadata.jsonl"
    _write_jsonl(
        meta_file,
        [
            {
                "document_id": "DOC-001",
                "format": "MD",
                "allowed_groups": ["全社員"],
                "relative_path": "ok.md",
            },
            # 重複ID
            {
                "document_id": "DOC-001",
                "format": "MD",
                "allowed_groups": ["全社員"],
                "relative_path": "ok.md",
            },
            # パス脱出
            {
                "document_id": "DOC-002",
                "format": "MD",
                "allowed_groups": ["全社員"],
                "relative_path": "../secret.md",
            },
            # allowed_groups 空
            {
                "document_id": "DOC-003",
                "format": "MD",
                "allowed_groups": [],
                "relative_path": "ok.md",
            },
            # 0文字
            {
                "document_id": "DOC-004",
                "format": "MD",
                "allowed_groups": ["全社員"],
                "relative_path": "empty.md",
            },
            # 許可外拡張子
            {
                "document_id": "DOC-005",
                "format": "TXT",
                "allowed_groups": ["全社員"],
                "relative_path": "bad.txt",
            },
            # 欠損ファイル
            {
                "document_id": "DOC-006",
                "format": "MD",
                "allowed_groups": ["全社員"],
                "relative_path": "missing.md",
            },
        ],
    )

    result = load_corpus(metadata_file=meta_file, data_dir=data_dir)
    assert result.total_records == 7
    assert [doc.document_id for doc in result.documents] == ["DOC-001"]
    assert len(result.errors) == 6


def test_html_strips_script_and_style(tmp_path: Path) -> None:
    """HTML抽出で script/style が除去され、本文のみ取得できることを確認。"""
    html_file = tmp_path / "sample.html"
    html_file.write_text(
        "<html><head><style>body{color:red;}</style>"
        "<script>alert('xss')</script></head>"
        "<body><h1>手順</h1><p>申請してください。</p></body></html>",
        encoding="utf-8",
    )
    segments = extract_document_segments(html_file)
    combined = "\n".join(s.text for s in segments)
    assert "申請してください。" in combined
    assert "alert" not in combined
    assert "color:red" not in combined


def test_csv_and_markdown_locations(tmp_path: Path) -> None:
    """CSVの行番号とMarkdownの見出し位置が保持されることを確認。"""
    csv_file = tmp_path / "price.csv"
    csv_file.write_text("プラン,月額\nBasic,1800\n", encoding="utf-8")
    csv_segs = extract_document_segments(csv_file)
    assert csv_segs[1].location == {"row": 2}
    assert "プラン: Basic" in csv_segs[1].text

    md_file = tmp_path / "rule.md"
    md_file.write_text("# 第一章\n## 概要\nルール本文\n", encoding="utf-8")
    md_segs = extract_document_segments(md_file)
    assert md_segs[-1].location["section"] == "第一章 > 概要"


def test_actual_corpus_100_records() -> None:
    """実データ metadata.jsonl の100件をすべて突合・抽出できることを確認。"""
    config = load_config()
    resolved = config["resolved_paths"]
    allowed = set(config["ingest"]["allowed_extensions"])

    result = load_corpus(
        metadata_file=resolved["metadata_file"],
        data_dir=resolved["data_dir"],
        allowed_extensions=allowed,
    )
    assert result.total_records == 100
    assert len(result.documents) + len(result.errors) == 100
    assert len(result.errors) == 0, f"取込エラーが発生しました: {result.errors}"


def test_load_continues_after_non_object_and_invalid_policy_metadata(tmp_path: Path) -> None:
    """不正な行を隔離し、正常な前後のレコードを維持する。"""
    (tmp_path / "sample.md").write_text("# 正常文書\n本文", encoding="utf-8")
    base = {"relative_path": "sample.md", "allowed_groups": ["全社員"]}
    metadata = tmp_path / "metadata.jsonl"
    _write_jsonl(metadata, [
        {**base, "document_id": "TEST-1"},
        None,
        [],
        {**base, "document_id": "TEST-2", "status": "未定義"},
        {**base, "document_id": "TEST-3", "effective_from": "2026-02-30"},
        {**base, "document_id": "TEST-4", "status": "有効", "effective_from": "2026-02-28"},
    ])

    result = load_corpus(metadata, tmp_path)

    assert [doc.document_id for doc in result.documents] == ["TEST-1", "TEST-4"]
    assert [error.document_id for error in result.errors] == ["LINE-2", "LINE-3", "TEST-2", "TEST-3"]


def test_pdf_loader_rejects_markdown_content(tmp_path: Path) -> None:
    """PDFとして登録されたMarkdownを取り込みから除外する。"""
    import pytest

    path = tmp_path / "document.pdf"
    path.write_text("# 形式が違う通常文書\n本文", encoding="utf-8")

    with pytest.raises(ValueError, match="PDF形式"):
        extract_document_segments(path)
