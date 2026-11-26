"""文書の抽出を個別のプロセスで実行する。"""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

from rag.loader import extract_document_segments


def main() -> None:
    path = Path(sys.argv[1])
    max_archive_bytes, max_characters, max_segments = map(int, sys.argv[2:5])
    try:
        if path.suffix.lower() in {".docx", ".xlsx"}:
            with ZipFile(path) as archive:
                if sum(entry.file_size for entry in archive.infolist()) > max_archive_bytes:
                    raise ValueError("文書の展開量が上限を超えています。")
        segments = extract_document_segments(path)
        if len(segments) > max_segments or sum(len(s.text) for s in segments) > max_characters:
            raise ValueError("抽出された文書の文字数またはセグメント数が上限を超えています。")
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
    else:
        print(json.dumps({"segments": [asdict(segment) for segment in segments]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
