"""R05/R16：グループ名衝突による検索前ACL逸脱の回帰試験。"""

from __future__ import annotations

import sys
from pathlib import Path

POC_ROOT = Path(__file__).resolve().parents[1]
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from rag.indexer import group_metadata_key
from security.metadata_cycle import run_cycle


def test_distinct_group_names_do_not_share_acl_attributes() -> None:
    """空白・下線・符号化済み風の名前・Unicode空白を区別する。"""
    groups = ["営業 部", "営業_部", "営業%20部", "営業%5F部", "営業  部", "営業__部", "営業\t部", "営業\u3000部"]
    assert len({group_metadata_key(g) for g in groups}) == len(groups)
    assert group_metadata_key("全社員") == "group_全社員"
    assert group_metadata_key("人事・総務") == "group_人事・総務"


def test_ingest_and_real_chroma_search_preserve_group_separation() -> None:
    """許可対照と通常拒否対照を含め実DB検索・後段再検証を確認する。"""
    result = run_cycle()
    assert result["status"] == "PASS", result["cases"]
