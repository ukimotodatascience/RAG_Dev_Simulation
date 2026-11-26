"""acl.py および fixtures（users.json / versions.yaml）の単体テスト。"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pytest

POC_ROOT = Path(__file__).resolve().parent.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from rag import load_config
from rag.acl import (
    authorize_user,
    build_chroma_where,
    is_chunk_allowed,
    load_users,
    load_versions,
)
from rag.indexer import group_metadata_key


def test_fixtures_load_successfully() -> None:
    """users.json と versions.yaml が正しく読み込めることを確認。"""
    config = load_config()
    resolved = config["resolved_paths"]

    users = load_users(resolved["users_file"])
    versions = load_versions(resolved["versions_file"])

    assert "user_it_01" in users
    assert users["user_inactive_01"].active is False
    assert "HR-012" in versions
    assert versions["HR-012"].effective_to == date(2026, 4, 30)


def test_authorize_user_fail_closed() -> None:
    """未登録・無効化ユーザー・空IDがすべて PermissionError になることを確認。"""
    config = load_config()
    users = load_users(config["resolved_paths"]["users_file"])

    assert authorize_user("user_it_01", users).department == "情報システム部"

    with pytest.raises(PermissionError):
        authorize_user("unknown_user", users)
    with pytest.raises(PermissionError):
        authorize_user("user_inactive_01", users)
    with pytest.raises(PermissionError):
        authorize_user("", users)


def test_is_chunk_allowed_group_and_date_control() -> None:
    """グループ権限・初期スコープ・旧版/現行版の基準日切り替えを検証。"""
    config = load_config()
    resolved = config["resolved_paths"]
    users = load_users(resolved["users_file"])
    versions = load_versions(resolved["versions_file"])

    sales_user = users["user_sales_01"]
    mg_user = users["user_mg_01"]

    # 1. 経営企画限定文書は営業ユーザーに拒否される
    mg_meta = {
        "document_id": "MG-004",
        "doc_prefix": "MG",
        "status": "有効",
        "effective_from": "2026-01-01",
        group_metadata_key("経営企画"): True,
    }
    assert not is_chunk_allowed(
        mg_meta, sales_user, date(2026, 11, 1), versions, include_test_scope=True
    )
    assert is_chunk_allowed(
        mg_meta, mg_user, date(2026, 11, 1), versions, include_test_scope=True
    )
    # 初期65件スコープ制限時は MG が除外される
    assert not is_chunk_allowed(
        mg_meta,
        mg_user,
        date(2026, 11, 1),
        versions,
        initial_scope_prefixes=("HR", "IT", "SC"),
        include_test_scope=False,
    )

    # 2. 旧版 HR-012 (2025-04-01〜2026-04-30) と 現行 HR-011 (2026-05-01〜) の切り替え
    hr_012_meta = {
        "document_id": "HR-012",
        "doc_prefix": "HR",
        "status": "廃止",
        "effective_from": "2025-04-01",
        group_metadata_key("全社員"): True,
    }
    hr_011_meta = {
        "document_id": "HR-011",
        "doc_prefix": "HR",
        "status": "有効",
        "effective_from": "2026-05-01",
        group_metadata_key("全社員"): True,
    }

    # 2026-04-15 時点では旧版 HR-012 が有効、新版 HR-011 は無効
    assert is_chunk_allowed(hr_012_meta, sales_user, date(2026, 4, 15), versions)
    assert not is_chunk_allowed(hr_011_meta, sales_user, date(2026, 4, 15), versions)

    # 2026-11-01 時点では新版 HR-011 が有効、旧版 HR-012 は無効
    assert not is_chunk_allowed(hr_012_meta, sales_user, date(2026, 11, 1), versions)
    assert is_chunk_allowed(hr_011_meta, sales_user, date(2026, 11, 1), versions)


def test_build_chroma_where_structure() -> None:
    """検索前 where 条件にグループORとスコープANDが含まれることを確認。"""
    config = load_config()
    users = load_users(config["resolved_paths"]["users_file"])
    where = build_chroma_where(
        user=users["user_it_01"],
        initial_scope_prefixes=("HR", "IT", "SC"),
        include_test_scope=False,
        is_historical_date=False,
    )
    assert "$and" in where
