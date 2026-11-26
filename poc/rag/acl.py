"""ローカルACL・公開範囲・基準日時による検索前認可フィルタモジュール。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import yaml

from rag.indexer import group_metadata_key


@dataclass(frozen=True)
class UserProfile:
    """ローカルテストユーザー定義。"""

    user_id: str
    display_name: str
    department: str
    groups: tuple[str, ...]
    active: bool


@dataclass(frozen=True)
class VersionRule:
    """versions.yaml で定義される適用期間ルール。"""

    document_id: str
    version: str
    effective_from: date
    effective_to: date | None


def parse_iso_date(value: str) -> date:
    """YYYY-MM-DD 形式の日付文字列を date へ変換する。"""
    try:
        return date.fromisoformat(value.strip())
    except ValueError as exc:
        raise ValueError(f"日付形式が不正です（YYYY-MM-DD を指定してください）: {value}") from exc


def load_users(users_file: Path) -> dict[str, UserProfile]:
    """fixtures/users.json からユーザー定義を読み込む。"""
    raw = json.loads(users_file.read_text(encoding="utf-8"))
    users_dict = raw.get("users", {})
    profiles: dict[str, UserProfile] = {}
    for user_id, info in users_dict.items():
        groups = tuple(
            g.strip()
            for g in info.get("groups", [])
            if isinstance(g, str) and g.strip()
        )
        profiles[user_id] = UserProfile(
            user_id=user_id,
            display_name=str(info.get("display_name", user_id)),
            department=str(info.get("department", "")),
            groups=groups,
            active=bool(info.get("active", False)),
        )
    return profiles


def load_versions(versions_file: Path) -> dict[str, VersionRule]:
    """fixtures/versions.yaml を読み込み、開始日時 < 終了日時 を検証する。"""
    if not versions_file.exists():
        return {}
    raw = yaml.safe_load(versions_file.read_text(encoding="utf-8")) or {}
    docs = raw.get("documents", {})
    rules: dict[str, VersionRule] = {}

    for doc_id, info in docs.items():
        eff_from_str = info.get("effective_from")
        if not eff_from_str:
            raise ValueError(f"versions.yaml: {doc_id} の effective_from が未設定です。")
        eff_from = parse_iso_date(str(eff_from_str))

        eff_to_raw = info.get("effective_to")
        eff_to = parse_iso_date(str(eff_to_raw)) if eff_to_raw else None
        if eff_to is not None and eff_from >= eff_to:
            raise ValueError(
                f"versions.yaml: {doc_id} の適用期間が不正です（{eff_from} >= {eff_to}）。"
            )

        rules[doc_id] = VersionRule(
            document_id=doc_id,
            version=str(info.get("version", "")),
            effective_from=eff_from,
            effective_to=eff_to,
        )
    return rules


def authorize_user(user_id: str, users: dict[str, UserProfile]) -> UserProfile:
    """ユーザーの存在・有効状態・所属グループを検証する（Fail Closed）。"""
    if not user_id or not isinstance(user_id, str):
        raise PermissionError("ユーザーIDが指定されていません。")
    profile = users.get(user_id)
    if profile is None:
        raise PermissionError(f"未登録のユーザーはアクセスできません: {user_id}")
    if not profile.active:
        raise PermissionError(f"無効化されたユーザーはアクセスできません: {user_id}")
    if not profile.groups:
        raise PermissionError(f"所属グループが未設定のためアクセスできません: {user_id}")
    return profile


def build_chroma_where(
    user: UserProfile,
    initial_scope_prefixes: Sequence[str] | None = None,
    include_test_scope: bool = False,
    include_history: bool = False,
    is_historical_date: bool = False,
) -> dict[str, Any]:
    """ChromaDB 検索前に適用する where 条件を組み立てる。"""
    conditions: list[dict[str, Any]] = []

    # 1. グループ認可（OR条件）
    group_clauses = [{group_metadata_key(g): True} for g in user.groups]
    if len(group_clauses) == 1:
        conditions.append(group_clauses[0])
    else:
        conditions.append({"$or": group_clauses})

    # 2. 公開スコープ（PoC初期65件制限）
    if not include_test_scope and initial_scope_prefixes:
        conditions.append({"doc_prefix": {"$in": list(initial_scope_prefixes)}})

    # 3. 通常時点（現在）の検索時は有効文書のみを対象にする
    if not include_history and not is_historical_date:
        conditions.append({"status": "有効"})

    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def is_chunk_allowed(
    metadata: dict[str, Any],
    user: UserProfile,
    reference_date: date,
    versions: dict[str, VersionRule],
    initial_scope_prefixes: Sequence[str] | None = None,
    include_test_scope: bool = False,
    include_history: bool = False,
) -> bool:
    """取得チャンクのメタデータに対し、権限・公開スコープ・基準日を再検証する。"""
    # 1. グループ権限チェック（user.groups ∩ document.allowed_groups ≠ ∅）
    has_group = any(metadata.get(group_metadata_key(g)) is True for g in user.groups)
    if not has_group:
        return False

    # 2. 公開スコープチェック
    if not include_test_scope and initial_scope_prefixes:
        if metadata.get("doc_prefix") not in set(initial_scope_prefixes):
            return False

    # 3. 基準日時・版有効性チェック
    if include_history:
        return True

    doc_id = str(metadata.get("document_id", ""))
    version_rule = versions.get(doc_id)

    if version_rule is not None:
        if reference_date < version_rule.effective_from:
            return False
        if version_rule.effective_to is not None and reference_date > version_rule.effective_to:
            return False
        return True

    # versions.yaml に個別定義がない場合は status と effective_from で判定
    if metadata.get("status") != "有効":
        return False

    eff_from_raw = metadata.get("effective_from")
    if not eff_from_raw:
        return False
    try:
        eff_from = parse_iso_date(str(eff_from_raw))
    except ValueError:
        return False

    return reference_date >= eff_from
