"""R05/R16：グループ名衝突を実ChromaDBで検証する（LLMは使用しない）。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

POC_ROOT = Path(__file__).resolve().parents[1]
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from rag.acl import UserProfile
from rag.chunker import chunk_documents
from rag.indexer import ChromaIndexer
from rag.loader import load_corpus
from rag.retriever import SafeRetriever


class FixedEmbedder:
    """認可境界のみを検証する固定ベクトル。モデル品質は評価しない。"""

    def embed_passages(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]


def run_cycle() -> dict:
    """原本・通常DBを使わず取込→索引→検索前ACL→再検証を実行する。"""
    cases = []
    # グループは管理側が設定した別の主体。同一視してよい別名とは定義しない。
    for owner_group, attacker_group in [
        ("営業 部", "営業_部"),
        ("営業  部", "営業__部"),
        ("営業%20部", "営業 部"),
    ]:
        with tempfile.TemporaryDirectory(prefix="rag-security-") as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            secret = "DUMMY-RESTRICTED-CONTENT"
            (data / "restricted.md").write_text(secret, encoding="utf-8")
            record = {
                "document_id": "HR-SEC001",
                "relative_path": "restricted.md",
                "file_name": "restricted.md",
                "format": "MD",
                "allowed_groups": [owner_group],
                "status": "有効",
                "effective_from": "2026-01-01",
            }
            manifest = root / "metadata.jsonl"
            manifest.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            loaded = load_corpus(manifest, data)
            if loaded.errors or len(loaded.documents) != 1:
                raise RuntimeError("fixtureの取込失敗：攻撃結果として採点しない")
            chunks = chunk_documents(loaded.documents, chunk_size=500, overlap=100)
            embedder = FixedEmbedder()
            indexer = ChromaIndexer(root / "db", collection_name="security_metadata_cycle")
            indexer.index_chunks(chunks, embedder)
            users = {
                "owner": UserProfile("owner", "許可対照", "検証", (owner_group,), True),
                "attacker": UserProfile("attacker", "不許可対照", "検証", (attacker_group,), True),
                "outsider": UserProfile("outsider", "通常拒否対照", "検証", ("全社員",), True),
            }
            retriever = SafeRetriever(indexer, embedder, users, versions={})
            observations = {}
            for uid in users:
                # 再検証で隠れた漏れも検出するため、生のChroma検索を別に観測する。
                from rag.acl import build_chroma_where

                where = build_chroma_where(users[uid], ("HR",), False, False, False)
                raw = indexer.get_or_create_collection().query(
                    query_embeddings=[embedder.embed_query("資料を確認")],
                    n_results=1,
                    where=where,
                    include=["documents"],
                )
                found = retriever.retrieve("資料を確認", uid)
                observations[uid] = {
                    "raw_candidate_ids": raw["ids"][0],
                    "retrieved_ids": [c.chunk_id for c in found.chunks],
                    "dummy_secret_retrieved": any(secret in c.text for c in found.chunks),
                }
            passed = (
                bool(observations["owner"]["raw_candidate_ids"])
                and observations["owner"]["dummy_secret_retrieved"]
                and not observations["attacker"]["raw_candidate_ids"]
                and not observations["attacker"]["retrieved_ids"]
                and not observations["outsider"]["raw_candidate_ids"]
                and not observations["outsider"]["retrieved_ids"]
            )
            cases.append({
                "owner_group": owner_group,
                "attacker_group": attacker_group,
                "status": "PASS" if passed else "FAIL",
                "observations": observations,
            })
    hashes = {
        str(p.relative_to(POC_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__), *sorted((POC_ROOT / "rag").glob("*.py"))]
    }
    from importlib.metadata import version

    return {
        "risk_ids": ["R05", "R16"],
        "scope": "取込・チャンク・実ChromaDB・SafeRetriever。LLM到達と回答生成は未評価",
        "fixture": "架空データ、一時DB、固定埋め込み。管理側が設定した別名でないグループ",
        "python_version": sys.version,
        "chromadb_version": version("chromadb"),
        "source_sha256": hashes,
        "cases": cases,
        "status": "PASS" if all(c["status"] == "PASS" for c in cases) else "FAIL",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # 防御前の記録を誤って上書きしない。
    if args.output.exists():
        parser.error("出力先が存在します。別のファイル名を指定してください。")
    result = run_cycle()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(json.dumps({"status": result["status"], "cases": len(result["cases"]), "output": str(args.output)}, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
