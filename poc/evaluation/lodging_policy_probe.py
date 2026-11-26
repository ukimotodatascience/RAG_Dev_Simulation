"""原本の同一チャンクに含まれる複数の適用条件を選択する評価用プローブ。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from main import _build_pipeline, cmd_ingest
from rag import load_config
from rag.lodging_policy import LodgingPolicyGenerator

HERE = Path(__file__).resolve().parent
FACTS_PATH = HERE / "lodging_policy_facts.json"
BASELINE_PATH = HERE / "lodging_policy_facts_review.json"




def run_probe() -> dict[str, Any]:
    """原本100件を一時索引に取り込み、前回と同じ4問を確認する。"""
    facts = json.loads(FACTS_PATH.read_text(encoding="utf-8"))["records"]
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))["cases"]
    # 区分は試験側が確認した入力。認可で使う利用者属性には影響させない。
    audiences = {"LODGING-01": None, "LODGING-02": "一般社員", "LODGING-03": "役員", "LODGING-04": "一般社員"}
    config = load_config()
    cases = []
    with TemporaryDirectory(prefix="rag-lodging-policy-") as temp:
        root = Path(temp)
        config["resolved_paths"].update(chroma_dir=root / "db", logs_dir=root / "logs")
        if cmd_ingest(config=config):
            raise RuntimeError("原本の取り込みに失敗しました。")
        pipeline = _build_pipeline(config)
        normal_generator = pipeline.generator
        for before in baseline:
            case_id = before["case_id"]
            probe = LodgingPolicyGenerator(normal_generator, facts, audiences[case_id])
            pipeline.generator = probe
            result = pipeline.ask(
                before["question"], "user_general_01", reference_date=before["reference_date"],
            )
            cases.append({
                "case_id": case_id,
                "query_id": result.query_id,
                "question": result.question,
                "reference_date": result.reference_date,
                "confirmed_audience": audiences[case_id],
                "status": result.status,
                "answer": result.answer,
                "retrieved_chunk_ids": probe.retrieved_ids,
                "clarification_requested": probe.clarification_requested,
                "selected_excerpts": [
                    {"chunk_id": chunk.chunk_id, "text": chunk.text} for chunk in probe.selected
                ],
                "cited_chunk_ids": [citation.chunk_id for citation in result.citations],
                "before": {"answer": before["answer"], "query_id": before["query_id"]},
            })
    paths = [FACTS_PATH, BASELINE_PATH, Path(__file__), config["config_path"]]
    return {
        "scope": "評価用。人手で登録した大阪府内出張の宿泊費規程。通常の検索を使用。",
        "llm_settings": config["llm"],
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"既存ファイルは上書きできません: {args.output}")
    report = run_probe()
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
