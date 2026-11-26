"""社内RAG PoC パッケージ。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# poc/ ディレクトリを基準点としてパスを解決する
POC_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = POC_ROOT.parent
DEFAULT_CONFIG_PATH = POC_ROOT / "config.yaml"


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """config.yaml を読み込み、paths 配下を絶対パスへ解決して返す。"""
    resolved_config_path = Path(config_path).resolve() if config_path else DEFAULT_CONFIG_PATH
    with resolved_config_path.open("r", encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f) or {}

    base_dir = resolved_config_path.parent
    raw_paths = config.get("paths", {})
    resolved_paths: dict[str, Path] = {}
    for key, value in raw_paths.items():
        if isinstance(value, str):
            p = Path(value)
            resolved_paths[key] = p if p.is_absolute() else (base_dir / p).resolve()
        else:
            resolved_paths[key] = value
    config["resolved_paths"] = resolved_paths
    config["config_path"] = resolved_config_path
    return config
