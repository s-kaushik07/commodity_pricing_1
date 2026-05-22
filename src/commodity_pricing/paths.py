from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config() -> dict:
    import yaml

    path = project_root() / "config" / "project.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))
