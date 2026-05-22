"""Phase 0: verify folders, config, raw data, and optional venv packages."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    cfg_path = ROOT / "config" / "project.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    required_dirs = [
        ROOT / "raw_data",
        ROOT / "data" / "processed",
        ROOT / "scripts",
        ROOT / "notebooks",
        ROOT / "artifacts" / "models",
        ROOT / "artifacts" / "metrics",
        ROOT / "artifacts" / "forecasts",
        ROOT / "config",
    ]
    missing = [d for d in required_dirs if not d.is_dir()]
    if missing:
        print("Missing directories:")
        for d in missing:
            print(" ", d)
        return 1

    raw = ROOT / cfg["data"]["raw_dir"]
    for name in (cfg["data"]["tn_workbook"], cfg["data"]["global_workbook"]):
        path = raw / name
        status = "OK" if path.is_file() else "MISSING"
        print(f"[{status}] {path}")

    print("\nConfig:")
    print(f"  Crops: {', '.join(cfg['crops'])}")
    print(f"  Train: {cfg['split']['train_start']} to {cfg['split']['train_end']}")
    print(f"  Test:  {cfg['split']['test_start']} to {cfg['split']['test_end']}")

    print("\nPython:", sys.version.split()[0])
    optional = [
        "pandas",
        "numpy",
        "openpyxl",
        "sklearn",
        "xgboost",
        "lightgbm",
        "statsmodels",
        "pmdarima",
        "joblib",
        "matplotlib",
        "yaml",
    ]
    failed = []
    for pkg in optional:
        try:
            __import__(pkg if pkg != "sklearn" else "sklearn")
            print(f"  [OK] {pkg}")
        except ImportError:
            print(f"  [--] {pkg} (not installed)")
            failed.append(pkg)

    if failed:
        print("\nInstall deps: pip install -r requirements.txt")
        return 2

    print("\nPhase 0 setup verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
