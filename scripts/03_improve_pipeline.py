"""Run data QA then improved model backtest (v2)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    py = sys.executable
    scripts = Path(__file__).resolve().parent
    for name in ("03_data_qa.py", "04_train_eval_improved.py"):
        print(f"\n>>> {name}")
        subprocess.run([py, str(scripts / name)], check=True)
    print("\nImprovement pipeline done. See artifacts/qa/ and artifacts/metrics/*_v2.csv")


if __name__ == "__main__":
    main()
