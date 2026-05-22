"""Run Phase 2 + EDA + Phase 3 in order."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    scripts = Path(__file__).resolve().parent
    py = sys.executable
    for name in ("02_split.py", "02_eda.py", "03_features.py"):
        print(f"\n>>> {name}")
        subprocess.run([py, str(scripts / name)], check=True)
    print("\nAll preparation steps completed.")


if __name__ == "__main__":
    main()
