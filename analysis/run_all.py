from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str], *, cwd: Path) -> None:
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=str(cwd))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Backward-compatible wrapper for the core analysis pipeline. "
            "Prefer pipelines/run_core_analysis.py for direct usage."
        )
    )
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--window-days", type=int, default=90)
    parser.add_argument("--skip-overlap", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    python = sys.executable

    cmd = [
        python,
        str(repo_root / "pipelines" / "run_core_analysis.py"),
        "--n-boot",
        str(args.n_boot),
        "--window-days",
        str(args.window_days),
    ]
    if args.skip_overlap:
        cmd.append("--skip-overlap")
    _run(cmd, cwd=repo_root)


if __name__ == "__main__":
    main()
