#!/usr/bin/env python3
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
            "Run the core analysis pipeline used in the report: overlap stats, "
            "ECI prediction with uncertainty, METR prediction with uncertainty, QC, and plots."
        )
    )
    parser.add_argument("--n-boot", type=int, default=200, help="Bootstrap reps for ECI/METR/overlap scripts.")
    parser.add_argument("--window-days", type=int, default=90, help="Doc-pair window for overlap analysis.")
    parser.add_argument("--skip-overlap", action="store_true", help="Skip overlap analysis.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    python = sys.executable

    if not args.skip_overlap:
        _run(
            [
                python,
                str(repo_root / "analysis" / "run_overlap_uncertainty.py"),
                "--window-days",
                str(args.window_days),
                "--n-boot",
                str(args.n_boot),
            ],
            cwd=repo_root,
        )

    _run(
        [
            python,
            str(repo_root / "analysis" / "run_eci_prediction_uncertainty.py"),
            "--n-boot",
            str(args.n_boot),
        ],
        cwd=repo_root,
    )
    _run(
        [
            python,
            str(repo_root / "analysis" / "run_metr_horizon_uncertainty.py"),
            "--n-boot",
            str(args.n_boot),
        ],
        cwd=repo_root,
    )
    _run([python, str(repo_root / "analysis" / "run_bias_qc.py")], cwd=repo_root)
    _run([python, str(repo_root / "analysis" / "make_plots.py")], cwd=repo_root)


if __name__ == "__main__":
    main()

