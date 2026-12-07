"""Select a task-C value checkpoint on an independent set of starting states.

The summary CSV and per-episode CSV are regenerated from the manifest after
each completed candidate. Re-run the same command to resume the fixed grid.
Selection ranks each controller and horizon by success, then median final
distance, then mean goal-only cost.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rloc.eval.common import ROOT
from rloc.eval.place_experiments import Candidate, add_experiment_args, parse_grid, run_experiment, snapshot_round


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path, help="value snapshots, e.g. checkpoints/value_place_r*.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "results/place_snapshots.csv", help="summary CSV")
    parser.add_argument("--controllers", default="V + goal only", help="comma-separated value controllers")
    add_experiment_args(parser, "selection")
    args = parser.parse_args()

    try:
        if args.out.suffix != ".csv":
            raise ValueError("--out must have a .csv suffix")
        names, horizons = parse_grid(args, value_only=True)
        checkpoints = sorted(
            {str(path.resolve()) for path in args.checkpoints}, key=lambda path: (snapshot_round(path) or 0, path)
        )
        candidates = [Candidate(name, H, ckpt) for ckpt in checkpoints for name in names for H in horizons]
        results = run_experiment(args, "selection", candidates, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    summaries = [result["summary"] for result in results.values()]
    for name in names:
        for H in horizons:
            winner = max(
                (row for row in summaries if row["controller"] == name and row["H"] == H),
                key=lambda row: (row["success_rate"], -row["median_final_dist_cm"], -row["mean_goal_only_cost"]),
            )
            print(f"selected {winner['ckpt']} for {name} H={H} "
                  f"(success {winner['success_rate']:.1%}, median slot distance {winner['median_final_dist_cm']:.1f} cm)")


if __name__ == "__main__":
    main()
