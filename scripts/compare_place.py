"""Compare task-C controllers on shared held-out starting states.

The default grid compares scripted, goal only, and V + goal only. The
scripted policy runs once, while MPC controllers run at each horizon. Choose
the value checkpoint on independent data with eval_place_snapshots.py.
Re-run the same command to resume the fixed grid.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rloc.eval.common import ROOT
from rloc.eval.place_experiments import Candidate, add_experiment_args, parse_grid, run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints/value_place.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "results/place_compare", help="output directory or summary CSV")
    parser.add_argument("--controllers", default="scripted,goal only,V + goal only", help="comma-separated controllers")
    add_experiment_args(parser, "heldout")
    args = parser.parse_args()

    try:
        names, horizons = parse_grid(args)
        ckpt = str(args.ckpt.resolve())
        candidates = []
        for name in names:
            if name == "scripted":
                candidates.append(Candidate(name, None))
            else:
                candidates.extend(Candidate(name, H, ckpt if name.startswith("V + ") else None) for H in horizons)
        out = args.out if args.out.suffix == ".csv" else args.out / "horizon_sweep.csv"
        run_experiment(args, "heldout", candidates, out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
