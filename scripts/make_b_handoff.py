"""Turn a task-B trace into task-C start states: B's final arm pose, fingers and drawer opening.

Task B opens the drawer by its handle; task C then starts where B stopped, instead of from the home
pose with the drawer fully open.  This script reads a trace saved by task B's
``scripts/run_open.py --trace`` and writes the final configuration of every successful B episode as
JSON, for ``compare_place.py --starts-from`` (the block is placed as in task C's own starts):

  q_arm   [n, 7]  arm joints [rad]
  fingers [n]     opening of each finger [m] (B leaves them closed on the handle bar)
  g_ref   [n]     finger servo target [m] (B's "close")
  drawer  [n]     drawer opening [m]

Both scenes share the robot, table and cabinet (assets/drawer.xml), so joint angles carry over.
B's state layout is [ qpos (10: 7 arm, 2 fingers, drawer) | qvel (10) | q_ref (7) | g_ref | ... ],
44 values (rloc/envs/panda_drawer_open.py on main); the checks below catch a changed layout.

Usage (B's code is on main; run its script from an export of main):
  mkdir /tmp/main && git archive origin/main | tar -x -C /tmp/main
  (cd /tmp/main && python scripts/run_open.py --controller scripted --episodes 32 --seed 500 --trace /tmp/b.pt)
  python scripts/make_b_handoff.py /tmp/b.pt --b-commit $(git rev-parse origin/main) \\
      --note "run_open.py --controller scripted --episodes 32 --seed 500" --out data/handoff_b_scripted_seed500.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

B_NX = 44
I_FINGERS, I_DRAWER, I_GREF = slice(7, 9), 9, 27
B_TARGET_OPEN = 0.15  # task B's success opening [m] (configs/panda_drawer_open.yaml on main)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", type=Path, help="task B trace (.pt) from run_open.py --trace")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--b-commit", default="", help="commit of the task B code that made the trace")
    ap.add_argument("--note", default="", help="how the trace was made, e.g. the run_open.py command")
    args = ap.parse_args()

    tr = torch.load(args.trace, map_location="cpu", weights_only=False)
    traj, success = tr["traj"], tr["success"].bool()
    if traj.shape[-1] != B_NX:
        raise SystemExit(f"expected task B states with {B_NX} values, got {traj.shape[-1]}")
    x = traj[success, -1]  # finished episodes are frozen at their final state
    if len(x) == 0:
        raise SystemExit("no successful task B episode in the trace")
    drawer = x[:, I_DRAWER]
    if (drawer < B_TARGET_OPEN - 0.005).any() or (drawer > 0.23).any():
        raise SystemExit(f"drawer openings {drawer.min():.3f}..{drawer.max():.3f} m are not task B successes; "
                         "has the state layout changed?")
    fingers = x[:, I_FINGERS].mean(-1)
    data = {
        "source": {"task": "B", "trace": args.trace.name, "trace_sha256": hashlib.sha256(args.trace.read_bytes())
                   .hexdigest(), "b_commit": args.b_commit, "note": args.note,
                   "episodes_in_trace": int(len(traj)), "successful": int(len(x))},
        "q_arm": [[round(float(v), 6) for v in q] for q in x[:, :7]],
        "fingers": [round(float(v), 6) for v in fingers],
        "g_ref": [round(float(v), 6) for v in x[:, I_GREF]],
        "drawer": [round(float(v), 6) for v in drawer],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"{len(x)}/{len(traj)} successful B episodes -> {args.out}: drawer {100 * drawer.min():.1f}-"
          f"{100 * drawer.max():.1f} cm, fingers {1e3 * fingers.mean():.1f} mm")


if __name__ == "__main__":
    main()
