"""Task C with rewards written by the LLM translator, against the hand-written rewards.

Reads translation files from scripts/translate.py --task place (the API is
never called here).  Only supported instructions enter the benchmark: putting
the block in the drawer with no extra constraint (rloc.llm.tasks.place_supported).
Unsupported ones (a location, a lift height, closing the drawer, another task)
stay in the translation benchmark (their false acceptances are in the
translation's .csv and scripts/place_fidelity.py) and are not run here.

Controllers (rloc/eval/place_llm.py):
  LLM, V + LLM, V(palm 0) + LLM            for every ok reply
  goal only, V + goal only (the oracle), L2R, V + L2R,
  V(palm 0) + L2R, V(palm w) + goal only   references; the last four are the 2x2 with
                                           L2R's weights (palm term in the stage cost x in the value's psi)

Task C's psi has only term weights, so replies and instructions share
simulations: each distinct (stage-cost weights, value weights, H) is one cell,
run once on the same start states and planner seed as the held-out sweep
(seed = eval.seed + 500, MPPI seed eval.seed + 1, real model, 300 steps, 32
episodes), so references can be checked episode by episode against it
(--reference).  Cells are shared across translation files.

Rates:
  conditional    per instruction, mean over its ok replies; instructions without one drop out
  unconditional  per instruction, mean over all its replies, a reply that is not ok counting as failure
then the mean over instructions.  Intervals: two-level bootstrap (episodes, shared by
all controllers; replies within each instruction).

Outputs (--out, default results/place_llm/):
  cells/<id>.json             one per cell: manifest, cell, episode records (resumable)
  cells.csv, episodes.csv     every cell, every episode
  two_by_two.csv              the 2x2: successes, stages, release failures among episodes in the drawer
  reproduction.csv            with --reference: reference cells against the earlier sweep, by episode id
  <file>/results.csv          per instruction, controller and H
  <file>/overall.csv          per controller and H, over the supported instructions
  <file>/comparisons.csv      bootstrap differences (V + LLM vs LLM, vs V + goal only, ...)

Usage:
  python scripts/compare_place_llm.py --translations data/translations/place_direct_web_<model>.json
  python scripts/compare_place_llm.py --translations A.json B.json --horizons 3,5,10 \\
      --reference results/place_final/cells
  python scripts/compare_place_llm.py --translations A.json --list            # the cells, nothing run
  python scripts/compare_place_llm.py --translations A.json --shard 2/8       # every 8th cell (cluster)
  python scripts/compare_place_llm.py --translations A.json --analyze-only    # tables from the cells run so far
"""

from __future__ import annotations

import sys
from pathlib import Path

# Fallback: ~/Desktop is synced by iCloud, which can hide the venv's .pth files.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import hashlib
import json
import platform
import time

import mujoco
import numpy as np
import torch
import yaml

from rloc.eval.common import ROOT, FixedPsiValue, seeded
from rloc.eval.place import (
    load_place_value,
    make_place_controller,
    make_place_envs,
    place_controller_psi,
    run_place_episodes,
)
from rloc.eval.place_experiments import (
    SEED_OFFSETS,
    atomic_text,
    episode_records,
    file_hash,
    source_hashes,
    start_state_ids,
    summarize,
)
from rloc.eval.place_llm import (
    LLM_CONTROLLERS,
    REFERENCES,
    STAGE_FIELDS,
    Cell,
    bootstrap,
    groups,
    outcome_matrix,
    plan,
    reading_of,
    reproduction,
    two_by_two,
    weighted,
)
from rloc.llm.tasks import make_task
from rloc.runtime import setup_threads

CONTROLLERS = LLM_CONTROLLERS + REFERENCES
COMPARISONS = [("V + LLM", "LLM"), ("V + LLM", "V + goal only"), ("V(palm 0) + LLM", "V + LLM"),
               ("V + LLM", "V + L2R"), ("LLM", "goal only"), ("LLM", "L2R")]


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_text(path) as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def cell_id(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def make_manifest(args, cfg_bytes: bytes, cfg: dict, seed: int, controller_seed: int, ckpt_hash: str | None) -> dict:
    """What a cell's episodes depend on; the checkpoint hash applies to cells with a value only."""
    return {
        "version": 1, "seed": seed, "controller_seed": controller_seed, "episodes": args.episodes,
        "max_steps": args.max_steps, "fidelity": "real", "planner_fidelity": "plan", "mppi": cfg["mppi"],
        "knot_spacing": 5, "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(), "checkpoint_sha256": ckpt_hash,
        "source_sha256": source_hashes(),
        "runtime": {"torch": str(torch.__version__), "mujoco": mujoco.__version__, "numpy": np.__version__,
                    "machine": platform.machine(), "system": platform.system()},
    }


def cell_manifest(manifest: dict, cell: Cell) -> dict:
    return dict(manifest, checkpoint_sha256=manifest["checkpoint_sha256"] if cell.value is not None else None)


def differences(saved: dict, expected: dict) -> list[str]:
    """Manifest keys that differ (the runtime may differ between machines; an unknown checkpoint, None,
    is not compared)."""
    keys = (saved.keys() | expected.keys()) - {"runtime"}
    if expected.get("checkpoint_sha256") is None and saved.get("checkpoint_sha256") is not None:
        keys -= {"checkpoint_sha256"}
    return sorted(k for k in keys if saved.get(k) != expected.get(k))


def load_cells(cell_dir: Path, cells: dict[str, Cell], manifest: dict, strict: bool) -> dict[str, list[dict]]:
    """Episode records of the cells already run.  A cell run with other settings stops the script
    (``strict``) or is only reported."""
    out = {}
    for key, cell in cells.items():
        path = cell_dir / f"{cell_id(key)}.json"
        if not path.exists():
            continue
        saved = json.loads(path.read_text())
        diff = differences(saved["manifest"], cell_manifest(manifest, cell))
        if diff:
            msg = f"{path} ({cell.label()}) was run with different settings: {', '.join(diff)}"
            if strict:
                sys.exit(msg + "; use a new --out")
            print("warning: " + msg, flush=True)
        out[key] = saved["episodes"]
    return out


def run_cells(args, cfg: dict, task, cells: dict[str, Cell], pending: list[str], cell_dir: Path,
              manifest: dict, ckpt: Path) -> None:
    seed, controller_seed = manifest["seed"], manifest["controller_seed"]
    threads = setup_threads(args.threads)
    needs_v = any(cells[k].value is not None for k in pending)
    if needs_v and manifest["checkpoint_sha256"] is None:
        sys.exit(f"{ckpt} not found (task C's value: results/place_v2/v2_phase/checkpoints/value_place_r40.pt "
                 f"on the cluster)")
    plan_env, real, reward = make_place_envs(cfg, n_threads=threads)
    try:
        x0 = real.sample_start_states(args.episodes, seeded(seed))
        ids = start_state_ids(x0)
        goal_psi = place_controller_psi(cfg, reward, "goal only", len(x0))
        net = load_place_value(ckpt, plan_env, reward) if needs_v else None
        print(f"seed={seed}, MPPI seed={controller_seed}, real model, {len(x0)} episodes, {args.max_steps} steps, "
              f"{threads} threads, {len(pending)} cells", flush=True)
        for key in pending:
            cell = cells[key]
            psi = task.psi(reading_of(task, cell.stage), len(x0))
            if cell.value is None:
                ctrl = make_place_controller(cfg, plan_env, reward, "goal only", cell.H, seed=controller_seed)
            else:
                v = FixedPsiValue(net, task.psi(reading_of(task, cell.value), 1)[0])
                ctrl = make_place_controller(cfg, plan_env, reward, "V + goal only", cell.H, net=v,
                                             seed=controller_seed)
            t0 = time.perf_counter()
            stats = run_place_episodes(real, reward, ctrl, x0, psi, args.max_steps)
            wall = time.perf_counter() - t0
            rows = episode_records(real, reward, stats, goal_psi, ids)
            if needs_v and file_hash(ckpt) != manifest["checkpoint_sha256"]:
                sys.exit(f"checkpoint changed during evaluation: {ckpt}")
            m = cell_manifest(manifest, cell)
            with atomic_text(cell_dir / f"{cell_id(key)}.json") as f:
                json.dump({"manifest": m, "cell": key, "label": cell.label(), "wall_seconds": wall,
                           "episodes": rows}, f, indent=1, allow_nan=False)
            s = summarize(rows)
            print(f"{cell.label():52s} success {s['success_rate']:.0%}  lifted {s['lifted_rate']:.0%}  "
                  f"in drawer {s['in_drawer_rate']:.0%}  ({wall:.0f}s)", flush=True)
    finally:
        plan_env.close()
        real.close()


def read_reference(paths: list[Path]) -> list[dict]:
    files = []
    for p in paths:
        if not p.exists():
            sys.exit(f"--reference: {p} not found (the held-out sweep's cells folder, or its "
                     "horizon_sweep.episodes.csv)")
        found = sorted(p.rglob("*.episodes.csv")) if p.is_dir() else [p]
        if not found:
            sys.exit(f"--reference: no *.episodes.csv under {p}")
        files += found
    rows = []
    for f in files:
        with open(f) as fh:
            rows += list(csv.DictReader(fh))
    return rows


def analyze(args, task, files: dict[str, list[dict]], cells: dict[str, Cell], rows: list[dict],
            cell_eps: dict[str, list[dict]], horizons: list[int], out: Path) -> None:
    missing = [k for k in cells if k not in cell_eps]
    if missing:
        print(f"{len(missing)} of {len(cells)} cells not run yet: tables cover the cells that are done", flush=True)
    write_csv([{"cell": cell_id(k), "label": cells[k].label(), "H": cells[k].H, "stage": json.dumps(cells[k].stage),
                "value": json.dumps(cells[k].value), "uses": sum(r["cell"] == k for r in rows),
                **summarize(eps)} for k, eps in cell_eps.items()], out / "cells.csv")
    write_csv([{"cell": cell_id(k), "label": cells[k].label(), **r} for k, eps in cell_eps.items() for r in eps],
              out / "episodes.csv")
    write_csv([r for H in horizons for r in two_by_two(task, cell_eps, H)], out / "two_by_two.csv")
    if args.reference:
        rep = reproduction(cell_eps, task, read_reference(args.reference))
        write_csv(rep, out / "reproduction.csv")
        for r in rep:
            print(f"reproduction {r['controller']:22s} H={r['H']:<3d} same outcome {r['same_outcome']}/"
                  f"{r['shared_episode_ids']} episodes, success {r['success_here']} here vs "
                  f"{r['success_before']} before", flush=True)
    if not cell_eps:
        return
    done = set(cell_eps)
    outcome = {f: outcome_matrix(cell_eps, f) for f in STAGE_FIELDS}
    names = [c for c in CONTROLLERS if any(r["controller"] == c for r in rows)]

    def complete(gs):
        return all(k is None or k in done for g in gs for k in g)

    for fname in files:
        dest = out / Path(fname).stem
        per, overall, comps = [], [], []
        for H in horizons:
            # per instruction
            for e in files[fname]:
                for name in (c for c in names if c in LLM_CONTROLLERS):
                    keys = [r["cell"] for r in rows if r["file"] == fname and r["instruction"] == e["id"]
                            and r["controller"] == name and r["H"] == H]
                    if not keys or not complete([keys]):
                        continue
                    ok = [k for k in keys if k is not None]
                    row = {"instruction": e["id"], "controller": name, "H": H, "samples": len(keys), "ok": len(ok),
                           "distinct_rewards": len(set(ok)),
                           "unconditional_success": float(np.mean(weighted([keys], outcome["success"], False)))}
                    for f in STAGE_FIELDS:
                        row[f"conditional_{f}"] = (float(np.mean(weighted([keys], outcome[f], True)))
                                                   if ok else None)
                    per.append(row)
            # over the supported instructions
            for name in names:
                gs = groups(rows, fname, name, H)
                if not gs or not complete(gs):
                    continue
                row = {"controller": name, "H": H, "instructions": len(gs),
                       "unconditional_success": float(np.nanmean(weighted(gs, outcome["success"], False)))}
                for f in STAGE_FIELDS:
                    row[f"conditional_{f}"] = float(np.nanmean(weighted(gs, outcome[f], True)))
                reached = np.nanmean(weighted(gs, outcome["in_drawer"], True))
                row["release_failure_given_in_drawer"] = (
                    float(1 - np.nanmean(weighted(gs, outcome["success"], True)) / reached) if reached > 0 else None)
                overall.append(row)
            for a, b in COMPARISONS:
                ga, gb = groups(rows, fname, a, H), groups(rows, fname, b, H)
                if not ga or not gb or not complete(ga) or not complete(gb):
                    continue
                for conditional in (True, False):
                    r = bootstrap(ga, gb, outcome["success"], conditional, n_boot=args.bootstrap, seed=args.boot_seed)
                    comps.append({"H": H, "a": a, "b": b, "conditional": conditional, "rate_a": r["a"],
                                  "rate_b": r["b"], "diff": r["diff"], "ci95_lo": r["ci_lo"], "ci95_hi": r["ci_hi"]})
        write_csv(per, dest / "results.csv")
        write_csv(overall, dest / "overall.csv")
        write_csv(comps, dest / "comparisons.csv")
        print(f"\n{fname}", flush=True)
        for r in overall:
            print(f"  H={r['H']:<3d} {r['controller']:22s} conditional {r['conditional_success']:.2f}  "
                  f"unconditional {r['unconditional_success']:.2f}", flush=True)
        for r in comps:
            if r["conditional"]:
                print(f"  H={r['H']:<3d} {r['a']} - {r['b']}: {r['diff']:+.2f} "
                      f"[{r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f}]", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--translations", nargs="+", required=True, type=Path,
                    help=".json files written by scripts/translate.py --task place")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/panda_drawer_place.yaml")
    ap.add_argument("--ckpt", default="checkpoints/value_place_v2_r40.pt", help="task C's value (v2_phase round 40)")
    ap.add_argument("--out", type=Path, default=ROOT / "results/place_llm")
    ap.add_argument("--horizons", default="3,5,10", help="comma-separated")
    ap.add_argument("--controllers", default=",".join(CONTROLLERS), help="comma-separated subset")
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=None, help="start-state seed (default: eval.seed + 500, held-out)")
    ap.add_argument("--controller-seed", type=int, default=None, help="MPPI seed (default: eval.seed + 1)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--shard", default=None, metavar="I/N", help="run only cells I, I+N, I+2N, ... (0-based)")
    ap.add_argument("--list", action="store_true", help="print the cells and exit")
    ap.add_argument("--analyze-only", action="store_true", help="run nothing; tables from the cells already run")
    ap.add_argument("--reference", nargs="*", type=Path, default=[],
                    help="episodes CSVs (or folders of them) of the held-out sweep, to check the references against")
    ap.add_argument("--bootstrap", type=int, default=2000, help="bootstrap draws")
    ap.add_argument("--boot-seed", type=int, default=0)
    args = ap.parse_args()

    cfg_bytes = args.config.read_bytes()
    cfg = yaml.safe_load(cfg_bytes)
    names = [c.strip() for c in args.controllers.split(",")]
    unknown = set(names) - set(CONTROLLERS)
    if unknown:
        sys.exit(f"unknown controllers {sorted(unknown)}; choose from {list(CONTROLLERS)}")
    horizons = [int(h) for h in args.horizons.split(",")]
    files = {}
    for p in args.translations:
        tr = json.loads(p.read_text())
        if tr["meta"]["task"] != "place":
            sys.exit(f"{p} is for task {tr['meta']['task']!r}, not 'place'")
        files[p.name] = tr["entries"]
    task = make_task("place", cfg)
    cells, rows = plan(task, files, horizons, names)
    order = sorted(cells, key=lambda k: (cells[k].H, k))
    seed = cfg["eval"]["seed"] + SEED_OFFSETS["heldout"] if args.seed is None else args.seed
    controller_seed = cfg["eval"]["seed"] + 1 if args.controller_seed is None else args.controller_seed
    cell_dir = args.out / "cells"
    cell_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.ckpt)
    ckpt = ckpt if ckpt.is_absolute() else ROOT / ckpt
    manifest = make_manifest(args, cfg_bytes, cfg, seed, controller_seed, file_hash(ckpt) if ckpt.exists() else None)

    if args.list:
        for i, k in enumerate(order):
            print(f"{i:3d} {cell_id(k)} {cells[k].label():52s} used by {sum(r['cell'] == k for r in rows)}")
        print(f"{len(order)} cells; with --shard I/N each array task runs every N-th")
        return
    done = load_cells(cell_dir, cells, manifest, strict=not args.analyze_only)
    if not args.analyze_only:
        pending = [k for k in order if k not in done]
        if args.shard:
            i, n = (int(v) for v in args.shard.split("/"))
            pending = [k for k in pending if order.index(k) % n == i]
        if pending:
            run_cells(args, cfg, task, cells, pending, cell_dir, manifest, ckpt)
        if args.shard:
            return
    analyze(args, task, files, cells, rows, load_cells(cell_dir, cells, manifest, strict=False), horizons, args.out)


if __name__ == "__main__":
    main()
