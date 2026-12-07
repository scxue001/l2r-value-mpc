"""Continue task-C FVI from one full checkpoint with 50- and 150-step rollouts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
import torch
import yaml

from rloc.eval.common import ROOT, load_config
from rloc.runtime import available_cpus
from scripts.train_value_place import atomic_text, file_identity, run_lock, validate_resume, write_json


def implementation_identity() -> dict:
    paths = [Path(name) for name in (
        "scripts/train_value_place.py", "scripts/ablate_place_rollouts.py", "rloc/runtime.py",
        "rloc/core/fvi.py", "rloc/core/mppi.py", "rloc/core/value_net.py", "rloc/core/demos.py",
        "rloc/core/reward_api.py", "rloc/eval/place.py", "rloc/eval/common.py", "rloc/envs/base.py",
        "rloc/envs/panda_drawer_place.py", "assets/panda_drawer_place.xml", "assets/drawer.xml",
        "assets/franka_emika_panda/panda.xml",
    )]
    mesh_dir = ROOT / "assets/franka_emika_panda/assets"
    paths.extend(p.relative_to(ROOT) for p in mesh_dir.rglob("*") if p.is_file())
    return {"sha256": {str(path): file_identity(ROOT / path)["sha256"] for path in paths},
            "versions": {"python": platform.python_version(), "mujoco": mujoco.__version__,
                         "torch": str(torch.__version__), "numpy": np.__version__}}


def check_csv(path: Path, rows: list[dict]) -> None:
    with path.open(newline="") as f:
        records = list(csv.DictReader(f))

    def matches(record, row):
        return ({k for k, value in record.items() if value != ""} == row.keys()
                and all(str(value) == record[k] or (math.isnan(value) and record[k].lower() == "nan")
                        for k, value in row.items()))

    if len(records) != len(rows) or not all(matches(record, row) for record, row in zip(records, rows)):
        raise ValueError(f"history differs from the checkpoint: {path}")


def check_baseline(source: Path, baseline: Path, history: Path, round_: int, cfg: dict) -> None:
    resume = torch.load(source, map_location="cpu", weights_only=False)
    round_found = validate_resume(resume)
    if round_found != round_:
        raise ValueError(f"expected round {round_}, found round {round_found} in {source}")
    export = torch.load(baseline, map_location="cpu", weights_only=False)
    if export["features"] != "place_v1" or export["value_cfg"] != cfg["value"]:
        raise ValueError(f"baseline value config differs from {baseline}")
    if cfg["value"]["rollout_steps"] != 50:
        raise ValueError("baseline value.rollout_steps must be 50")
    check_csv(history, resume["rows"])
    check_csv(history, export["history"])
    for key in ("net", "frozen"):
        weights = resume["fvi"][key]
        reference = export["state_dict"]
        if weights.keys() != {f"net.{name}" for name in reference} or any(
                not torch.equal(weights[f"net.{name}"], tensor) for name, tensor in reference.items()):
            raise ValueError(f"resume {key} weights differ from {baseline}")


def confirm_manifest(path: Path, data: dict) -> None:
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f"existing manifest differs: {path}")
    else:
        write_json(path, data)


def arm_configs(cfg: dict, total_rounds: int) -> dict[int, dict]:
    return {steps: {**cfg, "value": {**cfg["value"], "iterations": total_rounds,
                                    "eval_every": 1, "rollout_steps": steps}}
            for steps in (50, 150)}


def prepare_arm(run_dir: Path, steps: int, cfg: dict, pair: dict) -> Path:
    out = run_dir / f"rollout_{steps}"
    out.mkdir(exist_ok=True)
    confirm_manifest(out / "manifest.json", {**pair, "rollout_steps": steps})
    config = out / "config.yaml"
    if config.exists():
        if load_config(config) != cfg:
            raise ValueError(f"existing arm config differs: {config}")
    else:
        with atomic_text(config) as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
    return out


def run_arm(out: Path, cfg: dict, pair: dict) -> None:
    ckpt = out / "checkpoints" / "value_place.pt"
    resume = ckpt.with_suffix(".resume.pt")
    history = out / "history.csv"
    snapshot = ckpt.with_name(f"{ckpt.stem}_r{pair['total_rounds']}{ckpt.suffix}")
    expected = {"config": cfg, "threads": pair["threads"], "demos": pair["demos"], "fork": pair["source"]}

    def check_arm_state() -> dict:
        state = torch.load(resume, map_location="cpu", weights_only=False)
        round_ = validate_resume(state)
        if state.get("provenance") != expected or not pair["source"]["round"] <= round_ <= pair["total_rounds"]:
            raise ValueError(f"arm checkpoint differs from the experiment: {resume}")
        return state

    for key in ("source", "demos"):
        spec = pair[key]
        if spec is not None and file_identity(Path(spec["path"]))["sha256"] != spec["sha256"]:
            raise ValueError(f"experiment input changed: {spec['path']}")
    if resume.exists():
        state = check_arm_state()
        if (len(state["rows"]) == pair["total_rounds"] and ckpt.is_file() and snapshot.is_file() and history.is_file()
                and (out / "learning_curve.png").is_file()):
            check_csv(history, state["rows"])
            print(f"{out.name}: completed through round {pair['total_rounds']}", flush=True)
            return
        resume_args = ["--resume"]
    else:
        resume_args = ["--resume-from", pair["source"]["path"]]
    demos_args = ["--demos", pair["demos"]["path"]] if pair["demos"] is not None else []
    command = [sys.executable, str(ROOT / "scripts/train_value_place.py"),
               "--config", str(out / "config.yaml"), "--ckpt", str(ckpt), "--out", str(out),
               "--threads", str(pair["threads"]), *resume_args, *demos_args]
    log = out / "training.log"
    print(f"{out.name}: writing training output to {log}", flush=True)
    with log.open("a") as f:
        subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
    state = check_arm_state()
    if len(state["rows"]) != pair["total_rounds"]:
        raise ValueError(f"arm stopped before the requested final round: {out}")
    check_csv(history, state["rows"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="new experiment directory or an identical prior run")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/panda_drawer_place.yaml")
    parser.add_argument("--source", type=Path, default=ROOT / "checkpoints/value_place.resume.pt")
    parser.add_argument("--source-round", type=int, default=40)
    parser.add_argument("--baseline", type=Path, default=ROOT / "checkpoints/value_place_r40.pt")
    parser.add_argument("--history", type=Path, default=ROOT / "results/place_value/history.csv")
    parser.add_argument("--demos", type=Path, help="demonstrations override (defaults to demos.path)")
    parser.add_argument("--additional-rounds", type=int, default=3)
    parser.add_argument("--threads", type=int, default=available_cpus())
    parser.add_argument("--prepare-only", action="store_true", help="validate inputs and write configs without training")
    args = parser.parse_args()
    if min(args.source_round, args.additional_rounds, args.threads) < 1:
        parser.error("source round, additional rounds and threads must be positive")
    torch.set_num_threads(1)  # baseline validation only, workers use the requested thread count
    try:
        prepare_and_run(args)
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


def prepare_and_run(args):
    run_dir = args.run_dir.resolve()
    cfg = load_config(args.config)
    # Take identities before validation so a later replacement of an input is detectable.
    source = file_identity(args.source)
    baseline = file_identity(args.baseline)
    history = file_identity(args.history)
    check_baseline(args.source, args.baseline, args.history, args.source_round, cfg)
    use_demos = any(cfg["value"].get(k, 0) > 0 for k in ("demo_frac", "pretrain_steps", "demo_anchor_frac"))
    demos = file_identity(args.demos or ROOT / cfg["demos"]["path"]) if use_demos else None
    total_rounds = args.source_round + args.additional_rounds
    pair = {"source": {**source, "round": args.source_round}, "baseline": baseline,
            "baseline_history": history, "baseline_config": file_identity(args.config),
            "demos": demos, "total_rounds": total_rounds, "threads": args.threads, "eval_every": 1,
            "implementation": implementation_identity(),
            "evaluation_rng": "Held-out Bellman diagnostics advance the training RNG in both arms."}

    run_dir.mkdir(parents=True, exist_ok=True)
    lock = run_dir / ".experiment.lock"
    manifest = run_dir / "manifest.json"
    with run_lock(lock):
        if not manifest.exists() and any(path != lock for path in run_dir.iterdir()):
            raise ValueError(f"experiment directory needs a new destination: {run_dir}")
        confirm_manifest(manifest, pair)
        arms = [(prepare_arm(run_dir, steps, arm_cfg, pair), arm_cfg)
                for steps, arm_cfg in arm_configs(cfg, total_rounds).items()]
        print(f"Prepared {run_dir} for rounds {args.source_round + 1}–{total_rounds}", flush=True)
        if not args.prepare_only:
            for out, arm_cfg in arms:
                run_arm(out, arm_cfg, pair)


if __name__ == "__main__":
    main()
