"""Task C with LLM-written rewards: which simulations to run, and the analysis of their episodes.

A *cell* is one simulation setting: the stage-cost weights the planner
optimises, the weights of the psi the value is conditioned on (None: no
value), and the horizon.  Task C's psi holds only term weights, so many
replies and instructions share a cell; each cell runs once on the shared
start states, and every (instruction, sample, controller) keeps a pointer
to its cell.

Controllers that depend on the reply (only ok replies get a cell):

  LLM               the reply's reward, no value
  V + LLM           the reply's reward, the value conditioned on it
  V(palm 0) + LLM   the reply's reward in the stage cost, the value given the same
                    weights with palm_to_block = 0 (the same cell as V + LLM when the
                    reply has no palm term)

References (one cell each, the same for every instruction, since psi has no target):

  goal only, V + goal only (the oracle), L2R, V + L2R, and the other two corners
  of the 2x2 with the L2R weights: V(palm 0) + L2R (palm in the stage cost only)
  and V(palm w) + goal only (palm in the value's psi only).

Success rates (``weighted``):

* conditional: per instruction, the mean over its ok samples of their cell's
  success; instructions with no ok sample drop out;
* unconditional (end to end): per instruction, the mean over all its samples,
  a sample that is not ok counting as failure;

then the mean over instructions, per episode, and over episodes.  For the
references both equal the cell's success rate.  ``bootstrap`` resamples
episodes (the same indices for every controller, since they share start
states) and, within each instruction, its samples.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

import numpy as np

from rloc.llm.tasks import PlaceTask, Reading, place_supported

LLM_CONTROLLERS = ("LLM", "V + LLM", "V(palm 0) + LLM")
REFERENCES = ("goal only", "V + goal only", "L2R", "V + L2R", "V(palm 0) + L2R", "V(palm w) + goal only")
# the 2x2 with fixed slot and palm weights (L2R's): (palm in the stage cost, palm in the value's psi)
TWO_BY_TWO = {(False, False): "V + goal only", (True, True): "V + L2R",
              (True, False): "V(palm 0) + L2R", (False, True): "V(palm w) + goal only"}
STAGE_FIELDS = ("success", "block_contact", "sustained_bilateral_contact", "lifted", "above_slot", "in_drawer",
                "released_in_drawer", "dropped")
PALM = "palm_to_block"


@dataclass(frozen=True)
class Cell:
    stage: tuple  # sorted (term, weight) pairs of the planner's stage cost
    value: Optional[tuple]  # sorted (term, weight) pairs of the value's psi; None = no value
    H: int

    @property
    def key(self) -> str:
        return json.dumps({"stage": self.stage, "value": self.value, "H": self.H})

    @classmethod
    def from_key(cls, key: str) -> "Cell":
        d = json.loads(key)
        return cls(tuple(map(tuple, d["stage"])), None if d["value"] is None else tuple(map(tuple, d["value"])),
                   d["H"])

    def label(self) -> str:
        short = {"block_to_slot": "slot", PALM: "palm"}
        fmt = lambda ws: ", ".join(f"{short[k]} {w:g}" for k, w in ws if k in short)  # noqa: E731
        v = "" if self.value is None else f" | V: {fmt(self.value)}"
        return f"[{fmt(self.stage)}{v}] H={self.H}"


def _weights(task: PlaceTask, reading: Reading, palm_zero: bool = False) -> tuple:
    w = task.weights(reading)
    if palm_zero:
        w.pop(PALM, None)
    return tuple(sorted((k, round(float(v), 6)) for k, v in w.items() if v != 0))


def controller_cell(task: PlaceTask, name: str, H: int, reading: Optional[Reading] = None) -> Cell:
    """The cell of a controller: an LLM controller with the reply's reading, or a reference."""
    if name in LLM_CONTROLLERS:
        if reading is None:
            raise ValueError(f"{name} needs the reply's reading")
        stage = _weights(task, reading)
        if name == "LLM":
            return Cell(stage, None, H)
        return Cell(stage, _weights(task, reading, palm_zero=name.startswith("V(palm 0)")), H)
    goal, l2r = task.oracle(), task.l2r()
    refs = {"goal only": (goal, None), "V + goal only": (goal, goal), "L2R": (l2r, None), "V + L2R": (l2r, l2r),
            "V(palm 0) + L2R": (l2r, goal), "V(palm w) + goal only": (goal, l2r)}
    if name not in refs:
        raise ValueError(f"unknown controller {name!r}; choose from {LLM_CONTROLLERS + REFERENCES}")
    s, v = refs[name]
    return Cell(_weights(task, s), None if v is None else _weights(task, v), H)


def reading_of(task: PlaceTask, weights: tuple) -> Reading:
    """The reading of a cell's weights (the LLM-set terms only), to build its psi."""
    return Reading({k: w for k, w in weights if k in task.LLM_TERMS})


def plan(task: PlaceTask, files: dict[str, list[dict]], horizons: list[int], controllers: list[str]
         ) -> tuple[dict[str, Cell], list[dict]]:
    """(cells by key, assignments).  ``files``: translation file name -> its entries.

    One assignment per (file, supported instruction, sample, LLM controller, H), with its cell key or
    None when the sample is not ok, plus one per (reference, H) with ``file`` = None.
    Unsupported instructions get no assignment: they are not part of the control benchmark.
    """
    cells, rows = {}, []

    def add(cell: Cell) -> str:
        cells.setdefault(cell.key, cell)
        return cell.key

    for H in horizons:
        for name in controllers:
            if name in REFERENCES:
                rows.append({"file": None, "instruction": None, "sample": None, "status": "ok",
                             "controller": name, "H": H, "cell": add(controller_cell(task, name, H))})
        for fname, entries in files.items():
            for e in entries:
                if not place_supported(e.get("truth", {}) or {}):
                    continue
                for k, s in enumerate(e["samples"]):
                    reading = Reading.from_dict(s["reading"]) if s["status"] == "ok" else None
                    for name in controllers:
                        if name not in LLM_CONTROLLERS:
                            continue
                        key = add(controller_cell(task, name, H, reading)) if reading is not None else None
                        rows.append({"file": fname, "instruction": e["id"], "sample": k, "status": s["status"],
                                     "controller": name, "H": H, "cell": key})
    return cells, rows


# --------------------------------------------------------------------------- #
# sample-weighted rates and the two-level bootstrap
# --------------------------------------------------------------------------- #
def outcome_matrix(cell_episodes: dict[str, list[dict]], field: str = "success") -> dict[str, np.ndarray]:
    """{cell key: [E] float array of ``field``} from the episode records of each cell."""
    return {k: np.array([float(r[field]) for r in rows]) for k, rows in cell_episodes.items()}


def groups(rows: list[dict], file: Optional[str], controller: str, H: int) -> list[list[Optional[str]]]:
    """Cell keys of the samples of each instruction (None = not ok), for one file, controller and H.

    A reference gives a single group with one sample."""
    sel = [r for r in rows if r["controller"] == controller and r["H"] == H
           and (r["file"] == file or r["file"] is None and controller in REFERENCES)]
    by = {}
    for r in sel:
        by.setdefault(r["instruction"], []).append(r["cell"])
    return list(by.values())


def weighted(groups_: list[list[Optional[str]]], outcome: dict[str, np.ndarray], conditional: bool,
             episodes: Optional[np.ndarray] = None, picks: Optional[list[np.ndarray]] = None) -> np.ndarray:
    """[E] per-episode sample-weighted rate (NaN rows only if no instruction counts).

    ``episodes``: indices of the episodes to use (a bootstrap draw); ``picks``: per group, indices of
    the samples to use (a bootstrap draw).
    """
    E = len(next(iter(outcome.values())))
    ep = np.arange(E) if episodes is None else episodes
    per_instruction = []
    for g, keys in enumerate(groups_):
        keys = keys if picks is None else [keys[i] for i in picks[g]]
        ok = [k for k in keys if k is not None]
        if conditional and not ok:
            continue
        total = sum(outcome[k][ep] for k in ok) if ok else np.zeros(len(ep))
        per_instruction.append(total / (len(ok) if conditional else len(keys)))
    if not per_instruction:
        return np.full(len(ep), np.nan)
    return np.mean(per_instruction, axis=0)


def bootstrap(groups_a, groups_b, outcome: dict[str, np.ndarray], conditional: bool, n_boot: int = 2000,
              seed: int = 0) -> dict:
    """Rates of A and B, their difference A - B and a 95% percentile interval of it.

    Each draw resamples the episodes once for both (they share start states) and the samples of every
    instruction; groups of A and B with the same index are the same instruction (as ``groups`` returns
    them for two LLM controllers of one file) and share the draw; a reference has one group.
    """
    rng = np.random.default_rng(seed)
    E = len(next(iter(outcome.values())))
    a = np.nanmean(weighted(groups_a, outcome, conditional))
    b = np.nanmean(weighted(groups_b, outcome, conditional))
    same_instructions = [len(g) for g in groups_a] == [len(g) for g in groups_b]
    draw = lambda gs: [rng.integers(0, len(g), len(g)) for g in gs]  # noqa: E731
    diffs = []
    for _ in range(n_boot):
        ep = rng.integers(0, E, E)
        pa = draw(groups_a)
        pb = pa if same_instructions else draw(groups_b)
        diffs.append(np.nanmean(weighted(groups_a, outcome, conditional, ep, pa))
                     - np.nanmean(weighted(groups_b, outcome, conditional, ep, pb)))
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return {"a": float(a), "b": float(b), "diff": float(a - b), "ci_lo": float(lo), "ci_hi": float(hi)}


def mcnemar_p(won: int, lost: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs."""
    import math

    n = won + lost
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(won, lost) + 1)) / 2**n)


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Successes of two cells on the same episodes, discordant pairs and the exact McNemar p."""
    won, lost = int(((a > 0) & (b == 0)).sum()), int(((a == 0) & (b > 0)).sum())
    return {"a": int(a.sum()), "b": int(b.sum()), "n": len(a), "won": won, "lost": lost, "p": mcnemar_p(won, lost)}


# --------------------------------------------------------------------------- #
# the 2x2 and the reproducibility check
# --------------------------------------------------------------------------- #
def two_by_two(task: PlaceTask, cell_episodes: dict[str, list[dict]], H: int) -> list[dict]:
    """Per corner: successes, stage counts, and release failures among episodes that reached the drawer."""
    out = []
    for (palm_stage, palm_value), name in TWO_BY_TWO.items():
        key = controller_cell(task, name, H).key
        if key not in cell_episodes:
            continue
        eps = cell_episodes[key]
        reached = [r for r in eps if r["in_drawer"]]
        out.append({"H": H, "controller": name, "palm_in_stage_cost": palm_stage, "palm_in_value": palm_value,
                    "episodes": len(eps), **{f"n_{f}": sum(bool(r[f]) for r in eps) for f in STAGE_FIELDS},
                    "in_drawer_not_success": sum(not r["success"] for r in reached),
                    "in_drawer_never_released": sum(not r["released_in_drawer"] for r in reached)})
    return out


REFERENCE_FIELDS = ("success", "progress")


def reproduction(cell_episodes: dict[str, list[dict]], task: PlaceTask, reference: list[dict]) -> list[dict]:
    """Per reference cell that the earlier sweep also ran: episodes whose outcome matches, by episode id.

    ``reference``: rows of an earlier ``horizon_sweep.episodes.csv`` (``scripts/compare_place.py``).
    """
    out = []
    by = {}
    for r in reference:
        # other controllers of the sweep are not compared; "scripted" has no horizon (H is empty)
        if r["controller"] not in REFERENCES or not str(r.get("H", "")).strip():
            continue
        by.setdefault((r["controller"], int(r["H"])), {})[r["episode_id"]] = r
    for (name, H), ref in sorted(by.items()):
        key = controller_cell(task, name, H).key
        if key not in cell_episodes:
            continue
        mine = {r["episode_id"]: r for r in cell_episodes[key]}
        shared = sorted(mine.keys() & ref.keys())
        same = [i for i in shared
                if all(str(mine[i][f]).lower() == str(ref[i][f]).lower() for f in REFERENCE_FIELDS)]
        out.append({"controller": name, "H": H, "episodes_here": len(mine), "episodes_before": len(ref),
                    "shared_episode_ids": len(shared), "same_outcome": len(same),
                    "success_here": sum(bool(mine[i]["success"]) for i in shared),
                    "success_before": sum(str(ref[i]["success"]).lower() == "true" for i in shared),
                    "different": ",".join(str(mine[i]["episode_index"]) for i in shared if i not in same)})
    return out
