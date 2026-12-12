"""Task C with LLM rewards: cells, deduplication and the sample-weighted analysis (no simulation)."""

import numpy as np
import pytest

from rloc.eval.common import ROOT, load_config
from rloc.eval.place_llm import (
    LLM_CONTROLLERS,
    REFERENCES,
    Cell,
    bootstrap,
    controller_cell,
    groups,
    paired,
    plan,
    reading_of,
    reproduction,
    two_by_two,
    weighted,
)
from rloc.llm.tasks import Reading, make_task


@pytest.fixture(scope="module")
def task():
    return make_task("place", load_config(ROOT / "configs/panda_drawer_place.yaml"))


def sample(status, weights=None):
    return {"status": status, "reading": None if weights is None else {"weights": weights, "targets": {}},
            "errors": [], "attempts": [], "stages": []}


GOAL = {"block_to_slot": 5.0}
L2R = {"block_to_slot": 5.0, "palm_to_block": 5.0}
OTHER = {"block_to_slot": 6.0, "palm_to_block": 3.0}


@pytest.fixture
def files():
    return {"a.json": [
        {"id": "put", "truth": {"task": "place"}, "samples": [sample("ok", GOAL), sample("ok", L2R),
                                                             sample("out_of_support", {**GOAL, "gripper": 5.0})]},
        {"id": "pick_up", "truth": {"task": "place", "stages": ["grasp"]},
         "samples": [sample("ok", OTHER), sample("invalid"), sample("ok", OTHER)]},
        {"id": "back", "truth": {"task": "place", "needs": ["location"]}, "samples": [sample("ok", GOAL)] * 3},
    ]}


def test_llm_rewards_equal_to_references_share_their_cells(task):
    for H in (3, 5):
        assert controller_cell(task, "LLM", H, Reading(dict(GOAL))) == controller_cell(task, "goal only", H)
        assert controller_cell(task, "V + LLM", H, Reading(dict(L2R))) == controller_cell(task, "V + L2R", H)
        assert controller_cell(task, "V(palm 0) + LLM", H, Reading(dict(L2R))) == \
            controller_cell(task, "V(palm 0) + L2R", H)
        # without a palm term, V(palm 0) + LLM is V + LLM
        assert controller_cell(task, "V(palm 0) + LLM", H, Reading(dict(GOAL))) == \
            controller_cell(task, "V + goal only", H)
    assert controller_cell(task, "LLM", 3, Reading(dict(GOAL))) != controller_cell(task, "LLM", 5, Reading(dict(GOAL)))
    # the 2x2's fourth corner: palm in the value's psi only
    c = controller_cell(task, "V(palm w) + goal only", 5)
    assert dict(c.stage).get("palm_to_block") is None and dict(c.value)["palm_to_block"] == 5.0


def test_cell_key_round_trip_and_psi(task):
    c = controller_cell(task, "V(palm 0) + LLM", 5, Reading(dict(OTHER)))
    assert Cell.from_key(c.key) == c
    assert reading_of(task, c.stage).weights == OTHER and reading_of(task, c.value).weights == {"block_to_slot": 6.0}
    assert "slot 6, palm 3 | V: slot 6" in c.label()


def test_plan_runs_each_distinct_reward_once_and_skips_unsupported(task, files):
    cells, rows = plan(task, files, [5], list(LLM_CONTROLLERS + REFERENCES))
    assert not any(r["instruction"] == "back" for r in rows)
    # LLM rewards: goal (= goal only), L2R (= L2R), OTHER; V + LLM likewise; V(palm 0) + LLM adds OTHER without palm
    # references: 6.  New LLM cells: LLM OTHER, V + LLM OTHER, V(palm 0) + LLM OTHER
    assert len(cells) == 6 + 3
    llm = [r for r in rows if r["file"] == "a.json" and r["controller"] == "LLM"]
    assert [r["cell"] is None for r in llm] == [False, False, True, False, True, False]
    assert groups(rows, "a.json", "goal only", 5) == [[controller_cell(task, "goal only", 5).key]]


def test_weighted_conditional_and_unconditional(task, files):
    cells, rows = plan(task, files, [5], ["LLM", "goal only", "L2R"])
    g, l2r = controller_cell(task, "goal only", 5).key, controller_cell(task, "L2R", 5).key
    other = controller_cell(task, "LLM", 5, Reading(dict(OTHER))).key
    outcome = {g: np.array([1.0, 0.0]), l2r: np.array([1.0, 1.0]), other: np.array([0.0, 1.0])}
    gs = groups(rows, "a.json", "LLM", 5)
    # put: ok samples goal, l2r -> episode means (1, .5); pick_up: other twice -> (0, 1)
    assert np.allclose(weighted(gs, outcome, True), [0.5, 0.75])
    # unconditional: put (2 + 0)/3, (1)/3 -> (2/3, 1/3); pick_up (0, 2/3)
    assert np.allclose(weighted(gs, outcome, False), [1 / 3, 0.5])
    assert np.allclose(weighted(groups(rows, "a.json", "goal only", 5), outcome, True), [1.0, 0.0])


def test_bootstrap_identical_controllers_have_zero_difference(task, files):
    cells, rows = plan(task, files, [5], ["LLM", "V + LLM"])
    rng = np.random.default_rng(0)
    outcome = {k: rng.integers(0, 2, 16).astype(float) for k in cells}
    gs = groups(rows, "a.json", "LLM", 5)
    r = bootstrap(gs, gs, outcome, True, n_boot=200)
    assert r["diff"] == 0 and r["ci_lo"] == 0 and r["ci_hi"] == 0
    r = bootstrap(gs, groups(rows, "a.json", "V + LLM", 5), outcome, False, n_boot=200)
    assert r["ci_lo"] <= r["diff"] <= r["ci_hi"]


def test_paired_counts():
    r = paired(np.array([1, 1, 0, 0, 1.0]), np.array([0, 1, 1, 0, 0.0]))
    assert (r["a"], r["b"], r["won"], r["lost"]) == (3, 2, 2, 1) and 0 < r["p"] <= 1


def episode(i, success, in_drawer, released=True, progress="success"):
    return {"episode_id": f"{i:04d}-x", "episode_index": i, "success": success, "in_drawer": in_drawer,
            "released_in_drawer": released, "progress": progress, "block_contact": True,
            "sustained_bilateral_contact": True, "lifted": in_drawer, "above_slot": in_drawer, "dropped": False}


def test_two_by_two_counts_release_failures(task):
    eps = {controller_cell(task, "V + L2R", 5).key: [episode(0, True, True), episode(1, False, True, False, "x"),
                                                    episode(2, False, False, False, "x")],
           controller_cell(task, "V + goal only", 5).key: [episode(0, True, True)] * 3}
    rows = {r["controller"]: r for r in two_by_two(task, eps, 5)}
    assert set(rows) == {"V + L2R", "V + goal only"}
    r = rows["V + L2R"]
    assert r["palm_in_stage_cost"] and r["palm_in_value"]
    assert (r["n_success"], r["n_in_drawer"], r["in_drawer_not_success"], r["in_drawer_never_released"]) == (1, 2, 1, 1)


def test_reproduction_matches_by_episode_id(task):
    key = controller_cell(task, "L2R", 5).key
    mine = {key: [episode(0, True, True), episode(1, False, False, progress="no_block_contact")]}
    ref = [{"controller": "L2R", "H": "5", "episode_id": "0000-x", "success": "True", "progress": "success"},
           {"controller": "L2R", "H": "5", "episode_id": "0001-x", "success": "True", "progress": "success"},
           {"controller": "staged shaping", "H": "5", "episode_id": "0000-x", "success": "True", "progress": "success"},
           # the merged sweep also has "scripted", with no horizon
           {"controller": "scripted", "H": "", "episode_id": "0000-x", "success": "True", "progress": "success"}]
    (r,) = reproduction(mine, task, ref)
    assert (r["shared_episode_ids"], r["same_outcome"], r["different"]) == (2, 1, "1")
    assert (r["success_here"], r["success_before"]) == (1, 2)


# -- semantic fidelity ---------------------------------------------------------- #
def test_fidelity_levels_and_annotation(files):
    from rloc.llm.fidelity import annotation_template, overall, sample_key, score

    files["a.json"][2]["text"] = "Put the block at the back of the drawer."
    for e in files["a.json"]:
        e.setdefault("text", e["id"])
        for s in e["samples"]:
            s["stages"] = [{"reply": "```python\n...\n```  # the API cannot say where in the drawer"}]
    template = annotation_template(files)
    assert len(template) == 3 and all(t["flagged"] is None and "file" not in t for t in template)
    samples, table = score(files, {})
    rows = {r["instruction"]: r for r in table}
    assert rows["put"]["faithful"] == 2 and rows["put"]["rejected_out_of_support"] == 1
    assert rows["pick_up"]["rejected_invalid"] == 1
    assert rows["back"]["kind"] == "omitted_location" and rows["back"]["false_acceptance_rate"] == 1.0
    assert rows["back"]["silent_acceptance_rate"] is None  # not annotated yet
    flags = {sample_key("a.json", "back", 0): True, sample_key("a.json", "back", 1): False,
             sample_key("a.json", "back", 2): False}
    _, table = score(files, flags)
    (o,) = overall(table)
    assert o["false_acceptance_rate"] == 1.0 and o["silent_acceptance_rate"] == pytest.approx(2 / 3)
    assert o["flagged_acceptance_rate"] == pytest.approx(1 / 3) and o["usable_rate"] == pytest.approx(4 / 6)
