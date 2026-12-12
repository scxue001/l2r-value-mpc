"""Reward translator: parsing, validation against the value's support, psi, prompts (no API calls)."""

import math

import pytest
import torch

from rloc.eval.common import ROOT, load_config
from rloc.eval.drawer import make_open_psi
from rloc.envs.panda_drawer_open import PandaDrawerOpen
from rloc.llm import prompts
from rloc.llm.client import FakeClient
from rloc.llm.parse import ParseError, parse_calls
from rloc.llm.tasks import Reading, make_task
from rloc.llm.translate import modal_reading, summarize, translate


@pytest.fixture(scope="module")
def cfg():
    return load_config(ROOT / "configs/panda_drawer_open.yaml")


@pytest.fixture(scope="module")
def task(cfg):
    return make_task("open", cfg)


def block(*lines):
    return "Here is the reward.\n```python\n" + "\n".join(lines) + "\n```\n"


# -- parsing ------------------------------------------------------------------ #
def test_parse_last_code_block_and_literals():
    text = "first try\n```python\nfoo(1)\n```\nbetter:\n" + block(
        "# comment", 'set_joint_fraction_reward("drawer", 0.5, weight=6)', "set_l2_distance_reward('palm', 'handle')")
    calls = parse_calls(text)
    assert [c.name for c in calls] == ["set_joint_fraction_reward", "set_l2_distance_reward"]
    assert calls[0].args == ("drawer", 0.5) and calls[0].kwargs == {"weight": 6}


def test_parse_without_fence():
    assert parse_calls('set_joint_fraction_reward("drawer", 1.0)')[0].args == ("drawer", 1.0)


@pytest.mark.parametrize("src", [
    "import os",
    "x = 1",
    "os.system('ls')",
    "set_joint_fraction_reward('drawer', open('f').read())",
    "set_joint_fraction_reward(**kw)",
    "set_joint_fraction_reward(0.5 if x else 1.0)",
    "def f(:",
    "",
])
def test_parse_rejects_non_literal_code(src):
    with pytest.raises(ParseError):
        parse_calls(block(src))


# -- validation ---------------------------------------------------------------- #
def test_ok_goal_only_and_l2r(task):
    c = task.check(block('set_joint_fraction_reward("drawer", 1.0)'))
    assert c.status == "ok" and c.reading.weights == {"drawer_opening": 5.0}
    c = task.check(block('set_joint_fraction_reward("drawer", 0.5, weight=4)', 'set_l2_distance_reward("handle", "palm", 6)'))
    assert c.status == "ok"
    assert c.reading.weights == {"drawer_opening": 4.0, "palm_to_handle": 6.0}
    assert c.reading.targets == {"drawer_opening": 0.5}


@pytest.mark.parametrize("lines, needle", [
    (['set_joint_fraction_reward("drawer", 0.1)'], "fraction 0.1"),
    (['set_joint_fraction_reward("drawer", 1.0, weight=10)'], "drawer weight 10"),
    (['set_joint_fraction_reward("drawer", 1.0)', 'set_l2_distance_reward("palm", "handle", 1)'], "palm-handle weight 1"),
    (['set_joint_fraction_reward("drawer", 1.0)', 'set_gripper_reward("closed")'], "gripper"),
    (['set_l2_distance_reward("palm", "handle")'], "required"),
    (['set_joint_fraction_reward("drawer", 1.0, weight=0)'], "required"),
])
def test_out_of_support(task, lines, needle):
    c = task.check(block(*lines))
    assert c.status == "out_of_support"
    assert c.reading is not None
    assert any(needle in e for e in c.errors), c.errors


@pytest.mark.parametrize("lines", [
    ['set_door_reward("drawer", 1.0)'],
    ['set_joint_fraction_reward("door", 1.0)'],
    ['set_joint_fraction_reward("drawer", 1.5)'],
    ['set_joint_fraction_reward("drawer", "half")'],
    ['set_joint_fraction_reward("drawer", True)'],
    ['set_joint_fraction_reward("drawer")'],
    ['set_joint_fraction_reward("drawer", 1.0, speed=2)'],
    ['set_joint_fraction_reward("drawer", 1.0, weight=-1)'],
    ['set_joint_fraction_reward("drawer", 1.0)', 'set_joint_fraction_reward("drawer", 0.5)'],
    ['set_joint_fraction_reward("drawer", 1.0)', 'set_l2_distance_reward("palm", "drawer")'],
    ['set_joint_fraction_reward("drawer", 1.0)', 'set_gripper_reward("half")'],
])
def test_invalid(task, lines):
    c = task.check(block(*lines))
    assert c.status == "invalid" and c.reading is None and c.errors


def test_support_matches_value_sampler(cfg, task):
    vc = cfg["value"]
    assert task.drawer_target == tuple(vc["drawer_target_range"])
    assert task.drawer_weight == tuple(vc["drawer_weight_range"])
    assert task.palm_weight == tuple(vc["palm_weight_range"])


# -- psi --------------------------------------------------------------------- #
def test_psi_matches_hand_written(cfg, task):
    reward = PandaDrawerOpen.default_reward()
    for name in ("goal_only", "l2r"):
        spec = cfg["reward"][name]
        weights = {k: float(spec[k]) for k in ("drawer_opening", "palm_to_handle") if k in spec}
        reading = Reading(weights, {"drawer_opening": 0.7})
        assert torch.allclose(task.psi(reading, 3), make_open_psi(cfg, reward, spec, 3, drawer_target=0.7))


def test_oracle_is_goal_only(cfg, task):
    reward = PandaDrawerOpen.default_reward()
    want = make_open_psi(cfg, reward, cfg["reward"]["goal_only"], 2, drawer_target=0.5)
    assert torch.allclose(task.psi(task.oracle(0.5), 2), want)


# -- prompts and the translate loop --------------------------------------------- #
def test_prompts_show_ranges_only_when_asked(task):
    with_r = prompts.coder_system(task, show_ranges=True)
    without = prompts.coder_system(task, show_ranges=False)
    assert "0.5-1" in with_r and "0.5-1" not in without
    for f in task.functions:
        assert f.name in without
    assert "palm should move close to" in prompts.motion_system(task)


def test_translate_direct_retries_once(task):
    client = FakeClient([block('set_joint_fraction_reward("drawer", 0.1)'),
                         block('set_joint_fraction_reward("drawer", 0.5)')])
    s = translate(task, client, "Open the drawer a bit.", "direct")
    assert [a["status"] for a in s["attempts"]] == ["out_of_support", "ok"]
    assert s["status"] == "ok" and s["reading"]["targets"]["drawer_opening"] == 0.5
    assert "fraction 0.1" in client.requests[1][1]  # the retry quotes the validator's message


def test_translate_no_retry_keeps_first(task):
    client = FakeClient([block('set_joint_fraction_reward("drawer", 0.1)')])
    s = translate(task, client, "x", "direct", retry=False)
    assert s["status"] == "out_of_support" and len(client.requests) == 1


def test_translate_l2r_coder_sees_only_description(task):
    desc = "[start of description]\n* The drawer should end up 0.5 of the way open.\n[end of description]"
    client = FakeClient([desc, block('set_joint_fraction_reward("drawer", 0.5)')])
    s = translate(task, client, "Open the drawer halfway.", "l2r")
    assert s["status"] == "ok"
    assert [st["stage"] for st in s["stages"]] == ["motion", "coder"]
    assert "halfway" not in client.requests[1][1] and "0.5 of the way" in client.requests[1][1]


def test_modal_reading_and_summary(task):
    ok_half = block('set_joint_fraction_reward("drawer", 0.5)')
    client = FakeClient([ok_half, ok_half, block('set_joint_fraction_reward("drawer", 0.6)'), "no code", "no code"])
    samples = [translate(task, client, "halfway", "direct", retry=False) for _ in range(4)]
    modal, share = modal_reading(samples)
    assert modal.targets["drawer_opening"] == 0.5 and share == 0.5
    s = summarize({"id": "halfway", "truth": {"fraction": 0.5}, "samples": samples})
    assert s["ok"] == 0.75 and s["invalid"] == 0.25
    assert s["mean_abs_fraction_error"] == pytest.approx(0.1 / 3)


# -- model profiles ------------------------------------------------------------- #
@pytest.fixture(scope="module")
def profiles():
    import yaml

    with open(ROOT / "configs/llm.yaml") as f:
        return yaml.safe_load(f)


def test_default_profile_and_overrides(profiles):
    from rloc.llm.client import DEFAULT_MODEL, load_profile

    p = load_profile(profiles)
    assert (p.provider, p.model, p.fallbacks) == ("anthropic", DEFAULT_MODEL, True)
    p = load_profile(profiles, "opus", fallbacks=False, effort="high", model=None)
    assert (p.model, p.fallbacks, p.effort) == (DEFAULT_MODEL, False, "high")
    p = load_profile(profiles, "openai", model="some-model", base_url="http://localhost:1/v1")
    assert (p.provider, p.model, p.base_url, p.api_key_env) == ("openai", "some-model", "http://localhost:1/v1",
                                                                "OPENAI_API_KEY")


def test_every_profile_loads_once_named(profiles):
    from rloc.llm.client import load_profile

    for name, d in profiles["profiles"].items():
        load_profile(profiles, name, model=None if "<" not in d["model"] else "some-model")


@pytest.mark.parametrize("name, overrides", [
    ("openai", {}),  # the placeholder model name must be replaced
    ("nope", {}),
    ("opus", {"provider": "other"}),
])
def test_bad_profiles(profiles, name, overrides):
    from rloc.llm.client import load_profile

    with pytest.raises((KeyError, ValueError)):
        load_profile(profiles, name, **overrides)


def test_missing_api_key_env(monkeypatch):
    from rloc.llm.client import ModelProfile

    monkeypatch.delenv("RLOC_TEST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="RLOC_TEST_KEY"):
        ModelProfile(provider="openai", model="m", api_key_env="RLOC_TEST_KEY").api_key()


# -- web chat UI: export / import -------------------------------------------------- #
@pytest.fixture(scope="module")
def items():
    import yaml

    with open(ROOT / "data/instructions/open.yaml") as f:
        return yaml.safe_load(f)["instructions"]


def test_export_holds_no_ground_truth(task, items):
    from rloc.llm.web import export_web

    for mode in ("per_instruction", "batch"):
        files, manifest = export_web(task, items, mode)
        text = "\n".join(files.values())
        for leak in ("truth", "expect", "0.682", "0.227", "tempts", "in_support"):
            assert leak not in text, (mode, leak)
        assert manifest["ids"] == [it["id"] for it in items]
    files, _ = export_web(task, items, "per_instruction")
    assert sorted(files) == sorted(f"{it['id']}.md" for it in items)
    halfway = files["halfway.md"]
    assert "Open the drawer halfway." in halfway and "## halfway" in halfway
    assert "Open the drawer just a crack." not in halfway  # one instruction per chat
    files, _ = export_web(task, items, "batch")
    assert list(files) == ["prompt.md"] and all(it["text"] in files["prompt.md"] for it in items)


def test_export_only_direct(task, items):
    from rloc.llm.web import export_web

    with pytest.raises(ValueError, match="direct"):
        export_web(task, items, template="l2r")


def test_manifest_detects_prompt_change(task, items):
    from rloc.llm.web import check_manifest, export_web

    _, manifest = export_web(task, items)
    assert check_manifest(task, items, manifest) is None
    changed = [dict(it, text=it["text"] + " Now.") if it["id"] == "open" else it for it in items]
    assert "changed" in check_manifest(task, changed, manifest)
    _, no_ranges = export_web(task, items, show_ranges=False)
    assert no_ranges["prompt_hash"] != manifest["prompt_hash"]


def test_split_replies():
    from rloc.llm.web import split_replies

    text = ("Intro text.\n## a\n```python\nf(1)\n```\n### `b`\nnote\n## Notes\n```python\n## a\nf(2)\n```\n"
            "## c\nx\n## c\ny\n## zzz\n")
    sections, twice, absent = split_replies(text, ["a", "b", "c", "d"])
    assert sections["a"].endswith("f(1)\n```")
    assert "## Notes" in sections["b"] and "f(2)" in sections["b"]  # a heading inside a code block is not a section
    assert twice == ["c"] and "c" not in sections
    assert absent == ["d"]


def test_import_matches_api_format(task, items):
    from rloc.llm.web import export_web, import_web

    _, manifest = export_web(task, items)
    r1 = block('set_joint_fraction_reward("drawer", 0.5)')
    r_crack = block('set_joint_fraction_reward("drawer", 0.1)')
    replies = {"round1.md": f"## halfway\n{r1}\n## crack\n{r_crack}",
               "round2.md": f"## halfway\n{r1}\n## halfway\n{r1}"}
    entries, problems = import_web(task, items, manifest, replies, "chat-model")
    by_id = {e["id"]: e for e in entries}
    assert set(by_id) == {"halfway", "crack"}  # instructions without any answer get no entry
    assert [s["status"] for s in by_id["halfway"]["samples"]] == ["ok", "invalid"]  # answered twice in round2
    assert by_id["crack"]["samples"][0]["status"] == "out_of_support"
    assert by_id["halfway"]["truth"] == {"fraction": 0.5}  # truth comes from the instruction file, not the export
    assert any("more than once" in p for p in problems) and any("no answer" in p for p in problems)
    api = translate(task, FakeClient([r1]), "Open the drawer halfway.", retry=False)
    web = by_id["halfway"]["samples"][0]
    assert set(web) == set(api) and web["reading"] == api["reading"]
    modal, share = modal_reading(by_id["halfway"]["samples"])
    assert modal.targets["drawer_opening"] == 0.5 and share == 0.5


def test_web_cli_round_trip(tmp_path, items):
    import json
    import subprocess
    import sys

    import yaml

    script = str(ROOT / "scripts/translate.py")
    d = tmp_path / "export"
    run = lambda *a: subprocess.run([sys.executable, script, *a], capture_output=True, text=True)  # noqa: E731
    r = run("--export-web", str(d), "--only", "halfway,crack")
    assert r.returncode == 0, r.stderr
    assert json.loads((d / "manifest.json").read_text())["ids"] == ["halfway", "crack"]
    (d / "replies" / "round1.md").write_text("## halfway\n" + block('set_joint_fraction_reward("drawer", 0.5)'))
    out = tmp_path / "web.json"
    assert run("--import-web", str(d), "--out", str(out)).returncode != 0  # --model is required
    r = run("--import-web", str(d), "--model", "chat model", "--out", str(out))
    assert r.returncode == 0, r.stderr
    saved = json.loads(out.read_text())
    assert saved["meta"]["source"] == "web" and saved["meta"]["retry"] is False
    assert [e["id"] for e in saved["entries"]] == ["halfway"]
    assert out.with_suffix(".csv").exists()
    # the instruction text changed since the export: refused unless --force
    changed = tmp_path / "open.yaml"
    changed.write_text(yaml.safe_dump({"instructions": [dict(it, text=it["text"] + " Please.") for it in items]}))
    r = run("--import-web", str(d), "--model", "m", "--out", str(out), "--instructions", str(changed))
    assert r.returncode != 0 and "changed" in r.stderr
    r = run("--import-web", str(d), "--model", "m", "--out", str(out), "--instructions", str(changed), "--force")
    assert r.returncode == 0, r.stderr
    assert json.loads(out.read_text())["meta"]["prompt_changed_since_export"]


# -- task A: push the block by an offset ----------------------------------------- #
@pytest.fixture(scope="module")
def push_cfg():
    return load_config(ROOT / "configs/panda_push.yaml")


@pytest.fixture(scope="module")
def push(push_cfg):
    return make_task("push", push_cfg)


@pytest.fixture(scope="module")
def push_items():
    import yaml

    with open(ROOT / "data/instructions/push.yaml") as f:
        return yaml.safe_load(f)["instructions"]


def test_push_ok_goal_only_and_l2r(push):
    c = push.check(block("set_block_target_offset(0, 15)"))
    assert c.status == "ok" and c.reading.weights == {"block_to_target": 5.0}
    assert push.offset_cm(c.reading) == (0.0, 15.0)
    c = push.check(block('set_block_target_offset(dx_cm=-10.6, dy_cm=10.6, weight=4)',
                         'set_l2_distance_reward("block", "palm", 3)'))
    assert c.status == "ok" and c.reading.weights == {"block_to_target": 4.0, "palm_to_block": 3.0}


@pytest.mark.parametrize("lines,needle", [
    (["set_block_target_offset(0, 3)"], "offset length 3.0 cm"),
    (["set_block_target_offset(40, 0)"], "offset length 40.0 cm"),
    (["set_block_target_offset(0, 15, weight=10)"], "target weight 10"),
    (["set_block_target_offset(0, 15)", 'set_l2_distance_reward("palm", "block", 1)'], "palm-block weight 1"),
    (['set_l2_distance_reward("palm", "block")'], "is required"),
])
def test_push_out_of_support(push, lines, needle):
    c = push.check(block(*lines))
    assert c.status == "out_of_support" and any(needle in e for e in c.errors), c.errors


@pytest.mark.parametrize("lines", [
    ['set_l2_distance_reward("palm", "target")'],
    ["set_block_target_offset(0, 15)", "set_block_target_offset(15, 0)"],
    ['set_block_target_offset("left", 15)'],
    ['set_joint_fraction_reward("drawer", 0.5)'],
])
def test_push_invalid(push, lines):
    assert push.check(block(*lines)).status == "invalid"


def test_push_support_matches_value_sampler(push_cfg, push):
    vc = push_cfg["value"]
    assert push.target_weight == tuple(vc["target_weight_range"])
    assert push.palm_weight == tuple(vc["palm_weight_range"])
    assert push.holdout_box == {k: tuple(v) for k, v in vc["holdout_box"].items()}
    assert push.distance == tuple(100 * d for d in push_cfg["env"]["goal_dist"])


def test_push_psi_matches_hand_written(push_cfg, push):
    from rloc.envs.panda_push import PandaPush, PandaPushConfig
    from rloc.eval.arm import make_push_psi

    env, reward = PandaPush(PandaPushConfig()), PandaPush.default_reward()
    xy = torch.tensor([[0.50, 0.00], [0.60, -0.10]])
    for name in ("goal_only", "l2r"):
        spec = push_cfg["reward"][name]
        reading = Reading({k: float(spec[k]) for k in ("block_to_target", "palm_to_block") if spec.get(k)},
                          {"block_to_target.dx": 10.0, "block_to_target.dy": -5.0})
        want = make_push_psi(env, reward, xy + torch.tensor([0.10, -0.05]), spec)
        assert torch.allclose(push.psi(reading, xy), want)
    assert torch.allclose(push.psi(push.oracle(10.0, -5.0), xy),
                          make_push_psi(env, reward, xy + torch.tensor([0.10, -0.05]), push_cfg["reward"]["goal_only"]))
    env.close()


def test_push_target_in_support(push):
    t = torch.tensor([[0.50, 0.00], [0.70, 0.20], [0.30, 0.00], [0.50, 0.35]])
    assert push.target_in_support(t).tolist() == [True, False, False, False]  # held-out box, too close, off the side


def test_offset_errors_separate_distance_and_direction():
    from rloc.llm.tasks import offset_errors

    e = offset_errors((15.0, 0.0), (0.0, 15.0))  # swapped axes
    assert e["direction"] == pytest.approx(90) and e["distance"] == pytest.approx(0)
    e = offset_errors((0.0, -15.0), (0.0, 15.0))  # wrong sign
    assert e["direction"] == pytest.approx(180) and e["target"] == pytest.approx(30)
    e = offset_errors((0.0, 20.0), (0.0, 15.0))
    assert e["direction"] == pytest.approx(0) and e["distance"] == pytest.approx(5)


def test_push_summary(push):
    replies = [block("set_block_target_offset(0, 15)"), block("set_block_target_offset(0, 15)"),
               block("set_block_target_offset(15, 0)"), "no code"]
    client = FakeClient(replies)
    samples = [translate(push, client, "left 15", "direct", retry=False) for _ in range(4)]
    s = summarize({"id": "left_15", "truth": {"dx": 0.0, "dy": 15.0}, "samples": samples}, push)
    assert s["truth_dy_cm"] == 15.0 and s["modal_dy_cm"] == 15.0 and s["agreement"] == 0.5
    assert s["mean_target_error_cm"] == pytest.approx(math.hypot(15, 15) / 3)
    assert s["mean_direction_error_deg"] == pytest.approx(30)
    assert s["invalid"] == 0.25 and s["palm_term_rate"] == 0.0


def test_push_export_holds_no_ground_truth(push, push_items):
    from rloc.llm.web import export_web

    files, manifest = export_web(push, push_items, "per_instruction")
    text = "\n".join(files.values())
    for leak in ("truth", "expect", "in_support", "15.24", "14.14", "reads it correctly", "no push answers"):
        assert leak not in text, leak
    assert manifest["ids"] == [it["id"] for it in push_items]
    assert "Push the block 15 cm to the left." in files["left_15.md"] and "+y is left" in files["left_15.md"]


def test_offset_episodes_fit_the_intended_target(push):
    from rloc.envs.panda_push import PandaPush, PandaPushConfig
    from rloc.eval.arm import sample_offset_episodes
    from rloc.eval.common import seeded

    env = PandaPush(PandaPushConfig())
    off = torch.tensor([-0.12, 0.0])
    x0 = sample_offset_episodes(env, off, 6, push.target_in_support, seeded(0), settle_steps=0)
    assert x0.shape[0] == 6 and push.target_in_support(x0[:, env.sl_box_pos][:, :2] + off).all()
    env.close()


# -- task C: put the block in the drawer ----------------------------------------- #
@pytest.fixture(scope="module")
def place_cfg():
    return load_config(ROOT / "configs/panda_drawer_place.yaml")


@pytest.fixture(scope="module")
def place(place_cfg):
    return make_task("place", place_cfg)


@pytest.fixture(scope="module")
def place_items():
    import yaml

    with open(ROOT / "data/instructions/place.yaml") as f:
        return yaml.safe_load(f)["instructions"]


def test_place_ok_goal_only_and_l2r(place):
    c = place.check(block('set_l2_distance_reward("block", "drawer_slot")'))
    assert c.status == "ok" and c.reading.weights == {"block_to_slot": 5.0}
    c = place.check(block('set_l2_distance_reward("drawer_slot", "block", weight=4)',
                          'set_l2_distance_reward("block", "palm", 6)'))
    assert c.status == "ok" and c.reading.weights == {"block_to_slot": 4.0, "palm_to_block": 6.0}


@pytest.mark.parametrize("lines, needle", [
    (['set_l2_distance_reward("block", "drawer_slot")', 'set_gripper_reward("closed")'], "set_gripper_reward"),
    (['set_l2_distance_reward("block", "drawer_slot")', 'set_joint_fraction_reward("drawer", 0.0)'],
     "set_joint_fraction_reward"),
    (['set_l2_distance_reward("block", "drawer_slot", 10)'], "block-drawer_slot weight 10"),
    (['set_l2_distance_reward("block", "drawer_slot")', 'set_l2_distance_reward("palm", "block", 1)'],
     "palm-block weight 1"),
    (['set_l2_distance_reward("palm", "block")'], "is required"),
    (['set_gripper_reward("open")'], "is required"),
])
def test_place_out_of_support(place, lines, needle):
    c = place.check(block(*lines))
    assert c.status == "out_of_support" and c.reading is not None
    assert any(needle in e for e in c.errors), c.errors


@pytest.mark.parametrize("lines", [
    ['set_l2_distance_reward("palm", "handle")'],
    ['set_l2_distance_reward("block", "handle")'],
    ['set_l2_distance_reward("block", "drawer_slot")', 'set_l2_distance_reward("drawer_slot", "block", 4)'],
    ['set_joint_fraction_reward("drawer_slot", 0.0)'],
    ['set_joint_fraction_reward("drawer", 1.5)'],
    ['set_gripper_reward("half")'],
    ['set_block_target_offset(0, 15)'],
])
def test_place_invalid(place, lines):
    c = place.check(block(*lines))
    assert c.status == "invalid" and c.reading is None and c.errors


def test_place_drawer_is_the_joint_not_the_slot(place):
    from rloc.llm.tasks import DRAWER_NAME_ERROR

    c = place.check(block('set_l2_distance_reward("block", "drawer")'))
    assert c.status == "invalid" and DRAWER_NAME_ERROR in c.errors[0]


def test_place_support_matches_value_sampler(place_cfg, place):
    vc = place_cfg["value"]
    assert place.slot_weight == tuple(vc["slot_weight_range"])
    assert place.palm_weight == tuple(vc["palm_weight_range"])
    # the value's psi sampler leaves exactly these terms to the LLM
    assert set(place.fixed) == set(place_cfg["reward"]["goal_only"]) - {"block_to_slot"}


def test_place_psi_matches_hand_written(place_cfg, place):
    from rloc.envs.panda_drawer_place import PandaDrawerPlace
    from rloc.eval.place import place_controller_psi

    reward = PandaDrawerPlace.default_reward()
    assert torch.equal(place.psi(place.oracle(), 3), place_controller_psi(place_cfg, reward, "goal only", 3))
    assert torch.equal(place.psi(place.l2r(), 3), place_controller_psi(place_cfg, reward, "V + L2R", 3))
    c = place.check(block('set_l2_distance_reward("block", "drawer_slot", 5)', 'set_l2_distance_reward("palm", "block", 5)'))
    assert torch.equal(place.psi(c.reading, 2), place_controller_psi(place_cfg, reward, "L2R", 2))


def test_place_prompt_allows_the_distance_function_twice(place, task):
    assert "each term at most once" in prompts.coder_system(place)
    assert "each one at most once" in prompts.coder_system(task)  # tasks A and B keep their prompt


def test_place_instructions_are_labelled(place_items):
    from rloc.llm.tasks import place_supported

    ids = [it["id"] for it in place_items]
    assert len(ids) == len(set(ids))
    for it in place_items:
        t = it["truth"]
        assert t["task"] in ("place", "other") and set(t.get("needs") or []) <= {"location", "height", "close"}
        assert it["expect"] == ("in_support" if place_supported(t) else it["expect"])
        assert place_supported(t) or it["expect"] in ("out_of_support", "not_expressible")
    assert sum(place_supported(it["truth"]) for it in place_items) >= 8


def test_place_summary(place):
    replies = [block('set_l2_distance_reward("block", "drawer_slot")'),
               block('set_l2_distance_reward("block", "drawer_slot")', 'set_gripper_reward("closed")'),
               block('set_l2_distance_reward("block", "drawer")'), "I cannot do that."]
    client = FakeClient(replies)
    samples = [translate(place, client, "x", "direct", retry=False) for _ in range(4)]
    s = summarize({"id": "back", "truth": {"task": "place", "needs": ["location"]}, "samples": samples}, place)
    assert not s["supported"] and s["truth_needs"] == "location"
    assert s["false_acceptance"] == 0.25 and s["ok"] == 0.25
    assert s["gripper_term_rate"] == 0.5 and s["drawer_name_confusion"] == 0.25
    assert s["modal_slot_weight"] == 5.0 and s["modal_palm_weight"] == 0.0
    s = summarize({"id": "put", "truth": {"task": "place"}, "samples": samples}, place)
    assert s["supported"] and s["false_acceptance"] is None


def test_place_export_holds_no_ground_truth(place, place_items):
    from rloc.llm.web import export_web

    files, manifest = export_web(place, place_items, "per_instruction")
    text = "\n".join(files.values())
    for leak in ("truth", "expect", "in_support", "not_expressible", "needs", "stages:", "supported"):
        assert leak not in text, leak
    assert manifest["ids"] == [it["id"] for it in place_items]
    assert '"drawer_slot"' in files["put.md"] and "Put the block in the drawer." in files["put.md"]
