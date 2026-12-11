"""Reward translator: parsing, validation against the value's support, psi, prompts (no API calls)."""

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
