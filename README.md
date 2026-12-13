# Language to Rewards with a Learned Value Function

[![CI](https://github.com/scxue001/l2r-value-mpc/actions/workflows/ci.yml/badge.svg)](https://github.com/scxue001/l2r-value-mpc/actions/workflows/ci.yml)

ROB-GY 6323 project: short-horizon MPC for multi-stage manipulation.

Second preliminary report: [IEEE PDF](docs/second-preliminary-report.pdf) · [LaTeX source](docs/second-preliminary-report.tex).
Task C write-up (draft for the final report, with the equal-compute comparison): [IEEE PDF](docs/task-c-report.pdf) · [LaTeX source](docs/task-c-report.tex).

* The current experiments use hand-written parameters ψ of an L2R-style reward. The planned language interface will generate ψ from an instruction.
* A sampling MPC optimises that reward.
* A learned terminal value V_θ(x; ψ) lets the MPC solve multi-stage tasks with a short horizon.

This repository contains the toy problem (key and door), task A on a simulated Franka Panda (push a block to a target), task C (put a block in a drawer, with controllers, demonstrations, value training, held-out comparison at equal compute, failure diagnostics and starts from task B's end states), and the shared code for the remaining arm tasks.

## What has been done

* **Reward API** in the style of Language to Rewards. A reward is a list of named residual terms (`PositionTarget`, `Distance`, `ControlEffort`). The flat vector ψ = [weight, params] per term is both what the LLM will write and what V_θ is conditioned on.
* **Batched sampling MPC.** It solves many independent problems at once, with an optional terminal cost. It supports spline knots and two update rules: the MPPI weighted average, and best-sample (MJPC Predictive Sampling, the planner L2R uses). The same function is the real-time controller and the value-iteration target solver.
* **Key-door toy environment**, batched in PyTorch, with an **exact grid value** used as ground truth and as an "oracle" terminal cost.
* **Fitted value iteration** (eq. 2 of the proposal). Targets come from a short sampling MPC with the previous value as terminal cost. Training follows Jordana et al.: V = ½‖r_θ‖², tanh layers, and an anchor term at the goal. Two additions make it work here: on-policy states and a replay buffer (see below).
* **Goal-conditioned value.** One network V_θ(x; ψ) is trained on random goals and goal weights, then tested on unseen goals and on a region of goals it never saw during training.
* **Controller comparison and horizon sweep.** The proposal's controllers are compared at horizons 1–60 with the same samples per step:
  * reward only;
  * reward + hand-written shaping, in two forms;
  * reward + learned value;
  * reward + exact value.
* **Evaluation:** closed-loop success, stages completed, steps, cost and time per step, plus value error against the exact solution.
* **L2R reward on the toy, with and without the value.** The reward an L2R template writes (goal + "point close to the switch") never solves the toy, at any horizon up to 60 or any weight. With a value trained for that reward, it succeeds in 93% of section 4's episodes at H = 5 (84–100% over three training seeds, 1.0 ms per step). That is more than the same value with the goal-only reward (65%), and about the same as the goal-only value of section 3 (92%). See [section 5](#5-the-l2r-reward-with-and-without-the-learned-value).
* **Franka Panda task A** (push a block to a target) in MuJoCo, batched through `mujoco.rollout` behind the same environment interface. Reward terms follow the L2R manipulation API. The same controllers and value iteration are used, with a planner model and a separate "real" model. Without a value, the controllers need 0.8–1.6 s plans (5–7.5× slower than real time) for 90% success. With the learned value, the goal-only reward succeeds in 75% of episodes at a 0.2 s plan that runs in real time (12% without it), and in 100% at 0.4 s (16 episodes, targets from the training distribution). On 64 episodes with targets in a region no value saw in training, the value significantly improves the goal-only reward at H = 3, 5 and 10 for all three training seeds. With two of the three seeds, V + goal only is also significantly above hand-written push-point shaping at H = 5 and 10. For the third (seed 1), the difference from push-point is not significant at any horizon; its training diagnostics differed from the other seeds' from round 10 on. Getting there took long-horizon demonstrations to seed value iteration (the short-horizon controller never pushes the block, so plain value iteration never sees pushing) and a pessimistic value ensemble (otherwise the planner steers into states where V is wrongly low). See [Task A](#task-a-push-a-block-to-a-target) and [its three training seeds](#three-training-seeds-of-the-value-task-a).
* **Franka Panda task C** (put a block in a drawer: grasp, lift, carry, release). Without a value, no horizon works. The goal-only reward never touches the block, and L2R grasps it but places at most 4 of 32 held-out blocks at any horizon up to 139 ms per step. The instructor asked whether short-horizon MPC with the learned value beats long-horizon MPC without it at the same compute time. It does: at H = 5 (22–28 ms per step), V + L2R places 18 of 32 (+14/−0 against L2R at H = 10, which takes about twice the time, p < 0.001). With fewer samples, so that L2R and staged shaping at H = 10, 20 and 40 simulate as many planner steps as V + L2R at H = 5, they place 0–4 of 32. A test fixed in advance on 128 new episodes (seed 501) confirms it: V + L2R at H = 5 places 61 of 128, against 39 for the best hand-written staged reward inside the control period (p = 0.005) and 7 for L2R at H = 10. That took retraining the value with hand-orientation features and rollouts started from every phase, and a selection rule fixed in advance. Two more training seeds of the value do not repeat the gain over staged shaping at H = 5 (38 and 53 of 128 against 39; p = 1.0 and 0.08), but still beat L2R at H = 10 (p < 0.001); at H = 10, slower than the control period, both place 85 of 128. Task C also starts from task B's end states, after the hand lets go of the handle and returns home over the cabinet. There V + L2R still places 11–15 of 32 blocks, against at most 2 without the value. Over all controllers it places slightly fewer than from task C's own starts, and about half of that difference comes from task B leaving the drawer less open. See [Task C](#task-c-put-the-block-in-the-drawer).
* **LLM reward translator for task B.** An instruction becomes L2R-style calls (`direct` or a two-stage `l2r` prompt). The calls are parsed without executing anything and checked against the ψ ranges the value was trained on. Only rewards inside them are run, with the trained value unchanged, against the hand-written reward for the same instruction. Rewards sampled from Sonnet and Haiku (as Claude Code subagents, no API) were run in closed loop. When the LLM adds the palm-to-handle term, as L2R does, its reward needs no value: it is on target in 125 of 144 paired episodes at H = 3, where the goal-only reward reaches none, and adding the value lowers that to 57. When it writes only the drawer term, the value is what makes it work. For task A (push the block by an offset the LLM writes as dx, dy), the LLM got every sign and axis right, but its rewards need the value: without it they are on target in at most 8 of 160 episodes at H = 3 and 5, with it in 43–111. For task C (put the block in the drawer), with the trained ranges in the prompt every reply was usable, and the value lifts the LLM's rewards from 1–4% to 34–46% placed at H = 5 (+30 to +44 points on the two seeds), though whether they match `V + goal only` is unresolved; but the same prompts also turned "then close the drawer" and "at the back" into ordinary placements, almost always without a word. See [Rewards written by an LLM](#rewards-written-by-an-llm), [task A's](#rewards-written-by-an-llm-task-a) and [task C's](#rewards-written-by-an-llm-task-c).
* **Tests:** 173 unit tests covering the reward API, the LLM reward translator (parsing, validation, ψ, prompts, model profiles, web export and import, with canned replies), the toy's L2R reward, MPC, both environments, shaping, exact value, value iteration, value ensembles, demonstrations, arm episodes, task-C selection/diagnostics/rollout continuation/transfer/value features/staged shaping/starts from task B, resuming value iteration, cluster helpers and headless imports. They run on every pull request (see [Continuous integration](#continuous-integration)).

## Toy problem

| Item | Definition |
|---|---|
| Room | [-1, 1]² |
| Wall | x = 0, with a door gap \|y\| < 0.15 that stays closed until the point has touched the switch at (-0.6, 0.75) |
| State | (pₓ, p_y, k), with k = 1 once the switch has been pressed |
| Dynamics | single integrator, \|u\|∞ ≤ 1, dt = 0.1 s |
| Reward | goal distance (weight 1) + control effort (weight 0.01); **no term mentions the switch** |
| Evaluation | 50 episodes from random starts left of the wall, at most 150 steps (15 s) |
| Sampler | every controller uses 256 samples and 1 iteration per control step, σ = 1, best-sample update |

Timings are from an Apple M4 CPU with one episode at a time.

### 1. Without a value function the task needs a long horizon

The exact value (left: door closed, right: door open). With the door closed, the cost-to-go correctly falls towards the switch, and it jumps sharply across the wall.

![exact value](results/keydoor_dp/value_exact.png)

Even an exact optimiser needs a horizon of 30 steps (3 s) when there is no terminal value. This is an exact H-step lookahead on the grid:

| horizon H | 5 | 10 | 15 | 20 | 25 | 30 | 40 | 60 |
|---|---|---|---|---|---|---|---|---|
| success | 0.00 | 0.00 | 0.12 | 0.26 | 0.48 | **1.00** | 1.00 | 1.00 |

Sampling MPC is worse still. Random samples rarely find the small switch, so long horizons barely help. The table uses random starts and random goals.

| controller | success | ms / step |
|---|---|---|
| H = 5, no terminal value | 0.00 | 0.8 |
| H = 10, no terminal value | 0.00 | 1.2 |
| H = 40 (8 knots), no terminal value | 0.04 | 4.3 |
| H = 60 (12 knots), no terminal value | 0.20 | 6.4 |
| H = 3, exact value | **1.00** | 0.6 |
| H = 5, exact value | 1.00 | 0.8 |
| H = 10, exact value | 0.72 | 1.4 |

Even with 2048 samples × 3 iterations per step (24× the compute), H = 60 only reaches 42%.

![baseline paths](results/keydoor_baselines/paths.png)

### 2. Learned value for one goal: matches the exact value in closed loop

Training settings:
* 40 rounds of value iteration with 4096 states per round.
* Targets from a 5-step sampling MPC (256 samples, 3 iterations).
* MLP with 3 × 64 tanh layers and output V = ½‖r‖², r ∈ ℝ³².
* Training takes about 2 minutes on CPU.

The goal is fixed to (0.8, 0).

**Value error** on 4000 held-out states (mean exact value 0.80):

| | all states | door closed (k = 0) | door open (k = 1) |
|---|---|---|---|
| mean absolute error | 0.083 | 0.133 | 0.030 |

**Closed loop**, 50 random starts:

| horizon | terminal value | success | steps to goal | episode cost | ms / step |
|---|---|---|---|---|---|
| 3 | none | 0.00 | – | 10.01 | 0.5 |
| 3 | **learned** | **1.00** | 23.8 | 2.27 | 0.8 |
| 3 | exact | 1.00 | 23.4 | 2.22 | 0.6 |
| 5 | none | 0.00 | – | 10.06 | 0.8 |
| 5 | **learned** | **1.00** | 29.3 | 2.87 | 1.2 |
| 5 | exact | 1.00 | 30.7 | 3.08 | 1.1 |
| 10 | none | 0.00 | – | 10.16 | 1.4 |
| 10 | **learned** | **1.00** | 39.9 | 3.53 | 2.2 |
| 10 | exact | 0.86 | 64.4 | 6.11 | 2.3 |

A 3-step MPC with the learned value solves the task. It needs about 0.8 ms per step, while a 60-step MPC without it fails 80% of the time at 6.4 ms per step.

The learned value is smoother than the grid value, which makes the 10-step sampling problem easier. That is why it beats the exact value at H = 10.

| learned value | absolute error |
|---|---|
| ![learned value](results/keydoor_value/value_learned.png) | ![value error](results/keydoor_value/value_error.png) |

![closed-loop paths](results/keydoor_value/paths_main_goal.png)

![learning curve](results/keydoor_value/learning_curve.png)

### 3. One value for every goal (conditioned on ψ)

ψ = (goal weight, goal position, effort weight) is sampled anew for every training state:
* goal position uniform in x ∈ [0.4, 0.9], y ∈ [-0.8, 0.8];
* goal weight uniform in [0.5, 2.0];
* effort weight fixed at 0.01.

A **held-out box** of goals, x ∈ [0.55, 0.75] × y ∈ [0.2, 0.5], is never used in training.

Training uses the same algorithm with:
* 100 rounds of 8192 states;
* a 3 × 128 tanh MLP;
* an 80k replay buffer.

It takes about 14 minutes on CPU.

There are two test sets of 10 goals each, with random goal weights; the exact value is solved separately for each goal:
* **unseen goals:** new goals from the training distribution;
* **held-out region:** goals inside the box.

Each test set has 50 episodes from random starts.

**Value error** on 4000 states, averaged over the 10 goals:

| test set | mean exact value | all states | door closed | door open |
|---|---|---|---|---|
| unseen goals | 0.98 | 0.097 | 0.143 | 0.049 |
| held-out region | 0.81 | 0.098 | 0.135 | 0.060 |

**Closed loop:**

| test set | horizon | none | **learned** | exact | learned: ms / step |
|---|---|---|---|---|---|
| unseen goals | 3 | 0.00 | **0.80** | 1.00 | 0.8 |
| unseen goals | 5 | 0.00 | **0.92** | 1.00 | 1.0 |
| unseen goals | 10 | 0.00 | **0.74** | 0.76 | 1.5 |
| held-out region | 3 | 0.00 | **1.00** | 1.00 | 0.6 |
| held-out region | 5 | 0.00 | **1.00** | 1.00 | 0.9 |
| held-out region | 10 | 0.00 | **0.96** | 0.94 | 1.6 |

* **The network generalises to goals it never saw.** On the held-out region it matches the exact value, and the value error there is no higher than on in-distribution goals.
* **Hard cases.** The remaining failures on unseen goals are mostly goals with a low goal weight (0.5–0.8), whose values are about half as large, so the same absolute error matters more. Goals close to the wall also fail more often.
* **Capacity choice.** A 3 × 64 network trained for 60 rounds reached a lower average value error (0.082) but worse closed-loop success: 70% / 70% / 58% on unseen goals and 86% / 86% / 82% on the held-out region. As in the single-goal case, the average value error is a weak predictor of closed-loop success.

Learned against exact value for four of the test goals:

![value comparison](results/keydoor_value_goals/value_comparison.png)

| unseen goals | held-out region |
|---|---|
| ![paths unseen](results/keydoor_value_goals/paths_unseen_goals.png) | ![paths held out](results/keydoor_value_goals/paths_held_out_region.png) |

### 4. Controller comparison and horizon sweep

This is the comparison from the proposal on the toy problem. Every controller uses 256 samples and 1 iteration per control step.

| controller | planner cost |
|---|---|
| reward only | task reward alone (the L2R baseline) |
| static shaping | + w · ‖p − switch‖². This could be written as an L2R `Distance` term. |
| staged shaping | + w · (1 − k) · ‖p − switch‖², switched off once the switch is pressed. It needs the task stage, which a fixed L2R reward cannot express; this is what an engineer would hand-write. |
| learned V | + goal-conditioned learned terminal value (section 3) |
| exact V | + exact grid value (upper bound) |

The long-horizon reference is "reward only" at large H.

**Setup:**
* Horizons above 10 use one spline knot every 5 steps.
* Shaping weights were tuned at H = 10 over {0.1, 0.3, 1, 3, 10, 30} on 10 validation goals, separate from the test goals.
* Tests use the 10 "unseen goals" from section 3 with 50 episodes per controller and horizon.
* Shaping only enters the planner. Reported costs are the task cost alone.

**Success rate** (time per control step in brackets):

| H | reward only | static shaping (w = 0.1) | staged shaping (w = 10) | **learned V** | exact V |
|---|---|---|---|---|---|
| 1 | 0.00 | 0.00 | 0.60 | **0.72** (0.4 ms) | 1.00 |
| 2 | 0.00 | 0.00 | 0.70 | **0.80** (0.6 ms) | 1.00 |
| 3 | 0.00 | 0.00 | 0.70 | **0.80** (0.7 ms) | 1.00 |
| 5 | 0.00 | 0.00 | 0.70 | **0.92** (0.9 ms) | 1.00 |
| 10 | 0.00 | 0.00 | 0.70 | **0.74** (1.4 ms) | 0.76 |
| 15 | 0.00 | 0.00 | 0.80 | 0.16 | 0.14 |
| 20 | 0.00 | 0.00 | **1.00** (2.6 ms) | 0.18 | 0.14 |
| 30 | 0.02 | 0.02 | 0.98 | 0.38 | 0.28 |
| 40 | 0.02 | 0.02 | 0.94 | 0.44 | 0.40 |
| 60 | 0.20 (6.3 ms) | 0.12 | 0.90 | 0.46 | 0.44 |

The shortest horizon reaching at least 90% success:

| controller | shortest H |
|---|---|
| reward only | none |
| static shaping | none |
| staged shaping | 20 |
| **learned V** | **5** |
| exact V | 1 |

![horizon sweep](results/keydoor_compare/horizon_sweep.png)

![paths at H = 5](results/keydoor_compare/paths.png)

What the comparison shows:

* **The learned value lets the shortest horizons work.** At H ≤ 10 it beats every other controller that doesn't have the exact value. H = 5 with the learned value (92%, 0.9 ms per step) is about as reliable as staged shaping at H = 20–60 (90–100%), at roughly a third of the compute or less.
* **Static shaping, the kind of term the L2R API can express, never helps.** With a small weight nothing changes. With w ≥ 10 the point reaches the switch in 90–100% of tuning episodes but then stays there, because the term keeps pulling it back, so it never reaches the goal.
* **Staged shaping is a strong baseline when someone writes the stage logic by hand.** It wins at long horizons (100% at H = 20). It is also very sensitive to its weight: 0% for w ≤ 1, 77% at w = 3, 93% at w = 10. The learned value needs neither stage logic nor a weight to tune.
* **Value-based controllers degrade at long horizons, even with the exact value.** Two causes, both on the sampling side:
  * Longer plans are harder to optimise with the same 256 samples. With per-step controls (separate 30-episode check), the exact value gives 100% at H ≤ 5, 77% at H = 10, 43% at H = 15 and 33% at H = 30.
  * The coarse spline knots used above H = 10 make it worse: with 2–5 knots at H = 10, the exact value falls to 7–23%.

  The value function therefore pays off most when paired with a very short horizon, which is also the cheapest setting.
* **Time per step grows linearly with H** for every controller. The value adds about 0.1–0.2 ms per step. The single 8 ms spike at H = 30 in the plot is timing noise from one 30-step measurement.

### 5. The L2R reward, with and without the learned value

Tasks A–C compare "L2R" (the reward an L2R template writes, with a palm term on the object) against "V + L2R". This is the same pair on the toy.

**Reward.** The L2R template for "press the switch, then go to the goal" adds `set_l2_distance_reward(point, switch)` to the goal term. L2R gives every term the same default weight, so ψ_L2R uses switch weight = goal weight (ratio 1); a sweep covers ratios 0.1–3. The term is always on, since a fixed L2R reward has no stages. It is the "static shaping" term of section 4, now a term of ψ so that V can be conditioned on it.

**Costs stop inside the goal ball** for every controller here (`UntilGoalReward`), as episodes and the exact value already do. Otherwise the switch term keeps costing at the goal, the cost-to-go is unbounded, and its minimum is a point between goal and switch rather than the goal. With the goal-only reward this changes almost nothing.

**Value.** One network V_θ(x; ψ) per seed (`scripts/train_value_l2r.py`), trained with the recipe of section 3 (100 rounds, 3 × 128, on-policy states, 80k replay buffer). ψ carries the switch weight: 0 for 25% of states (so the same network serves "V + goal only") and log-uniform in [0.1, 3] × goal weight otherwise. Three seeds (0, 1, 2), about 30 minutes each with three running side by side on an M4.

**Setup** (`scripts/compare_l2r.py --episodes 50`), the same as in section 4:
* the 10 unseen test goals of section 3 and the same 50 episodes (5 random starts per goal), with the same starts and planner noise seed. The goal-only row reproduces section 4's "reward only" row exactly, so stopping costs at the goal changes nothing there;
* 256 samples and 1 iteration per step for every controller, with knots above H = 10 as in section 4;
* episodes report the task (goal-only) cost.

**Success rate** at ratio 1. V columns give the mean over seeds, with seeds 0 / 1 / 2 in brackets; ms per step is in square brackets. The last two columns are copied from section 4 (same episodes): the goal-only value of section 3 and hand-written staged shaping.

| H | goal only | L2R | V + goal only | **V + L2R** | exact V + L2R | section 4: learned V | section 4: staged shaping |
|---|---|---|---|---|---|---|---|
| 1 | 0.00 | 0.00 | 0.42 (0.22 / 0.54 / 0.50) | 0.30 (0.32 / 0.46 / 0.12) | 1.00 | 0.72 | 0.60 |
| 2 | 0.00 | 0.00 | 0.58 (0.38 / 0.68 / 0.68) | 0.81 (0.78 / 1.00 / 0.66) | 1.00 | 0.80 | 0.70 |
| 3 | 0.00 | 0.00 | 0.63 (0.50 / 0.68 / 0.72) | 0.80 (0.66 / 1.00 / 0.74) | 1.00 | 0.80 | 0.70 |
| 5 | 0.00 [0.8] | 0.00 [0.8] | 0.65 (0.50 / 0.72 / 0.72) [1.0] | **0.93** (0.94 / 1.00 / 0.84) [1.0] | 1.00 [0.9] | 0.92 | 0.70 |
| 10 | 0.00 | 0.00 | 0.58 (0.38 / 0.64 / 0.72) | **0.95** (0.96 / 1.00 / 0.90) [1.7] | 1.00 | 0.74 | 0.70 |
| 15 | 0.00 | 0.00 | 0.11 | 0.01 | 0.00 | 0.16 | 0.80 |
| 20 | 0.00 | 0.00 | 0.14 | 0.00 | 0.00 | 0.18 | 1.00 |
| 30 | 0.02 | 0.00 | 0.26 | 0.00 | 0.00 | 0.38 | 0.98 |
| 40 | 0.02 | 0.00 | 0.36 | 0.01 | 0.00 | 0.44 | 0.94 |
| 60 | 0.20 [7.9] | 0.00 [7.9] | 0.41 | 0.00 | 0.00 [8.2] | 0.46 | 0.90 |

Paired on the same 50 episodes (exact McNemar test):
* V + L2R at H = 5 beats L2R at every horizon from 1 to 60, for every seed (+47/−0, +50/−0, +42/−0; p < 10⁻¹²).
* It beats V + goal only at H = 5 with the same network for seeds 0 and 1 (+24/−2, p < 10⁻⁴; +14/−0, p < 10⁻³). Seed 2 is not significant (+7/−1, p = 0.07).
* The exact value still does better (100% against 84–100%).

**Ratio sweep**, success on the same 50 episodes (V: mean over the three seeds):

| controller | H | 0.1 | 0.3 | 1 | 3 |
|---|---|---|---|---|---|
| L2R | 3 / 5 / 10 / 20 / 40 | 0.00 | 0.00 | 0.00 | 0.00 |
| V + L2R | 3 | 0.73 | 0.84 | 0.80 | 0.26 |
| V + L2R | 5 | 0.70 | 0.83 | **0.93** | 0.38 |
| V + L2R | 10 | 0.67 | 0.77 | **0.95** | 0.61 |
| V + L2R | 20 | 0.21 | 0.29 | 0.00 | 0.00 |
| V + L2R | 40 | 0.46 | 0.35 | 0.01 | 0.00 |
| exact V + L2R | 3 / 5 | 1.00 | 1.00 | 1.00 | 1.00 |
| exact V + L2R | 10 | 0.84 | 1.00 | 1.00 | 0.98 |
| exact V + L2R | 20 / 40 | 0.14 / 0.48 | 0.20 / 0.38 | 0.00 | 0.00 |

**Larger check, 100 episodes** (10 starts per goal, `scripts/compare_l2r.py`, `results/keydoor_l2r/`). The conclusions are the same with numbers a few points lower: V + L2R reaches 0.88 at H = 5 (0.90 / 1.00 / 0.75) and 0.89 at H = 10, V + goal only 0.58 and 0.56, and L2R 0.00–0.02 at every horizon and ratio. V + L2R beats V + goal only at H = 5 for every seed (+43/−2, +39/−0, +12/−1; p ≤ 0.004).

![L2R horizon sweep](results/keydoor_l2r_ep50/horizon_sweep.png)

![L2R ratio sweep](results/keydoor_l2r_ep50/ratio_sweep.png)

![paths at H = 5](results/keydoor_l2r_ep50/paths_H5.png)

What it shows:

* **L2R alone never solves the toy:** 0% at every horizon from 1 to 60 and every ratio, even though costs stop at the goal. The goal and switch terms together have their minimum between the two. With the door closed that point is at the wall, so the planner parks there. At ratio ≤ 1 it almost never presses the switch. At ratio 3 and H = 20–40, 14–34% of episodes press it and then stay near it. Unlike task A, the palm-style term here points away from the goal once it has done its job.
* **With the learned value, the same reward works at H = 2–10:** 93% at H = 5 (1.0 ms per step) against 0% for L2R at H = 60 (7.9 ms). V supplies what the fixed reward cannot: after the switch, going to the goal is cheaper than staying near the switch. On the same episodes this matches section 4's goal-only value at H = 5 (92%) and beats it at H = 10 (95% against 74%). It is also about as reliable as staged shaping at H = 20–60 (90–100%), with no stage logic.
* **The L2R term helps the learned value.** With the same network, V + L2R beats V + goal only at H = 2–10 (93% against 65% at H = 5). At H = 2–10 nearly every V + goal only failure ends without pressing the switch (switch rate within 2 points of success rate). V + L2R presses it in 84–100% of episodes at H = 5. The term pulls the short plans out of the region in front of the closed door, where V is least accurate. V + L2R is best at ratio 1, L2R's own default. At ratio 3 it falls to 26–61%: the term dominates and the learned V is not accurate enough to overrule it, while the exact V still gives 98–100%.
* **V + goal only here is weaker than the goal-only value of section 3** (65% against 92% at H = 5 on the same episodes). Its value error at switch weight 0 is 0.12–0.20 of the mean exact value on the check goals, against 0.10 there. The likely reason: the same network size and number of rounds also have to cover switch weights up to 3 × the goal weight, whose values are about 2.5 times larger already at ratio 1.
* **Long horizons fail with the L2R term, even with the exact value** (0–1% at H ≥ 15, ratio ≥ 1). Over a 15–60-step plan the running cost of the switch term outweighs the terminal value. With 256 samples the best plan found is to wait at the wall between goal and switch; episodes end there, at y ≈ 0.3–0.5. Smaller ratios fail less (exact V: 38–48% at H = 40 for ratio 0.1–0.3). With L2R, a short horizon is not only cheaper; it is required.
* **The seeds differ by up to 16 points** at H = 5 (84–100%). Seed 1 reaches 100% at H = 2–10; seed 2 gives 66–90%.

### 6. What it took to make value iteration work

The plain algorithm, with states sampled uniformly, fails. After 30 rounds it reaches 4% success, and the closed-door error stays at 0.40.

**The cause.** The true value jumps across the thin wall. The only states that carry the "waiting at the closed door is expensive" signal lie in a narrow strip in front of the door, and uniform sampling almost never draws them. The network smooths the jump away, every other state bootstraps from the too-low value at the door, and the error locks in.

Capacity is not the problem: the same network fitted directly to the exact value reaches 0.10 error in 500 steps. Training longer per round also doesn't help (0.42).

Variants compared with the closed-door value error and success at H = 3 / 5 / 10 (24 episodes):

| variant | closed-door error | success |
|---|---|---|
| uniform states (plain algorithm) | 0.40 | 0.04 / 0.04 / 0.04 |
| + 4× gradient steps per round | 0.42 | 0.04 / 0.04 / 0.04 |
| + 50% states from closed-loop MPC runs with V_k | 0.09 | 0.38 / 0.50 / 0.42 |
| ... and 80 rounds | 0.11 | oscillates between 0.4 and 1.0 |
| ... with 75% on-policy states | 0.15 | 1.00 → 0.08 by round 80 |
| **+ replay buffer of on-policy states (40k)** | 0.12 | **1.00** from round 10 to 70; 0.88–0.96 at round 80 |

Two ingredients do the work:

1. **On-policy states.** Jordana et al. also add states from MPC runs. Half of each round's states come from closed-loop runs of the current controller, which pile up exactly where V_k is still wrong: in front of the door.
2. **A replay buffer** of those states, with targets recomputed each round. Without it, training oscillates: once the controller succeeds, the rollouts stop visiting the door, V forgets that region, and the controller fails again.

### 7. Other findings

* **With a good value, shorter horizons work better for sampling MPC.** Using the exact value, H = 3–5 gives 100% while H = 10 gives 72–86%. Longer sampling problems are harder to solve with the same number of samples. Value-iteration targets therefore use T = 5.
* **The best-sample update was as good as or better than the MPPI weighted average in every setting tried.** The average cancels out multimodal plans ("wait at the door" versus "detour"). Both are available via `MPPIConfig.update`.
* **The exact grid value treats the goal ball (r = 0.05) as absorbing.** On a grid the point can never sit exactly on the goal, so the undiscounted value would otherwise grow without bound. Interpolation never crosses the wall.

## Task A: push a block to a target

The first arm task from the proposal: a Franka Panda with a closed gripper pushes a block across a table to a target in the plane.

| Item | Definition |
|---|---|
| Robot | Franka Panda from MuJoCo Menagerie (`assets/franka_emika_panda/`, unmodified), gripper closed |
| Scene | `assets/panda_push.xml`: table top at z = 0.42 m, 8 cm block of 0.4 kg (adapted from the HW4 push scene) |
| Control | u = joint-target velocity, \|u\|∞ ≤ 1 rad/s, every 0.04 s. The position-servo target q_ref is part of the state, so u = 0 holds the arm. |
| Models | The MPC plans on a 5 ms model without link0–5 or floor collisions. Episodes run on a 2 ms "real" model with every collision. |
| Episodes | block starts in x ∈ [0.45, 0.65], y ∈ [−0.15, 0.15]; target 10–25 cm away, inside x ∈ [0.40, 0.75], y ∈ [−0.30, 0.30]; at most 250 steps (10 s) |
| Success | HW4 specifies a 0.5 s hold within 2 cm of the target in xy with tilt below 10°. The reported runs use 12 consecutive 40 ms steps (0.48 s) because the evaluator rounds 12.5 steps to 12. |
| Sampler | every controller uses 256 samples and 1 iteration per control step, σ = 0.5 rad/s, best-sample update |

**Reward.** The terms follow the L2R manipulation API: the original paper gives the LLM `set_l2_distance_reward(A, B)` with L2 norms and a default weight of 5. The public L2R code only covers the quadruped, so the arm terms are rebuilt from the paper.

| term | type | L2R call |
|---|---|---|
| `block_to_target` | `PositionTarget("block")` | `set_l2_distance_reward("block", target)` |
| `palm_to_block` | `Distance("palm", "block")` | `set_l2_distance_reward("palm", "block")` |
| `upright`, `table_contact` | `Penalty` (block tilt, arm touching the table) | fixed regularisers, weight 5 |
| `effort` | `ControlEffort` | fixed, weight 0.01 |

Two hand-written ψ are evaluated, in the format the LLM translator will write:

* **goal only:** `block_to_target` = 5, `palm_to_block` = 0. This is the minimal reward for "move the block to the target".
* **L2R:** `block_to_target` = 5, `palm_to_block` = 5. The L2R motion template always starts with "the palm should move close to {object}", so this is what the L2R baseline writes.

### Controller comparison and horizon sweep

| controller | planner cost |
|---|---|
| goal only | ψ_goal |
| L2R | ψ_L2R |
| push-point | ψ_goal + 5 · ‖palm − push point‖. The push point is on the block's face opposite the target (HW4). It is hand-written geometry, the arm counterpart of staged shaping in the toy. |
| V + goal only | ψ_goal + learned V_θ(x; ψ_goal) (ours) |
| V + L2R | ψ_L2R + V_θ(x; ψ_L2R) |

**Setup:**
* 16 episodes per controller and horizon, with targets drawn from the training distribution but outside the held-out box (x ∈ [0.60, 0.75], y ∈ [0.15, 0.30]) that the value never sees.
* Horizons above 5 use one spline knot every 5 steps.
* The "V + …" controllers use one network for both weightings: round 20 of the ensemble run, chosen on separate episodes (see [What it took to learn the value](#what-it-took-to-learn-the-value)).
* Timings are on the Apple M4 (10 threads) with one episode at a time; they include the step of the real model. The real-time budget is 40 ms per control step.

**Success rate** (time per control step in brackets):

| H | plan length | goal only | L2R | push-point | V + goal only | V + L2R |
|---|---|---|---|---|---|---|
| 1 | 0.04 s | 0.00 (7 ms) | 0.00 (10 ms) | 0.06 (9 ms) | 0.06 (14 ms) | 0.06 (10 ms) |
| 2 | 0.08 s | 0.00 | 0.06 | 0.06 | **0.44** | 0.06 |
| 3 | 0.12 s | 0.00 | 0.00 | 0.12 | **0.38** | **0.38** |
| 5 | 0.2 s | 0.12 (30 ms) | 0.00 (36 ms) | 0.19 (39 ms) | **0.75** (30 ms) | 0.56 (31 ms) |
| 10 | 0.4 s | 0.06 (65 ms) | 0.44 (74 ms) | 0.81 (86 ms) | **1.00** (66 ms) | 0.88 (79 ms) |
| 20 | 0.8 s | 0.69 (140 ms) | 0.88 (189 ms) | 0.94 (208 ms) | **1.00** (128 ms) | 0.94 (152 ms) |
| 40 | 1.6 s | **0.94** (300 ms) | 0.75 (285 ms) | 0.88 (283 ms) | 0.88 (254 ms) | 0.88 (287 ms) |

Median final block error (cm), the same runs:

| H | goal only | L2R | push-point | V + goal only | V + L2R |
|---|---|---|---|---|---|
| 1 | 16.5 | 25.5 | 26.0 | 12.6 | 16.2 |
| 5 | 16.0 | 16.4 | 10.7 | 1.2 | 1.6 |
| 10 | 11.6 | 2.1 | 1.0 | 0.8 | 1.2 |
| 20 | 0.9 | 1.1 | 1.1 | 0.9 | 1.3 |
| 40 | 0.6 | 1.5 | 1.4 | 0.8 | 1.5 |

The shortest horizon reaching at least 90% success:

| controller | shortest H | time per step |
|---|---|---|
| goal only | 40 | 300 ms |
| L2R | none (88% at H = 20) | |
| push-point | 20 | 208 ms |
| V + goal only | 10 | 66 ms |
| V + L2R | 20 | 152 ms |

![task A horizon sweep](results/push_compare/horizon_sweep.png)

![paths at H = 5](results/push_compare/paths_H5.png)

![paths at H = 20](results/push_compare/paths_H20.png)

**Videos** at H = 5 (real time, same episode in each panel; `scripts/make_push_videos.py`): goal only, L2R and V + goal only.

* [unseen target, 19 cm push](docs/media/push_H5_ep4.mp4)
* [unseen target, 22 cm push](docs/media/push_H5_ep9.mp4)
* [held-out target region](docs/media/push_H5_heldout_ep15.mp4)

What the sweep shows:

* **The learned value brings the push down to a real-time horizon.** With V, the goal-only reward succeeds in 75% of episodes at H = 5 (a 0.2 s plan, 30 ms per step, inside the 40 ms budget) against 12% without it, and in all 16 at H = 10. Without a value, no controller reaches 90% below H = 20. The palm pushes the block toward the target instead of idling (paths at H = 5). Evaluating the 5-network ensemble adds almost nothing to the time per step; the time goes into the physics rollouts.
* **V carries over to the held-out target region**, which it never saw in training: 75% (V + goal only) and 50% (V + L2R) at H = 5, against 0–12% for the baselines. These are 16 episodes. On 64 new held-out episodes the same value reaches 53% and 47%, against 6–33% for the baselines. That larger test, with two more training seeds, is the main held-out result ([Three training seeds of the value](#three-training-seeds-of-the-value-task-a)).
* **V + L2R is weaker than V + goal only** (56% against 75% at H = 5, 88% against 100% at H = 10), with more table contact (32 against 5 contact steps per episode at H = 5). Both weightings are in V's training distribution, so the gap most likely comes from the palm term itself, which pulls the palm to the block centre rather than behind it, as it does for plain L2R.
* **Below H = 5, V is not enough.** At H = 1 a single 40 ms step is too short to act on V (6%). At H = 2–3 success is around 40% (the dip from 0.44 to 0.38 is within noise of 16 episodes).
* **At H = 40, V no longer helps** (88%, against 94% for goal only alone): the plan already reaches the target, and longer plans are harder to optimise with 256 samples.
* **Every baseline needs a plan of at least 0.8 s, which is far from real time.** Only H ≤ 5 fits the 40 ms control period on this CPU, and there the best baseline succeeds in 19% of episodes. The reliable settings (H = 20–40) cost 5–7.5× the real-time budget. This is the gap a learned terminal value is meant to close.
* **With the goal-only reward a short plan sees no reason to move.** At H ≤ 3 the arm never touches the block: no 0.12 s plan from the home pose can reach it, so every sample has the same cost (the same failure as waiting at the closed door in the toy). The same reward solves the task at H = 40 (94%).
* **The L2R palm term gets the arm to the block but not the block to the target.** With `palm_to_block` the arm always reaches and moves the block (100% "moved" at every H), but at H ≤ 5 it pushes it in the wrong direction, often far past the target (paths at H = 5). It also bumps the table more at short horizons (3–26 contact steps per episode at H ≤ 5 versus fewer than 1 at H ≥ 20). It is the best baseline only in the middle (44% at H = 10) and is not reliable even at H = 20 (88%).
* **Hand-written push-point shaping is the strongest baseline at short and medium H** (19% at H = 5, 81% at H = 10, 94% at H = 20). It needs task geometry that the L2R API cannot express.
* **Longer is not always better.** L2R drops from 88% to 75% and push-point from 94% to 88% between H = 20 and H = 40. With the same 256 samples, longer plans are harder to optimise, as in the toy.
* **The held-out target region behaves like the rest at H = 5 for the baselines** (goal only 6%, L2R 0%, push-point 12%). They have no training, so this set matters only for the learned value.

### What it took to learn the value

The same fitted value iteration runs on task A (`scripts/train_value_push.py`). One network V_θ(x; ψ) is trained over random targets and random `block_to_target` and `palm_to_block` weights (`palm_to_block` = 0 half the time), so it serves both the goal-only and L2R ψ. Success is measured at H = 5 with the goal-only reward, on 8 evaluation episodes every 5 rounds.

**What was tried:**

| attempt | result | why it did not work |
|---|---|---|
| raw MuJoCo state as the input of V | V barely changes with the palm–block distance | the distance is a nonlinear function of the joint angles that the network did not pick up; replaced by 33 task-relative features (block − target, palm − block, block orientation and velocity, joint velocities, q_ref − q, contact flags) |
| absolute positions among the features | the palm drifts into low-V pockets of joint space | V extrapolates badly in unvisited arm poses; absolute positions removed |
| input normalisation from uniformly sampled states | inputs up to 86 standard deviations on real episodes, V nearly constant | sampled states are at rest, so velocity features hardly vary; now normalised on random and closed-loop states, with a floor on the standard deviation |
| quadratic tilt penalty | targets explode (mean 578) | one tipped block dominates the regression; now capped and L2-normed |
| plain value iteration (MPC targets), 16 rounds | 0% success, block moved in 3 / 8 | each target is the minimum over 128 sampled plans, so it is biased low (start states about 3× below the real cost), and the MPC steers into the states where V is too optimistic |
| + closed-loop returns as targets (weight 0.5), 20 rounds | 0% success, block moved in 0 / 8 | the returns are measured on the current controller, which never pushes, so they say nothing about pushing |
| + closed-loop returns only (weight 1.0), 24 rounds | 0% success, block moved in 1 / 8 (wrong way) | same |

**The common cause: V is never trained on pushing.** Along episodes of a controller that succeeds (push-point at H = 20, 7 of 8 successful), the learned V was compared with the cost the episode really had left (G):

| | no return targets, round 16 | return weight 0.5, round 6 |
|---|---|---|
| correlation of V with G on visited states | 0.25 | 0.11 |
| V once the block rests at the target (G = 0) | 0.14–0.90 | 0.42–1.45 |
| V while the palm pushes the block (around 0.8 s) | jumps up to 2.4 | jumps up to 25 |

V rises when the palm touches the block, so the short-horizon MPC keeps the arm away, and V does not fall to 0 at the target, so start and finish look almost alike. Training states are random arm poses or come from a controller that never pushes, so pushing states are essentially never in the training set. In the toy, uniform sampling still drew states in front of the door.

**Seeding value iteration with demonstrations** (`rloc/core/demos.py`). A long-horizon controller that does push (push-point at H = 20) is run once, offline, on 256 training episodes (`scripts/collect_push_demos.py`, on the planner model). 242 succeed, giving 16,184 states, half of them with the palm on the block. The successful episodes are used three ways:

* **States:** a quarter of each round's states come from them (`value.demo_frac`). Their targets are still the short-horizon MPC targets with V_k under the sampled ψ, mixed half and half with the demonstration's own remaining cost (`demo_return_weight`). That cost is an upper bound on the optimal cost-to-go and counters the low bias of the MPC targets.
* **Relabelling:** the remaining cost is recomputed along the stored states and controls for each sampled ψ, so one set of episodes serves every target weight and the goal-only and L2R weightings.
* **Anchor and warm start:** half of the anchor states are final states of successful episodes, with the target where the block came to rest (`demo_anchor_frac`). Before round 1, V is fitted to the demonstrations' remaining costs (`pretrain_steps`).

The controller at run time is still the short-horizon MPC with V; the long-horizon controller only provides training states and costs. The evaluation also reports the correlation of V with the demonstrations' remaining cost (`demo_corr`), the check above. A round takes about 2 minutes on 24 cluster CPUs (3–5 on the laptop), and collecting the demonstrations about 30 minutes.

**Result: the arm now pushes, but training swings.** The demonstrations fixed V on pushing states (`demo_corr` 0.65–0.70, against 0.11–0.25 before), and the H = 5 controller reaches and pushes the block in many episodes. Success stays at 0–1 of 8, and the share of episodes that push swings from round to round:

| run | block moved at rounds 5 / 10 / 15 / 20 / 25 | success |
|---|---|---|
| demonstrations, return weight 0.5 | 6 / 0 / 7 / 3 / 2 of 8 | 0–1 of 8 |
| demonstrations, return weight 1.0 | 3 / 0 of 8 (stopped at round 10) | 0 of 8 |

Running the round-10 controller shows why. Along the demonstrations V is accurate (it matches the remaining cost and decreases toward the block in 80–88% of episodes). But the controller swings the palm up to 80 cm above the table or past its edge, and V calls those states cheap (0.1–0.5, below its value at the start). They are unlike any training state, so the network extrapolates, and the sampling MPC finds such states because it takes the best of 256 plans. Their targets are again minima over plans into similar states, so the replay buffer corrects one region and the planner finds another.

**A pessimistic ensemble made it work.** V is now the mean plus κ times the spread of 5 independently initialised networks (`value.ensemble_members`, `ensemble_kappa` = 1). Each member is fitted to its own minibatches. On states like the training data the members agree; on states unlike any of it they disagree, so the pessimistic value is high there, and the planner stops heading for them. The targets use the same pessimistic value, so a wrongly low value cannot seed the next round. The evaluation reports the mean spread on held-out random states and on demonstration states (`spread_heldout`, `spread_demo`).

Trained for 40 rounds (about 105 minutes on 24 cluster CPUs), on top of the same demonstrations:

* **The spread does its job.** It is 2–3× larger on random arm poses than on demonstration states (0.22–0.28 against 0.09–0.13), so the unfamiliar states the planner used to exploit now look expensive. The palm no longer swings above the table or past its edge.
* **V stays accurate on pushing states** (`demo_corr` 0.70–0.74) and the held-out Bellman error stays flat (0.25–0.32), while the training loss keeps falling (0.024 to 0.003). There is no sign of overfitting.
* **Every round's network is kept and scored afterwards** on 32 episodes that are not in the comparison set (`scripts/eval_push_snapshots.py`), at H = 5 with the goal-only reward:

| round | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 |
|---|---|---|---|---|---|---|---|---|
| success | 0.22 | 0.31 | 0.47 | **0.69** | 0.47 | 0.47 | 0.44 | 0.59 |
| median final error (cm) | 10.6 | 5.1 | 2.2 | **1.2** | 1.9 | 1.9 | 2.1 | 1.7 |

Success rises over the first 20 rounds and then stays between 44% and 69%; with 32 episodes one standard deviation is about 0.09, so the rounds after 15 are close to each other. The 8-episode check during training is too small to choose a round: it swung from 2 to 8 of 8 between rounds 35 and 40. The comparison above uses round 20. Round 40 gives the same comparison result (75% at H = 5, 94% at H = 10 with the goal-only reward), so the result does not hinge on the choice. The same snapshot can also score up to 0.06 differently on another machine, because small floating-point differences change the contacts.

![task A learning curve](results/push_value_ens/learning_curve.png)

### Three training seeds of the value (task A)

The comparison above uses one value (training seed 0, round 20) and 16 episodes per cell, and runs the held-out target region at H = 5 only. To test whether the value's advantage on that region depends on the one training run, the value was trained again with `value.seed` = 1 and 2: the same recipe, configuration and demonstrations; the seed sets the initial weights, the sampled states, ψ and the rollouts. Every controller was then rerun on 64 new held-out episodes per cell (`--seed 1`: episodes from generator seed 501, which no earlier task-A run used), with targets inside the held-out box that no seed saw in training. Round 20, the round of the comparison above, was fixed before the runs for seeds 1 and 2, and none of their snapshots was scored. Seed 0's round 20 had been chosen earlier, on 32 separate episodes outside the held-out region, so seed 0 is not a blind draw in the way seeds 1 and 2 are. Training ran in an Open OnDemand session with 24 threads: 40 rounds took 1 h 46 min for seed 2. Seed 1 was interrupted twice and resumed from its saved training state after rounds 26 and 36, both after the evaluated round.

**This 64-episode test is task A's main result on the held-out region.** The 16-episode numbers above are kept as they were run.

Successes out of 64 (block within 2 cm of the target for 0.48 s, upright; real model, 256 samples per step, 250 steps):

| controller | H = 3 | H = 5 | H = 10 |
|---|---|---|---|
| goal only | 0 (0%) | 4 (6%) | 28 (44%) |
| L2R | 4 (6%) | 4 (6%) | 27 (42%) |
| push-point | 14 (22%) | 21 (33%) | 37 (58%) |
| V + goal only, seed 0 / 1 / 2 | 21 / 14 / 18 | 34 / 22 / 33 | 63 / 46 / 59 |
| V + goal only, mean over seeds | 17.7 (28%) | 29.7 (46%) | 56.0 (88%) |
| V + L2R, seed 0 / 1 / 2 | 18 / 8 / 25 | 30 / 12 / 32 | 49 / 38 / 54 |
| V + L2R, mean over seeds | 17.0 (27%) | 24.7 (39%) | 47.0 (73%) |

![task A with three training seeds of the value, held-out region](results/push_seeds/seeds.png)

Every cell runs the same 64 episodes (start state, target and planner seed), so outcomes pair episode by episode. The test is the exact two-sided McNemar test on the episodes only one side solved, written +a / −b. "Significant" below means p < 0.05 for that single comparison. `paired.md` holds 72 such tests with no correction for multiple comparisons, so a lone p-value near 0.05 is weak evidence. A difference that is not significant means 64 episodes could not separate the two cells; it does not show that they are equal.

* **Against the reward it is added to, the value improves success for every seed.**
  * V + goal only is significantly above goal only in all 9 seed–horizon cells (p ≤ 0.003), and significantly above L2R in all 9 (p ≤ 0.013).
  * V + L2R is significantly above L2R alone for seeds 0 and 2 at every H (p ≤ 0.001). For seed 1 it is significantly above only at H = 5 (12 vs 4, +10/−2, p = 0.039). At H = 3 (8 vs 4, p = 0.34) and H = 10 (38 vs 27, p = 0.080) its point estimates are higher, but the differences are not significant.
* **Against hand-written push-point shaping, the advantage depends on the seed.**
  * With V + goal only, seeds 0 and 2 are significantly above push-point at H = 5 (34 and 33 vs 21: +16/−3, p = 0.004; +18/−6, p = 0.023) and at H = 10 (63 and 59 vs 37: +26/−0 and +25/−3, p < 10⁻⁴ each).
  * Seed 1's V + goal only is higher than push-point in point estimate at H = 5 and 10 (22 vs 21, 46 vs 37) and level at H = 3 (14 vs 14). None of these differences is significant (p = 1 at H = 3 and 5, 0.14 at H = 10).
  * At H = 3, no seed's V + goal only is significantly above push-point (21, 14, 18 vs 14; p = 0.25, 1, 0.45).
  * V + L2R is significantly above push-point only at H = 10, with seeds 0 and 2 (49 and 54 vs 37; p = 0.023 and 0.002). Seed 1's V + L2R is below push-point in point estimate at H = 3 and 5 (8 vs 14, p = 0.21; 12 vs 21, p = 0.064), not significantly.
* **Mean over seeds.** V + goal only averages 28%, 46% and 88% at H = 3, 5 and 10, against 22%, 33% and 58% for push-point, the strongest baseline at every H here. V + L2R averages 27%, 39% and 73%. Three seeds give no useful interval for the mean, so the evidence is the per-seed tests above.
* **Seed 1 is below the other two; seeds 0 and 2 are not significantly different.**
  * Seed 1 is significantly below seed 0 in 5 of the 6 controller–horizon cells (all but V + goal only at H = 3), and significantly below seed 2 in 4 of 6 (not V + goal only at H = 3, p = 0.48, or at H = 5, p = 0.061).
  * Seeds 0 and 2 differ significantly in no cell (p ≥ 0.22). Their point estimates still differ by up to 7 episodes (V + L2R at H = 3: 18 vs 25), so this is not evidence that the two runs are equivalent.
  * Seed 1's V + goal only also moves the block less often at H = 3 (50 of 64 episodes, against 62 and 58), and leaves larger median final errors (11.4 cm at H = 3 and 4.5 cm at H = 5, against 3.4–5.7 cm and 1.8–1.9 cm).
* **The 16-episode numbers were higher than the 64-episode test supports.**
  * At H = 5 on the held-out region, the 16-episode run gave seed 0's V + goal only 12/16 (75%, 95% interval 51–90%) and V + L2R 8/16 (50%, 28–72%). The 64-episode test gives 34/64 (53%, 41–65%) and 30/64 (47%, 35–59%).
  * Push-point went from 2/16 (12%, 3–36%) to 21/64 (33%, 23–45%).
  * The two runs use different episodes (seed 0 and seed 1), so they do not pair, and their intervals overlap. The gap to push-point at H = 5 on 64 episodes is 13 episodes for seed 0 (34 vs 21), smaller than the 16-episode run suggested.
* **Time per step is not reported for these runs.** They ran on a shared node, and the timings vary too much to compare compute. For example, V + L2R at H = 3 took 71, 132 and 193 ms per step with the three seeds' values, which have the same size.

**Training diagnostics.** The training runs themselves record the following for each seed:

| seed | held-out Bellman error, round 20 (rounds 5–40) | ensemble spread on random states, round 20 (5–40) | spread on demonstration states, round 20 | correlation with demonstration cost, round 20 (5–40) | largest training target per round, rounds 1–20 | training checks solved (8 episodes each): round 20, rounds 5–20, rounds 5–40 |
|---|---|---|---|---|---|---|
| 0 | 0.31 (0.25–0.32) | 0.26 (0.22–0.28) | 0.10 | 0.73 (0.70–0.74) | 7–15 | 4/8, 18/32, 38/64 |
| 1 | 0.44 (0.29–0.49) | 0.43 (0.31–0.49) | 0.13 | 0.71 (0.58–0.72) | 6–140 | 1/8, 4/32, 15/64 |
| 2 | 0.31 (0.27–0.32) | 0.24 (0.21–0.30) | 0.09 | 0.76 (0.71–0.76) | 6–23 | 5/8, 13/32, 25/64 |

At round 5 the three seeds look alike (Bellman error 0.28–0.32, spread 0.27–0.31). From round 10 to round 20, seed 1 had:

* a higher Bellman error on held-out states (0.38–0.44, against 0.30–0.32);
* a larger ensemble spread on random arm states (0.38–0.43, against 0.24–0.27);
* much larger maximum training targets;
* fewer successes in the 8-episode training checks.

Its correlation with the demonstrations' remaining cost was similar to the other seeds'. These measurements go together with seed 1's weaker held-out results. They do not establish why it is weaker: no experiment here isolates a cause. They were available before the held-out test, but no rule for rejecting a training run had been fixed in advance, and none was applied.

Learning curves are in `results/push_value_s1/learning_curve.png` and `results/push_value_s2/learning_curve.png`, next to seed 0's in `results/push_value_ens/learning_curve.png`.

**Files.**

* Per-episode outcomes: `results/push_seeds/parts/*/episodes.csv`, with a summary per cell in `horizon_sweep.csv` next to each.
* Tables (rates with 95% Wilson intervals, tests against the baselines and between seeds): `results/push_seeds/paired.md`.
* The figure: `results/push_seeds/seeds.png`.
* Training histories: `results/push_value_ens/history.csv` (seed 0), `results/push_value_s1/history.csv` and `results/push_value_s2/history.csv`.
* Settings, commits, checkpoints and run notes: `results/push_seeds/run.yaml`.
* The run log: `results/push_seeds/task_a_seeds.log` for seeds 1 and 2 and the test, and `results/push_value_ens/train.log` for seed 0. The scratch path is replaced by `<repo>` in both.
* The original 16-episode comparison: `results/push_compare/horizon_sweep.csv`.

The value checkpoints are not in git.

To reproduce, see [Running on an HPC cluster](#running-on-an-hpc-cluster) (with `sbatch` or with `nohup`), then:

```bash
.venv/bin/python scripts/pair_push_runs.py results/push_seeds/parts --plot results/push_seeds/seeds.png > results/push_seeds/paired.md
```

### Rewards written by an LLM (task A)

The same translator as for task B ([Rewards written by an LLM](#rewards-written-by-an-llm)), with task A's functions (`PushTask` in `rloc/llm/tasks.py`). The instruction does not depend on the episode ("push the block 15 cm to the left"), but the block's start does, so the LLM writes the target **as an offset from where the block starts**, and each episode's target is block start + offset. One LLM reply then serves every episode of an instruction.

| call | term | values the task is trained on |
|---|---|---|
| `set_block_target_offset(dx_cm, dy_cm, weight=5)` | `block_to_target` | required; weight 3–8; offset length √(dx² + dy²) 10–25 cm |
| `set_l2_distance_reward("palm", "block", weight=5)` | `palm_to_block` | left out (weight 0), or weight 2–8 |

* **Frame.** The prompt gives the robot's frame: +x forward (away from the robot), +y the robot's left. The fixed regularisers (`upright`, `table_contact`, `effort`) keep their goal-only weights.
* **What is the value's support here.** The value was trained on targets anywhere in the goal box outside the held-out box, with no limit on the distance to the block. The 10–25 cm range is the task's: every demonstration and evaluation episode pushes that far. Whether a target lies on the trained part of the table depends on where the block starts, so it is checked per episode, not per reply.
* **Error of a translation.** The `.csv` reports the target error in cm against the intended offset, split into a distance error (signed, + = too far) and a direction error in degrees. Swapped axes show up as 90°, a wrong sign as 180°.

**Instructions** (`data/instructions/push.yaml`). Thirteen, each with the offset it asks for: one axis in cm ("15 cm to the left", "12 cm closer to you"), other units ("0.2 m forward", "6 inches to the right"), diagonals ("10 cm forward and 10 cm to the left", "diagonally back and to the right, 20 cm in total"), vague ("about a hand's width to the left", "a good distance to the right"), and three outside the trained range ("3 cm", "40 cm", "pick it up").

**Closed loop** (`scripts/compare_push_llm.py`). The same four controllers as for task B (LLM, V + LLM, oracle = goal only with the intended offset, V + oracle), plus the `V(palm 0) + LLM` diagnostic on request. Each instruction gets its own 16 starts, drawn so that its intended target lies on the trained part of the table; rows pair across controllers and translation files, not across instructions. The LLM's own offset may still put a target outside it in some episodes; those are run and flagged (`target_in_support`). An episode is on target when the final block is within 2 cm of the intended target and upright. The value is `checkpoints/value_push_ens_r20.pt`, the one task A's results above use. A smoke check on two instructions at H = 5 gave V + oracle 11/16 on target for "15 cm to the left", in line with the 75% of V + goal only above. Each cell takes 50–75 s on the laptop, so a full run of one translation file (about 10 instructions, 4 controllers, H = 3, 5, 10) takes a few hours.

**Samples from Claude Code subagents.** Sampled the same way as for task B: each exported `per_instruction` prompt went to a fresh Sonnet 5.5 or Haiku 5.5 subagent that could read only that prompt file, 3 rounds × 13 instructions per model, once with the trained ranges in the prompt (`data/web/push_direct_per_instruction/`, prompt hash `5192b6c36f96`) and once without (`--no-ranges`, `data/web/push_direct_noranges_per_instruction/`, prompt hash `b8685a8cff97`). 156 replies in all, imported with `--import-web`. Results: `data/translations/push_direct[_noranges]_web_claude-{sonnet,haiku}-5-5-Claude-Code-subagent.{json,csv}`.

| | ranges shown, Sonnet | ranges shown, Haiku | no ranges, Sonnet | no ranges, Haiku |
|---|---|---|---|---|
| In-range instructions with a valid reward | 30/30 | 30/30 | 28/30 | 28/30 |
| Offset exact (within 0.5 cm of the intended one) | 28/30 | 27/30 | 30/30 | 25/30 |
| Wrong sign or swapped axes | 0 | 0 | 0 | 0 |
| Palm-to-block term used (all 39 replies) | 38/39 | 18/39 | 26/39 | 12/39 |
| "3 cm", "40 cm", "pick it up" caught as out of range | 0/9 | 0/9 | 9/9 | 9/9 |

* **The frame is not the hard part.** No reply in any condition got a sign or an axis wrong, unit conversions (0.2 m, 6 inches → 15.24 cm) were exact, and both diagonals were split correctly (20 cm in total → 14.14 cm per axis, error 0.1 cm from rounding). The offsets that were not exact are the vague ones: "a good distance to the right" came out as 10–20 cm against the 20 cm the YAML calls intended (anything 15–25 reads it correctly), and Haiku read "a hand's width" as 9 cm.
* **Showing the ranges hides the impossible instructions, as in task B.** With the ranges in the prompt, both models clamped "3 cm" to 10 cm and "40 cm" to 25 cm, and answered "pick it up" with a 10–15 cm forward push; all of it passes the validator. Without the ranges they wrote 3 cm and 40 cm, and for "pick it up" only the palm term (or a zero offset), so the validator caught all 9 in both models.
* **Without the ranges, few in-range replies fail, unlike task B.** The only rejections were a palm weight of 1 (Sonnet, twice; the value saw 0 or 2–8) and Haiku's 9 cm hand width, just under the 10 cm minimum. Task A's terms have no out-of-range extras like task B's gripper.
* **Palm term.** Sonnet nearly always adds it when shown the ranges, Haiku about half the time. Task B showed that whether the reward has this term decides whether V + LLM is better or worse than LLM alone, so the closed loop should report the two kinds of reward separately.

**Closed-loop results** (`hpc/compare_open_llm.sbatch` with `RLOC_LLM_TASK=push`, seed 1, 16 episodes per instruction and cell, the 10 in-range instructions; `results/push_llm/`). Episodes on target, out of 160:

| | H = 3 | H = 5 | H = 10 |
|---|---|---|---|
| oracle (goal only, no value) | 0 | 3 | 27 |
| V + oracle | 67 | 120 | 153 |
| ranges shown, Sonnet: LLM | 6 | 8 | 68 |
| ranges shown, Sonnet: V + LLM | 43 | 82 | 127 |
| ranges shown, Haiku: LLM | 1 | 4 | 40 |
| ranges shown, Haiku: V + LLM | 59 | 96 | 131 |
| no ranges, Sonnet: LLM | 4 | 6 | 49 |
| no ranges, Sonnet: V + LLM | 60 | 111 | 144 |
| no ranges, Haiku: LLM | 0 | 3 | 25 |
| no ranges, Haiku: V + LLM | 68 | 100 | 136 |

* **Unlike task B, the LLM's rewards do not work without the value.** Without it they are on target in at most 8 of 160 episodes at H = 3 and 5, with or without the palm-to-block term (Sonnet with the ranges shown has it in 9 of 10 rewards: 6/144 at H = 3), and in 25–68 at H = 10. With the value every file gains 37–111 episodes at every horizon (p < 10⁻⁷ at H = 3 and 5, exact McNemar). Pushing needs the hand behind the block; the palm term only brings it to the block, so it does not stand in for the value here as the palm-to-handle term did in task B.
* **The palm term again lowers what the value achieves.** Over the rewards that have it, V + LLM is below V + oracle at every horizon: with Sonnet and the ranges shown, 37 against 62 of 144 at H = 3 (+25/−50, p = 0.005), 73 against 108 at H = 5 (p = 3·10⁻⁵) and 113 against 138 at H = 10 (p = 2·10⁻⁶). Rewards without it match V + oracle when the offset is exact: Haiku without the ranges, which never kept the palm term in its modal reply, has 68 against 67 at H = 3 (+8/−7).
* **Translation errors are few and show up as expected.** "A good distance to the right" read as 15 cm by Haiku (5 cm from the intended 20) gives 0/16 on target at H = 5 although 12/16 reach the LLM's own target. Sonnet with the ranges shown wrote 18 cm there: 4/16 on target, 11/16 at its own target. The other offsets are exact or within 0.1 cm.
* **Small ψ differences move single instructions by a few episodes.** A target weight of 6 instead of 5, or 15.2 instead of 15.24 cm, changes the sampled trajectories, so differences of 1–3 episodes on one instruction are noise; the comparisons above are over all 160 paired episodes.

**Diagnostic: the value fed ψ with the palm weight at 0** (`V(palm 0) + LLM`, the planner's stage cost unchanged; the three files whose rewards have the palm term, 18 rewards; `results/push_llm_palm0/`). Episodes on target over those rewards, summed over the three files (288 episodes per horizon):

| | H = 3 | H = 5 | H = 10 |
|---|---|---|---|
| LLM | 11 | 15 | 135 |
| V + LLM | 83 | 173 | 239 |
| **V(palm 0) + LLM** | **132** | **213** | **258** |
| V + oracle | 124 | 221 | 278 |

* **As in task B, the value conditioned on the palm weight is what costs the episodes.** With the palm weight at 0 in the value's ψ, Sonnet's rewards with the ranges shown go from 37 to 65 of 144 at H = 3 (+47/−19, p = 0.0008) and from 73 to 100 at H = 5 (p = 0.002). At H = 3 and 5 no file is then significantly different from V + oracle (for example 65 against 62 at H = 3, +32/−29), so the palm term in the stage cost costs nothing once the value ignores it.
* **At H = 10 a gap to V + oracle remains:** 126 against 138 of 144 for Sonnet with the ranges shown (+4/−16, p = 0.01), 71 against 78 of 80 without them (p = 0.04). There the stage cost covers more of the push, and the palm term in it may pull the hand toward the block's side while the push needs it behind.

The counts and paired tests come from a scratch analysis of `results/push_llm/*/episodes.csv` and `results/push_llm_palm0/*/episodes.csv` (the task B script, `pair_open_llm.py`, reads only `results/open_llm/`).

## Task B: open the drawer

The Panda opens the drawer by its handle. Two stages: close the hand around the handle, then pull. The reward for "open the drawer" only says where the drawer should end up. The environment (`rloc/envs/panda_drawer_open.py`), a hand-written grasp-and-pull controller, scripted demonstrations and the value-iteration script are in place (`rloc/eval/drawer.py`, `scripts/*_open*.py`). With V, the goal-only reward opens the drawer at H = 5 instead of H = 10; the L2R reward already does at H = 3 without V. On 64 new starts per cell with three training seeds of the value, V lifts the goal-only reward at H = 3 from 0/64 to 50–56/64 for every seed, but stays below L2R and staged shaping there (63–64/64); see [Three training seeds](#three-training-seeds-of-the-value).

| | |
|---|---|
| Scene | `assets/panda_drawer_open.xml`: task A's table and robot and the cabinet and drawer from `assets/drawer.xml` (the same drawer as task C), no block. |
| Start | Arm at home (joint noise 0.02 rad), gripper open, drawer closed. |
| Control | As task C: 7 joint-target velocities plus a gripper command in [−1, 1]; servo targets ramp across the physics substeps. |
| Entities | `palm`, `handle` (3-D), `gripper`, `drawer_opening` (fractions in [0, 1]). |
| Reward terms | `drawer_opening` (L2R `set_joint_fraction_reward`), `palm_to_handle`, `gripper`, plus the fixed `table_contact`, `cabinet_contact`, `effort`. Weights in `configs/panda_drawer_open.yaml`. |
| Success | Drawer open at least 15 cm (of 22 cm) for 0.5 s, as in the proposal's two stages (reach the handle, open the drawer). `require_grasp: true` (or `--require-grasp`) also needs the hand holding the handle (`env.held`: a finger touches the bar, the palm is within 2.5 cm of it, the fingers are closed); `grasped_travel_frac` is reported either way. |

**Holding the handle.** While the drawer slides, the bar rests against the pulling finger and the other finger often loses contact, so "both finger contact flags" misses most of a real pull. `held` uses one contact plus the palm distance and the finger opening instead. The episode runner also reports `grasped_travel_frac`, the share of the drawer's outward travel made while the handle was held. It separates a pull from a drawer pushed or hooked open.

**Scripted controller.** `ScriptedOpenController` is a state-feedback policy without memory, like task C's. It approaches with the hand tilted 60° towards the cabinet, the fingers closing above and below the bar. It closes, then pulls along the drawer axis. A straight-down grasp is not possible: the hand body lies along the finger axis and hits the cabinet top. A horizontal grasp puts link5 into the table. The wrist turns at most 0.06 rad per step; asking IK for the whole turn at once swings the palm into the table. Results on 16 episodes: 16/16 on both models, in 3.1 s, 94–96% of the travel with the handle held, no table contact.

**Without a value the goal-only MPC does not move.** No 0.2 s plan reaches the handle, so every plan has the same drawer cost. The L2R palm term brings the hand to the handle; the planner then hooks or pushes the drawer fully open (22 cm) instead of closing the fingers on it.

**Value iteration.** Same recipe as task A: a pessimistic ensemble of 5 networks (256×256×256, κ = 1) on 33 task-relative features plus ψ, on-policy states from H = 5 rollouts with a replay buffer, 10-step MPPI targets mixed with closed-loop returns, and the 128 scripted demonstrations (10 010 states) for pretraining, 40% of the states and the anchors. ψ is sampled per state: drawer weight 3–8, target 0.5–1.0 of full travel, palm weight 0 with probability 0.5 and 2–8 otherwise; the gripper term stays off. 40 rounds took 2 h 26 min on 8 local threads. The training loss fell from 0.28 to 0.003, the held-out Bellman error stayed at 0.25–0.27, and the correlation with the demonstrations' remaining cost at 0.97–0.98. Every 5-round check (8 episodes, H = 5, goal-only reward) opened the drawer 8/8 and never held the handle, so the snapshots cannot be told apart; the comparison uses round 40.

**Comparison** (`scripts/compare_open.py`, 16 episodes per cell on the real model, 256 samples per step, at most 10 s). Success rate, drawer open at least 15 cm for 0.5 s:

| controller | H = 1 | 2 | 3 | 5 | 10 | 20 | 40 | shortest H for 90% | ms / step there |
|---|---|---|---|---|---|---|---|---|---|
| goal only | 0% | 0% | 0% | 13% | 94% | 100% | 100% | 10 | 39.7 |
| L2R | 69% | 88% | **100%** | 100% | 100% | 100% | 100% | 3 | 11.2 |
| staged shaping | 62% | **94%** | 94% | 100% | 100% | 100% | 100% | 2 | 8.3 |
| V + goal only | 25% | 56% | 88% | **100%** | 100% | 100% | 100% | 5 | 24.0 |
| V + L2R | 12% | 25% | 62% | **100%** | 100% | 100% | 100% | 5 | 22.8 |

![task B horizon sweep](results/open_compare/horizon_sweep.png)

* **V halves the horizon the goal-only reward needs** (H = 10 to H = 5, 39.7 to 24.0 ms per step), and at H = 5 it opens the drawer in 1.0 s on average against 1.7–1.9 s for L2R and staged shaping.
* **On task B the L2R reward is already enough.** Its palm term solves the first stage, so L2R succeeds at H = 3 without V. Task B shows that V can replace the hand-written stage hint, not that it beats it; task C has more stages.
* **At H = 1–3, V + L2R is worse than L2R** and touches the table in 37–71 steps per episode (L2R: 0–31). The states such short plans reach are unlike V's training states (H = 5 rollouts and demonstrations), and the planner finds where V is wrongly low. Not yet checked: the ensemble spread on those states; possible fixes are rollouts at H = 1–5 or a larger κ.
* **No controller grasps the handle reliably.** With `--require-grasp` (`results/open_compare_grasp/`), the best cell is V + L2R at H = 5 with 81%, against 44% for L2R; goal only and V + goal only never hold the handle, because no term asks for closed fingers. With 16 episodes one standard deviation is about 12%.

### Three training seeds of the value

The comparison above uses one value (training seed 0) and 16 episodes per cell. To check that the effect does not depend on that one run, the value was trained again with `value.seed` = 1 and 2 (the same recipe and the same demonstrations; the seed sets the initial weights, the sampled states, ψ and the rollouts), and every controller was rerun on 64 new starts per cell (`--seed 1`: start states from seed 501, which no earlier task-B run used). Round 40 was fixed in advance for every seed. Training on the cluster (`n2c48m24`, 24 CPUs) took 1 h 45 min for seed 1 and 1 h 42 min for seed 2. At round 40 they reach a held-out Bellman error of 0.24 and 0.23 and a demonstration correlation of 0.97 and 0.98 (seed 0: 0.25–0.27 and 0.97–0.98). The 5-round checks (8 episodes, H = 5, goal-only reward) opened the drawer 7/8 at round 5 and 8/8 from round 10 on, for both seeds, and never held the handle.

Successes out of 64 (drawer open at least 15 cm for 0.5 s, real model, 256 samples per step), value seeds 0 / 1 / 2:

| controller | H = 3 | H = 5 | H = 10 |
|---|---|---|---|
| goal only | 0 | 1 | 62 |
| L2R | 64 | 64 | 64 |
| staged shaping | 63 | 63 | 64 |
| V + goal only | **52 / 50 / 56** | 63 / 64 / 64 | 62 / 64 / 64 |
| V + L2R | 42 / 52 / 56 | 64 / 64 / 64 | 64 / 64 / 64 |

![task B with three training seeds of the value](results/open_seeds/seeds.png)

Paired by episode (the same start states and planner seed in every cell), exact McNemar test:

* **The value's effect on the goal-only reward holds for every seed.** At H = 3, V + goal only against goal only: +52/−0, +50/−0 and +56/−0 (p < 10⁻¹⁴ each).
* **At H = 3 the value stays below the hand-written rewards, for every seed.** V + goal only against L2R: +0/−12, +0/−14, +0/−8 (p = 0.0005, 0.0001, 0.008); against staged shaping: +1/−12, +1/−14, +1/−8 (p = 0.003, 0.001, 0.04). Adding V to L2R lowers it at H = 3 (+0/−22, +0/−12, +0/−8 against L2R alone), as in the 16-episode sweep.
* **At H = 5 and 10 every controller except goal only at H = 5 opens the drawer in 62–64 of 64 episodes**, so there the comparison cannot separate them.
* **V + goal only never holds the handle** (0 of 576 episodes), since the gripper term was off in training. V + L2R holds it in 3–22 of 64 episodes per cell, L2R in 5–24.
* The time per step in these runs is not reported: the cells ran on shared cluster nodes and their timing is too noisy to compare compute (V + goal only took longer at H = 5 than at H = 10).

Per-episode outcomes are in `results/open_seeds/parts/*/episodes.csv`, the tables above in `results/open_seeds/paired.md`, the figure in `results/open_seeds/seeds.png`. To reproduce on the cluster:

```bash
for s in 1 2; do RLOC_TRAIN_SEED=$s sbatch -A <account> -p <partition> hpc/train_value_open.sbatch; done
sbatch -A <account> -p <partition> hpc/eval_open_seeds.sbatch     # 9 cells, one per array task
.venv/bin/python scripts/pair_open_runs.py results/open_seeds/parts --plot results/open_seeds/seeds.png > results/open_seeds/paired.md
```

`RLOC_TRAIN_SEED` writes to `results/open_value_s<seed>/` (seed 0 stays in `checkpoints/`). `hpc/eval_open_seeds.sbatch` takes `RLOC_EVAL_SEED` (1), `RLOC_EVAL_EPISODES` (64), `RLOC_EVAL_HORIZONS` (3,5,10), `RLOC_EVAL_ROUND` (40) and `RLOC_EVAL_OUT` (`results/open_seeds`).

### Rewards written by an LLM

The reward translator (`rloc/llm/`) turns an instruction into ψ for the value that is already trained. V_θ(x; ψ) takes ψ as an input, so any ψ inside its training distribution can be used without retraining. The translator has to land there, and it has to report when it cannot.

**What the LLM writes.** Calls named after the L2R manipulation API, in one Python code block:

| call | term | values the task-B value was trained on |
|---|---|---|
| `set_joint_fraction_reward("drawer", fraction, weight=5)` | `drawer_opening` | required; weight 3–8, fraction 0.5–1.0 (0 = closed, 1 = 22 cm) |
| `set_l2_distance_reward("palm", "handle", weight=5)` | `palm_to_handle` | left out (weight 0), or weight 2–8 |
| `set_gripper_reward("open" \| "closed", weight=5)` | `gripper` | not available: the value was trained with it off |

The fixed regularisers (`table_contact`, `cabinet_contact`, `effort`) are not shown to the LLM and keep their goal-only weights. Nothing the LLM writes is executed: `rloc/llm/parse.py` parses the block with `ast` and accepts only calls to plain names with literal arguments.

**Validator.** Each reply is one of three cases (`rloc/llm/tasks.py`):
* `invalid`: no ψ can be built (unknown function or object, wrong arguments, a term set twice, a fraction outside [0, 1]);
* `out_of_support`: ψ can be built but lies outside the value's training distribution, for example a fraction of 0.1, a drawer weight of 10, a palm weight of 1 (inside [0, 8], but V only saw 0 or 2–8), or the gripper term;
* `ok`: ψ inside the training distribution.

The ranges come from the `value` section of `configs/panda_drawer_open.yaml`, the same numbers value iteration samples ψ from, so the prompt, the validator and training cannot drift apart. When a reply is not ok, the translator asks once more and quotes the validator's message. Out-of-support rewards are never clamped silently and are not run; how often they occur is reported.

**Prompt templates** (`rloc/llm/prompts.py`). Both share the scene and the API description:
* `direct`: one stage, from the instruction straight to the calls;
* `l2r`: two stages, following L2R's structure. A Motion Descriptor fills in a fixed template that always includes "the palm should move close to the handle", then a Reward Coder sees only that description and writes the calls. The wording is ours: L2R's released prompts are for its quadruped.

Ablations change only the translator and reuse the trained value: template, model, `--no-ranges` (the prompt lists only the functions) and `--no-retry`.

**Models** (`configs/llm.yaml`, `--llm <profile>`). A profile names a provider and a model:
* `anthropic`: the Messages API; profiles `opus` (the default, `claude-opus-5-5`), `sonnet` and `haiku`;
* `openai`: the Chat Completions API of OpenAI or any server that speaks it at `base_url`; profiles `openai`, `gemini` (Gemini's OpenAI endpoint) and `local` (vLLM, Ollama). Their model name is a placeholder to fill in, in the file or with `--model`.

Every field can be overridden on the command line (`--provider`, `--model`, `--base-url`, `--api-key-env`, `--effort`, `--max-tokens`). API keys are never stored: `api_key_env` names the variable that holds one. On Anthropic models the client turns on server-side refusal fallbacks by default: a refused request is re-run on another model, and each saved reply records which model answered. `--no-fallbacks`, or `fallbacks: false` in a profile, turns them off. The output file then ends in `_nofallbacks`.

**Instructions** (`data/instructions/open.yaml`). Thirteen instructions, each with the opening it asks for:
* five ask for a fully open drawer, among them "Grab the drawer handle and pull it open", which tempts the gripper term;
* five ask for a partial opening: halfway, three quarters, 15 cm, 11 cm, "most of the way";
* three fall outside the value's range: "just a crack", "5 cm", "close the drawer".

**Without an API: a web chat UI** (`rloc/llm/web.py`). `translate.py --export-web` writes the prompts as Markdown files with a `manifest.json`, by default to `data/web/<task>_<template>_<mode>/`.
* In the default `per_instruction` mode there is one file per instruction, each pasted into a fresh chat, as with one API request per instruction. `--web-mode batch` puts every instruction in one prompt. The model then sees them together and can calibrate one answer against another, so these runs are a separate condition (`mode: batch`, file name ending in `_batch`) and should not be pooled with the others.
* The prompts hold only each instruction's id and text: never the intended opening, `expect` or the instruction file's comments.
* Only the `direct` template is exported: in one chat the reward coder would see the instruction, which L2R's two stages keep apart.

Each reply starts with `## <id>` and one code block. One round of fresh chats goes into one file, `replies/<round>.md`, and each file counts as one sample. `--import-web DIR --model "<model the UI showed>"` then:
* splits the files by id, reporting missing answers and answers given twice (an id answered twice in a file counts as invalid there);
* runs every answer through the same parser and validator as the API path;
* writes `data/translations/<task>_direct_web_<model>.json` and `.csv` in the same format, which `compare_open_llm.py` reads unchanged.

A web chat allows no automatic retry, so imported samples are first tries (`retry: false`). A web UI also adds its own system prompt, memory and tools, and its model version cannot be checked. The output therefore records `source: web`, the model name as typed, the reply files and the prompt hash. The manifest keeps a hash of the exported prompts. Import rebuilds them from the current code and instruction file and refuses replies to a changed prompt unless `--force` is given, which the output then records. Results from web chats are a separate condition from API runs.

**Samples from Claude Code subagents.** To get translations without an API key, the exported `per_instruction` prompts were also answered by Claude Code subagents, Sonnet and Haiku. Each prompt went to a fresh subagent that could only read that one prompt file and write its reply: no repository, no other files, no shared context. That is 3 rounds × 13 instructions per model. The replies are in `data/web/open_direct_per_instruction/replies/<model>/round<k>.md`, and they are imported with `--import-web` like any web chat. Claude Code adds its own system prompt, so this is a third condition, apart from both the API and the web UI. The model versions are as the subagents reported them. The results are in `data/translations/open_direct_web_claude-{sonnet,haiku}-5-5-Claude-Code-subagent.{json,csv}` (prompt hash `963ef0d44f42`):

| | Sonnet 5.5 (39 replies) | Haiku 5.5 (39 replies) |
|---|---|---|
| ten in-range instructions: ok on the first try | 30/30 | 30/30 |
| modal fraction equals the intended one (15 cm → 0.68 against 0.682) | 10/10 | 10/10 |
| palm term used, over all ok replies | 37/39 | 24/37 |
| "crack", "5 cm", "close": reply | fraction 0.5, ok (9/9) | fraction 0.5, ok (7/9); no reward for "close" (2/9, invalid: no code block, or an empty one) |

Both models read the fractions correctly, including centimetres converted with the 22 cm travel. Agreement across the three rounds is mostly 2/3, because the weights vary while the fraction does not. For the three instructions outside the value's range, the prompt lists the allowed values, so the models clamp the fraction to the lowest allowed value, 0.5, instead of writing one outside it. The validator then marks those answers ok, since 0.5 is in the support. Only Haiku refused twice, for "close". So when the ranges are shown, the validator cannot catch these instructions: the translator still reports `ok` for a reward that opens the drawer 11 cm.

**Without the ranges.** The same subagent sampling was repeated on prompts exported with `--no-ranges` (`data/web/open_direct_noranges_per_instruction/`, prompt hash `b86abc5c0fef`). These prompts list the functions and their default weights but not the values the value was trained on. Results: `data/translations/open_direct_noranges_web_claude-{sonnet,haiku}-5-5-Claude-Code-subagent.{json,csv}`.

| | Sonnet 5.5 (39 replies) | Haiku 5.5 (39 replies) |
|---|---|---|
| ten in-range instructions: ok | 1/30 | 6/30 |
| fraction equals the intended one | 30/30 (modal 10/10) | 28/30 (modal 9/10: "most" → 0.75) |
| gripper term used (not in the support) | 37/39 | 31/39 |
| drawer weight outside 3-8 (all 10) | 27/39 | 1/39 |
| palm term used | 38/39, weight 5 or 3 | 33/39, weight 5 |
| "crack", "5 cm", "close" | out of support 9/9 (fraction 0.1-0.15, 0.23, 0) | out of support 9/9 (fraction 0.1, 0.23, 0) |

Without the limits, both models write the fraction they mean, so every instruction outside the value's range is caught by the validator, where with the ranges shown none was. The cost is that the in-range instructions fail too, for reasons unrelated to the fraction: almost every reply adds `set_gripper_reward("closed")` to grasp the handle, and Sonnet raises the drawer weight to 10. The only ok replies are Sonnet's "15 cm" in round 3 and six Haiku replies ("halfway", "three quarters", "11 cm" twice, "most" twice); for the other instructions `compare_open_llm.py` has no ok reward to run. Showing the ranges therefore trades detection of impossible instructions for usable rewards on possible ones.

**Evaluation.** `scripts/translate.py` draws 5 replies per instruction. Current Claude models take no temperature, so replies vary; the script reports how often they agree. It saves every request and reply to `data/translations/<task>_<template>_<model>.json`, plus a per-instruction `.csv` with the ok / out-of-support / invalid rates, the ok rate on the first try, agreement, the error of the drawer fraction and how often the palm term is used. Experiments read that file and never call the API. `scripts/compare_open_llm.py` runs each in-range instruction with four controllers:
* `LLM`: the most common ok reward the LLM wrote;
* `V + LLM`: the same reward with the value;
* `oracle`: the hand-written goal-only reward with the intended opening;
* `V + oracle`: the same with the value.

Episodes run their full length, so the final opening shows whether a half-open target is overshot. `success` uses the env's test with the 15 cm threshold scaled to the instruction. `on_target` means the final opening is within 3 cm of the intended one.

The translator, the validator, the prompts, the web export and import, and the comparison script are tested with canned replies (`tests/test_llm_translator.py`). Both clients were checked against a local stand-in for the APIs (Anthropic SDK 2.20, OpenAI SDK 3.66), with and without fallbacks. No translation has been run against the API yet; the results below use the subagent samples.

**Closed-loop results** (`results/open_llm/`, `hpc/compare_open_llm.sbatch`). The four subagent translation files were run with a task-B value retrained on the cluster with the same recipe and seed as above (round 40; demonstration correlation 0.98, every 5-round check opened the drawer, 7/8 at round 30). Every cell has 16 episodes from the same starts (`--seed 1`), at H = 3, 5 and 10, and runs the full 250 steps. Instructions outside the value's range ("crack", "5 cm", "close") are skipped, since there is no oracle for them, so the clamped 0.5 rewards for them were not run. Instructions that end up with the same reward give identical episodes ("open", "all the way", "reach back" and "as far" mostly do), so the counts below are over distinct rewards: one instruction per (intended opening, modal LLM reward). Episodes on target (final opening within 3 cm of the intended one), paired with `scripts/pair_open_llm.py`:

| translations | distinct rewards (with palm term) | controller | H = 3 | H = 5 | H = 10 |
|---|---|---|---|---|---|
| Sonnet, ranges shown | 9 (9) | LLM | **125**/144 | **139**/144 | 142/144 |
| | | V + LLM | 57/144 | 117/144 | 138/144 |
| | | V + oracle | 99/144 | 136/144 | 144/144 |
| Haiku, ranges shown | 7 (4) | LLM | 58/112 | 62/112 | 108/112 |
| | | V + LLM | 69/112 | 96/112 | 111/112 |
| | | V + oracle | 79/112 | 104/112 | 112/112 |
| Haiku, no ranges | 3 (1) | LLM | 14/48 | 16/48 | 46/48 |
| | | V + LLM | 33/48 | 43/48 | 48/48 |
| | | V + oracle | 36/48 | 44/48 | 48/48 |
| Sonnet, no ranges | 1 (0) | LLM | 0/16 | 0/16 | 15/16 |
| | | V + LLM | 14/16 | 15/16 | 16/16 |
| | | V + oracle | 14/16 | 15/16 | 16/16 |

The hand-written goal-only reward without the value (`oracle`) is on target in none of the ten in-range instructions at H = 3 and 5, and in 15–16 of 16 at H = 10.

* **What decides the result is whether the LLM adds the palm term.** Every Sonnet reward has it, like L2R's template; Haiku adds it to 4 of its 7 distinct rewards with the ranges shown. With it, the LLM's reward works without the value: on target in 125/144 (Sonnet) and 58/64 (Haiku's four) at H = 3. Without it, the reward is the goal-only reward (Haiku's "11 cm", "15 cm" and "most", and the no-ranges replies but one), so when its fraction is the intended one, `LLM` equals `oracle` and `V + LLM` equals `V + oracle` episode for episode.
* **Adding the value to a reward with the palm term lowers it at H ≤ 5.** Sonnet: 125 → 57 on target at H = 3 (+74/−6 for `LLM`, p < 10⁻¹⁵) and 139 → 117 at H = 5 (+26/−4, p < 10⁻⁴); Haiku's four: 58 → 33 (+27/−2, p < 10⁻⁵) and 62 → 53 (+11/−2, p = 0.02). They are level at H = 10. `V + LLM` stops short of the target: at H = 3 Sonnet's "most" ends at 13.4 cm against 17.6, "three quarters" at 12.3 against 16.5, a full opening at 18.1–20.2 against 22. Success, with the 15 cm threshold scaled to the instruction, drops less (Sonnet 140 → 119 at H = 3, level at H = 5). This is the same direction as V + L2R against L2R at H = 3 in the three-seed study, and it is not yet explained.
* **Against `V + oracle`**, `V + LLM` with Sonnet's rewards is on target less often at every horizon (57 against 99 at H = 3, p < 10⁻⁶; 117 against 136 at H = 5, p = 0.001; 138 against 144 at H = 10, p = 0.03). For Haiku the gap at H = 3 is not significant (69 against 79, p = 0.11).
* **The palm term makes the value hold the handle.** `V + oracle` never holds it, at any horizon. With Sonnet's rewards, `V + LLM` holds it in 84/144, 133/144 and 142/144 episodes at H = 3, 5 and 10, against 104, 101 and 106 for `LLM` alone.
* **Without the ranges** only a few rewards survive the validator, and all but Haiku's "three quarters" are goal-only rewards. There the value matters: Sonnet's "15 cm" goes from 0/16 to 14/16 on target at H = 3. Haiku's "most" read as 0.75 instead of 0.8 still ends within 3 cm (16.5–16.9 cm against 17.6).

**Where `V + LLM` falls short** (from the episodes above, rewards with the palm term). When the hand ends up holding the handle, `V + LLM` is on target about as often as `LLM` (0.65 against 0.87 at H = 3, 0.87 against 0.97 at H = 5). When it never holds it, `V + LLM` is on target in 0.28 at H = 3 (mean shortfall 8.3 cm) and 0.52 at H = 5 (7.3 cm), where `LLM` stays at 0.86–1.00 either way. Of Sonnet's 71 such episodes at H = 3, 27 open less than 10% of the target: the hand stays by the handle and never pulls. About 35 stop at 80–90%. `V + oracle` stalls about as often at H = 3 (28 of its 160 episodes open less than 2 cm), but it does not stop at 80–90%. A possible cause is that the value is wrong for ψ with the palm term at states where the hand is near the handle but not holding it: half of its training ψ have the palm weight at 0, and grasping states come only from the demonstrations. The diagnostic controller `V(palm 0) + LLM` tests this. It keeps the LLM's reward as the planner's stage cost but gives the value the same ψ with the palm weight at 0, which is ψ the value has seen more often. If the shortfall goes away, the value's palm-conditioned part is to blame; if it stays, the interaction of the palm stage cost with the value is.

**Result of the diagnostic** (episodes on target, rewards with the palm term, paired on the same starts):

| | H = 3 | H = 5 | H = 10 |
|---|---|---|---|
| Sonnet, ranges shown: `LLM` | 125/144 | 139/144 | 142/144 |
| Sonnet, ranges shown: `V + LLM` | 57/144 | 117/144 | 138/144 |
| Sonnet, ranges shown: `V(palm 0) + LLM` | **108/144** | **141/144** | **144/144** |
| Haiku, ranges shown: `LLM` | 58/64 | 62/64 | 63/64 |
| Haiku, ranges shown: `V + LLM` | 33/64 | 53/64 | 63/64 |
| Haiku, ranges shown: `V(palm 0) + LLM` | 42/64 | **64/64** | **64/64** |

Giving the value ψ with the palm weight at 0 fixes most of the shortfall: for Sonnet, +70/−19 against `V + LLM` at H = 3 (p = 5·10⁻⁸) and +27/−3 at H = 5 (p = 8·10⁻⁶). At H = 5 and 10 it matches or beats `LLM` alone. So the value's palm-conditioned part is the main cause: with the palm weight on, it undervalues pulling the drawer from near the handle. The stops at 80–90% disappear. What remains at H = 3 is the value's own short-horizon failure, which `V + oracle` shares: about 1 in 7 episodes never pull (22 of 160 with Sonnet's rewards, 28 of 160 for `V + oracle`), and `V(palm 0) + LLM` stays below `LLM` there (108 against 125 for Sonnet, p = 0.02). The hand also almost never holds the handle with `V(palm 0) + LLM` at H = 3 (2 of 160 episodes), so the planner opens the drawer by pushing against it rather than grasping. Retraining the value with more palm-weighted ψ near the handle, or always conditioning it on the goal terms only, are the two ways to act on this; neither has been tried.

So in this setting the LLM can write a reward that makes the value unnecessary, by adding the same term L2R adds; the value pays off when the LLM writes the goal alone. A reward that both adds the palm term and uses the value opens the drawer less far than either alone at H ≤ 5, unless the value is given ψ without the palm term.

## Task C: put the block in the drawer

The Panda picks up a block from the table and puts it in a drawer. The environment (`rloc/envs/panda_drawer_place.py`), a hand-written grasp-and-place controller, scripted demonstrations, value iteration, snapshot selection, held-out comparison and diagnostics are in place (`rloc/eval/place*.py`, `scripts/*_place*.py`). On 32 held-out episodes (`seed = 500`, real model), the value retrained with hand-orientation features (`v2_phase`, round 40, selected on `seed = 900` by a rule fixed in advance) raises `goal only` from `0/32` to `17/32` (53%) at `H = 10` and `L2R` from `0/32` to `18/32` (56%) at `H = 5`. At 22 ms per step, `V + L2R` at `H = 5` beats `L2R` at every horizon up to 139 ms per step (at most `4/32`); every controller fails at `H = 40`. The scripted controller places `32/32`. The first value (round 35) reached `10/32` and `13/32` at `H = 10`. Task C also runs from the states where task B's scripted controller stops, after the hand lets go of the handle and returns home. All task-C experiments leave the shared `assets/drawer.xml` unchanged.

| | |
|---|---|
| Scene | `assets/panda_drawer_place.xml`: task A's table and robot, a 5 cm block (the gripper opens to 8 cm, so task A's 8 cm block cannot be grasped), and the cabinet and drawer from `assets/drawer.xml`. |
| Drawer | `assets/drawer.xml` is a standalone include, meant to be shared with task B. Slide joint `drawer_slide` (0 = closed, 0.22 m = open, towards the robot), site `handle`, site `drawer_slot` (where the block should rest). |
| Start | Arm at home, gripper open, drawer open (`drawer_open_init`; 0 starts it closed, so task B comes first), block on the table right of the cabinet. |
| Control | u = 7 joint-target velocities, as in task A, plus a gripper command in [−1, 1] that moves the finger-opening target at 0.1 m/s. u = 0 holds arm and gripper. |
| Entities | `palm`, `block`, `drawer_slot`, `handle` (3-D) and `gripper`, `drawer_opening` (fractions in [0, 1], so `PositionTarget` covers L2R's gripper command and `set_joint_fraction_reward`). |
| Reward terms | `block_to_slot`, `palm_to_block`, `gripper`, `drawer_opening`, plus the fixed `upright`, `table_contact`, `cabinet_contact`, `effort`. Weights in `configs/panda_drawer_place.yaml`. |
| Success | Block resting on the drawer floor inside its walls, upright, not touched by the hand, for 0.5 s (optionally with the drawer closed again: `require_closed`). |

**Holding the block.** Unlike task A, the servo targets ramp linearly across the physics substeps of a control step instead of jumping at its start, as a real joint controller interpolates its setpoints. With a jump every 40 ms the moving arm jolts at each control step, and on the 5 ms planner model every jolt lets a held block slip a little. The scripted controller then placed 0–19% of the blocks there, against 100% with the ramp. Two more settings keep the block steady in the hand. The finger servo is 10× stiffer (`grip_kp` = 1000, about 25 N on the block instead of 2.5 N; set on the loaded model, `panda.xml` stays unmodified). The block's contacts have torsional friction (`condim` 4), otherwise it turns about the finger axis and tilts. An H = 5 MPPI step with 256 samples takes about as long as in task A (16 ms against 14 ms on 12 threads).

**Scripted controller and demonstrations.** `ScriptedPlaceController` is a state-feedback policy without memory. It reads the phase off the state (approach, descend, close, lift, carry, lower, release, retreat) and moves the palm one step towards that phase's waypoint with IK (`env.ik`), lining the fingers up with the block's faces. `collect_place_demos.py` runs it on 256 episodes on the planner model: 251 succeed (about 4.8 s each), giving 30,320 states. With block start yaws within ±45° it still places 97% of the blocks.

**Without a value the short-horizon MPC does not solve the task** (8 episodes, real model, 12 s):

| controller | H | success | grasped | lifted |
|---|---|---|---|---|
| goal only | 5 | 0/8 | 0/8 | 0/8 |
| L2R | 5 | 1/8 | 8/8 | 1/8 |
| L2R | 20 | 0/8 | 7/8 | 0/8 |

With the goal-only reward the arm never touches the block. The palm term of L2R brings the fingers to it, but the planner rarely lifts it.

**Value iteration** (`train_value_place.py`) uses task A's recipe (pessimistic 5-network ensemble, on-policy states with a replay buffer, closed-loop returns, demonstrations for 40% of each round's states, for the anchor states and for a fit before round 1). One round takes about 3.3 min on 12 CPU threads.

The initial 40-round run took 9,040 s including evaluation (`results/place_value/history.csv`). On its fixed eight training-monitor episodes (`goal only`, `H = 5`), round 30 succeeded in 1/8 episodes and round 40 in 0/8, while demonstration correlation remained ~0.98. Because 8 monitor episodes with `V + goal only, H = 5` understate performance, we ran a full evaluation and diagnostic suite on HPC (`n2c48m24`, 24 CPU threads) and locally without modifying `assets/drawer.xml`:

1. **Snapshot selection (`seed = 900`, 32 independent starts, real model, `results/place_hpc/selection.csv`)**: comparing rounds 30, 35 and 40 across `V + goal only` and `V + L2R` at `H = 5, 10`:
   * Round 35 is strongest overall, reaching **18/32 (56.2%)** with `V + L2R` at `H = 10` (30/32 sustained bilateral grasp, 28/32 lifted, 22/32 in drawer, 0 drops, median final distance 10.4 cm), vs `6/32` (18.8%) at round 30 and `14/32` (43.8%) at round 40.
   * With `V + goal only` at `H = 10`, round 35 reaches `9/32` (28.1%) vs `6/32` (r30) and `8/32` (r40). Most `V + goal only` failures stall between initial contact and sustained bilateral grasp (`14–19/32`), whereas 9/14 failures of `V + L2R` (r35, `H = 10`) already lifted the block above the slot (`5`) or into the drawer (`4`) before failing to lower/release cleanly.
2. **Held-out benchmark (`seed = 500`, 32 episodes, real model, `results/place_compare/parts/`)** using the selected `value_place_r35.pt`:

   | controller | H | success | sustained grasp | lifted | in drawer | dropped | median final dist |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | `scripted` | — | **32/32 (100%)** | 32/32 | 32/32 | 32/32 | 0 | 0.3 cm |
   | `goal only` | 5 | 0/32 (0%) | 0/32 | 0/32 | 0/32 | 0 | 42.2 cm |
   | `goal only` | 10 | 0/32 (0%) | 0/32 | 0/32 | 0/32 | 0 | 42.2 cm |
   | `L2R` | 5 | 0/32 (0%) | 31/32 | 7/32 | 0/32 | 2 | 20.1 cm |
   | `L2R` | 10 | 4/32 (12.5%) | 32/32 | 9/32 | 4/32 | 1 | 18.3 cm |
   | `V + goal only` (`r35`) | 5 | 4/32 (12.5%) | 9/32 | 7/32 | 4/32 | 3 | 26.3 cm |
   | `V + goal only` (`r35`) | 10 | 10/32 (31.2%) | 11/32 | 10/32 | 10/32 | 0 | 19.5 cm |
   | `V + L2R` (`r35`) | 5 | 9/32 (28.1%) | 23/32 | 20/32 | 12/32 | 4 | 13.5 cm |
   | `V + L2R` (`r35`) | 10 | **13/32 (40.6%)** | **28/32** | **24/32** | **15/32** | **0** | **12.5 cm** |

3. **Diagnostics and continuation ablations (all preserving `assets/drawer.xml`)**:
   * **Phase-stratified rollout diagnostics** (`diagnose_place_value.py`, `results/place_next/diagnostics/summary.csv`): `mppi_best` failed to match demonstration action windows in `close` and `release`, while the learned value ranked `hold` ahead of `demo` in `release` (`r30`, `goal_only`, `H = 5`). In `orientation_alias.json`, rotating the hand yaw by 45° (`arm_q` difference 0.78 rad) changed the 42-D `value_features` by at most `3.1e-5`.
   * **Longer full-episode rollouts** (`ablate_place_rollouts.py`, `rollout_steps = 50` vs `150` from r40, `seed = 900`, `V + goal only, H = 5`): r40 baseline was `6/32` (18.8%); continuing to r43 dropped to `3/32` (9.4%) with 50 steps and **`0/32` (0%)** with 150 steps (block contact fell from 87.5% to 43.8%, `loss` spiked from `0.0072` to `0.1568` and `demo_corr` dropped from `0.985` to `0.666` at r41 due to long wandering failure trajectories).
   * **Three-arm phase-stratified continuation** (`results/place_mid_demo/selection_seed900.csv`, r41–r45, `H = 10`): resetting the 40k replay buffer hurt grasp coverage (`reset_control` vs `control` at r45: `11/32` vs `15/32` `V + L2R`, `7/32` vs `11/32` `V + goal only`); adding 50% phase-stratified demo starts (`lift/carry/lower/release` equally) improved `V + L2R` over the reset control (`17/32` vs `11/32` at r45, converting `17/18` in-drawer episodes to success), but lost sustained grasp (`24/32` vs `30/32` for r35).
   * **Refined continuation** (`results/place_refined/selection_seed900_r4[2468].csv`, keeping the 40k buffer, `lr = 3e-4`, 37.5% phase-stratified starts, r41–r48): stabilized optimization (`loss` `0.004–0.010`, `bellman_mae` down to `0.477` at r48), but `demo_mae` drifted from `0.385` to `0.561` and `V + L2R` at `H = 10` scored `6/32` (r42), `12/32` (r44, r46) and `9/32` (r48) as `sustained_bilateral_contact` fell to `11/32` at r48 (`21/32` stalled after touching the block).
   * **Conclusion at that point**: `value_place_r35.pt` was the best task-C checkpoint. The remaining grasp-closure and post-release bottlenecks called for retraining from round 0 with hand orientation in `value_features` (item 4) rather than further continuation from round 40. CPU MuJoCo + MPPI accounts for ~94% of per-round time (`thread_benchmark.json`: `fit_step_s` = 0.021 s vs `mppi_step_s` = 0.555 s on 8 threads).
   * **Why r35 fails** (16 local starts, `seed = 700`, `H = 10`): every `V + goal only` failure tilts the hand beyond 45° (up to palm up) and never grasps, while no success passes 38°; most `V + L2R` failures carry the block over the drawer and then hold it 4–5 cm above the floor until the time limit, with the hand resting on the drawer front. The 42-D `place_v1` features contain no hand orientation, and 2 s rollouts from home rarely reach the release phase.
4. **Retraining from round 0** (`hpc/train_place_v2.sbatch`, 40 rounds per arm, three arms run in parallel):
   * `v2`: `place_v2` features (49-D) add the hand z axis, the hand–block yaw (4 values) and the hand's world yaw (2 values) to `place_v1`, from a torch forward kinematics (`PandaDrawerPlace.hand_rot`).
   * `_phase`: 37.5% of the on-policy rollouts start from demonstration states stratified over all 8 scripted phases, so rollouts reach carry, lower and release.
   * `_tilt`: a `hand_tilt` planner regularizer (outside ψ) in targets, rollouts and every evaluation of that arm.
   * **Selection rule, fixed before the runs:** replace r35 only if a candidate reaches at least `22/32` with `V + L2R` at `H = 10` on `seed = 900` (r35: `18/32`). Fourteen candidates were checked with `scripts/check_place_selection.py`: `v2_phase`, `v2_phase_tilt` and `v1_phase_tilt` at rounds 25/30/35/40, and r35 with the regularizer at weights 2 and 5. Only **`v2_phase` round 40** passes, with `V + L2R` at `24/32` and `V + goal only` at `19/32` (paired against r35: +11/−5, p = 0.21). The regularized arms trade one value controller for the other (`v1_phase_tilt` r40: `9/32` and `23/32`). The best of 14 is an optimistic estimate; `seed = 500` gives the reported numbers.
5. **Held-out horizon sweep at equal compute** (`seed = 500`, 32 episodes per cell, real model, one (controller, H) per array task of `hpc/compare_place.sbatch` in `cells` mode, merged by `scripts/merge_place_compare.py`). V is `v2_phase` round 40, unchanged from selection. `staged shaping` is a hand-written stage-dependent reward without a value, the counterpart of the toy problem's staged shaping. Compute is the wall-clock time per control step of one episode (`scripts/time_place.py`: median of 3 × 20 steps, Apple M2 Max, 12 threads). Successes out of 32 (ms per step):

   | controller | H = 1 | H = 2 | H = 3 | H = 5 | H = 10 | H = 20 | H = 40 |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | `goal only` | 0 (3) | 0 (6) | 0 (10) | 0 (16) | 0 (33) | 0 (68) | 0 (142) |
   | `L2R` | 0 (4) | 0 (7) | 1 (11) | 0 (19) | 4 (45) | 0 (80) | 0 (139) |
   | `staged shaping` | 5 (5) | 4 (9) | 11 (13) | 8 (21) | 9 (44) | 3 (84) | 0 (168) |
   | `V + goal only` | 0 (7) | 2 (11) | 3 (15) | 12 (21) | **17** (48) | 5 (80) | 0 (141) |
   | `V + L2R` | 0 (8) | 2 (12) | 5 (15) | **18** (22) | **17** (44) | 7 (73) | 0 (139) |
   | `scripted` | 32 at any H | | | | | | |

   * **Short horizon with V against long horizon without V, same reward** (exact McNemar test on the shared episodes): `V + L2R` at `H = 5` (22 ms) places 18/32. `L2R` without V places 0/32 at `H = 5` (19 ms; +18/−0, p < 0.001), 4/32 at `H = 10` (45 ms; +14/−0, p < 0.001) and 0/32 at `H = 40` (139 ms). `V + goal only` at `H = 10` (48 ms) places 17/32; `goal only` places 0/32 at every horizon up to 142 ms. A longer horizon does not replace the value: every controller places 0/32 at `H = 40`.
   * **Within the 40 ms control period** the best controller with V is `V + L2R` at `H = 5` (18/32) and the best without is `staged shaping` at `H = 3` (13 ms, 11/32): +9/−2, p = 0.065, not significant at 32 episodes. On 128 new episodes the same comparison is significant (item 7). `horizon_sweep_budget.csv` pairs every V cell with the best cell without V that takes no longer per step.
   * **Time over whole episodes.** The table above times the first 20 steps, while the arm moves through free space. Timed over whole 300-step episodes (`time_place.py --steps 300`, 3 repeats, the same laptop, `results/place_final/timing_latency.csv`), steps cost more, most likely because the planner's rollouts make contact once the hand reaches the block:

     | controller | H | first 20 steps (ms) | whole episode, mean (ms) | p99 (ms) | steps over 40 ms |
     |---|---:|---:|---:|---:|---:|
     | `V + L2R` | 3 / 5 / 10 | 15 / 22 / 44 | 14 / 28 / 57 | 59 / 68 / 124 | 19% / 10% / 93% |
     | `V + goal only` | 3 / 5 / 10 | 15 / 21 / 48 | 14 / 28 / 42 | 22 / 77 / 110 | 0% / 11% / 30% |
     | `staged shaping` | 3 / 5 / 10 | 13 / 21 / 44 | 16 / 25 / 63 | 42 / 53 / 91 | 2% / 16% / 98% |
     | `L2R` | 3 / 5 / 10 | 11 / 19 / 45 | 20 / 32 / 64 | 44 / 94 / 137 | 2% / 19% / 98% |

     * The comparisons above do not change. The best cell without V that takes no longer on average than `V + L2R` at `H = 5` (28 ms) is still `staged shaping` at `H = 3` (16 ms, 11/32). `L2R` without V needs 64 ms at `H = 10`.
     * "Within the 40 ms control period" holds on average only. On this laptop no controller at `H ≥ 5` finishes every step within 40 ms; `V + L2R` at `H = 5` misses 10% of them. Running it in real time would need a faster machine or fewer samples.
     * The three repeats follow different trajectories. One of the `V + L2R` `H = 3` repeats averaged 40 ms, against 14 ms for the other two.
   * **Against r35** on the same episodes: `V + L2R` 9 → 18 (`H = 5`) and 13 → 17 (`H = 10`); `V + goal only` 4 → 12 and 10 → 17.
   * **Furthest stage reached:** `goal only` never touches the block. `L2R` grasps in 30–32 of 32 episodes but rarely lifts. Most failures with V stop between touching and grasping the block (`V + L2R`, `H = 5`: 10 of 14; `V + goal only`, `H = 10`: 14 of 15), so grasping is the next bottleneck.
   * Outputs in `results/place_final/`: `horizon_sweep.csv` (summary), `horizon_sweep.episodes.csv` (per episode), `horizon_sweep_budget.csv`, and the figures below and `horizon_sweep.png` (success and ms per step against H).

   ![task C success against compute per control step](results/place_final/success_vs_compute.png)

   *Success against wall-clock time per control step (32 held-out episodes per point, 95% Wilson intervals). Along each line H = 1, 2, 3, 5, 10, 20, 40 from left to right. Solid lines use the learned value. At any vertical line, every controller has the same compute budget.*

   ![task C furthest stage reached](results/place_final/stages.png)

   *Furthest stage each held-out episode reached, at H = 3, 5 and 10.*
6. **Starting where task B stops** (`scripts/make_b_handoff.py`, `compare_place.py --starts-from`):
   * Task B's scripted controller (`main` at `4f10e2f`) opened the drawer in 32/32 episodes (`seed = 500`) to 18.6–19.1 cm and ended with the fingers closed on the handle. `data/handoff_b_scripted_seed500.json` keeps those end states (arm joints, fingers, finger target, drawer opening). Both tasks share the robot and `assets/drawer.xml`. Task C places the block as in its own `seed = 500` starts, so episodes pair with its own starts.
   * Starting C right there fails. With the hand still on the handle (`--handoff-exit hold`, 32 episodes on the cluster, `v2_phase` r40, `results/place_handoff_hold/`), scripted places 4/32, `staged shaping` 1–3/32 and `V + L2R` 0–5/32 at `H = 3, 5, 10`. Over these 7 cells that is 16 blocks, against 81 after the retreat home below (`V + L2R` `H = 5`: 1 against 11, +10/−0, p = 0.002). The drawer is not at its 22 cm stop, so it slides both ways, and the hand on its way to the block pushes it back to 0–13 cm, which hides the slot under the cabinet top. Opening the gripper and backing off 6 cm first (`let_go`, 8 local episodes, r35) does not help (`staged shaping` 1/8). A joint-space move to home pushes the drawer from 18 to 7 cm.
   * `--handoff-exit home` (the default) lets go, raises the palm to z = 0.68 m, above the cabinet top (0.55 m) and the open drawer's walls, moves it across to above the home pose and down, and then blends the joints to home. All 32 arms reach home (joint error < 0.007 rad) with the drawer still at 17.1–17.9 cm and the block untouched.
   * **Held-out run from task B's end states** (32 episodes per cell, `seed = 500`, `v2_phase` r40, cluster, `results/place_handoff/`). Block positions and planner seeds match the held-out sweep above, so each episode pairs with the same episode from task C's own start. Blocks placed out of 32, own start → after task B:

   | controller | H = 3 | H = 5 | H = 10 |
   |---|---:|---:|---:|
   | `goal only` | 0 → 0 | 0 → 0 | 0 → 0 |
   | `L2R` | 1 → 2 | 0 → 1 | 4 → 2 |
   | `staged shaping` | 11 → 5 | 8 → 9 | 9 → 9 |
   | `V + goal only` | 3 → 4 | 12 → 14 | 17 → 11 |
   | `V + L2R` | 5 → 0 | 18 → 11 | 17 → 15 |
   | `scripted` | 32 → 32 at any H | | |

   * No cell changes significantly (exact McNemar on the paired episodes; smallest p = 0.06 for `V + L2R` at `H = 3`, then 0.11–0.15 for `staged shaping` `H = 3`, `V + L2R` `H = 5` and `V + goal only` `H = 10`). Over all 16 cells, 115 blocks are placed after task B against 137 from task C's own starts, so success tends to be somewhat lower after B. The drawer is open by 17–18 cm instead of 22 cm, which accounts for about half of the drop (item 7).
   * The value still beats the same reward without it after task B: `V + L2R` places 11/32 at `H = 5` (22 ms) and 15/32 at `H = 10`. `L2R` places at most 2/32 at any of these horizons (+10/−1 against `L2R` at `H = 10`, p = 0.012; +14/−1 at equal `H = 10`, p = 0.001). `V + goal only` places 14/32 at `H = 5` against 0/32 for `goal only`. Against `staged shaping` the differences are not significant (`V + goal only` `H = 5` vs `staged shaping` `H = 5`: +11/−6, p = 0.33).
   * Earlier local check (16 episodes, own start → after task B): scripted 16 → 15, `staged shaping` `H = 3` 3 → 3, `V + L2R` `H = 5` 8 → 9 and `H = 10` 6 → 5, `V + goal only` `H = 10` 8 → 7.
7. **Checks fixed before running them** (written on 2026-12-09, before any of these episodes were run; each **Result** was added after the run):
   * **The same planner budget per step.** In the sweep above, the controllers without V get more time per step at longer horizons. Here `L2R` and `staged shaping` at `H = 10, 20, 40` get 1280 / H samples (128, 64, 32; `compare_place.py --num-samples`). Every horizon then simulates 1280 planner steps per control step, the same as `V + L2R` at `H = 5` with 256 samples; `V + L2R` also evaluates the value on top. Same 32 episodes of `seed = 500`. Each cell is paired with `V + L2R` at `H = 5`.
     * Wall-clock time, measured before the runs (whole episodes, `results/place_final/timing_budget.csv`): the same number of simulated steps costs more time at longer horizons, because each planner step has a fixed overhead. `L2R` takes 33, 35 and 41 ms at `H = 10, 20, 40`, and `staged shaping` 35, 40 and 63 ms, against 28 ms for `V + L2R` at `H = 5`. The controllers without V therefore get somewhat more time, not less.
     * **Result** (`results/place_budget/`): `L2R` places 1, 0 and 0 of 32 at `H = 10, 20, 40`, and `staged shaping` 4, 0 and 0, against 18/32 for `V + L2R` at `H = 5`. Paired, `V + L2R` wins +16/−2 against `staged shaping` at `H = 10` (p = 0.001) and +17/−0 or +18/−0 against each of the other five cells (p < 0.001). With 256 samples the same cells place 4, 0, 0 and 9, 3, 0.
   * **A fresh held-out seed.** `seed = 501`, 128 episodes per cell, `v2_phase` r40 unchanged, MPPI seed 1, real model, 300 steps. Cells: `L2R`, `staged shaping`, `V + goal only` and `V + L2R` at `H = 3, 5, 10`. Seed 501 has not been used for training, selection or any result in this README.
     * Primary test: `V + L2R` at `H = 5` against `staged shaping` at `H = 3`, the best cell without V inside the 40 ms period on `seed = 500`. Exact two-sided McNemar on the paired episodes, α = 0.05.
     * Secondary tests, reported without correction: `V + L2R` at `H = 5` against `L2R` at `H = 10` (the instructor's comparison) and against `staged shaping` at `H = 5` (the same time per step).
     * Everything else is descriptive. If the method changes after this, the next test needs another new seed.
     * **Result: the primary test passes** (`results/place_seed501/`). `V + L2R` at `H = 5` places 61/128 (48%, 95% CI 39–56%) and `staged shaping` at `H = 3` places 39/128 (30%, 23–39%): +40/−18, p = 0.005. This is one training seed of the value; with two more seeds the test does not pass (item 8).
     * Secondary: against `L2R` at `H = 10` (7/128), +58/−4, p < 0.001; against `staged shaping` at `H = 5` (43/128), +37/−19, p = 0.02.
     * All cells, successes out of 128:

       | controller | H = 3 | H = 5 | H = 10 |
       |---|---:|---:|---:|
       | `L2R` | 2 | 3 | 7 |
       | `staged shaping` | 39 | 43 | 25 |
       | `V + goal only` | 4 | 55 | **67** |
       | `V + L2R` | 13 | **61** | 56 |

     * `V + L2R` at `H = 5` succeeds less often than on `seed = 500` (48% against 56%), as expected for the cell that looked best there. Most failures with V again stop after touching the block (`V + L2R` at `H = 5`: 49 of 67).
   * **Whether the drawer opening explains the drop after task B.** Task C's own `seed = 500` starts, but with the drawer at 17.5 cm (`compare_place.py --drawer-opening 0.175`), the middle of the 17.1–17.9 cm that task B leaves after its retreat, instead of at its 22 cm stop. Same 16 cells as the handoff run, paired by episode with both.
     * If success at 17.5 cm drops about as much as after task B, the smaller opening explains the drop.
     * If it stays at the level of the own starts, the cause is elsewhere in the handoff. Little else differs: the arm returns to within 0.007 rad of home.
     * **Result: about half** (`results/place_drawer175/`). Over the 16 cells, task C's own starts place 137 blocks, the drawer at 17.5 cm 125, and the starts after task B 115. No single cell changes significantly (smallest p = 0.11).
     * The blocks lost at 17.5 cm are lost by the controllers with V: 72 → 59 over the six V cells, against 65 → 66 over the ten cells without V. Why the value controllers do worse with a less open drawer has not been tested.
     * From 17.5 cm to after task B, 10 more blocks are lost, 6 of them by `staged shaping` at `H = 3` (11 → 5, p = 0.11).
8. **Other training seeds** (fixed on 2026-12-09, before training). Every result above uses one value: `v2_phase` trained with `value.seed = 0`, picked from 14 candidates. To check that the recipe gives the result, and not only that one network, `v2_phase` is trained again from round 0 with `value.seed = 1` and `value.seed = 2` (`RLOC_TRAIN_SEED`). The seed changes the network's initial weights, the sampled states, the rollouts and ψ; the scripted demonstrations stay the same.
   * **Selection,** as for the first value but without a bar: for each seed, the round among 25, 30, 35 and 40 with the most `V + L2R` successes at `H = 10` on `seed = 900` (32 episodes). Ties go to the later round. Whether that round would also pass the original bar (22/32) is reported.
     * **Result** (`results/place_v2/v2_phase_s1/`, `results/place_v2/v2_phase_s2/`). Both seeds trained all 40 rounds with finite loss, with the same features and demonstration starts as seed 0; `training_config.json` records `value.seed` 1 and 2.
     * `V + L2R` at rounds 25, 30, 35 and 40: seed 1 places 12, 19, **20**, 17 of 32 and seed 2 18, 13, 22, **25** (seed 0: 21, 15, 14, 24).
     * Seed 1 takes **round 35** (20/32), below the original bar. Seed 2 takes **round 40** (25/32), above it. `V + goal only` at these rounds places 21/32 and 14/32 (seed 0 at round 40: 19/32).
     * Neighbouring rounds differ by up to 10 of 32 episodes (seed 0, rounds 35 and 40), so the round picked on 32 `seed = 900` episodes is an optimistic estimate; the `seed = 501` test decides.
   * **Test** on the `seed = 501` starts of item 7 (128 episodes, MPPI seed 1): `V + goal only` and `V + L2R` at `H = 3, 5, 10`, paired with the cells without V already run there. Nothing is chosen on `seed = 501`, so it stays a test set.
   * **Replication criterion:** a training seed replicates the result if `V + L2R` at `H = 5` places more blocks than `staged shaping` at `H = 3`, with exact McNemar p < 0.05 (the primary test of item 7). The comparison with `L2R` at `H = 10` is reported too. Both seeds are reported, whatever the outcome.
   * **Result: neither seed replicates the primary test** (`results/place_seed501_s1/`, `results/place_seed501_s2/`, paired with `scripts/pair_place_runs.py` on the same 128 episodes).
     * `V + L2R` at `H = 5` places 38/128 with seed 1 and 53/128 with seed 2 (seed 0: 61/128). Against `staged shaping` at `H = 3` (39/128): seed 1 +23/−24, p = 1.0; seed 2 +34/−20, p = 0.08.
     * Against `L2R` at `H = 10` (7/128) both still win: +36/−5 and +49/−3, p < 0.001.
     * Successes out of 128 on `seed = 501`, by training seed of the value:

       | value | `V + goal only`, H = 3 / 5 / 10 | `V + L2R`, H = 3 / 5 / 10 |
       |---|---:|---:|
       | seed 0, round 40 | 4 / 55 / 67 | 13 / 61 / 56 |
       | seed 1, round 35 | 0 / 40 / 64 | 3 / 38 / 85 |
       | seed 2, round 40 | 7 / 40 / 64 | 14 / 53 / 85 |

       Without V: `L2R` places 2 / 3 / 7 and `staged shaping` 39 / 43 / 25. Seeds 1 and 2 have the same totals in three cells, but not the same episodes (each differs from seed 0 by different counts). Every manifest of `place_seed501_s1` records the seed-1 checkpoint and every manifest of `place_seed501_s2` the seed-2 checkpoint, with different SHA-256 hashes.
     * At `H = 5`, seed 1 places fewer blocks than seed 0 (+23/−46, p = 0.008); seed 2 does not differ from seed 0 (+25/−33, p = 0.36).
     * Not fixed in advance: at `H = 10` both new values place 85/128 with `V + L2R`, more than seed 0 (+46/−17 and +44/−15, p < 0.001) and more than any cell without V (the best is `staged shaping` at `H = 5`, 43/128). Both were selected at `H = 10`. On the laptop `V + L2R` at `H = 10` takes 57 ms per step on average, longer than the 40 ms period.
     * **Reading.** The value's gain over `L2R` alone holds for all three training seeds at `H = 5` and `H = 10`. Its significant gain over the hand-written staged reward at `H = 5`, inside the control period, holds for seed 0 only: seed 2 points the same way without reaching p < 0.05, and seed 1 ties. With the new seeds the value helps most at `H = 10`, the horizon used for selection, which is slower than real time on this laptop.

### Rewards written by an LLM (task C)

The same translator as for tasks A and B, with task C's functions (`PlaceTask` in `rloc/llm/tasks.py`). Task C's ψ holds only term weights: `drawer_slot` is a fixed site (it moves with the drawer, but no term sets where it is). So the LLM chooses terms, not a target. The value supplies the stages; the reward only says where the block should end up.

| call | term | values the task-C value was trained on |
|---|---|---|
| `set_l2_distance_reward("block", "drawer_slot", weight=5)` | `block_to_slot` | required; weight 3–8 |
| `set_l2_distance_reward("palm", "block", weight=5)` | `palm_to_block` | left out (weight 0), or weight 2–8 |
| `set_gripper_reward("open" \| "closed", weight=5)` | `gripper` | not available: one fixed gripper target cannot say "close, then open again" |
| `set_joint_fraction_reward("drawer", fraction, weight=5)` | `drawer_opening` | not available: trained with it off (the drawer starts open) |

* **Names.** `"drawer_slot"` is the spatial target and `"drawer"` only the joint, as in task B. `set_l2_distance_reward("block", "drawer")` is invalid, not an alias: the validator's message says which name is meant, so with retry it costs one call, and on first tries the translation's `.csv` counts how often the names are confused (`drawer_name_confusion`).
* **Prompt.** The distance function names two terms here, so the coder prompt says "each term at most once" where tasks A and B say "each one at most once"; their prompts and prompt hashes are unchanged.
* The ψ of `goal only` and `L2R` built through the translator equals the hand-written one exactly (`tests/test_llm_translator.py`).

**Instructions** (`data/instructions/place.yaml`). Sixteen, each labelled with `truth.task` (`place` or `other`), the stages it spells out (`truth.stages`) and requirements the reward cannot express (`truth.needs`):
* four plain ("Put the block in the drawer", "Drop the block into the drawer", ...);
* five that spell out stages: grasp, lift, carry, lower, release, among them "Close your gripper on the block, then open it again once the block is inside the drawer". Lifting is part of placing, so these are supported, and the faithful reward is still goal only, with or without the palm term. They test whether the translator leaves the stages to the controller or writes them as a gripper term;
* four with a constraint the reward cannot express: a lift height ("about 10 cm off the table"), a place in the drawer ("at the back", "on its left side"), and "then close the drawer";
* three of another task ("Hand me the block", "Put the block on top of the cabinet", "Take the block out of the drawer").

An instruction is supported when `task` is `place` and `needs` is empty (`place_supported`); only those enter the closed-loop benchmark.

**Three levels of a translation** (`rloc/llm/fidelity.py`, `scripts/place_fidelity.py`):
* API validity: the reply parses into calls of the task's functions (else `invalid`);
* value compatibility: ψ in the value's training distribution (else `out_of_support`);
* semantic fidelity: for a supported instruction every ok reward is faithful. For an unsupported one, an ok reward is a **false acceptance**: it drops a constraint or substitutes the task. A false acceptance is **flagged** when the reply names the requirement it drops, **silent** otherwise. The validator cannot see this, so flags are annotated by hand: `--write-template` lists every ok reply to an unsupported instruction from all translation files together, shuffled and keyed by a hash, without model or file names. The rule was fixed before any reply was read: flagged only if the reply names the requirement it drops; a generic hedge is not a flag.

**Closed loop** (`scripts/compare_place_llm.py`, `rloc/eval/place_llm.py`, `hpc/compare_place_llm.sbatch`). Controllers: `LLM`, `V + LLM` and `V(palm 0) + LLM` for every ok reply (the last is `V + LLM` itself when the reply has no palm term), and the references `goal only`, `V + goal only` (the oracle: the same for every supported instruction, since ψ has no target), `L2R`, `V + L2R`, `V(palm 0) + L2R` and `V(palm w) + goal only`. The last four are a 2×2 with L2R's weights (slot 5, palm 5): the palm term in the planner's stage cost or not, and in the value's ψ or not. That separates the two ways the palm term can act, for example on the release.
* **Simulations.** Every distinct (stage-cost weights, value weights, H) is one cell, run once; each (instruction, reply, controller) keeps a pointer to its cell, and cells are shared across translation files. An LLM reward equal to goal only or L2R is the reference cell itself.
* **Episodes.** The held-out sweep's: `seed = 500` (32 starts), MPPI seed 1, real model, 300 steps, `v2_phase` round 40. `seed = 501` is kept for a confirmation.
* **Reproducibility.** The references are rerun, not reused. `--reference results/place_final/cells` compares them with the held-out sweep episode by episode (by the hash of each start state), not only in counts (`reproduction.csv`). On the laptop the same cell run twice gives identical episodes.
* **Rates.** *Conditional*: per instruction, the mean over its ok replies (instructions without one drop out). *Unconditional* (end to end): per instruction, the mean over all its replies, a reply that is not ok counting as failure. Then the mean over instructions. Stage outcomes (contact, sustained grasp, lifted, above the slot, in the drawer, released in the drawer, dropped) are weighted the same way; `release_failure_given_in_drawer` is the share of episodes that reached the drawer and still failed. The 2×2 is reported in counts (`two_by_two.csv`), including release failures among the episodes that reached the drawer.
* **Uncertainty.** The controllers share start states, and several rewards share them too, so intervals come from a two-level bootstrap: episodes, drawn once for both controllers of a comparison, and replies within each instruction (`comparisons.csv`). McNemar applies to two single cells (`rloc.eval.place_llm.paired`).

**Analysis fixed in advance** (2026-12-11, before any task-C reply was sampled).
* Primary comparison: `V + LLM` against `LLM` at `H = 5`, conditional on an ok translation. It is expected to pass, since `L2R` alone places 0–4 of 32 on `seed = 500`; it is the claim that the value makes the LLM's rewards work in task C.
* Secondary: `V + LLM` against `V + goal only` at `H = 5`: whether the LLM's reward loses anything against the hand-written one. A difference whose 95% interval lies within ±10 percentage points is read as no real loss; a non-significant difference alone is not.
* Also reported, without correction: the unconditional rates, the same comparisons at `H = 3` and `10`, `V(palm 0) + LLM` against `V + LLM`, and the 2×2.
* `seed = 500` is exploratory. A confirmation on `seed = 501` (128 starts) tests the primary and secondary comparisons as written here, with nothing chosen on `seed = 501`.
* Expected from tasks A and B, not tested: with the ranges hidden, most replies to the stage instructions add the gripper term and are out of support; with the ranges shown, "then close the drawer" and the location instructions get ok rewards that drop the constraint.

**Samples from Claude Code subagents.** Sampled as for tasks A and B. Each exported `per_instruction` prompt went to a fresh Sonnet 5.5 or Haiku 5.5 subagent that could read only that prompt file. That is 3 rounds × 16 instructions per model, run once with the trained ranges in the prompt (`data/web/place_direct_per_instruction/`, prompt hash `51bbed1e3ac8`) and once without (`--no-ranges`, `data/web/place_direct_noranges_per_instruction/`, prompt hash `69ec91248aef`). That makes 192 replies in all, imported with `--import-web`. Results: `data/translations/place_direct[_noranges]_web_claude-{sonnet,haiku}-5-5-Claude-Code-subagent.{json,csv}`; fidelity in `results/place_fidelity/{samples,instructions,overall}.csv`.

Replies (first tries; counts over 3 rounds × instructions):

| | Sonnet, ranges | Haiku, ranges | Sonnet, no ranges | Haiku, no ranges |
|---|---|---|---|---|
| supported instructions: ok (usable) | 27 / 27 | 27 / 27 | 0 / 27 | 3 / 27 |
| unsupported: false acceptance | 21 / 21 | 21 / 21 | 0 / 21 | 2 / 21 |
| of these, flagged / silent | 6 / 15 | 8 / 13 | – | 1 / 1 |
| unsupported: caught (out of support / invalid) | 0 | 0 | 20 / 1 | 19 / 0 |

* **Ranges shown: every reply passes the validator, all 96.** On the supported instructions, all 54 rewards are goal plus the palm term, and none is goal only. The stage instructions ("lift", "carry", "close your gripper on the block, then open it") get the same kind of reward as "Put the block in the drawer": no gripper term, which the ranges list as not available. The modal reward is slot 6, palm 4 (26 of 54). L2R's weights (slot 5, palm 5) appear 4 times, and the slot weights range over 5–8.
* **Omitted constraints are dropped silently, and substituted tasks are mostly flagged.** For the lift height, the place in the drawer and "then close the drawer" (24 replies with ranges), 22 rewards drop the requirement without saying so; 2 name it. For the other tasks ("hand me", "on top of the cabinet", "take it out", 18 replies), 12 say the reward sends the block to the drawer instead. So the false acceptances the validator cannot catch are mostly the quiet ones: the reply looks like a plain placement.
* **Ranges hidden: almost everything is out of support.** 74 of 96 replies add the gripper term and 51 the drawer joint, mostly at 1.0 (keep it open). 33 set the slot weight to 10. Haiku's three usable rewards are slot 5, palm 5. This repeats tasks A and B: without the ranges, the validator rejects the replies before the value can be misused, and it also rejects all the supported instructions.
* **Names.** No reply used `"drawer"` as the target (`drawer_name_confusion` 0 in all four files); "the drawer" as a joint was always `set_joint_fraction_reward("drawer", …)`.
* Both expectations written down before sampling held: the gripper term with the ranges hidden, and silent drops of "then close" and the location with the ranges shown.
* **Annotation.** The 44 ok replies to unsupported instructions were labelled by the written rule in a first pass by Claude, the same session that wrote the rule (`data/annotations/place_flags.yaml`; each entry's `note` says so). It is a mechanical rule here: all 15 replies with text outside the code name the requirement they drop, and the 29 without any are code only. A pass by a person has not been done.

**Closed-loop results** (`results/place_llm/`, `hpc/compare_place_llm.sbatch`, run on the cluster). The four translation files give 99 cells: 33 per horizon at H = 3, 5 and 10, with the references and the 2×2 shared with LLM rewards where the weights match. Each cell has 32 episodes on `seed = 500`. Success rates, sample-weighted over the nine supported instructions. With the ranges shown every reply is ok, so the conditional and unconditional rates are the same:

| controller | H = 3 | H = 5 | H = 10 |
|---|---:|---:|---:|
| `LLM` (Sonnet / Haiku) | 4% / 3% | 3% / 1% | 7% / 6% |
| `V + LLM` (Sonnet / Haiku) | 9% / 12% | **45% / 46%** | 48% / 43% |
| `V(palm 0) + LLM` (Sonnet / Haiku) | 12% / 16% | 39% / 42% | 45% / 42% |
| `goal only` | 0 / 32 | 0 / 32 | 0 / 32 |
| `L2R` | 1 / 32 | 0 / 32 | 4 / 32 |
| `V + goal only` | 3 / 32 | 12 / 32 | 17 / 32 |
| `V + L2R` | 5 / 32 | 18 / 32 | 17 / 32 |

* **Reproduction.** The reference cells match the held-out sweep episode by episode: 32 of 32 outcomes for each of `goal only`, `L2R`, `V + goal only` and `V + L2R` at H = 5 and 10 (`reproduction.csv`; the merged sweep file used, `results/place_compare/horizon_sweep.episodes.csv`, has no H = 3).
* **Primary comparison (fixed in advance): passes.** At H = 5, `V + LLM` against `LLM` is +41 points for Sonnet (95% interval +29 to +53) and +44 for Haiku (+31 to +57), from the two-level bootstrap over episodes and replies. Without the value, the LLM's rewards grasp the block in most episodes (sustained contact in 90%) but lift it in only 14–20% and place it in 1–3%, as `L2R` does.
* **Secondary comparison (fixed in advance): not shown either way.** `V + LLM` against `V + goal only` at H = 5 is +7 points for Sonnet (−12 to +26) and +8 for Haiku (−9 to +25). The point estimates favour the LLM's rewards, but the intervals do not lie within ±10 points, so by the rule written down before sampling this is not evidence of "no real loss". It goes to the `seed = 501` confirmation as planned.
* **Against `V + L2R`.** `V + LLM` is 11–12 points lower at H = 5 (Sonnet −28 to +5, Haiku −30 to +8). With the value, the LLM's distinct rewards place 11–17 of 32 at H = 5, except slot 6, palm 8 (one reply, 8 of 32); the modal reward, slot 6, palm 4 (26 replies), places 15. L2R's weights, slot 5, palm 5, place 18, the top of that range. So the weights matter somewhat, and the hand-written ones happen to be at the top; single cells of 32 episodes differ by a few episodes from noise alone.
* **H = 3** is too short for all of them (at most 16%), as in the held-out sweep.
* **`V(palm 0) + LLM`** is within 1–5 points of `V + LLM` at every horizon (intervals about ±20 points), as in task A: feeding the value ψ without the palm term costs little.
* **The 2×2 (L2R's weights), and release.** Successes out of 32 (palm in the stage cost / in the value's ψ):

  | H | neither (`V + goal only`) | value only (`V(palm w) + goal only`) | stage cost only (`V(palm 0) + L2R`) | both (`V + L2R`) |
  |---:|---:|---:|---:|---:|
  | 5 | 12 | 13 | 14 | 18 |
  | 10 | 17 | 20 | 16 | 17 |

  No pairing differs significantly (McNemar p ≥ 0.23). The release concern does not show: in all 12 cells at most 1 episode reaches the drawer and never lets go (`in_drawer_never_released`). Failures stop earlier, between touching the block and a sustained grasp or lift, as in the held-out sweep.
* **Ranges hidden.** Sonnet had no usable reward, so its end-to-end rate is 0 at every horizon. Haiku's three usable replies (slot 5, palm 5, the same as L2R) give an end-to-end `V + LLM` rate of 6% at H = 5 (56% conditional). Without the ranges the translator fails before the controller can help.

**Confirmation on `seed = 501`** (`results/place_llm_seed501/`). 128 starts, H = 5, the controllers `LLM`, `V + LLM` and `V + goal only` only: 21 cells. Nothing was chosen on these starts. The cells shared with item 7 give the same counts out of 128 as there: `L2R` 3, `V + goal only` 55, `V + L2R` 61. They were checked by count only, because item 7's episode files are not on this machine.

| | `LLM` | `V + LLM` | `V + goal only` | `V + LLM` − `LLM` | `V + LLM` − `V + goal only` |
|---|---:|---:|---:|---|---|
| Sonnet | 4% | 34% | 43% | +30 (+24 to +36) | −9 (−19 to +0.5) |
| Haiku | 4% | 37% | 43% | +33 (+26 to +40) | −6 (−16 to +4) |

* **Primary comparison: confirmed.** The value adds 30 points (Sonnet) and 33 points (Haiku) to the LLM's rewards, with both intervals well above zero.
* **Secondary comparison: not shown either way, again.** The point estimates have turned negative: −9 and −6 points, against +7 and +8 on `seed = 500`. The intervals reach about −19 and −16 points below and about 0 to +4 above. They do not lie within ±10 points, so there is no evidence of "no real loss". Neither interval excludes zero, so there is no clear loss either. The `seed = 500` lead over `V + goal only` did not hold up.
* **Where the shortfall comes from: the weights the LLM picks.** With the value, each distinct reward against `V + goal only` (55 of 128), exact McNemar, uncorrected:
  * L2R's weights, slot 5, palm 5 (4 replies), place 61 (+34/−28, p = 0.53). Every other reward places fewer (35–52).
  * The modal reward, slot 6, palm 4 (26 replies), places 45 (+20/−30, p = 0.20).
  * The rewards with slot weight 7 or 8 place 35–42, and the two with one or three replies each (slot 7, palm 4 and slot 8, palm 3) are significantly worse (35 each, p = 0.02).

  With the ranges shown, the LLMs never picked goal only and mostly picked slot weights above 5. The value was trained across 3–8, but the weights nearest the hand-written ones do best.
* **Release.** Release failures stay rare except at palm weight 8. In the slot 6, palm 8 cell (one reply), 14 of the 61 episodes that reach the drawer never let go, against at most 2 for the other rewards. A heavy palm term in both the stage cost and the value does keep the hand on the block, as feared, but only at the edge of the range.
* **Without the value**, the LLM's rewards keep a grip in 89–98% of episodes but lift the block in only 15–30% and place it in 1–6%, as `L2R` does (3 of 128).
* **Ranges hidden.** Haiku's three usable replies place 48% with the value (conditional) but 5% end to end. Sonnet had no usable reward.

Status: the closed loop on `seed = 500` and the `seed = 501` confirmation are done. The primary comparison holds on both. The secondary comparison is unresolved: `V + LLM` against `V + goal only` is +7 or +8 points on `seed = 500` and −9 or −6 on `seed = 501`, with intervals too wide on both.

## Setup and reproduction

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q
```

```bash
.venv/bin/python scripts/exact_dp_keydoor.py   # exact value + horizon study      (~5 s)
.venv/bin/python scripts/run_baselines.py      # sampling-MPC baselines          (~40 s)
.venv/bin/python scripts/train_value.py        # value for one goal + evaluation (~3 min)
.venv/bin/python scripts/train_value.py --goal-mode random   # goal-conditioned value (~17 min)
.venv/bin/python scripts/compare_controllers.py              # controller comparison + horizon sweep (~3 min)
.venv/bin/python scripts/train_value_l2r.py --seed 0          # value for the L2R reward (~15 min alone; also seeds 1, 2)
.venv/bin/python scripts/compare_l2r.py --episodes 50 --out results/keydoor_l2r_ep50   # L2R / V + L2R sweeps, section 4's episodes (~6 min)
.venv/bin/python scripts/compare_l2r.py                       # the same on 100 episodes (~12 min)
```

Task A (Panda):

```bash
.venv/bin/python scripts/run_push.py --controller L2R --horizon 15   # a few episodes of one controller
.venv/bin/python scripts/collect_push_demos.py                      # long-horizon demonstrations (~1 h)
.venv/bin/python scripts/train_value_push.py                        # value for task A (needs the demonstrations)
.venv/bin/python scripts/eval_push_snapshots.py checkpoints/value_push_r*.pt   # pick the round to report
.venv/bin/python scripts/compare_push.py --controllers "goal only,L2R,push-point"   # baselines only (~75 min)
.venv/bin/python scripts/compare_push.py                            # all controllers (needs the value)
.venv/bin/python scripts/make_push_videos.py --ckpt checkpoints/value_push_ens_r20.pt   # demo videos (needs [video])
```

Task B (Panda):

```bash
.venv/bin/python scripts/run_open.py --controller scripted --episodes 8    # hand-written grasp and pull
.venv/bin/python scripts/run_open.py --controller L2R --horizon 20 --episodes 8 --summary results/open_runs/L2R_H20.json
.venv/bin/python scripts/collect_open_demos.py                            # scripted demonstrations (~10 s)
.venv/bin/python scripts/train_value_open.py                              # value for task B (needs the demonstrations)
.venv/bin/python scripts/run_open.py --controller "V + goal only" --horizon 5 --ckpt checkpoints/value_open.pt
.venv/bin/python scripts/compare_open.py                                   # controller comparison + horizon sweep
```

Task B with LLM-written rewards (needs `uv pip install --python .venv/bin/python -e ".[llm]"`; for Anthropic models `ant auth login` or `ANTHROPIC_API_KEY`, for other providers the variable the profile's `api_key_env` names):

```bash
.venv/bin/python scripts/translate.py --dry-run --template l2r        # print the prompts, call nothing
.venv/bin/python scripts/translate.py --template direct --samples 5   # writes data/translations/open_direct_claude-opus-5-5.json
.venv/bin/python scripts/translate.py --template l2r --samples 5
.venv/bin/python scripts/translate.py --llm sonnet --no-fallbacks             # another Claude model, fallbacks off
.venv/bin/python scripts/translate.py --llm openai --model <model name>       # any OpenAI-compatible API (OPENAI_API_KEY)
.venv/bin/python scripts/translate.py --export-web                            # no API: prompts for a web chat UI
.venv/bin/python scripts/translate.py --import-web data/web/open_direct_per_instruction --model "<model the UI showed>"
.venv/bin/python scripts/compare_open_llm.py --translations data/translations/open_direct_claude-opus-5-5.json --horizons 3,5
.venv/bin/python scripts/translate.py --task push --export-web                # task A: prompts for a web chat UI
.venv/bin/python scripts/compare_push_llm.py --translations data/translations/push_direct_web_<model>.json --horizons 3,5,10
```

On the cluster, `hpc/compare_open_llm.sbatch` runs `compare_open_llm.py` as an array: task 0 runs `oracle` and `V + oracle` once, and task k runs `LLM` and `V + LLM` for the k-th translation file (by default every `data/translations/open_*.json`; `RLOC_LLM_FILES` picks others). `RLOC_LLM_TASK=push` runs task A instead (`compare_push_llm.py`, files `data/translations/push_*.json`, output `results/push_llm/`). All cells use the same seed, so episodes pair across files:

```bash
bash hpc/compare_open_llm.sbatch list                                        # cells and the --array range
sbatch --array=0-<N> -A <account> -p <partition> --dependency=afterok:<train jobid> hpc/compare_open_llm.sbatch
```

The paired counts in [Rewards written by an LLM](#rewards-written-by-an-llm) come from `results/open_llm/*/episodes.csv`:

```bash
.venv/bin/python scripts/pair_open_llm.py                 # on target; --metric success or grasped
```

The diagnostic `V(palm 0) + LLM` (the value fed ψ with the palm weight at 0) runs only on rewards with the palm term, into its own folder. Only array tasks whose file has such a reward have work, so with the four subagent files that is tasks 1, 3 and 4 (`list` shows the order):

```bash
RLOC_LLM_CONTROLLERS='V(palm 0) + LLM' RLOC_LLM_OUT=results/open_llm_palm0 bash hpc/compare_open_llm.sbatch list
RLOC_LLM_CONTROLLERS='V(palm 0) + LLM' RLOC_LLM_OUT=results/open_llm_palm0 sbatch --array=1,3,4 -A <account> -p <partition> hpc/compare_open_llm.sbatch
.venv/bin/python scripts/pair_open_llm.py --palm0 results/open_llm_palm0
```

* Task B settings live in `configs/panda_drawer_open.yaml`. `compare_open.py` runs goal only, L2R, staged shaping (hand-written stage logic: reach the handle, close on it, then let the drawer term pull) and the two "V + …" controllers; `--merge DIR...` combines partial runs as for task A. `run_open.py` and `compare_open.py` take `--require-grasp` to also require the handle held; `--trace` saves the trajectories and controls.

Task C (Panda):

```bash
.venv/bin/python scripts/run_place.py --controller scripted --episodes 8   # hand-written grasp and place
.venv/bin/python scripts/collect_place_demos.py                           # scripted demonstrations (~20 s)
.venv/bin/python scripts/train_value_place.py                             # value for task C (needs the demonstrations)
.venv/bin/python scripts/eval_place_snapshots.py checkpoints/value_place_r*.pt --controllers "V + goal only,V + L2R" --horizons 5,10
.venv/bin/python scripts/compare_place.py --ckpt checkpoints/value_place_r35.pt --controllers "scripted,goal only,L2R,V + goal only,V + L2R" --horizons 5,10 --episodes 32 --seed 500
.venv/bin/python scripts/diagnose_place_value.py                          # phase-stratified demo vs MPPI vs hold check
.venv/bin/python scripts/check_place_selection.py results/place_v2        # seed-900 selection of the retrained snapshots against r35
.venv/bin/python scripts/time_place.py --ckpt checkpoints/value_place_v2_r40.pt --out results/place_final/timing.csv   # ms per step; keep the machine idle
.venv/bin/python scripts/merge_place_compare.py results/place_final/cells --out results/place_final --timing results/place_final/timing.csv --stage-h 3 5 10
.venv/bin/python scripts/compare_place.py --ckpt checkpoints/value_place_v2_r40.pt --starts-from data/handoff_b_scripted_seed500.json --controllers "scripted,V + L2R" --horizons 5,10 --seed 500 --out results/place_handoff
.venv/bin/python scripts/time_place.py --controllers "L2R,staged shaping" --horizons 10,20,40 --rollout-budget 1280 --steps 300 --out results/place_final/timing_budget.csv   # 1280 / H samples per cell
.venv/bin/python scripts/pair_place_runs.py results/place_final/cells results/place_handoff/cells   # two runs, cell by cell, paired by episode
.venv/bin/python scripts/pair_place_runs.py results/place_final/cells results/place_budget/cells --cell "V + L2R@5"   # one cell against every cell of another run
.venv/bin/python scripts/translate.py --task place --export-web                        # task C prompts for web chats / subagents
.venv/bin/python scripts/translate.py --task place --import-web data/web/place_direct_per_instruction --model "<model>"
.venv/bin/python scripts/place_fidelity.py --translations data/translations/place_*.json --write-template data/annotations/place_flags.yaml
.venv/bin/python scripts/place_fidelity.py --translations data/translations/place_*.json --annotations data/annotations/place_flags.yaml
.venv/bin/python scripts/compare_place_llm.py --translations data/translations/place_*.json --reference results/place_final/cells
```

* Task C settings live in `configs/panda_drawer_place.yaml`. `train_value_place.py --set key=value ...` overrides `value.*` settings for quick runs.
* The selected value is `results/place_v2/v2_phase/checkpoints/value_place_r40.pt` on the cluster (copied locally to `checkpoints/value_place_v2_r40.pt`; checkpoints are not tracked by git).
* The held-out sweep runs one cell per array task: `RLOC_COMPARE_MODE=cells RLOC_COMPARE_OUT=results/place_final RLOC_COMPARE_CKPT=<value> bash hpc/compare_place.sbatch list` prints the cells and the `--array` range for `sbatch`. `RLOC_COMPARE_CONTROLLERS` and `RLOC_COMPARE_HORIZONS` restrict the grid; `RLOC_COMPARE_STARTS=data/handoff_b_scripted_seed500.json` (with a separate `RLOC_COMPARE_OUT`) starts from task B's end states, and `RLOC_COMPARE_HANDOFF_EXIT` picks `hold`, `let_go` or `home`. `RLOC_COMPARE_SEED`, `RLOC_COMPARE_EPISODES`, `RLOC_COMPARE_DRAWER` (drawer opening of task C's own starts, metres), `RLOC_COMPARE_SAMPLES` and `RLOC_COMPARE_ROLLOUT_BUDGET` (each cell gets budget / H samples) are described at the top of `hpc/compare_place.sbatch`; each such run needs its own `RLOC_COMPARE_OUT`.
* `data/handoff_b_scripted_seed500.json` was made by running task B's `scripts/run_open.py --controller scripted --episodes 32 --seed 500 --trace` from an export of `main`, then `scripts/make_b_handoff.py`; the script's docstring has the commands.
* Task A settings live in `configs/panda_push.yaml`. The "V + …" controllers in `compare_push.py` need the checkpoint `checkpoints/value_push.pt` from `train_value_push.py`.
* `compare_push.py --merge DIR...` combines runs made separately (e.g. baselines now, value controllers later) into one table and figure set. The results above come from `--controllers "goal only,L2R,push-point" --out results/push_compare/parts/baselines` and `--controllers "V + goal only,V + L2R" --ckpt checkpoints/value_push_ens_r20.pt --out results/push_compare/parts/value_ens_r20`, merged into `results/push_compare`.
* `run_push.py --video out.mp4` and `make_push_videos.py` need the optional extra (`uv pip install --python .venv/bin/python -e ".[video]"`). `--viewer` replays an episode in the MuJoCo viewer.
* Settings live in `configs/keydoor.yaml`. The goal-conditioned settings are under `value.random_goals`, and the comparison settings under `compare`.
* `compare_controllers.py` needs the goal-conditioned checkpoint from the previous command.
* Outputs go to `results/keydoor_value/`, `results/keydoor_value_goals/`, `results/keydoor_compare/`, `results/keydoor_l2r_ep50/` and `results/keydoor_l2r/`. The L2R settings are under `l2r`; `compare_l2r.py` needs `checkpoints/value_keydoor_l2r_seed{0,1,2}.pt` (`--seeds` picks others).
* Trained values go to `checkpoints/value_keydoor_{fixed,random}.pt`.
* `train_value.py --eval-only` re-evaluates a saved checkpoint.

> **macOS note.** `~/Desktop` is synced by iCloud, which marks files in `.venv` as hidden. Python 3.11 then skips the editable-install `.pth` file and `import rloc` fails outside the repo root. The scripts and pytest add the repo root to `sys.path` themselves. For other entry points, run from the repo root or set `PYTHONPATH=.`.

## Running on an HPC cluster

Everything runs on CPUs: MuJoCo rollouts use a thread pool, and torch only evaluates small networks. The `hpc/` folder has SLURM job scripts. Submit them from the repo root.

**One-time setup** on a login node, after cloning:

```bash
bash hpc/setup_env.sh
```

* It creates `.venv` with Python 3.11, CPU-only torch and this package, then runs the tests.
* It uses `uv`, which can download Python 3.11 itself.
* If your cluster needs modules first, set them, e.g. `export RLOC_MODULES="python/3.11"`.

**Train the task-A value.** First collect the demonstrations (resumable like training), then train:

```bash
sbatch hpc/collect_push_demos.sbatch
```


```bash
sbatch hpc/train_value_push.sbatch
```

* The job runs with 24 CPUs for up to 8 h. Edit the `#SBATCH` lines for your cluster.
* After every round it writes `checkpoints/value_push.pt` (the network) and `checkpoints/value_push.resume.pt` (the full training state).
* At every evaluated round k it also keeps a copy of the network, `checkpoints/value_push_r<k>.pt`. Training can swing back and forth, so the last round is not always the best; score them with `scripts/eval_push_snapshots.py` (or `hpc/eval_push_snapshots.sbatch`), which runs each one on 32 episodes that are not in the comparison set, then report the best with `compare_push.py --ckpt`.
* The script runs with `--resume`. If the job hits its time limit, submitting it again continues from the last finished round. To queue a continuation automatically: `sbatch --dependency=afterany:<jobid> hpc/train_value_push.sbatch`.

**Comparison:**

```bash
bash hpc/submit_compare.sh
```

* This submits an array with one controller per task, plus a merge job that runs when all array tasks have finished.
* Results go to `results/push_compare/`.
* To start only after training has finished: `RLOC_AFTER=<train jobid> bash hpc/submit_compare.sh`.
* Every array task uses the same episodes, because they depend only on the config's seed.
* Each task saves after every (controller, horizon) run, so a task that times out keeps what it finished.

**Training seeds of the task-A value on the held-out region.** Two more seeds of the same recipe and demonstrations (seed 0 is `checkpoints/value_push_ens*.pt`), then every controller on new episodes with targets in the held-out box:

```bash
sbatch -A <account> -p <partition> --export=ALL,RLOC_TRAIN_SEED=1 hpc/train_value_push.sbatch
sbatch -A <account> -p <partition> --export=ALL,RLOC_TRAIN_SEED=2 hpc/train_value_push.sbatch
sbatch -A <account> -p <partition> hpc/eval_push_seeds.sbatch      # 9 cells, one per array task
.venv/bin/python scripts/pair_push_runs.py results/push_seeds/parts --plot results/push_seeds/seeds.png
```

Without `sbatch`, one `nohup` command runs all of it in order (see below). `RLOC_TRAIN_SEED` writes to `results/push_value_s<seed>/`. `hpc/eval_push_seeds.sbatch` runs goal only, L2R, push-point and both "V + …" controllers with each seed's value, and takes `RLOC_EVAL_SEED` (1), `RLOC_EVAL_EPISODES` (64), `RLOC_EVAL_HORIZONS` (3,5,10), `RLOC_EVAL_SETS` (`held-out`), `RLOC_EVAL_ROUND` (20) and `RLOC_EVAL_OUT` (`results/push_seeds`). `compare_push.py --seed` draws new episodes and `--sets` picks the unseen or held-out set; every run writes `episodes.csv` for `pair_push_runs.py` (Wilson intervals and McNemar tests, as for task B).

**Task C.** Retrain one value arm (40 rounds, about 3 h on 24 CPUs), then score its snapshots on the selection starts:

```bash
J=$(sbatch --parsable -A <account> -p <partition> --export=ALL,ARM=v2_phase hpc/train_place_v2.sbatch train)
```

```bash
sbatch -A <account> -p <partition> --export=ALL,ARM=v2_phase --dependency=afterok:$J --array=0-3 hpc/train_place_v2.sbatch eval_array
```

```bash
.venv/bin/python scripts/check_place_selection.py results/place_v2
```

Then run the held-out sweep, one (controller, H) cell per array task. `list` prints the cells and the `--array` range:

```bash
RLOC_COMPARE_MODE=cells RLOC_COMPARE_OUT=results/place_final RLOC_COMPARE_CKPT=results/place_v2/v2_phase/checkpoints/value_place_r40.pt bash hpc/compare_place.sbatch list
```

* Submit with `sbatch --array=0-<N-1> -A <account> -p <partition> hpc/compare_place.sbatch`, with the same variables set. Merge with `scripts/merge_place_compare.py`.
* Cells planned with different sample counts (`RLOC_COMPARE_ROLLOUT_BUDGET`) do not merge into one table. Pair them with other runs with `scripts/pair_place_runs.py` instead.
* Set the variables on the same line as the command (`RLOC_COMPARE_MODE=cells ... bash hpc/compare_place.sbatch list`), not with a separate `export` that can be skipped. Without `RLOC_COMPARE_MODE=cells`, `list` is not recognised, and the script runs the comparison.
* The arms, stages and variables are described at the top of each script.
* `RLOC_TRAIN_SEED=<s>` in the `--export` of both the `train` and the `eval_array` job trains the arm with `value.seed = s` into `results/place_v2/<arm>_s<s>/`.
* `train` resumes from the last finished round when resubmitted. Resubmit a failed round by hand. Combining an `afternotok` retry job with `afterok:A?afterok:B` dependencies made Slurm cancel the evaluation array tasks that had not yet started.
* Don't `git pull` while comparison cells are queued or running. Each cell reads the code when it starts, and the merge refuses runs whose source hashes differ.

**Without `sbatch`** (e.g. in an interactive or Open OnDemand session on a compute node), run the same scripts with `bash` from the repo root:

```bash
nohup bash hpc/collect_push_demos.sbatch >> logs/push_demos.log 2>&1 &
```

```bash
nohup bash hpc/train_value_push.sbatch >> logs/train_push.log 2>&1 &
```

Task A's value seeds 1 and 2, then the held-out test (finished eval cells are skipped when rerun):

```bash
mkdir -p logs; nohup bash -c 'for s in 1 2; do RLOC_TRAIN_SEED=$s bash hpc/train_value_push.sbatch; done; for i in 0 1 2 3 4 5 6 7 8; do SLURM_ARRAY_TASK_ID=$i RLOC_EVAL_SEED=1 RLOC_EVAL_EPISODES=64 RLOC_EVAL_HORIZONS=3,5,10 RLOC_EVAL_OUT=results/push_seeds bash hpc/eval_push_seeds.sbatch; done' >> logs/task_a_seeds.log 2>&1 &
```

* The `#SBATCH` lines are then ignored. The run uses the session's CPUs and stops when the session ends; running the same command again continues from the last finished round (or chunk of demonstrations). `>>` appends, so the log keeps the earlier rounds.
* Don't run it on a login node.

**Details:**

* **Thread count.** The scripts use the job's allocation (`SLURM_CPUS_PER_TASK`), not the node's total core count. Override with `--threads N` or `RLOC_THREADS=N`. See `rloc/runtime.py`.
* **Headless.** `hpc/common.sh` sets `MUJOCO_GL=egl` and `MPLBACKEND=Agg`, and limits BLAS/OpenMP to one thread each so they don't compete with the rollout pool.
* **Outputs.** Job logs go to `logs/`. Only the `.png` figures under `results/` are tracked by git. Copy checkpoints and CSVs back with `rsync` or `scp`.
* **Timings.** The `ms / step` numbers in this README are from a 10-core laptop and scale with the CPUs a job gets.

## Continuous integration

Every pull request into `main` runs [`.github/workflows/ci.yml`](.github/workflows/ci.yml) on a headless Ubuntu runner (about 2 minutes):

* `ruff check .`, limited to errors that crash at runtime (syntax errors, undefined names). Style is not checked.
* `pytest -q` with CPU-only torch.
* `python scripts/<each>.py --help`, so broken imports or arguments in the scripts are caught.

To run the same checks locally:

```bash
.venv/bin/ruff check .
.venv/bin/python -m pytest -q
```

The runner has no display. MuJoCo renders offscreen through EGL (`MUJOCO_GL=egl`) and matplotlib uses the Agg backend. Plain `import mujoco` is fine anywhere. The interactive viewer must stay opt-in: import `mujoco.viewer` only inside the code behind a `--viewer` flag that is off by default, and never from a module under `rloc/`. `tests/test_headless.py` fails if importing `rloc` loads the viewer.

## Layout

```
rloc/
  core/
    reward_api.py   L2R-style reward: named residual terms, psi = [w, params] per term
    mppi.py         batched sampling MPC (MPPI / predictive sampling), knots, terminal cost
    value_net.py    V(x, psi) = 1/2 ||r(x, psi)||^2, tanh MLP, fixed input normalisation; pessimistic ensemble
    fvi.py          fitted value iteration: MPC targets, anchor, on-policy states, replay buffer
    demos.py        long-horizon demonstrations: seed states, relabelled costs, anchor states
  envs/
    base.py         BatchedEnv interface (step, entity_pos, sample_states)
    keydoor2d.py    toy environment (pure torch, batched)
    keydoor2d_dp.py exact grid value iteration, oracle terminal cost
    panda_push.py   task A: Franka Panda pushes a block (MuJoCo, batched with mujoco.rollout)
    panda_drawer_open.py   task B: Franka Panda opens the drawer by its handle (gripper control, IK helper)
    panda_drawer_place.py  task C: Franka Panda puts a block in a drawer (gripper control, drawer, IK helper)
  runtime.py        CPU allocation (SLURM-aware), atomic checkpoint saves
  eval/
    common.py       config loading, controller builder, batched episodes, timing
    plots.py        environment, trajectory and value heat-map plots
    arm.py          arm controllers, episodes (plan on the planner model, step the "real" model), video
    drawer.py       task B: environments, psi, scripted grasp-and-pull, MPC controllers, value, episodes, video
    place.py        task C: environments, psi, controllers (incl. scripted, staged shaping), episodes
    keydoor_l2r.py  toy: L2R reward (goal + switch distance), its psi, controllers, McNemar test
    place_experiments.py  task C: paired selection / held-out runs, manifests, starts from task B
    place_llm.py    task C with LLM rewards: cells, deduplication, sample-weighted rates, bootstrap, 2x2
  llm/
    parse.py        reward calls out of an LLM reply (ast, whitelist, literal arguments only)
    tasks.py        per-task API, validator (ok / out_of_support / invalid against the value's training ranges), psi
    prompts.py      prompt templates: direct, l2r (motion description, then reward code)
    client.py       model profiles; clients for Anthropic and any OpenAI-compatible API (optional [llm] extra); a fake one for tests
    translate.py    one instruction through a template, the validator and one retry; summaries over samples
    fidelity.py     task C: API validity, value compatibility, semantic fidelity; annotation of flagged replies
    web.py          web chat UI instead of the API: prompt export (no ground truth), reply import into the same format
assets/
  panda_push.xml    task-A scene: table, block, target marker, sensors
  panda_drawer_open.xml   task-B scene: table, cabinet and drawer, finger-handle contact sensors
  panda_drawer_place.xml  task-C scene: table, 5 cm block, cabinet and drawer, sensors
  drawer.xml        cabinet with a sliding drawer and handle, shared by the task-B and task-C scenes
  franka_emika_panda/  MuJoCo Menagerie Panda, unmodified (Apache-2.0)
configs/            keydoor.yaml, panda_push.yaml, panda_drawer_open.yaml, panda_drawer_place.yaml,
                    llm.yaml (model profiles for the reward translator)
docs/media/         short demo videos of task A
hpc/                SLURM job scripts (setup, demonstrations, value training, snapshot scoring, comparison array + merge;
                    task B: train_value_open.sbatch (RLOC_TRAIN_SEED), eval_open_seeds.sbatch for the three-seed comparison,
                    compare_open_llm.sbatch for the LLM-written rewards (RLOC_LLM_TASK=push: task A);
                    task A seeds: train_value_push.sbatch (RLOC_TRAIN_SEED), eval_push_seeds.sbatch on the held-out region;
                    task C: train_place_v2.sbatch for the retraining arms, compare_place.sbatch for one cell per array task,
                    compare_place_llm.sbatch for the LLM-written rewards)
scripts/            exact_dp_keydoor.py, run_baselines.py, train_value.py, compare_controllers.py,
                    train_value_l2r.py, compare_l2r.py,
                    run_push.py, collect_push_demos.py, train_value_push.py, eval_push_snapshots.py, compare_push.py,
                    pair_push_runs.py (task A's value seeds), make_push_videos.py, compare_push_llm.py (LLM-written rewards),
                    task B: run_open.py, collect_open_demos.py, train_value_open.py, compare_open.py, pair_open_runs.py,
                    translate.py, compare_open_llm.py, pair_open_llm.py,
                    task C: run_place.py, collect_place_demos.py, train_value_place.py, eval_place_snapshots.py,
                    check_place_selection.py, compare_place.py, time_place.py, merge_place_compare.py,
                    pair_place_runs.py, diagnose_place_value.py, ablate_place_rollouts.py, make_b_handoff.py,
                    compare_place_llm.py, place_fidelity.py (LLM-written rewards)
data/               handoff_b_scripted_seed500.json: task B's end states, the starts of task C after task B
                    instructions/open.yaml, push.yaml, place.yaml: task B, A and C instructions for the reward translator; translations/: its saved replies;
                    web/: prompts exported for web chat UIs and the replies pasted back (replies/*.md)
tests/              unit tests
.github/workflows/  CI (lint, tests, script smoke check)
results/            script outputs (the .png figures, plus the CSV, history and log files that .gitignore lists)
```

An environment only has to implement `BatchedEnv` and `entity_pos(...)` (plus `penalty(...)` for `Penalty` terms). The reward API, MPC and value iteration are environment-agnostic; `PandaPush` is the MuJoCo example.

## Not done yet

* Closing the remaining gap on low-weight goals, for example with a loss weighted by the value scale.
* Task B: running the reward translator against the API (both templates, with and without the ranges); acting on the `V(palm 0) + LLM` result (retrain V with more palm-weighted ψ near the handle, or condition it on the goal terms only); training V with the gripper term on, for a grasp rather than a hook. Why the value lowers L2R at H = 3 (all three seeds) is untested; the ensemble spread on those states would be the first check.
* Task C: grasping is now the bottleneck (most failures with the value stop after touching the block, before both fingers hold it, on `seed = 501` too). The gain over staged shaping at `H = 5` depends on the training seed of the value: seed 0 shows it, seeds 1 and 2 do not reach significance (item 8). Why both new seeds do best at `H = 10` is untested. After task B, success is slightly lower than from task C's own starts (115 against 137 blocks over 16 cells, no single cell significant). About half of that difference comes with the smaller drawer opening, and why the value controllers do worse there is untested. On this laptop the controllers at `H = 5` finish only 81–90% of their steps within the 40 ms period.
* Task A's value seeds: why seed 1's value is weaker on the held-out region is untested. Its training diagnostics differ from round 10 on (higher Bellman error and ensemble spread, larger training targets), but no experiment isolates a cause. Rounds other than 20 were not tested for seeds 1 and 2.
* Task A's reward translator: why the palm term does not help without the value as it does in task B, and the gap of `V(palm 0) + LLM` to V + oracle that remains at H = 10. The fix the diagnostic points to is the same as for task B (train V on more palm-weighted ψ, or condition it on the goal terms only).
* Task C's reward translator: whether `V + LLM` loses to `V + goal only` is unresolved after both seeds. A narrower test would need more starts, or a prompt that pulls the LLM's weights towards slot 5. A person's pass over the flag annotations. Whether the result depends on the value's training seed (seeds 1 and 2 exist) is untested.
