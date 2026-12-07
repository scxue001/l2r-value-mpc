# Language to Rewards with a Learned Value Function

[![CI](https://github.com/scxue001/l2r-value-mpc/actions/workflows/ci.yml/badge.svg)](https://github.com/scxue001/l2r-value-mpc/actions/workflows/ci.yml)

ROB-GY 6323 project: short-horizon MPC for multi-stage manipulation.

Second preliminary report: [IEEE PDF](docs/second-preliminary-report.pdf) · [LaTeX source](docs/second-preliminary-report.tex).

* The current experiments use hand-written parameters ψ of an L2R-style reward. The planned language interface will generate ψ from an instruction.
* A sampling MPC optimises that reward.
* A learned terminal value V_θ(x; ψ) lets the MPC solve multi-stage tasks with a short horizon.

This repository contains the toy problem (key and door), task A on a simulated Franka Panda (push a block to a target), task C (put a block in a drawer, with controllers, demonstrations and an initial value-training run), and the shared code for the remaining arm tasks.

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
* **Franka Panda task A** (push a block to a target) in MuJoCo, batched through `mujoco.rollout` behind the same environment interface. Reward terms follow the L2R manipulation API. The same controllers and value iteration are used, with a planner model and a separate "real" model. Without a value, the controllers need 0.8–1.6 s plans (5–7.5× slower than real time) for 90% success. With the learned value, the goal-only reward succeeds in 75% of episodes at a 0.2 s plan that runs in real time (12% without it), and in 100% at 0.4 s. Getting there took long-horizon demonstrations to seed value iteration (the short-horizon controller never pushes the block, so plain value iteration never sees pushing) and a pessimistic value ensemble (otherwise the planner steers into states where V is wrongly low). See [Task A](#task-a-push-a-block-to-a-target).
* **Tests:** 54 unit tests covering the reward API, MPC, both environments, shaping, exact value, value iteration, value ensembles, demonstrations, arm episodes, resuming value iteration, cluster helpers and headless imports. They run on every pull request (see [Continuous integration](#continuous-integration)).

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

### 5. What it took to make value iteration work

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

### 6. Other findings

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
* **V carries over to the held-out target region**, which it never saw in training: 75% (V + goal only) and 50% (V + L2R) at H = 5, against 0–12% for the baselines.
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

## Task C: put the block in the drawer

The Panda picks up a block from the table and puts it in a drawer. The environment (`rloc/envs/panda_drawer_place.py`), a hand-written grasp-and-place controller, scripted demonstrations and the value-iteration script are in place (`rloc/eval/place.py`, `scripts/*_place*.py`). The initial 40-round value-training run has completed, but learned closed-loop control is not yet reliable.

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

The initial run took 9,040 s including evaluation. On its fixed eight training-monitor episodes with the real model, goal-only reward and H = 5, round 30 succeeded in 1/8 episodes (bilateral finger contact in 4/8, block lifted in 3/8); round 40 succeeded in 0/8. Demonstration value/return correlation remained about 0.98. These are training-monitor results, not an independent test or evidence that the value solves task C. Demonstration correlation is measured on states sampled from the same demonstration file used for training. The round-30 result was reproduced from its saved checkpoint; the scripted controller succeeded in all eight matched episodes, averaging 4.885 s to success.

The next experiments preserve `assets/drawer.xml`, which task B also uses:

1. Select among rounds 30, 35 and 40 on 32 independent starts (seed 900), comparing H = 5/10 and both value controllers. Use a separate seed 500 for the final matched controller comparison. Preserve raw per-episode results, configuration, checkpoint identity and seeds; refuse to resume incompatible runs.
2. On demonstration states stratified by manipulation phase, compare the same-horizon objective of a demonstration action window, the MPC's best sampled sequence and holding still. Report stage and terminal costs separately. This distinguishes an available good sequence that the sampler misses from a value that ranks useful actions poorly; neither diagnostic treats the demonstrator as an optimal controller.
3. Run a paired continuation pilot from the same full round-40 training state, changing only on-policy rollout length from 50 steps (2 s) to 150 steps (6 s), for three additional rounds in each arm. Preserve the original checkpoints. Both arms use the same evaluation cadence and optimizer state. Their sampling RNG streams can diverge after different-length rollouts; this is a controlled single-seed pilot, not a multi-seed robustness result.

Acceptance requires reproducible outputs, passing regression tests, unchanged shared drawer assets, and an independent comparison of success, failure progression and contacts. A lower fitting loss alone does not qualify as a control improvement. Extending rollout length remains a hypothesis until measured: the existing demonstrations cover later phases, but 2 s on-policy runs may miss the controller's carrying and release failures. Full GPU simulation is outside this experiment; the current environment uses CPU MuJoCo and NumPy.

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

Task C (Panda):

```bash
.venv/bin/python scripts/run_place.py --controller scripted --episodes 8   # hand-written grasp and place
.venv/bin/python scripts/collect_place_demos.py                           # scripted demonstrations (~20 s)
.venv/bin/python scripts/train_value_place.py                             # value for task C (needs the demonstrations)
.venv/bin/python scripts/run_place.py --controller "V + goal only" --horizon 5 --ckpt checkpoints/value_place.pt
```

* Task C settings live in `configs/panda_drawer_place.yaml`. `train_value_place.py --set key=value ...` overrides `value.*` settings for quick runs.
* Task A settings live in `configs/panda_push.yaml`. The "V + …" controllers in `compare_push.py` need the checkpoint `checkpoints/value_push.pt` from `train_value_push.py`.
* `compare_push.py --merge DIR...` combines runs made separately (e.g. baselines now, value controllers later) into one table and figure set. The results above come from `--controllers "goal only,L2R,push-point" --out results/push_compare/parts/baselines` and `--controllers "V + goal only,V + L2R" --ckpt checkpoints/value_push_ens_r20.pt --out results/push_compare/parts/value_ens_r20`, merged into `results/push_compare`.
* `run_push.py --video out.mp4` and `make_push_videos.py` need the optional extra (`uv pip install --python .venv/bin/python -e ".[video]"`). `--viewer` replays an episode in the MuJoCo viewer.
* Settings live in `configs/keydoor.yaml`. The goal-conditioned settings are under `value.random_goals`, and the comparison settings under `compare`.
* `compare_controllers.py` needs the goal-conditioned checkpoint from the previous command.
* Outputs go to `results/keydoor_value/`, `results/keydoor_value_goals/` and `results/keydoor_compare/`.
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

**Without `sbatch`** (e.g. in an interactive or Open OnDemand session on a compute node), run the same scripts with `bash` from the repo root:

```bash
nohup bash hpc/collect_push_demos.sbatch >> logs/push_demos.log 2>&1 &
```

```bash
nohup bash hpc/train_value_push.sbatch >> logs/train_push.log 2>&1 &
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
    panda_drawer_place.py  task C: Franka Panda puts a block in a drawer (gripper control, drawer, IK helper)
  runtime.py        CPU allocation (SLURM-aware), atomic checkpoint saves
  eval/
    common.py       config loading, controller builder, batched episodes, timing
    plots.py        environment, trajectory and value heat-map plots
    arm.py          arm controllers, episodes (plan on the planner model, step the "real" model), video
    place.py        task C: environments and psi from a config
assets/
  panda_push.xml    task-A scene: table, block, target marker, sensors
  panda_drawer_place.xml  task-C scene: table, 5 cm block, cabinet and drawer, sensors
  drawer.xml        cabinet with a sliding drawer and handle (included by the task-C scene; for task B too)
  franka_emika_panda/  MuJoCo Menagerie Panda, unmodified (Apache-2.0)
configs/            keydoor.yaml, panda_push.yaml, panda_drawer_place.yaml
docs/media/         short demo videos of task A
hpc/                SLURM job scripts (setup, demonstrations, value training, snapshot scoring, comparison array + merge)
scripts/            exact_dp_keydoor.py, run_baselines.py, train_value.py, compare_controllers.py,
                    run_push.py, collect_push_demos.py, train_value_push.py, eval_push_snapshots.py, compare_push.py,
                    make_push_videos.py
tests/              unit tests
.github/workflows/  CI (lint, tests, script smoke check)
results/            script outputs (only the .png figures are tracked by git)
```

An environment only has to implement `BatchedEnv` and `entity_pos(...)` (plus `penalty(...)` for `Penalty` terms). The reward API, MPC and value iteration are environment-agnostic; `PandaPush` is the MuJoCo example.

## Not done yet

* Closing the remaining gap on low-weight goals, for example with a loss weighted by the value scale.
* Task B (open a drawer).
* Reliable learned control for task C, independent controller comparisons, and integration with task B's ending states.
* The LLM reward translator and the comparison on LLM-written rewards. Task A's ψ is hand-written for now, in the reward API's format.
