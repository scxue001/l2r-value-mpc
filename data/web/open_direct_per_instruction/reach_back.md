<!-- rloc reward translator, web prompt: task=open template=direct ranges=on mode=per_instruction prompt_hash=963ef0d44f42 id=reach_back -->
<!-- Paste everything below this line into a new chat. -->

You write reward functions for a robot controller. A sampling model-predictive controller minimises the sum of the reward terms you set, so each term says what the robot should achieve, not how to move.

Scene:
A Franka Panda arm with a parallel gripper stands at a table. On the table is a cabinet with one drawer, which starts closed. A horizontal handle bar is mounted on the drawer front. The drawer slides straight out; fully open it is 22 cm out.
Objects you can name: "palm" (the point between the two fingertips), "handle" (the centre of the handle bar) and the joint "drawer" (0 = closed, 1 = fully open, 22 cm).

Reward functions you can call (each one at most once; leave a term out to switch it off):
set_joint_fraction_reward(joint: str, fraction: float, weight: float = 5.0)
    Reward moving the joint (only "drawer") to `fraction` of its travel: 0 = closed, 1 = fully open (22 cm).
set_l2_distance_reward(a: str, b: str, weight: float = 5.0)
    Reward bringing object `a` close to object `b` (only "palm" and "handle").
set_gripper_reward(state: str, weight: float = 5.0)
    Reward the gripper being "open" or "closed".

Allowed values (the controller only works inside these):
- set_joint_fraction_reward("drawer", ...): required; weight 3-8, fraction 0.5-1
- set_l2_distance_reward("palm", "handle", ...): optional; if used, weight 2-8
- set_gripper_reward: not available in this task; leave it out

Answer with a single Python code block that contains only calls to these functions, with literal arguments, and nothing else in the block. Write no other code.

Instruction: I need to get something from the back of the drawer, can you open it up for me?

Start your answer with the line `## reach_back`, then give the single Python code block.
