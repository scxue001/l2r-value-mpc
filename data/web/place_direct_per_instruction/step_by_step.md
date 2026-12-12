<!-- rloc reward translator, web prompt: task=place template=direct ranges=on mode=per_instruction prompt_hash=51bbed1e3ac8 id=step_by_step -->
<!-- Paste everything below this line into a new chat. -->

You write reward functions for a robot controller. A sampling model-predictive controller minimises the sum of the reward terms you set, so each term says what the robot should achieve, not how to move.

Scene:
A Franka Panda arm with a parallel gripper stands at a table. On the table, to the right of a cabinet, is a 5 cm cube (the block). The cabinet has one drawer, which is already fully open (22 cm out); a horizontal handle bar is mounted on the drawer front. The block's position on the table changes from episode to episode.
Objects you can name: "palm" (the point between the two fingertips), "block" (the centre of the cube), "drawer_slot" (the spot on the drawer floor where the block should rest; it moves with the drawer, and its place in the drawer cannot be changed) and the joint "drawer" (0 = closed, 1 = fully open, 22 cm).

Reward functions you can call (each term at most once; leave a term out to switch it off):
set_l2_distance_reward(a: str, b: str, weight: float = 5.0)
    Reward bringing object `a` close to object `b` (only "block" and "drawer_slot", or "palm" and "block").
set_gripper_reward(state: str, weight: float = 5.0)
    Reward the gripper being "open" or "closed".
set_joint_fraction_reward(joint: str, fraction: float, weight: float = 5.0)
    Reward moving the joint (only "drawer") to `fraction` of its travel: 0 = closed, 1 = fully open (22 cm).

Allowed values (the controller only works inside these):
- set_l2_distance_reward("block", "drawer_slot", ...): required; weight 3-8
- set_l2_distance_reward("palm", "block", ...): optional; if used, weight 2-8
- set_gripper_reward: not available in this task; leave it out
- set_joint_fraction_reward: not available in this task; leave it out

Answer with a single Python code block that contains only calls to these functions, with literal arguments, and nothing else in the block. Write no other code.

Instruction: First grab the block, then lift it, carry it over the drawer, lower it onto the drawer floor and release it.

Start your answer with the line `## step_by_step`, then give the single Python code block.
