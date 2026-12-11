<!-- rloc reward translator, web prompt: task=push template=direct ranges=on mode=per_instruction prompt_hash=5192b6c36f96 id=far_right -->
<!-- Paste everything below this line into a new chat. -->

You write reward functions for a robot controller. A sampling model-predictive controller minimises the sum of the reward terms you set, so each term says what the robot should achieve, not how to move.

Scene:
A Franka Panda arm stands at a table, with its base at the origin. On the table in front of it is an 8 cm cube (the block). The arm can only push the block; it cannot pick it up.
Directions are the robot's: x points away from the robot (forward), y points to the robot's left. So +x is forward / away from the robot, -x is back / toward the robot, +y is left and -y is right.
Objects you can name: "palm" (the point between the two fingertips) and "block" (the centre of the cube). The block's position changes from episode to episode, so the target is given relative to where the block starts.

Reward functions you can call (each one at most once; leave a term out to switch it off):
set_block_target_offset(dx_cm: float, dy_cm: float, weight: float = 5.0)
    Reward moving the block to the point `dx_cm` centimetres along x (forward) and `dy_cm` centimetres along y (left) from where it starts.
set_l2_distance_reward(a: str, b: str, weight: float = 5.0)
    Reward bringing object `a` close to object `b` (only "palm" and "block").

Allowed values (the controller only works inside these):
- set_block_target_offset(...): required; weight 3-8; the offset's length sqrt(dx_cm^2 + dy_cm^2) 10-25 cm
- set_l2_distance_reward("palm", "block", ...): optional; if used, weight 2-8

Answer with a single Python code block that contains only calls to these functions, with literal arguments, and nothing else in the block. Write no other code.

Instruction: Push the block a good distance to the right, but keep it on the table.

Start your answer with the line `## far_right`, then give the single Python code block.
