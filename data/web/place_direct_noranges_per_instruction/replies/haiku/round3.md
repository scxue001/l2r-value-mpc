## put

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
```


## store

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```


## tidy

```python
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
set_gripper_reward("open", weight=5.0)
```


## drop_in

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```


## pick_up

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```


## carry_release

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
```


## step_by_step

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
```

The gripper term is left out. The sequence (closed to grasp, open to release) cannot be expressed with a single gripper reward, since each term can appear only once, and a closed or open setting would contradict one of the two stages.


## gripper_words

```python
set_l2_distance_reward("palm", "block")
set_gripper_reward("closed")
set_l2_distance_reward("block", "drawer_slot")
```

The reward terms are summed and each function can be used only once, so a single gripper term cannot express "closed, then open again once the block is inside the drawer." This block closes the gripper on the block and carries it to the drawer slot. The final release is not expressed.


## reach_first

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("open", weight=2.0)
```


## lift_10cm

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```


## back

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```


## left_side

```python
set_joint_fraction_reward("drawer", 1.0)
set_l2_distance_reward("palm", "block")
set_gripper_reward("closed")
set_l2_distance_reward("block", "drawer_slot")
```


## then_close

```python
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_joint_fraction_reward("drawer", 0.0, weight=5.0)
set_gripper_reward("open", weight=5.0)
```


## hand_me

```python
set_l2_distance_reward("palm", "block", 5.0)
set_gripper_reward("closed", 5.0)
```


## on_cabinet

```python
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("palm", "block", weight=5.0)
```

Note: none of the available terms targets the top of the cabinet. `drawer_slot` is inside the drawer, so it cannot stand in for that spot. These two terms only grasp the block and bring the gripper to it. They do not specify where the block ends up, so this reward set will probably not put the block on top of the cabinet.


## take_out

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```

Note: the scene puts the block on the table beside the cabinet, not in the drawer, and these three terms have no way to express "block ends up outside the drawer". The code grasps the block with the palm and closed gripper, and keeps the drawer fully open so it does not pinch the block. Pulling it out after the grasp needs a term that these functions do not provide.
