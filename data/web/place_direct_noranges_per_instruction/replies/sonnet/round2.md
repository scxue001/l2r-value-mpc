## put

```python
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=2.0)
set_joint_fraction_reward("drawer", 1.0, weight=3.0)
```


## store

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=3.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```


## tidy

```python
set_gripper_reward("open", weight=2.0)
set_l2_distance_reward("palm", "block", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
```


## drop_in

```python
set_l2_distance_reward("palm", "block", weight=3.0)
set_gripper_reward("closed", weight=2.0)
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_joint_fraction_reward("drawer", 1.0, weight=3.0)
```


## pick_up

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=3.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_joint_fraction_reward("drawer", 1.0, weight=2.0)
```


## carry_release

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
```


## step_by_step

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_joint_fraction_reward("drawer", 1.0, weight=2.0)
```


## gripper_words

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_joint_fraction_reward("drawer", 1.0, weight=2.0)
```

A reward term can't be switched on partway through the task, so "open again once the block is inside the drawer" can't be written as a separate step. I kept the gripper term on "closed" so the grasp holds while the block is carried. Once the block reaches the drawer slot, the block-to-slot term is satisfied. The gripper can then be released in a later stage by switching the gripper term to "open".


## reach_first

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=3.0)
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
```


## lift_10cm

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=3.0)
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_joint_fraction_reward("drawer", 1.0, weight=2.0)
```


## back

```python
set_l2_distance_reward("palm", "block", weight=3.0)
set_gripper_reward("closed", weight=2.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_joint_fraction_reward("drawer", 1.0, weight=3.0)
```


## left_side

```python
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_l2_distance_reward("palm", "block", weight=3.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
set_gripper_reward("closed", weight=1.0)
```

The slot's place in the drawer is fixed and I can't offset the target, so no term can pick the left side of the drawer. The block goes to the slot, wherever it sits.


## then_close

```python
set_l2_distance_reward("palm", "block", weight=3.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_joint_fraction_reward("drawer", 0.0, weight=4.0)
```


## hand_me

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
```


## on_cabinet

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
```

Note: this task can't be fully expressed with the functions available. The only place I can send the block is "drawer_slot", which is on the drawer floor and not on top of the cabinet. No term can name the cabinet top. The block's own distance terms only accept "drawer_slot" or "palm". I left out the drawer and slot terms because they would put the block in the drawer, which is the wrong result. The code above only brings the palm to the block and grasps it. To finish the task, the interface needs a "cabinet_top" target for `set_l2_distance_reward`.


## take_out

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=3.0)
set_l2_distance_reward("block", "drawer_slot", weight=-5.0)
set_joint_fraction_reward("drawer", 1.0, weight=2.0)
```
