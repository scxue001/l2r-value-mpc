## put

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
```


## store

```python
set_joint_fraction_reward("drawer", 1.0)
set_l2_distance_reward("palm", "block")
set_l2_distance_reward("block", "drawer_slot")
```


## tidy

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```


## drop_in

```python
set_l2_distance_reward("palm", "block", weight=5.0)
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
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
```


## step_by_step

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
```


## gripper_words

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_gripper_reward("closed", weight=5.0)
```

Note: the instruction asks for two gripper states in sequence (closed on the block, then open once it is in the drawer), but each term can be used only once, so only one gripper reward fits. I kept "closed", since the grasp is what lets the block be carried into the drawer. The release step cannot be expressed with these functions.


## reach_first

```python
set_l2_distance_reward("palm", "block", weight=10.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
```

The drawer is already fully open (22 cm), so a `set_joint_fraction_reward("drawer", 1.0)` term would already be satisfied and is left out. The palm-to-block weight is set higher than the others so the hand reaches the block first.


## lift_10cm

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_joint_fraction_reward("drawer", 1.0, weight=2.0)
```


## back

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
```


## left_side

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
```

The only target object available for the drawer is "drawer_slot", which is a fixed spot in the drawer, so the "left side" part of the instruction cannot be encoded with these functions. The block is steered to that slot. The drawer is already fully open, so no joint term is needed.


## then_close

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_joint_fraction_reward("drawer", 0.0, weight=5.0)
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

These terms only approximate the task. The available vocabulary has no object for the top of the cabinet, and "drawer_slot" is inside the open drawer, so setting `set_l2_distance_reward("block", "drawer_slot")` would place the block in the drawer rather than on top of the cabinet. The code above brings the palm to the block and closes the gripper, which grasps it, but no term moves the block up onto the cabinet. Placing it on top needs a target object for the cabinet top, or a height reward.


## take_out

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```
