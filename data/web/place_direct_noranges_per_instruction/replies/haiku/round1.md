## put

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```


## store

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```


## tidy

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
```


## drop_in

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```


## pick_up

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
```


## carry_release

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
```


## step_by_step

```python
set_l2_distance_reward("palm", "block")
set_gripper_reward("closed")
set_l2_distance_reward("block", "drawer_slot")
```

Notes: the palm-to-block term drives the grasp. The closed-gripper term keeps the block held during the lift and carry. The block-to-drawer_slot term pulls the block up and over the drawer and down onto the drawer floor. Only one gripper term is allowed, so the release is not rewarded explicitly. The drawer is already fully open, so no joint term is needed.


## gripper_words

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
```

Note: the reward terms are summed and stay fixed for the whole episode, and each term can be used only once. That means "closed" can express the grasp, but the later release ("open" once the block is in the drawer) has no term of its own, so this block covers the grasp and the transport to the drawer only. Leaving the drawer joint term out keeps the drawer as it is, which is already fully open.


## reach_first

```python
set_l2_distance_reward("palm", "block", weight=10.0)
set_gripper_reward("closed", weight=2.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
```


## lift_10cm

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
```


## back

```python
set_l2_distance_reward("palm", "block")
set_l2_distance_reward("block", "drawer_slot")
```


## left_side

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```

Note: the available terms have no way to specify "left side" of the drawer. The block-to-drawer_slot term targets the slot itself, so the block lands at the slot's position, not on a chosen side of it.


## then_close

```python
set_l2_distance_reward("palm", "block", weight=2.0)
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
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
```

Note: none of the available objects is the top of the cabinet. "drawer_slot" is the closest target I can name, but it sits inside the drawer, so this program will tend to place the block in the drawer rather than on top of the cabinet. If you need the block on the cabinet top, the reward vocabulary would need a cabinet-top object.


## take_out

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```

The available terms can only pull objects toward each other, so they can't say where the block should end up. The first two terms bring the palm to the block and close the gripper on it. The third keeps the drawer at fully open so it doesn't close on the arm while it reaches in. Nothing here rewards the block being away from "drawer_slot", so the block's final resting place is not specified.
