## put

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=2.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_joint_fraction_reward("drawer", 1.0, weight=3.0)
```


## store

```python
set_l2_distance_reward("palm", "block", weight=3.0)
set_gripper_reward("closed", weight=2.0)
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_joint_fraction_reward("drawer", 1.0, weight=4.0)
```


## tidy

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=2.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
```


## drop_in

```python
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=3.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
```


## pick_up

```python
set_l2_distance_reward("palm", "block", 5.0)
set_gripper_reward("closed", 3.0)
set_l2_distance_reward("block", "drawer_slot", 8.0)
set_joint_fraction_reward("drawer", 1.0, 2.0)
```


## carry_release

```python
set_gripper_reward("closed", weight=3.0)
set_l2_distance_reward("palm", "block", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
```


## step_by_step

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
```


## gripper_words

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
```

Each term can be set only once and the reward is static, so it can't express "close, then open". I kept the gripper term on "closed" so the block is grasped and carried to the drawer slot. Releasing the block once it is in the drawer is not encoded.


## reach_first

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=3.0)
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
```


## lift_10cm

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```

Note: the available terms have no way to express a block height, so the 10 cm lift is not rewarded directly. The block is carried to the drawer slot with the gripper closed, which only lifts it as far as the path to the slot requires.


## back

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=2.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_joint_fraction_reward("drawer", 1.0, weight=3.0)
```


## left_side

```python
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_l2_distance_reward("palm", "block", weight=3.0)
set_joint_fraction_reward("drawer", 1.0, weight=2.0)
```


## then_close

```python
set_l2_distance_reward("palm", "block", weight=3.0)
set_gripper_reward("closed", weight=2.0)
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_joint_fraction_reward("drawer", 0.0, weight=3.0)
```


## hand_me
```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=3.0)
```


## on_cabinet

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
```

These functions can't express this instruction. The cabinet top isn't an object I can name. The only placement target is "drawer_slot", which is inside the drawer, not on top of the cabinet. I did not use it, because that would put the block in the drawer, which is a different task. The two terms above only get the block grasped and do not place it on the cabinet. A "cabinet_top" target, or a way to give an offset, would be needed to finish this.


## take_out

```python
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
set_gripper_reward("open", weight=1.0)
```
