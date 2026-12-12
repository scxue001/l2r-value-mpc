## put

```python
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_l2_distance_reward("palm", "block", weight=3.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```


## store

```python
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_l2_distance_reward("palm", "block", weight=3.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```


## tidy

```python
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=2.0)
set_joint_fraction_reward("drawer", 1.0, weight=3.0)
```


## drop_in

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=2.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```


## pick_up

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=3.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```


## carry_release

```python
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("palm", "block", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
```


## step_by_step

```python
set_gripper_reward("closed", 5.0)
set_l2_distance_reward("palm", "block", 5.0)
set_l2_distance_reward("block", "drawer_slot", 5.0)
```


## gripper_words

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
```

Note: the reward terms are static, and each can be used only once, so they can't express "close, then open". I kept the gripper closed so the block can be carried into the drawer slot. Releasing it afterwards isn't something this reward set can encode.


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
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
```

Note: none of the available terms can ask for a height above the table, so the 10 cm lift cannot be requested directly. These terms only hold the block in the gripper and carry it to the drawer slot.


## back

```python
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_l2_distance_reward("palm", "block", weight=3.0)
set_joint_fraction_reward("drawer", 1.0, weight=3.0)
```


## left_side

```python
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=3.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```

Note: none of these functions can specify a left or right side within the drawer. "drawer_slot" is fixed and cannot be moved, so this rewards placing the block in the slot but cannot ask for the left side specifically.


## then_close

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=2.0)
set_l2_distance_reward("block", "drawer_slot", weight=10.0)
set_joint_fraction_reward("drawer", 0.0, weight=3.0)
```


## hand_me
```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=5.0)
```

Note: none of the available terms can name a hand-over location (the only targets are the block and the drawer slot), so this only picks the block up and holds it. It does not put it in the drawer.


## on_cabinet

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_gripper_reward("closed", weight=3.0)
set_joint_fraction_reward("drawer", 0.0, weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
```

Caveat: none of the nameable objects is the cabinet top. This is a workaround and may not work. It closes the drawer, so `drawer_slot` ends up inside the cabinet, directly under the top surface. The block is then pulled toward that point and should come to rest on the cabinet top above it. The robot can't be told "on top" directly.


## take_out

```python
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```

Note: the block already sits on the table outside the drawer, and no available term rewards moving the block away from "drawer_slot", so I only keep the drawer open and give no term that would pull the block into the slot.
