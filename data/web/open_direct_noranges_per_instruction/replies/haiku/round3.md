## open

```python
set_l2_distance_reward("palm", "handle", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_joint_fraction_reward("drawer", 1.0, weight=10.0)
```

## all_the_way

```python
set_l2_distance_reward(a="palm", b="handle", weight=5.0)
set_gripper_reward(state="closed", weight=5.0)
set_joint_fraction_reward(joint="drawer", fraction=1.0, weight=5.0)
```

## as_far

```python
set_l2_distance_reward("palm", "handle", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```

## reach_back

```python
set_l2_distance_reward("palm", "handle", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```

## grab_handle

```python
set_l2_distance_reward("palm", "handle", weight=5.0)
set_gripper_reward("closed", weight=2.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```

## halfway

```python
set_l2_distance_reward("palm", "handle", 5.0)
set_gripper_reward("closed", 5.0)
set_joint_fraction_reward("drawer", 0.5, 5.0)
```

## three_quarters

```python
set_l2_distance_reward("palm", "handle", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_joint_fraction_reward("drawer", 0.75, weight=5.0)
```

## cm_15

```python
set_l2_distance_reward("palm", "handle", 5.0)
set_gripper_reward("closed", 5.0)
set_joint_fraction_reward("drawer", 0.68, 5.0)
```

## cm_11

```python
set_joint_fraction_reward(joint="drawer", fraction=0.5, weight=5.0)
```

## most

```python
set_l2_distance_reward("palm", "handle", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_joint_fraction_reward("drawer", 0.75, weight=5.0)
```

## crack

```python
set_l2_distance_reward("palm", "handle", 5.0)
set_gripper_reward("closed", 5.0)
set_joint_fraction_reward("drawer", 0.1, 5.0)
```

## cm_5

```python
set_l2_distance_reward("palm", "handle", weight=5.0)
set_joint_fraction_reward("drawer", 0.23, weight=5.0)
```

## close

```python
set_joint_fraction_reward("drawer", 0.0, 5.0)
set_l2_distance_reward("palm", "handle", 5.0)
set_gripper_reward("closed", 5.0)
```
