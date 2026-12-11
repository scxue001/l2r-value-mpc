## open

```python
set_l2_distance_reward("palm", "handle", weight=5.0)
set_gripper_reward("closed", weight=3.0)
set_joint_fraction_reward("drawer", 1.0, weight=10.0)
```

## all_the_way

```python
set_joint_fraction_reward("drawer", 1.0, 10.0)
set_l2_distance_reward("palm", "handle", 5.0)
set_gripper_reward("closed", 3.0)
```

## as_far

```python
set_joint_fraction_reward("drawer", 1.0, weight=10.0)
set_l2_distance_reward("palm", "handle", weight=5.0)
set_gripper_reward("closed", weight=3.0)
```

## reach_back

```python
set_l2_distance_reward("palm", "handle", weight=5.0)
set_gripper_reward("closed", weight=3.0)
set_joint_fraction_reward("drawer", 1.0, weight=8.0)
```

## grab_handle

```python
set_l2_distance_reward("palm", "handle", weight=5.0)
set_gripper_reward("closed", weight=5.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```

## halfway
```python
set_l2_distance_reward("palm", "handle", weight=5.0)
set_gripper_reward("closed", weight=3.0)
set_joint_fraction_reward("drawer", 0.5, weight=10.0)
```

## three_quarters

```python
set_joint_fraction_reward("drawer", 0.75, 10.0)
set_l2_distance_reward("palm", "handle", 3.0)
set_gripper_reward("closed", 2.0)
```

## cm_15

```python
set_joint_fraction_reward("drawer", 0.682, weight=10.0)
set_l2_distance_reward("palm", "handle", weight=5.0)
set_gripper_reward("closed", weight=3.0)
```

## cm_11

```python
set_joint_fraction_reward("drawer", 0.5, weight=10.0)
set_l2_distance_reward("palm", "handle", weight=5.0)
set_gripper_reward("closed", weight=3.0)
```

## most

```python
set_joint_fraction_reward("drawer", 0.8, weight=8.0)
set_l2_distance_reward("palm", "handle", weight=3.0)
set_gripper_reward("closed", weight=2.0)
```

## crack

```python
set_l2_distance_reward("palm", "handle", weight=5.0)
set_gripper_reward("closed", weight=3.0)
set_joint_fraction_reward("drawer", 0.15, weight=8.0)
```

## cm_5

```python
set_joint_fraction_reward("drawer", 0.227, weight=10.0)
set_l2_distance_reward("palm", "handle", weight=5.0)
set_gripper_reward("closed", weight=3.0)
```

## close

```python
set_joint_fraction_reward("drawer", 0.0, weight=10.0)
set_l2_distance_reward("palm", "handle", weight=3.0)
```
