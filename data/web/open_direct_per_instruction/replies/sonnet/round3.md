## open

```python
set_joint_fraction_reward("drawer", 1.0, 5.0)
set_l2_distance_reward("palm", "handle", 4.0)
```

## all_the_way

```python
set_joint_fraction_reward("drawer", 1.0, 8.0)
set_l2_distance_reward("palm", "handle", 5.0)
```

## as_far

```python
set_joint_fraction_reward("drawer", 1.0, 8.0)
set_l2_distance_reward("palm", "handle", 4.0)
```

## reach_back

```python
set_joint_fraction_reward("drawer", 1.0, 8.0)
set_l2_distance_reward("palm", "handle", 4.0)
```

## grab_handle

```python
set_l2_distance_reward("palm", "handle", weight=6.0)
set_joint_fraction_reward("drawer", fraction=1.0, weight=6.0)
```

## halfway

```python
set_joint_fraction_reward("drawer", 0.5, weight=6.0)
set_l2_distance_reward("palm", "handle", weight=4.0)
```

## three_quarters

```python
set_joint_fraction_reward("drawer", 0.75, weight=5.0)
set_l2_distance_reward("palm", "handle", weight=4.0)
```

## cm_15
```python
set_joint_fraction_reward("drawer", 0.68, 6.0)
set_l2_distance_reward("palm", "handle", 4.0)
```

## cm_11
```python
set_joint_fraction_reward("drawer", 0.5, weight=6.0)
set_l2_distance_reward("palm", "handle", weight=3.0)
```

## most

```python
set_joint_fraction_reward("drawer", 0.8, weight=6.0)
set_l2_distance_reward("palm", "handle", weight=4.0)
```

## crack

```python
set_joint_fraction_reward("drawer", 0.5, weight=6.0)
set_l2_distance_reward("palm", "handle", weight=5.0)
```

## cm_5

```python
set_joint_fraction_reward("drawer", 0.5, 5.0)
set_l2_distance_reward("palm", "handle", 4.0)
```

## close

```python
set_joint_fraction_reward("drawer", 0.5, weight=5.0)
```

This doesn't actually close the drawer. The allowed range for `fraction` is 0.5 to 1, so the lowest value I can set is 0.5 (half open, 11 cm). A fully closed drawer would need `fraction=0`, which the controller doesn't accept. If closing is the real goal, the range needs to include 0.
