## open

```python
set_l2_distance_reward("palm", "handle", weight=3.0)
set_joint_fraction_reward("drawer", 1.0, weight=5.0)
```

## all_the_way

```python
set_l2_distance_reward("palm", "handle", weight=4.0)
set_joint_fraction_reward("drawer", 1.0, weight=6.0)
```

## as_far

```python
set_joint_fraction_reward("drawer", 1.0, weight=6.0)
set_l2_distance_reward("palm", "handle", weight=4.0)
```

## reach_back

```python
set_joint_fraction_reward("drawer", 1.0, weight=6.0)
set_l2_distance_reward("palm", "handle", weight=4.0)
```

## grab_handle

```python
set_l2_distance_reward("palm", "handle", 5.0)
set_joint_fraction_reward("drawer", 1.0, 5.0)
```

## halfway

```python
set_joint_fraction_reward("drawer", 0.5, weight=5.0)
set_l2_distance_reward("palm", "handle", weight=4.0)
```

## three_quarters

```python
set_joint_fraction_reward("drawer", 0.75, 5.0)
```

## cm_15

```python
set_joint_fraction_reward("drawer", 0.68, 5.0)
```

## cm_11

```python
set_joint_fraction_reward("drawer", 0.5, weight=5.0)
set_l2_distance_reward("palm", "handle", weight=5.0)
```

## most

```python
set_joint_fraction_reward("drawer", 0.8, 5.0)
```

## crack

```python
set_l2_distance_reward("palm", "handle", weight=2.0)
set_joint_fraction_reward("drawer", 0.5, weight=5.0)
```

Note: 0.5 is the smallest drawer fraction the controller allows, so the drawer opens to about 11 cm rather than a true crack.

## cm_5

```python
set_joint_fraction_reward("drawer", 0.5, 5.0)
set_l2_distance_reward("palm", "handle", 5.0)
```

Note: 5 cm is about 0.23 of the 22 cm travel, which is below the allowed fraction range of 0.5-1. I used 0.5, the lowest allowed value, so the drawer will open to about 11 cm rather than 5 cm.

## close

I can't encode this instruction within the allowed values. Closing the drawer means fraction 0, but the drawer term only allows 0.5 to 1, and 0.5 would pull the drawer partly open. So I'm leaving the joint term out rather than writing a reward that opens it.

```python
```
