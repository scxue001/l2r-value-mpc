## open

```python
set_joint_fraction_reward("drawer", 1.0, weight=6.0)
set_l2_distance_reward("palm", "handle", weight=4.0)
```

## all_the_way

```python
set_joint_fraction_reward("drawer", 1.0, 5.0)
```

## as_far

```python
set_joint_fraction_reward("drawer", 1.0, 5.0)
set_l2_distance_reward("palm", "handle", 5.0)
```

## reach_back

```python
set_joint_fraction_reward("drawer", 1.0, 6.0)
set_l2_distance_reward("palm", "handle", 4.0)
```

## grab_handle

```python
set_l2_distance_reward("palm", "handle", weight=6.0)
set_joint_fraction_reward("drawer", 1.0, weight=6.0)
```

## halfway

```python
set_joint_fraction_reward("drawer", 0.5, weight=5.0)
set_l2_distance_reward("palm", "handle", weight=5.0)
```

## three_quarters

```python
set_joint_fraction_reward("drawer", 0.75, weight=5.0)
set_l2_distance_reward("palm", "handle", weight=5.0)
```

## cm_15

```python
set_joint_fraction_reward("drawer", 0.68, 5.0)
```

## cm_11

```python
set_joint_fraction_reward("drawer", 0.5, weight=5.0)
```

## most

```python
set_joint_fraction_reward("drawer", 0.8, 5.0)
set_l2_distance_reward("palm", "handle", 5.0)
```

## crack

```python
set_joint_fraction_reward("drawer", 0.5, 5.0)
set_l2_distance_reward("palm", "handle", 5.0)
```

## cm_5

```python
set_joint_fraction_reward("drawer", 0.5, 5.0)
```

The instruction asks for 5 cm, which is a fraction of about 0.23 (5 / 22). The allowed range for the drawer fraction is 0.5 to 1, so I used the closest allowed value, 0.5 (11 cm). Tell me if you want a different setting, but 5 cm is outside what the controller accepts.

## close

Closing the drawer means a fraction of 0, but the allowed range for the drawer term is 0.5 to 1, so no allowed setting can close it. The closest allowed value, 0.5, would pull the drawer halfway open, which is the opposite of the goal. Please do not use the block below to close the drawer. Let me know whether the allowed range should include 0, or whether a different target is intended.

```python
set_joint_fraction_reward("drawer", 0.5, 8.0)
```
