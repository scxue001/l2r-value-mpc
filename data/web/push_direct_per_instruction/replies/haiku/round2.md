## left_15

```python
set_block_target_offset(dx_cm=0.0, dy_cm=15.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## right_20

```python
set_block_target_offset(0.0, -20.0, 5.0)
set_l2_distance_reward("palm", "block", 3.0)
```


## away_15

```python
set_block_target_offset(15.0, 0.0, 5.0)
set_l2_distance_reward("palm", "block", 2.0)
```


## toward_12

```python
set_block_target_offset(dx_cm=-12.0, dy_cm=0.0, weight=5.0)
```


## metres

```python
set_block_target_offset(dx_cm=20.0, dy_cm=0.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## inches

```python
set_block_target_offset(dx_cm=0.0, dy_cm=-15.24, weight=5.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## diag_parts

```python
set_block_target_offset(dx_cm=10.0, dy_cm=10.0, weight=5.0)
```


## diag_total

```python
set_block_target_offset(dx_cm=-14.14, dy_cm=-14.14, weight=5.0)
```


## hand_width

```python
set_block_target_offset(0.0, 10.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## far_right

```python
set_block_target_offset(0.0, -18.0, 6.0)
set_l2_distance_reward("palm", "block", 4.0)
```


## cm_3

```python
set_block_target_offset(0.0, 10.0, 5.0)
```

The requested nudge of 3 cm to the left is below the allowed 10-25 cm offset length, so I used the closest allowed value: 10 cm to the left (dx 0, dy +10), with weight 5.0.


## cm_40

```python
set_block_target_offset(dx_cm=25.0, dy_cm=0.0, weight=5.0)
```

Note: a 40 cm offset is outside the allowed 10-25 cm range for the offset length, so this clamps the target to 25 cm forward. The palm-to-block term is left out.


## lift

```python
set_block_target_offset(dx_cm=15.0, dy_cm=0.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```

These functions only set x-y targets for the block and the palm-to-block distance, with no height term, so they cannot make the controller lift the block above the table. This sets a forward block target and pulls the palm toward the block as the closest available approximation.


