## left_15

```python
set_block_target_offset(dx_cm=0.0, dy_cm=15.0, weight=6.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## right_20

```python
set_block_target_offset(0.0, -20.0, 6.0)
set_l2_distance_reward("palm", "block", 3.0)
```


## away_15

```python
set_block_target_offset(dx_cm=15.0, dy_cm=0.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## toward_12

```python
set_block_target_offset(dx_cm=-12.0, dy_cm=0.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## metres

```python
set_block_target_offset(20.0, 0.0, 5.0)
set_l2_distance_reward("palm", "block", 4.0)
```


## inches

```python
set_block_target_offset(0.0, -15.24, 5.0)
set_l2_distance_reward("palm", "block", 3.0)
```


## diag_parts

```python
set_block_target_offset(10.0, 10.0, 5.0)
set_l2_distance_reward("palm", "block", 4.0)
```


## diag_total

```python
set_block_target_offset(-14.14, -14.14, 5.0)
set_l2_distance_reward("palm", "block", 3.0)
```


## hand_width

```python
set_block_target_offset(0.0, 10.0, 5.0)
set_l2_distance_reward("palm", "block", 3.0)
```


## far_right
```python
set_block_target_offset(0.0, -18.0, weight=6.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## cm_3

```python
set_block_target_offset(0.0, 10.0, 5.0)
set_l2_distance_reward("palm", "block", 3.0)
```


## cm_40

```python
set_block_target_offset(25.0, 0.0, 8.0)
set_l2_distance_reward("palm", "block", 3.0)
```


## lift

```python
set_block_target_offset(10, 0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```

Note: this arm can only push the block, and none of the available reward terms can describe a height, so picking the block up and holding it above the table can't be expressed or done here. The code above is only the closest allowed fallback: it nudges the block the minimum permitted 10 cm forward, with the palm kept close to it. It will not lift the block.


