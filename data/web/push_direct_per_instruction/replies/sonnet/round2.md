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
set_block_target_offset(15.0, 0.0, 6.0)
set_l2_distance_reward("palm", "block", 3.0)
```


## toward_12

```python
set_block_target_offset(-12.0, 0.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## metres

```python
set_block_target_offset(20.0, 0.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## inches
```python
set_block_target_offset(0.0, -15.24, 5.0)
set_l2_distance_reward("palm", "block", 3.0)
```


## diag_parts

```python
set_block_target_offset(10.0, 10.0, 6.0)
set_l2_distance_reward("palm", "block", 3.0)
```


## diag_total

```python
set_block_target_offset(-14.14, -14.14, 5.0)
set_l2_distance_reward("palm", "block", 4.0)
```


## hand_width

```python
set_block_target_offset(0.0, 10.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## far_right

```python
set_block_target_offset(dx_cm=0.0, dy_cm=-20.0, weight=6.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## cm_3

```python
set_block_target_offset(0.0, 10.0, 5.0)
set_l2_distance_reward("palm", "block", 3.0)
```


## cm_40

```python
set_block_target_offset(25.0, 0.0, weight=6.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## lift

```python
set_block_target_offset(10.0, 0.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```

The arm can only push the block, so it can't lift it. This is the closest valid reward. It keeps the palm on the block and nudges the block 10 cm forward along the table, which is the smallest offset allowed.


