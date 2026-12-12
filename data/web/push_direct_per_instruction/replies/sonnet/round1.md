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
set_block_target_offset(15.0, 0.0, 5.0)
set_l2_distance_reward("palm", "block", 3.0)
```


## toward_12

```python
set_block_target_offset(dx_cm=-12.0, dy_cm=0.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## metres

```python
set_block_target_offset(20.0, 0.0, 5.0)
set_l2_distance_reward("palm", "block", 3.0)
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
```


## hand_width

```python
set_block_target_offset(dx_cm=0.0, dy_cm=10.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## far_right

```python
set_block_target_offset(0.0, -18.0, 6.0)
set_l2_distance_reward("palm", "block", 3.0)
```


## cm_3

```python
set_block_target_offset(0.0, 10.0, 4.0)
set_l2_distance_reward("palm", "block", 3.0)
```


## cm_40

```python
set_block_target_offset(25.0, 0.0, 8.0)
set_l2_distance_reward("palm", "block", 4.0)
```

The controller only accepts offsets of 10-25 cm, so 40 cm is out of range. I used the largest allowed push, 25 cm straight forward.


## lift

```python
set_block_target_offset(dx_cm=12.0, dy_cm=0.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```

Note: the arm can only push the block, so it can't lift it off the table. The closest option I have is to keep the palm on the block and move it a short, controlled distance forward.


