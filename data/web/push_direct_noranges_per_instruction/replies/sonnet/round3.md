## left_15

```python
set_block_target_offset(dx_cm=0.0, dy_cm=15.0, weight=5.0)
```


## right_20

```python
set_block_target_offset(dx_cm=0.0, dy_cm=-20.0, weight=5.0)
set_l2_distance_reward(a="palm", b="block", weight=5.0)
```


## away_15

```python
set_block_target_offset(dx_cm=15.0, dy_cm=0.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=5.0)
```


## toward_12

```python
set_block_target_offset(dx_cm=-12.0, dy_cm=0.0, weight=5.0)
```


## metres

```python
set_block_target_offset(dx_cm=20.0, dy_cm=0.0, weight=5.0)
```


## inches

```python
set_block_target_offset(dx_cm=0.0, dy_cm=-15.24, weight=5.0)
```


## diag_parts

```python
set_block_target_offset(10.0, 10.0, 5.0)
set_l2_distance_reward("palm", "block", 5.0)
```


## diag_total

```python
set_block_target_offset(dx_cm=-14.1, dy_cm=-14.1, weight=5.0)
set_l2_distance_reward("palm", "block", weight=2.0)
```


## hand_width
```python
set_block_target_offset(dx_cm=0.0, dy_cm=10.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=1.0)
```


## far_right

```python
set_block_target_offset(dx_cm=0.0, dy_cm=-20.0, weight=5.0)
set_l2_distance_reward(a="palm", b="block", weight=2.0)
```


## cm_3

```python
set_block_target_offset(dx_cm=0.0, dy_cm=3.0, weight=5.0)
set_l2_distance_reward(a="palm", b="block", weight=5.0)
```


## cm_40

```python
set_block_target_offset(dx_cm=40.0, dy_cm=0.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=5.0)
```


## lift

```python
set_l2_distance_reward("palm", "block", weight=5.0)
```

Note: the arm can only push, so it cannot pick the block up or hold it above the table, and neither reward function can express height. The closest thing I can offer is keeping the palm on the block, so the block stays under control, but this will not lift it.


