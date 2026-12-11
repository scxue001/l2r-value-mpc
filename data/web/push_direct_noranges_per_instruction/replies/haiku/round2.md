## left_15

```python
set_block_target_offset(0.0, 15.0, 5.0)
```


## right_20

```python
set_block_target_offset(0.0, -20.0)
set_l2_distance_reward("palm", "block")
```


## away_15

```python
set_block_target_offset(15.0, 0.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=5.0)
```


## toward_12

```python
set_block_target_offset(dx_cm=-12.0, dy_cm=0.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=5.0)
```


## metres

```python
set_block_target_offset(dx_cm=20.0, dy_cm=0.0, weight=5.0)
```


## inches

```python
set_l2_distance_reward(a="palm", b="block", weight=5.0)
set_block_target_offset(dx_cm=0.0, dy_cm=-15.24, weight=5.0)
```


## diag_parts

```python
set_block_target_offset(dx_cm=10.0, dy_cm=10.0)
```


## diag_total

```python
set_block_target_offset(dx_cm=-14.14, dy_cm=-14.14, weight=5.0)
```


## hand_width

```python
set_block_target_offset(dx_cm=0.0, dy_cm=10.0, weight=5.0)
```


## far_right

```python
set_block_target_offset(0.0, -10.0, weight=5.0)
```


## cm_3

```python
set_block_target_offset(dx_cm=0.0, dy_cm=3.0, weight=5.0)
```


## cm_40

```python
set_l2_distance_reward("palm", "block", 5.0)
set_block_target_offset(40.0, 0.0, 5.0)
```


## lift

```python
set_l2_distance_reward("palm", "block", 5.0)
```

The available terms only control the block's position on the table (x and y) and the palm's distance to the block. None of them sets a height, so the controller has no direct way to lift the block. This term brings the palm to the block, which is the closest I can get with these functions.


