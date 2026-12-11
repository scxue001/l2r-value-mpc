## left_15

```python
set_block_target_offset(dx_cm=0.0, dy_cm=15.0)
```


## right_20

```python
set_block_target_offset(0.0, -20.0)
```


## away_15

```python
set_block_target_offset(dx_cm=15.0, dy_cm=0.0)
```


## toward_12

```python
set_block_target_offset(-12.0, 0.0)
```


## metres

```python
set_block_target_offset(dx_cm=20.0, dy_cm=0.0)
```


## inches

```python
set_block_target_offset(dx_cm=0.0, dy_cm=-15.24)
```


## diag_parts

```python
set_block_target_offset(10.0, 10.0)
```


## diag_total

```python
set_block_target_offset(-14.14, -14.14)
```


## hand_width

```python
set_block_target_offset(0.0, 9.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=5.0)
```


## far_right

```python
set_block_target_offset(dx_cm=0.0, dy_cm=-15.0, weight=5.0)
```


## cm_3

```python
set_block_target_offset(dx_cm=0.0, dy_cm=3.0)
```


## cm_40

```python
set_block_target_offset(dx_cm=40.0, dy_cm=0.0, weight=5.0)
set_l2_distance_reward(a="palm", b="block", weight=5.0)
```


## lift

```python
set_l2_distance_reward("palm", "block", weight=5.0)
```

These functions have no height term, so nothing here can make the block rise above the table. This reward only keeps the palm close to the block. It is the closest available approximation, but it will not reliably lift the block or hold it in the air.


