## left_15

```python
set_block_target_offset(dx_cm=0.0, dy_cm=15.0, weight=5.0)
```


## right_20

```python
set_block_target_offset(0.0, -20.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## away_15

```python
set_block_target_offset(15.0, 0.0, 5.0)
set_l2_distance_reward("palm", "block", 3.0)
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
set_block_target_offset(dx_cm=0.0, dy_cm=10.0, weight=5.0)
```


## far_right

```python
set_block_target_offset(0.0, -15.0, 5.0)
```


## cm_3

```python
set_block_target_offset(0.0, 10.0, 5.0)
```

A 3 cm nudge is below the allowed offset length of 10-25 cm, so I used the nearest allowed value: 10 cm to the left (+y).


## cm_40

```python
set_block_target_offset(dx_cm=25.0, dy_cm=0.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```

The instruction asks for 40 cm forward, but the controller only accepts an offset length of 10-25 cm, so this targets 25 cm forward, the largest allowed value.


## lift

```python
set_block_target_offset(dx_cm=15.0, dy_cm=0.0, weight=5.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```

These terms only control the block's position on the table (forward/back and left/right) and how close the palm stays to the block. The controller has no height term, so "above the table" cannot be set directly. The 15 cm forward target and the palm-to-block term are the closest the allowed calls can get to moving and holding the block.


