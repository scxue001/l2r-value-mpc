## put

```python
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## store

```python
set_l2_distance_reward("block", "drawer_slot", weight=7.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## tidy
```python
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## drop_in

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## pick_up

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## carry_release

```python
set_l2_distance_reward("palm", "block", weight=4.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```


## step_by_step

```python
set_l2_distance_reward("palm", "block", weight=6.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```


## gripper_words

```python
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```

Gripper control isn't available in this task, so the closing and opening can't be rewarded directly. The palm-to-block term brings the hand to the block, and the block-to-slot term carries it into the drawer.


## reach_first

```python
set_l2_distance_reward("palm", "block", weight=6.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```


## lift_10cm

```python
set_l2_distance_reward("palm", "block", weight=4.0)
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
```


## back

```python
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## left_side

```python
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## then_close

```python
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## hand_me

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## on_cabinet

```python
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## take_out

```python
set_l2_distance_reward("block", "drawer_slot", weight=3.0)
set_l2_distance_reward("palm", "block", weight=8.0)
```
