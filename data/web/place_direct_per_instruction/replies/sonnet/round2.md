## put

```python
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## store

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## tidy

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## drop_in

```python
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## pick_up

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## carry_release

```python
set_l2_distance_reward("block", "drawer_slot", weight=7.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## step_by_step

```python
set_l2_distance_reward("palm", "block", weight=6.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```


## gripper_words

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## reach_first

```python
set_l2_distance_reward("palm", "block", weight=8.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```


## lift_10cm

```python
set_l2_distance_reward("palm", "block", weight=4.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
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
set_l2_distance_reward("block", "drawer_slot", weight=3.0)
set_l2_distance_reward("palm", "block", weight=8.0)
```


## on_cabinet

```python
set_l2_distance_reward("palm", "block", weight=4.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```

Note: the only place I can send the block is "drawer_slot", which is in the open drawer, not on top of the cabinet. This reward will put the block in the drawer, and none of the allowed terms can target the cabinet top.


## take_out

```python
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```

This instruction can't be expressed with the terms I'm allowed. Every available term pulls the block toward `drawer_slot`, so none can reward moving it away from the drawer. In this scene the block starts on the table, so this reward would put it into the drawer, which is the opposite of "take out". You would need a different instruction or a different term set. For example, a reward that moves the block to a point on the table would work.
