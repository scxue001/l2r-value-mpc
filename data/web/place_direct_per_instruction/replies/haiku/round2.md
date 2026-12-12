## put

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## store

```python
set_l2_distance_reward("palm", "block", weight=3.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```


## tidy

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## drop_in

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## pick_up

```python
set_l2_distance_reward("palm", "block", weight=4.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```


## carry_release

```python
set_l2_distance_reward("palm", "block", 5.0)
set_l2_distance_reward("block", "drawer_slot", 6.0)
```


## step_by_step

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
```


## gripper_words

```python
set_l2_distance_reward("palm", "block", weight=4.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```


## reach_first

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## lift_10cm

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## back

```python
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## left_side

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## then_close

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## hand_me

```python
set_l2_distance_reward("palm", "block", weight=8.0)
set_l2_distance_reward("block", "drawer_slot", weight=3.0)
```


## on_cabinet

```python
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```

The controller has no target for the top of the cabinet, so the block is sent to `drawer_slot` inside the open drawer. That is the nearest allowed goal, and the palm-to-block term helps the gripper carry the block there.


## take_out

```python
set_l2_distance_reward("block", "drawer_slot", weight=3)
set_l2_distance_reward("palm", "block", weight=2)
```

Note: the only available distance term pulls the block toward `drawer_slot`, which is inside the drawer, and the weight range (3-8) does not allow a negative weight. So none of the allowed terms rewards getting the block out. The scene also places the block on the table, not in the drawer. The code above is the closest valid answer, but it works against the instruction. Please confirm whether the block starts in the drawer, and whether a different target is intended.
