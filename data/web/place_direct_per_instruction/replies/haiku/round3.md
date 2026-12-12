## put

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## store

```python
set_l2_distance_reward("palm", "block", weight=4.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```


## tidy

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## drop_in

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## pick_up

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```


## carry_release

```python
set_l2_distance_reward(a="palm", b="block", weight=4.0)
set_l2_distance_reward(a="block", b="drawer_slot", weight=6.0)
```


## step_by_step

```python
set_l2_distance_reward("palm", "block", weight=4.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```


## gripper_words

```python
set_l2_distance_reward("palm", "block", weight=4.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```

The gripper open/close terms are not available in this task, so the "close, then open" part of the instruction cannot be expressed. The palm-to-block term pulls the hand to the cube, and the block-to-drawer_slot term carries the cube into the drawer.


## reach_first

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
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
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
```


## then_close

```python
set_l2_distance_reward("palm", "block", weight=4.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```


## hand_me

```python
set_l2_distance_reward("palm", "block", weight=8.0)
set_l2_distance_reward("block", "drawer_slot", weight=3.0)
```


## on_cabinet

```python
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```

Note: the allowed objects have no target for the top of the cabinet. The only block target is "drawer_slot", which sits on the drawer floor inside the cabinet, so this code pulls the block into the drawer rather than onto the top. If you need the block on the cabinet top, the task setup needs a named target for that surface.


## take_out

```python
set_l2_distance_reward("palm", "block", weight=8.0)
set_l2_distance_reward("block", "drawer_slot", weight=3.0)
```

Note: the scene puts the block on the table beside the cabinet, not inside the drawer, so the instruction and the scene do not match. The only block-to-drawer term available pulls the block toward `drawer_slot`, which is the opposite of taking it out, and none of the available terms can reward the block being away from the drawer. The code above uses the lowest allowed weight for that required term and adds the palm-to-block term to grab the block. Expect it to be a weak fit for "take the block out"; please confirm whether the block starts inside the drawer.
