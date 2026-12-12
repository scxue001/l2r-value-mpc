## put

```python
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## store

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## tidy

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## drop_in

```python
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## pick_up

```python
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## carry_release

```python
set_l2_distance_reward("palm", "block", weight=4.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```


## step_by_step

```python
set_l2_distance_reward("palm", "block", weight=4.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```


## gripper_words

```python
set_l2_distance_reward("block", "drawer_slot", weight=7.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## reach_first

```python
set_l2_distance_reward("palm", "block", weight=6.0)
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
```


## lift_10cm

```python
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## back

```python
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## left_side
```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```

The available terms can't express "left side". The drawer_slot position is fixed, and no term takes a sub-position inside the drawer. So this puts the block in the drawer at the slot, and the side it lands on depends on where the slot is.


## then_close

```python
set_l2_distance_reward("block", "drawer_slot", weight=8.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## hand_me

```python
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```

I can't express handing the block to you with these reward terms. The only place the block can be sent is the drawer slot. These terms therefore make the palm go to the block and carry it to the drawer slot, which is the nearest thing available.


## on_cabinet

```python
set_l2_distance_reward("block", "drawer_slot", weight=5.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```

Note: the only available target for the block is "drawer_slot", which is inside the open drawer, not on top of the cabinet. No reward term here can point at the cabinet top, so this program cannot express "on top of the cabinet". It will bring the block to the drawer slot instead. Placing it on the cabinet top would need a different target object or a fixed-position goal.


## take_out

```python
set_l2_distance_reward("block", "drawer_slot", weight=3.0)
```

Note: the only reward available for the block is closeness to "drawer_slot", and that term is required. I can't reward moving the block away from the slot, so this is the weakest allowed setting (weight 3). It can't express "take the block out", and it will pull the block toward the drawer. I left out the palm-to-block term so the controller isn't also pushed to grasp the block.
