## put

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## store

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=3.0)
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
set_l2_distance_reward("palm", "block", weight=4.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```


## carry_release

```python
set_l2_distance_reward("palm", "block", weight=4.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```


## step_by_step

```python
set_l2_distance_reward("palm", "block", weight=5.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```


## gripper_words

```python
set_l2_distance_reward("palm", "block", weight=4.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```


## reach_first

```python
set_l2_distance_reward("palm", "block", 4.0)
set_l2_distance_reward("block", "drawer_slot", 6.0)
```


## lift_10cm

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## back

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```


## left_side

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=4.0)
```


## then_close

```python
set_l2_distance_reward("palm", "block", weight=3.0)
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
```

The drawer-closing part of the instruction cannot be expressed here, because `set_joint_fraction_reward` is not available in this task.


## hand_me

```python
set_l2_distance_reward("palm", "block", weight=8.0)
set_l2_distance_reward("block", "drawer_slot", weight=3.0)
```

The required block-to-drawer_slot term is kept at its minimum weight so the palm-to-block term dominates the hand-off. The instruction does not mention the drawer, so this term still pulls the block toward the drawer floor; if the block should not be placed in the drawer, that conflict needs to be resolved before this is used.


## on_cabinet

```python
set_l2_distance_reward("block", "drawer_slot", weight=6.0)
set_l2_distance_reward("palm", "block", weight=3.0)
```

Note: none of the allowed objects is the top of the cabinet. The only target available for the block is "drawer_slot", which is on the drawer floor inside the open drawer, so this sets the block into the drawer rather than on top of the cabinet.


## take_out

```python
set_l2_distance_reward("palm", "block", weight=8.0)
set_l2_distance_reward("block", "drawer_slot", weight=3.0)
```

Caveat: the required term `set_l2_distance_reward("block", "drawer_slot")` rewards the block being close to the drawer slot, which pulls it into the drawer. That is the opposite of "take it out". The block also starts on the table outside the drawer, so there is nothing to remove from the drawer. No allowed combination of these functions expresses "move the block away from drawer_slot". The code above keeps the required term at its minimum weight and adds the palm-to-block term at its maximum weight so the gripper reaches the block. It will not produce the requested motion on its own. You need an extra term (for example, a reward on the block being far from drawer_slot), or a clarified instruction.
