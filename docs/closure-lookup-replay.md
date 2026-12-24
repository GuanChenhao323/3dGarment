# Replaying the S208 stronger construction controls

[Decision rule](closure-lookup-location.md) · [Implementation](../experiments/structure/closure_lookup_location.py) · [Original lookup](neutral-lookup-results.md) · [Initial comparison](closure-localization-results.md)

Use the environment and path variables in [the training replay](sewn-spacing-replay.md). This invocation uses the archived Joint planner, Free vector weights and rule sequences. It fits no parameters.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.closure_lookup_location \
  "$ft" "$data" "$serial" "$plain" "$relations" \
  "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" \
  "$star" "$paired" "$refs"
```

The original command checks each Predicted and Equal drawing exactly on replay. It saves the two additional drawings for each image before loading scoring references. If two command sequences coincide, the same drawing is used. The stored lookup archive digest is `0a53b6eba4bae0cbddd9cec000829a19c8f8a015af25e0aaae5084966bc085a6`. The eight-image prediction digest is `d8c10fc304ee3071bbf499621ac7aee64e63ed42855c3863cd9f7798ff93f651`. Once results are published, append `--published` to verify the saved predictions and repeat the scoring. The full private archive stays on the server.

## Reading the comparisons

Each row compares Predicted with one control. Every image yields three binary outcomes at each RMS threshold. Let P denote Predicted, E equality and C the control being tested.

| Column | Designs counted |
|---|---|
| reproduced | P and C pass, E fails |
| restored | E and C pass, P fails |
| extra | C alone passes |
| lost_common | P and E pass, C fails |
| gain | P passes, C fails |
| loss | C passes, P fails |

The identities below separate the contribution of different successful designs from the net effect. An identical pass total can hide substitutions.

- gain = predicted_wins − reproduced + lost_common
- loss = restored + extra
- predicted − control_pass = gain − loss

The column `same` counts identical complete command sequences irrespective of pass status. Fixed retains neural predictions of the gather site and donor. Only Local substitutes the structural training table for both of those decisions.
