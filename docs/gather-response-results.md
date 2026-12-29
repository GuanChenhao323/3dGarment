# S264. A few local controls move many failed gathering requests

[Protocol](gather-response.md) · [Reconstruction](../experiments/structure/gather_response.py) · [Native edits](../experiments/structure/native_gather_response.py) · [Counts](../reports/native_response_counts.csv) · [Ranks](../reports/native_response_ranks.csv)

All 26 selected [S263 witnesses](reader-cover-results.md) replayed from the private archives. Each had 22 candidate controls. Of 572 pairs of interventions, 571 preserved layout and all tracked declarations with stable responses. One pants cuff edit failed the type and donor check. The original case remained in the denominator. For the first eligible case we also verified uncached regeneration at baseline and for the first two controls.

| Failed gathers in the selected correspondence | All 26 designs | 20 designs with at least three failing gather bundles |
|---|---:|---:|
| Individual requests | 177 | 161 |
| Panel pairs | 130 | 122 |
| Sewing calls | 61 | 55 |
| Respond to at least one ruffle control | 86 | 84 |
| Respond to at least one tested control | 177 | 161 |
| Without a recorded parameter path | 65 | 63 |
| Controls affecting multiple pairs, summed over designs | 59 | 54 |
| Sum of local response ranks | 47 | 40 |
| Complete response and lower rank than pair count | 21 | 20 |

At the primary threshold 16 designs had rank one, four had rank two and six had rank three or higher. The rank totals and category counts held at both steps and all three thresholds. Every unnamed request responded to some tested change. A missing parameter path in a trace therefore does not establish that a request is independent of design dimensions.

The [decision](../reports/native_response_gate.csv) passes on 20 of 20. Interpreting this result as 40 independently predictable image labels would be unjustified. A rank measures local changes for one body and a finite set of controls. Different initial values can have the same response. We [tested compatibility of absolute values](gather-sharing-results.md) separately.

## Reproduction

Follow [S263](reader-cover-results.md#reproduction) with the original private pattern archives available through the validation statistics file. The native backend is [GarmentCode](https://arxiv.org/abs/2306.03642) at `d449629979028123a5c4dc9e732a2ec19b7fce31`. Use a clean checkout. For an existing full archive add `--published` to the last command. Keep all generated records private.

```bash
export PYTHONHASHSEED=264 PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_native_gather_response.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.gather_response "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.gather_response "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.gather_response "$star" "$paired" "$refs" --full
sha256sum "$star/native_gather_response"/{first,all}/done.json
```

Protocol `ceefe5df`, implementation `e72b4c61`, native checks `c1d31bb2`. First and full receipts begin with `da640f898e9b5ecd` and `9b3dfc98c3cb3769`.
