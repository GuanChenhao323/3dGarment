# Relative panel supervision changes matching without a net verification gain

[Plan](panel-extent.md) · [All groups](../reports/panel_extent_scores.csv) · [Paired changes](../reports/panel_extent_pairs.csv) · [Decision](../reports/panel_extent_gate.csv)

We compared separate support errors (Solo) with their difference (Relative) on graph-distinct panel pairs, holding the original Free training schedule and the image-generated partners fixed. The two new models saw 108,486 directed pairs from 9,783 of the 10,000 training designs per epoch. The 128-design pilot reproduced the control weights. Both models completed 18 epochs. All 500 development images returned a valid solution in each arm.

| Model | Complete | Signed verified | Signed Joint | Cut failures | T2 | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Free | 184 | 111 | 87 | 80 | 181 | .740994 | .769419 |
| Solo | 183 | 112 | 88 | 77 | 182 | .741334 | .765608 |
| Relative | 189 | 111 | 87 | 69 | 183 | .741605 | .770468 |

**Keep Free.** On the primary comparison Relative gained 12 complete matches and lost six against Solo. The paired change was +1.2 percentage points (95% design interval −0.4 to +3.0). It gained 12 and lost seven against Free. Relative resolved 23 cutting failures and introduced 12 against Free, a net −2.2 points (−4.6 to 0). Neither comparison establishes an improvement across structures.

The net gain in complete matches did not carry through to signed verification or signed Joint. Against Free, Relative gained four and lost four on each measure. Of 59 previously missed assignments on exact contour plans, Relative recovered seven complete matches, Solo two. None verified. On the 111 unfamiliar contours signed verification fell from three with Free to one with Relative. No model achieved a complete match on the 42 new panel multigraphs. The last two observations limit a claim of broader coverage.

## Replay

Use [the same private inputs](redraw-replay.md). Training code `78aa083e`. Drawing and grading code `c6c0d3da`. Use the original small Free fit in place of the full vector fit in the pilot. The two prediction heads are fitted without validation selection.

```bash
python -B -m experiments.structure.train_panel_extent "${d[@]}" "${heads[0]}" "${heads[1]}" "$vec/small" "$star" --small
python -B -m experiments.structure.train_panel_extent "${d[@]}" "${heads[0]}" "${heads[1]}" "${heads[2]}" "$star"
python -B -m experiments.structure.draw_panel_extent "${d[@]}" "${heads[@]}" "$star" "$paired" --published
python -B -m experiments.structure.grade_panel_extent "$star" "$paired" "$refs" --published
```

Pilot training `ae18cf38463cab83edaf780d75ba06f24ba91bb1a32e1405a8c4a636c1dad1d1`. Full training `7673c64e7c2bd4d9e25daa62a5baa7911af85e00be66f55405d522451ff682b1`. Full predictions `78e441a9fad70bc34abfba78aa98b32624149971555b37d38f509c0143f15593`. First eight grades `730adc3f0c01fe452b83b9ed8dc3b050064dfab8c8ca99c96230aae3845853f6`. Full grades `0df9a164b694cfdc650cd793c948d0b8b5f00322a38475ab9bf5f9793438b119`.
