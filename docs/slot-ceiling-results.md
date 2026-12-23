# S82. The fourth local choice is a tighter limit than the garment budget

[Protocol](slot-ceiling.md) · [Support](../reports/slot_ceiling.csv) · [Paired differences](../reports/slot_ceiling_pairs.csv) · [First sufficient relaxation](../reports/slot_ceiling_losses.csv)

For each design, we ask whether **any** assembly in the given panel bank reproduces the anonymous boundary. A witness may rotate contours and rename panels consistently. It must place every free edge, stitch index and flip correctly. A reference-assisted search supplies these witnesses. They are never predictions. We checked every witness with a second cyclic comparison and reproduced the S79 and S59 endpoint records. There were no unresolved searches.

| Allowed local states | All 500 | 111 unfamiliar contours | 42 unfamiliar graphs |
|---|---:|---:|---:|
| Balanced with the original budget | 319 | 24 | 8 |
| No total budget, up to four per slot | 335 | 29 | 10 |
| No total budget, up to sixteen per slot | 432 | 66 | 27 |
| All training-local states | 486 | 97 | 38 |
| Shifted image, up to four per slot | 204 | 5 | 2 |

The larger banks keep the original image-generated anchor at each occupied position. At four per slot they contain 236 states per image and at sixteen they contain 544, compared with 21.8 on average after the original pruning. The three larger banks are reference controls for diagnosis. Their cost is not the original proposal budget.

The original bank missed 34 of 42 unfamiliar graphs. Lifting the global budget recovered two. The next twelve local choices recovered 17 more, with a paired improvement of 40.48 percentage points over the four-state bank and a 95% group bootstrap interval from 26.19 to 54.76. The remaining local alphabet added eleven. No training-local assignment could represent four. Among these 42 designs the four-state bank provided eight more exact boundaries than the shifted control and lost none. Visual evidence helps, yet useful alternatives often rank below the fourth position.

We will test local scores that give partial credit for neighboring contacts and compare them with single-contact evidence at the original budget. The four-state bank without a global budget will distinguish changed local rankings from allocation effects. A correct candidate still needs to be selected, given the right command and drawn.

## Reproduction

Use the [S81 prediction archive](cyclic-evidence-results.md#reproduction) and the S59 and S79 grades. Run the following with `--first` and then without a flag for a fresh study, or replay the published results as shown.

```bash
"${cpu[@]}" "$s/slot_ceiling.py" "$ft" "$star" "$paired" "$refs" --published
```
