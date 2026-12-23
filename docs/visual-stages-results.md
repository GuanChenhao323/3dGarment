# S99. Seven recoveries from model choice, 53 failures on gather values alone

[Protocol](visual-stages.md) · [Relaxations](../reports/visual_stages.csv) · [Exclusive gains](../reports/visual_stages_extra.csv) · [Reference tie breaks](../reports/visual_stages_selected.csv) · [Paired changes](../reports/visual_stages_pairs.csv)

The original Mean pair produced 75 numerical matches in 500 first predictions. A reference choosing a complete prediction per input from the 25 aligned [S98](visual-cross-results.md) combinations can reach 82. The same 82 are available among just the five matched pairs. All seven additional cases come from distinct reference groups. Four are covered by just one matched pair.

## Which part needs to change?

| Earliest Mean failure | Layout alone suffices | Reader alone suffices | Both required |
|---|---:|---:|---:|
| Panel graph | 2 | 0 | 0 |
| Boundary given graph | 3 | 0 | 1 |
| Operation type | 0 | 1 | 0 |
| Direction or amount | 0 | 0 | 0 |

No design was recoverable independently by either change. Holding the image comparison of the reader fixed still allows its output to respond to a different predicted boundary. The table is a statement about the two fitted stages. It does not fix the actual commands across different panels.

With reference access to the graph check, the first passing pair under the fixed ordering reached 77 numerical successes. Using boundary correctness as the tie break reached 81 and using type reached 82. These figures depend on the order and require the answers. None is a reference-free selector.

## Which values matter?

We retained the original 3 mm rule for all unmasked amounts and required one consistent correspondence even for the privileged checks. Ignoring the numerical part of the gather check leaves its type and donor direction compulsory. The equivalent computation sets the receiver length in that numerical comparison to zero. No geometric length in a drawing is changed. Ignoring both amounts reproduced all directed scores across 25 pairs and all 500 designs.

| Allowed choice on the same design | Original | Ignore gather values | Ignore ease values | Ignore both |
|---|---:|---:|---:|---:|
| Mean only | 75 | 128 | 82 | 136 |
| Layout, retaining Mean reader | 80 | 148 | 87 | 157 |
| Reader, retaining Mean layout | 76 | 132 | 86 | 147 |
| Any matched pair | 82 | 154 | 91 | 168 |
| Any aligned pair | 82 | 157 | 92 | 173 |

Among Mean's 136 direction-complete cases, 53 failed on gather values alone, seven on ease values alone and one required both relaxations. The gather relaxation added 10.60 percentage points across the 500, with a descriptive 95% interval of 6.90 to 14.29 over 325 groups. Perfect model selection under the unchanged check added 1.40 points with interval 0.42 to 2.64. This comparison identifies room for improvement. It says nothing about whether the missing ratios are visible.

Only one of the 53 gather-only cases had an unfamiliar contour. None had an unfamiliar graph. Even allowing any pair and relaxing both values leaves only one direction-complete output on the 42 unfamiliar graphs. This is a limitation before numerical estimation. We prioritize a different source of evidence for gather amounts on supported structures and retain a separate test of layout coverage. Earlier [amount estimators](deleted-gathers-results.md) and [interpolation bounds](gather-mixtures-results.md) preclude assuming that a better seam average will improve complete designs.

## Reproduction

Start with the [S98 archives](visual-cross-results.md#reproduction) and the paired references. Run with `--first` and then no flag for a fresh analysis. Replay and regenerate the public figure with

```bash
"${cpu[@]}" "$s/visual_stages.py" "$ft" "$star" "$paired" "$refs" --published
"${cpu[@]}" -m experiments.structure.plot_visual_cross
```
