# S94. Neighboring edges did not improve the first choice over panel counts

[Protocol](adjacent-roles.md) · [All counts](../reports/adjacent_roles.csv) · [Paired changes](../reports/adjacent_roles_pairs.csv) · [Decision](../reports/adjacent_roles_gate.csv)

The same first 500 Flat predictions had 188 correct anonymous boundaries. We replaced only the instruction sequences. Adjacent changed commands on 125 designs, repaired three complete sets of operation types and lost two. Its gain over Original was 0.20 percentage points with a descriptive 95% group bootstrap interval from −0.65 to 1.06. **Size and Adjacent succeeded on exactly the same designs for type.** The extra edge context failed the registered test. We retain the original reader and do not start a coordinate comparison.

| First Flat prediction | Types | Directed | Numerical |
|---|---:|---:|---:|
| Original image regression | 147 | 134 | 75 |
| Address | 148 | 135 | 75 |
| Size | 148 | 136 | 75 |
| Adjacent | 148 | 136 | 75 |
| Structure | 108 | 101 | 71 |
| Shift | 106 | 102 | 71 |

The correction predicts a residual above a conditional role frequency. Address conditions on presence of the proposed seam. Size adds the two panel edge counts and number of joins between those slots. Adjacent also uses the previous and next contacts on each side. The numerical setting is always the median for the selected address and role. Adjacent gained four directional successes and lost two versus Original. One numerical success was gained and one lost. Against Structure it gained 47 fully correct sets of types and lost seven. Against Shift it gained 48 and lost six. This supports a contribution from the aligned image regression in this model. Both controls still see the image-generated layout. On first Star, type, direction and numerical counts moved from 146, 134 and 71 to 147, 135 and 71.

## Covering more layouts

Within each image we deduplicated identical state selections across three frozen lists, leaving 15,683 combinations in total. All ranks were restored before scoring. For the 42 unfamiliar graphs, the only correct first Flat boundary had the right directions with Original and lost them with Adjacent. Neither reader produced a complete first numerical program in this subset. At up to 16 choices, Adjacent made one numerical hit available on each of Flat, Star and Reserve. This does not establish a first-choice gain. Across 500 images the corresponding numerical totals were 105, 84 and 86 for Adjacent versus 106, 85 and 87 for Size.

[Automatic digital garment assembly](https://arxiv.org/html/2610.20651v1#S4) uses context across segments to infer sewing topology. [Seam correspondence reconstruction](https://arxiv.org/html/2607.21213v1) evaluates how graph context affects locating corresponding seams. Here all proposed partners stay fixed. The question is whether local neighboring edges clarify the desired operation on a given pair. The [supplied layout diagnostic](supplied-roles-results.md) checks this without first requiring the image generator to recover the right boundary.

## Reproduction

Start with [S92](split-assembly-results.md#reproduction), [S93](full-readout-results.md#reproduction) and the S85 address archive. For new records, omit `--published` from prediction, then run grading with `--first` and again with no flag. Replay using

```bash
"${cpu[@]}" "$s/predict_adjacent_roles.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_adjacent_roles.py" "$ft" "$star" "$paired" "$refs" --published
```
