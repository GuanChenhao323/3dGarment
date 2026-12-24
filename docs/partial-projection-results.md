# Keeping successful seams can discard progress on the others

[Choice protocol](partial-projection.md) · [Scores](../reports/partial_scores.csv) · [Paired differences](../reports/partial_pairs.csv) · [Gate](../reports/partial_gate.csv) · [Residual protocol](partial-residuals.md) · [Directed results](../reports/partial_directed.csv) · [Differences](../reports/partial_directed_pairs.csv) · [Progress check](../reports/partial_progress.csv)

On the same 500 development images we allowed each moved endpoint to use either its original position or the projected one. When all generated requests passed, both policies kept the full projection. Otherwise **Component** kept successful groups of requests linked by shared moved vertices. **Minimum** kept each request that passed after projection and minimized total travel. We enumerated the two positions of at most four endpoints per protected seam, excluded combinations outside tolerance, and solved the resulting binary linear program. A mixed drawing failing structural, cutting or short-edge checks returned to raw. All choices were sealed before grading. Rejected drawings contribute zero successes and zero shape scores. No method changed the operations or stitch partners.

## Primary development checks

| Source and policy | Mixed | Vetoed | Cut failures | T2 | Verified | Joint | Repair | Harm | Net | IoU | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Program projected | 0 | 0 | 38 | 108 | 76 | 64 | 332 | 140 | 192 | .671157 | .610480 |
| Program Own | 0 | 0 | 12 | 109 | 76 | 64 | 113 | 9 | 104 | .673623 | .617680 |
| Program Component | 81 | 6 | 12 | 109 | 76 | 64 | 205 | 31 | 174 | .673204 | .615839 |
| Program Minimum | 148 | 15 | 12 | 109 | 76 | 64 | 296 | 49 | 247 | .672884 | .615196 |
| Geometry projected | 0 | 0 | 28 | 109 | 76 | 63 | 259 | 68 | 191 | .680168 | .626655 |
| Geometry Own | 0 | 0 | 16 | 109 | 76 | 63 | 84 | 23 | 61 | .681539 | .634210 |
| Geometry Component | 89 | 4 | 16 | 109 | 76 | 63 | 150 | 24 | 126 | .681287 | .631773 |
| Geometry Minimum | 131 | 10 | 16 | 109 | 76 | 63 | 220 | 30 | 190 | .681150 | .629908 |

Program uses emitted instructions. Geometry uses the training lookup Procedure. Own restores the whole drawing when any generated request fails. All four policies achieved 156 own passes for Program and 165 for Geometry. Both local policies passed the first screen. Minimum gained 55 net repairs on Program by foregoing 36 repairs and preventing 91 harms on balance. The paired mean gain was .110 per input [.016, .214]. F1 rose by .004716 [.000069, .009407]. Geometry gained .003253 [−.001306, .007852] in F1 and lost one net repair. On Geometry one new cutting failure appeared while 13 disappeared. The bootstrap intervals describe the development cohort. Neither source gained a Verified or Joint success under Minimum.

## Independent directed test

The standard checker accepts warnings and can swap the longer side. The second test keeps the declared donor fixed. We tracked the original 7,632 Program and 7,823 Geometry matches. Program rejected 32 designs and another 11 had no matches. Geometry rejected 26 and another ten had no matches. The respective 4,820 and 4,629 unmatched generated seams have no independent directed measurement. For each matched pair, excess is the positive part of directed residual minus 3 mm. Saved millimetres sum the decrease in excess against raw. The last column restricts that sum to pairs above tolerance both before and after.

| Drawing and policy | Directed repairs | New failures | Net | Saved mm | Saved on persistent failures, mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Program projected | 328 | 136 | 192 | 6,136 | 5,327 |
| Program Component | 208 | 26 | 182 | 1,631 | 447 |
| Program Minimum | 300 | 46 | 254 | 1,612 | 464 |
| Program Procedure | 294 | 52 | 242 | 2,559 | 1,250 |
| Program Equal | 347 | 136 | 211 | 3,314 | 2,898 |
| Geometry projected | 275 | 53 | 222 | 1,207 | 417 |
| Geometry Component | 168 | 18 | 150 | 768 | 115 |
| Geometry Minimum | 238 | 22 | 216 | 185 | −530 |
| Geometry Equal | 423 | 155 | 268 | 2,984 | 2,022 |

Minimum retained only 26.3% of the total progress on Program and 15.3% on Geometry. Its change against projection was −9.05 mm per input [−12.53, −5.57] and −2.04 mm [−5.10, +1.04], respectively. Both local policies missed the 75% safeguard on both generators. The large difference on Program comes mainly from seams that still fail. On identical Program drawings Emitted saved 7.16 mm more per input than Procedure [3.30, 11.32] while producing more new failures. This aggregate is sensitive to long or badly misplaced edges.

Of 136 directed harms under full Program projection, 125 had the wrong type, nine the wrong amount and two an instruction within tolerance. Geometry had 30 type, two donor, 17 amount and four within-tolerance errors among 53 harms. These are associations on the assigned seams. A neighboring instruction can move a shared vertex.

**Decision.** Keep the current projector. Test whether agreement with a second training-only estimate can identify where to retain continuous progress. Keep the aggregate millimetre and threshold tests together. The formal reserved comparison is unchanged.

## Reproduction

Use the [paired input paths](paired8-direction-results.md) with the private study root. Run the commands in order. Omit `--published` only on a new archive. S184 used 3e137946 with the test fixture corrected in 0f66e3a1, then cbfd192e for scoring. S185 used 43bce81a.

```bash
"${cpu[@]}" -m experiments.structure.partial_projection "$val" "$addr" "$star" --published
"${cpu[@]}" -m experiments.structure.grade_partial_projection "$val" "$addr" "$refs" "$star" --published
"${cpu[@]}" -m experiments.structure.partial_residuals "$val" "$addr" "$refs" "$star" --published
```

Full receipts in command order

```text
5b319379792ad0e2822a31f184f7730f7316b91abf19d2d8aefbb5af346c83ce
b7003906fd1312d705203339de5b8824b8dd8c25fad5571f1ab7bdb8415162fe
4bbf3e722ea7db426e58165692d0c4d734f8e1710c70134a842c74bbeba12881
```
