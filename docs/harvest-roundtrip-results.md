# Reference geometry and declared seam requirements can disagree

[Audit protocol](harvest-roundtrip.md) · [Sensitivity protocol](reference-sensitivity.md) · [Counts](../reports/roundtripref_cases.csv) · [Seam transitions](../reports/roundtripref_seams.csv) · [Cut diagnostics](../reports/roundtripref_cut.csv)

The source of a reference declaration matters for the paper's claim. We read only the 500 development IDs, retrieved the corresponding local harvest records, rebuilt the entire SGSL geometry and constraint strings and required exact equality to both frozen strings before measuring any discrepancies. All 500 matched. This extends the [earlier source check](../scripts/trace_target_mismatch.py) by crossing both parameter precisions with both geometries, checking cut validity and solving simultaneous movement bounds. We compare harvested records with their serialized equivalents. The earlier transformation from the native design program to a harvested record remains a separate source of error.

## What serialization changes

| Requirement | Seams | Harvest failures | Persistent | Introduced | Removed | Decoded failures |
|---|---:|---:|---:|---:|---:|---:|
| Equal | 10,585 | 424 | 408 | 6 | 16 | 414 |
| Ease | 1,089 | 26 | 25 | 0 | 1 | 25 |
| Gather | 2,592 | 214 | 209 | 4 | 5 | 213 |
| All | 14,266 | 664 | 642 | 10 | 22 | 652 |

We compare analytic arc lengths at the same ordered source addresses with equality, one-sided ease or the declared gather ratio. Residuals above 3 mm fail. A total of 212 original and 211 decoded designs had at least one such failure. Holding the coordinates fixed and replacing only the full-precision ratios by the three-decimal values changed **zero threshold decisions** in either direction on both geometries. This does not imply that each residual was unchanged. Encoding the geometry introduced ten failures and eliminated 22. Of 652 failures in the decoded references, 642 (98.5%) were present before encoding.

Of the 500 original targets, 98 had a T1 failure. These comprised degenerate edges in 36 and sharp angles in 67, with overlap. Of 75 affected decoded designs, all had sharp angles and nine had degenerate edges. No new design crossed into T1 failure, although the spike count increased from 350 to 379. The counts describe this checker at its configured thresholds. They do not establish whether a tailor could manufacture the items.

## Could a solver satisfy the declarations?

The original geometry met both T1 and every directed requirement on 248 designs. The decoded geometry met both on 264. We minimized the maximum L1 displacement using the same length program as [the motion analysis](role-capacity-results.md). We supplied every reference declaration and used the decoded reference drawing as the starting point. The solver held sewn chord directions fixed, allowed unsewn straight lines to turn, included curve supports and checked reconstruction at a numerical tolerance of 0.00001 mm.

| Input | Designs | Already meet both | Fit lengths at 10 mm | Witness also T1 valid | Fit lengths at 30 mm | Witness also T1 valid |
|---|---:|---:|---:|---:|---:|---:|
| All | 500 | 264 | 471 | 401 | 490 | 416 |
| Novel graph | 42 | 10 | 38 | 26 | 41 | 28 |
| Matched familiar | 42 | 9 | 37 | 27 | 41 | 29 |

Every drawing admitted a length solution without a radius cap. Ten required more than 30 mm in this family. The T1 counts use the particular returned witnesses. A different optimum might cut better. These results use true shapes, connections and declarations. They give neither a generation score nor an upper bound on generation. In particular, matching the decoded target exactly cannot by itself guarantee satisfying every independent declaration.

## What the harvest flags mean

The [program hook](../sewable/harvest/hooks.py) marks an interface mismatch above 3 mm before trying to explain the factor through design parameters. This warning applies to the interface and can occur on an individually passing seam. The [credibility filter](../sewable/harvest/reinstantiate.py) permits a ratio band in addition to the strict 3 mm tolerance and distinguishes unexplained mismatch from uncertain intent. The frozen build used `carry_declared` and retained both. The [disjoint breakdown](../reports/refsplit_flags.csv) applies the following priority order.

| First applicable flag | Reference seams | Failed at harvest | Above 30 mm |
|---|---:|---:|---:|
| Uncertain intent | 31 | 31 | 14 |
| Unexplained program mismatch | 269 | 269 | 104 |
| Remaining program warning | 2,439 | 348 | 0 |
| None of the three | 11,527 | 16 | 0 |

Every one of the 118 large residuals carried one of the first two flags. Since the flags use the relation and geometry as inputs, their association with high residuals is expected. A flag cannot tell us whether the drawing, the declared operation, or the mapping back to a stored panel is at fault.

## Sensitivity of the generation comparison

These [post hoc paired counts](../reports/refsplit_outside.csv) refer to the original 484 images outside the selected pilot. We use each reference's status to group existing outcomes, without dropping any design or changing any label. Each pair of rows below partitions all 484. Different partitions overlap. All columns except Direct refer to the same [Scaled solver](cumulative-margin-results.md). The last four columns are retained joint counts. The corresponding [500-image analysis](../reports/refsplit_all.csv) includes the selected 16.

| Reference condition | n | Complete Program matches | Direct Program | Scaled Program | Scaled Mode | Scaled Measured |
|---|---:|---:|---:|---:|---:|---:|
| Uncertain or unexplained | 81 | 2 | 1 | 2 | 1 | 0 |
| Neither | 403 | 163 | 46 | 78 | 75 | 50 |
| T1 and all decoded requests pass | 250 | 136 | 38 | 59 | 57 | 45 |
| At least one decoded failure | 234 | 29 | 9 | 21 | 19 | 5 |

On the 403 designs without either credibility flag, Scaled Program gained 32 retained joint successes over Direct with no losses (+7.94 points, 95% interval +3.90 to +13.13 over 252 contour groups). Even on the 250 passing the stricter reference checks, there were 21 gains without loss. The conversion result survives both checks. On those 403 inputs Program gained three over Mode on retained joint but independently verified and retained 89 against 91, with four gains and six losses. Only two of the 81 flagged inputs had a complete Program match. The groups differ sharply in difficulty and the contrasts are exploratory. We keep the original comparison and make no inference that removing warnings would solve generation.

## Reproduction

Use the [same private paths](role-capacity-results.md#reproduction) after the [dimension intervention](witness-dimensions-results.md) and [conversion comparison](cumulative-margin-results.md). The frozen build statistics point to the original home-directory harvest archives. The script uses only the development cohort. Run the first two commands only on fresh outputs, then use the published checks for completed archives.

```bash
twice scripts/harvest_roundtrip.py "$star" "$paired" "$refs"
"${cpu[@]}" scripts/reference_sensitivity.py "$star"
"${cpu[@]}" scripts/harvest_roundtrip.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/reference_sensitivity.py "$star" --published
```

Full manifest prefixes are `24c80dd8` and `293ba783`. Private records retain per-edge assignments, source digests, measurements and movement witnesses. The public tables are aggregated.
