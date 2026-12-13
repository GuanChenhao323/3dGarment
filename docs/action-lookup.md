# Can training stitch layouts explain the gain?

The [common-start experiment](common-start.md) gained 21 verified designs over equality and lost one. We ask whether a table of training declarations can recover those same gains. The comparison was registered in the [daily record](../reports/daily/2026-12-13.md) before projecting the lookup rules. It reuses 500 development images. The 2,000 formal inputs remain sealed.

## What the rule reader knows

Plain generates the boundary and stitch actions from the image. Every method uses the same generated panel coordinates, independent closure, stitch pairs and correspondence protocol. The table reads **only the generated actions**. It receives no coordinates, image features, sample IDs or reference layout. The upstream image model can still encode design information in the actions. The [earlier ambiguity analysis](assignment-intent.md) used true action sequences and addressed a different question.

The [training pass](../scripts/action_lookup.py) reads 10,000 training streams. It reduces the target to equality, gather on the first emitted side or gather on the other side. Ease maps to equality for this comparison. Each key takes the most frequent class, breaking ties in that order. For a gather, we exponentiate the median log ratio for the winning donor and clip to [1.1, 3].

* Exact indexes the full action string and opening position. It removes the serialization bit specifying which side was written first and preserves flip, panel order, cyclic start, free edges and live seam pointers.
* Local reads each side's cyclic sewn/free mask starting at the edge, in traversal order. The key also records flip, self-stitching and whether the previous and next edge pairs continue this same seam with matching orientation.
* Backoff, the primary lookup control, uses Exact for a known string and Local otherwise. Missing keys default to equality. Each lookup converts the donor back to the written edge order before solving.

The [projection](../scripts/project_action_lookup.py) uses the same targets and 10 mm per-vertex L1 budget as Separate. The [grader](../scripts/grade_action_lookup.py) reuses identical solutions after checking the archived inputs. It evaluates changed solutions against independent declarations, recomputes correspondence and counts every rejected generation. The original 3 mm tolerance applies. Verification requires complete initial matching and stable rematching as well as seam and cutting checks. Local run scores hold initial matches fixed. Missing runs fail.

## Verification and local conflicts

| Rule reader | T2 / 500 | Verified / 500 | Exact graph and verified | Matched errors / 8,974 | Both roles correct / 128 | Run passes / 128 | Both runs pass / 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Post | 103 | 63 | 38 | 1,916 | 0 | 1 | 0 |
| Separate | 126 | 83 | 58 | 1,702 | 117 | 109 | 51 |
| Measured | 124 | 81 | 57 | 1,719 | 116 | 113 | 54 |
| Exact | 127 | 83 | 58 | 1,836 | 110 | 109 | 53 |
| Local | 129 | 85 | 60 | 1,847 | 102 | 101 | 49 |
| Backoff | 127 | 83 | 58 | 1,844 | 112 | 111 | 54 |

Of 500 designs, 485 produced a drawing and 180 had complete initial matching. Among the 485, 393 generated streams occurred in training. Local found keys for 12,702 of 13,078 predicted pairs. The 64 designs with incompatible neighboring reference ratios spanned 27 contour graphs. Of their 128 runs, 117 had both segments matched. A run can pass a tolerance check with an incorrect role.

**Every one of the 21 additional verified designs that Separate recovered over Post was also recovered by each lookup.** All 21 used streams seen in training. They spanned three reference graphs and three normalized generated strings, with 11 designs in the largest group for each measure. Local gained another design. These comparisons concern additional passes over Post. The verified sets of Separate and Backoff differ by one win and one loss, for a difference of 0.0 percentage points (paired 95% interval −0.6 to +0.6). Separate minus Backoff is +0.000740 for IoU and +0.000484 for stitch F1. The intervals include zero in both cases.

Separate reduced fixed-address errors on 114 designs and increased them on 55 relative to Backoff. The mean difference is −0.284 errors per input (−0.450 to −0.110). On 111 unseen graphs the counts were 511 and 567, respectively. Neither reader verified any of these designs. The intervals use 10,000 paired design resamples with seed 1212. They condition on the trained models and do not account for exploratory comparisons or possible dependence among similar layouts.

## How often do we need a different amount?

A [post-hoc audit](../scripts/audit_lookup_amounts.py) looked up every original reference declaration, including those lacking generated counterparts. All 128 incompatible runs use the same 1.1 gather ratio. The full reference set contains 129 gathers within 0.000001 of 1.1 and 2,463 others. A design may contribute to both groups.

| Gathers outside 1.1 | Matched | Correct donor | Requested length within 3 mm | Pass after projection | Correct donor and pass |
|---|---:|---:|---:|---:|---:|
| Separate | 971 | 747 | 149 | 134 | 125 |
| Measured | 971 | 740 | 128 | 119 | 107 |
| Backoff | 971 | 380 | 34 | 63 | 38 |
| Local | 971 | 325 | 36 | 63 | 36 |

Requested length uses the initial generated donor length times absolute inverse-ratio error and requires a correct donor. A projected pass checks the final geometry against the reference. It can arise despite a wrong request. Of the 303 designs with at least one such gather, only 62 had complete initial matching. Even within these 62, Separate missed at least one such gather on 61. None of the six methods verified any of the 303.

The local allocation comparison supports preserving different instructions on neighboring segments. A simple structural lookup explains the extra whole-design passes here. The remaining conditional advantage for Separate combines role selection with amount estimation. To isolate amount estimation, the next comparison should hold the selected donor fixed and exchange amounts within repeated generated layouts. It must retain missing seams and evaluate changes at the design level.

## Reproduction

Follow the [common-start](common-start.md#reproduction) and [run transfer](paired-runs.md#reproduction) instructions. Retain the original arrays and directory names, including P for completed-pair predictions, the second entry of args for training labels and D for the run analysis. Assign L a fresh path under the server home. The shell helper runs the first eight cases before all 500. Only the grading and audit stages load validation references.

```bash
set -e
run_both scripts/project_action_lookup.py "${args[1]}" "$P" "$H/draw" "$F/draw" "$J/blind" "$L/blind"
run_both scripts/grade_action_lookup.py "$PAIR" "$REF" "$H/draw" "$J/blind" "$H/grade" "$J/grade" "$D/transfer" "$L/blind" "$L/grade"
run_both scripts/audit_lookup_amounts.py "$PAIR" "$REF" "$H/draw" "$J/blind" "$H/grade" "$D/bounds" "$L/blind" "$L/grade" "$L/amounts"
run_both scripts/canonical_lookup_counts.py "$J/blind" "$L/blind" "$L/grade" "$L/canonical"
PYTHONPATH="scripts:." python -B -m pytest -p no:cacheprovider -q tests/test_action_lookup.py tests/test_action_lookup_tables.py tests/test_canonical_lookup_counts.py
```

Use the lookup.csv in L/canonical/all. The initial export in L/grade/all counted reversals of symmetric equalities as different serialized operations. The [final pass](../scripts/canonical_lookup_counts.py) ignores those reversals when computing same_separate, eligible_same, disagree and amount_only. It checks the paired contrasts and support counts for byte equality. Against Separate, Backoff differs on 2,521 generated joins, of which 1,197 change only the requested amount.

The [comparison](../reports/action_lookup.csv), [paired contrasts](../reports/action_lookup_pairs.csv), [layout counts](../reports/action_lookup_support.csv) and [amount audit](../reports/action_lookup_amounts.csv) contain aggregates. The support table's n is the total development denominator and designs gives the subset size. Its exact_hit field counts full normalized stream matches, distinct from a correct reference graph. All per-design records remain on the research server.

The [fixed-donor exchange](generated-amount-exchange.md) now separates the amount prediction from donor selection and tests how much the initial drawing limits projection.
