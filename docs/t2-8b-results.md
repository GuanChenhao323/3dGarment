# What changes when unmatched seams fail the equality check?

We followed the [development protocol](t2-8b-sensitivity.md) after seeing a [ranking reversal on a separate planner](t2-reversal-results.md). We replayed 16 pilot cases and then all 500 paired 8B development images, including the pilot. The two generators independently produced panels and links. The study reuses the [original predictions](paired8-results.md). It adds no new independent images. No reserved cases entered this analysis.

## Paired outcomes

Each row uses all 500 scheduled inputs. Complete requires a nonempty one-to-one match between the initial and reference stitch sets. Strict requires both complete correspondence and T2. T2 uses equality on unmapped predicted seams. The sensitivity column adds back only failures confined to that fallback. A rejection or absence of any matched stitch still fails. This deliberately permissive calculation cannot certify a missing relation. The registered outcome remains T2.

| Drawing and policy | Rejected | Complete | T2 | Strict | Fallback only | Sensitivity |
|---|---:|---:|---:|---:|---:|---:|
| Geometry raw |26|141|80|64|80|160|
| Geometry equal |26|141|102|68|103|205|
| Geometry procedure |26|141|109|81|103|212|
| Program equal |32|126|96|61|100|196|
| Program procedure |32|126|104|76|104|208|
| Program emitted |32|126|108|78|95|203|

Program emitted passes T2 on 37 images where raw Geometry fails and fails on 9 where raw Geometry passes. The corresponding gains and losses are 26 and 12 under strict scoring and 83 and 40 under sensitivity. Of the 500 images, 113 have complete correspondence on both sides, 28 only for Geometry, 13 only for Program and 346 for neither, including rejections. The advantage on T2 comes with a mean stitch F1 reduction of 0.023819.

The difference against Geometry equal changes from +6 to −2 when fallback-only failures are ignored. Against Procedure on the same Program drawing it changes from +4 to −5. Against Geometry procedure it stays negative (−1 to −9). Against equality on the same Program drawing it stays positive (+12 to +7). The stronger independent verification in the [lookup comparison](paired8-results.md) gives 76 for Program emitted and 76 for Geometry procedure, with 61 shared successes. We have no clear advantage over the training lookup.

[All outcomes](../reports/paired_fallback_scores.csv) · [Paired changes](../reports/paired_fallback_pairs.csv). In the paired table, gain and loss use the named metric. The two fallback columns always describe the original T2 discordances. Control and emitted denote completeness on just that side.

## Where correspondence first breaks

This additional retrospective breakdown joins the sealed initial [capacity audit](../scripts/audit_edge_capacity.py) by image rank and checks the input digests. Each drawing enters exactly one row, at its first failed check. Columns show total drawings and the subset failing solely on fallback under each stated policy.

| First failed check | Geometry | Raw fallback only | Program | Emitted fallback only |
|---|---:|---:|---:|---:|
| Rejection |26|0|32|0|
| Too few panels |95|23|104|23|
| Insufficient edges even after reassigning panels |46|13|45|11|
| Panel assignment |37|14|35|16|
| Edge assignment |54|9|47|9|
| Stitch count |61|5|65|19|
| Occupied endpoints |21|3|23|1|
| Partners only |19|13|23|16|
| Complete |141|0|126|0|

Of 342 accepted incomplete Program drawings, 149 have a capacity shortage, 82 fail the current panel or edge assignment and 111 reach all required addresses but use different links. Only 23 reach the partner-only stage. These are ordered diagnostics under the current representation. Several defects can coexist. In particular a successful reassignment does not imply a correct design.

Prioritize an image-conditioned panel and boundary plan before freezing the drawing. Test whether it reduces shortages while preserving IoU, pairing F1 and independent verification on the full denominator. Keep instructions and projection fixed. A decrease confined to fallback failures would leave the structural problem open. [Stage counts for all policies](../reports/paired_fallback_capacity.csv).

## Replay

Use the private frozen inputs from the [paired readers](paired-policy-disagreement.md) and the [free drawing study](free-seam-bounds.md). Run the first two invocations only when constructing a fresh study. For a sealed study run the published checks directly. The capacity check repeats the pilot before aggregating the cohort.

```bash
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$HOME/venvs/sewable/bin/python"
z="$HOME/sim_outputs/stitch_8b_fb129a5"
validation="$z/validation_0bdd7f0f"
ca="$z/address_65cde9b2/canonical_fd036c34"
draw="$ca/inputs/generated"
lookup="$ca/grade/generated"
refs="$HOME/sim_outputs/sft/freeze_v2_len/sft.val.jsonl"
head="$z/read_edges_1550c98c"
archive="$z/continued_dev_9468483f/audit"
C=(nice -n19 "$py" -B scripts/paired_fallback.py "$validation" "$draw" "$lookup" "$refs" "$head")
"${C[@]}" --first
"${C[@]}"
"${C[@]}" --published
nice -n19 "$py" -B scripts/paired_fallback_capacity.py "$head" "$archive" "$validation" --published
```
