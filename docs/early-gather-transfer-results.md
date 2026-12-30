# S368. When should a corrected gather enter the generator?

[Design](early-gather-transfer.md) · [All arms](../reports/early_gather_scores.csv) · [Paired changes](../reports/early_gather_pairs.csv) · [Order checks](../reports/early_gather_flow.csv) · [Decision](../reports/early_gather_gate.csv)

![Fixed correspondence and a controlled change in gather timing](../paper/gather_timing.svg)

## What limits the original prediction?

On 500 images the original Aligned reader recovered 336 signed sewing orders, 234 including operation types, 217 including donor sides and 122 including numerical targets. Requiring complete transfer under the Coupled drawing's independent geometric match retained 101 of those 122. All 101 passed the transferred instruction test and the original and issued residual checks. One failed cutting. The original joint score was 102 because two additional official successes fell outside the signed criterion. In particular the two tests are not nested. The `joint` column in the ordered flow table is their intersection. Both additional successes were on unfamiliar contours.

## What changes if the requested value is known?

We reused the same 23 interventions selected with reference access on [Free](gather-menu-transfer-results.md). A denotes an original Aligned list. C changes only the specified gather values to Center's choices. The first letter chooses the instruction input to the coordinate model. The second chooses the instructions for projection. F uses Free geometry. For every changed design we reproduced the original A and Free coordinates and verified the stitch addresses. All other designs kept their original model outputs, so the comparisons between A and C change only these 23 inputs. Free and Coupled remain different models even on the other 477.

| On the 23 drawings | Complete match | All commands correct | Own requests met | T2 | Cut failures | Verified | Joint | Fixed to Free |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AA |21|0|23|0|1|0|0|0|
| CA |23|0|10|0|1|0|0|0|
| AC |21|21|11|10|0|10|10|11|
| CC |23|23|23|22|1|21|21|21|
| FA |23|0|7|0|2|0|0|0|
| FC |23|23|5|5|2|5|5|5|

Supplying C while drawing as well as projecting gained eleven joint successes over using C only at projection and lost none. Keeping the initial Free correspondence throughout gained ten and lost none. The fixed diagnostic requires all transferred requests, satisfaction of the generated commands and a clean cut. It omits rematching and the separate T2 check. On the eighteen original FC misses, AC recovered six and CC recovered sixteen. The largest per-design shift between A and C **before** projection was 138.151 mm L1, averaging 52.540 mm across the 23 design maxima. Each subsequent projection was limited to 10 mm from its own starting drawing. We did not enforce a common movement budget from the original A drawing to the final C result.

| All 500 designs | Full commands | Verified | Joint | Cut failures | Mean IoU | Stitch F1 | Chamfer (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| AA |103|108|102|85|.742787|.768351|20.448|
| AC |124|118|112|84|.742786|.769115|20.444|
| CA |103|108|102|85|.742909|.769017|20.455|
| CC |126|129|123|85|.743430|.769392|20.421|

We executed 69 additional projections. All returned valid solutions. No intervention occurred on the 111 unfamiliar contours or 42 unfamiliar graphs. All four Coupled arms retained seven and one joint passes respectively. The reported file stores sums in millionths for IoU and stitch F1 and in micrometres for distance. Divide each by the row count and unit scale to obtain the reported means. Here `miss` means the eighteen FC misses among 23 corrected cases. In the parent S365 table it refers to 78 grid-feasible errors.

The primary comparison failed its cut safeguard by one case. We retained the failure and [tested the existing fallback separately](early-gather-cut.md). This is evidence about how to use a supplied request on a selected set. The reference assisted both selection and numerical correction. Neither 123 nor the conditional eleven gains estimate autonomous generation performance.

## Reproduction

Use the [S349 environment](joint-command-drawings-results.md#reproduction) with the [S365](gather-menu-transfer-results.md#reproduction) and [S367](drawing-assignment-cross-results.md#reproduction) archives and the shell functions from [S356](both-endpoints-results.md#reproduction). The commands below start in a clean study directory with the named parent archives. The first eight cases include one intervention.

```bash
args=("$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired")
stages early_gather_draw "${args[@]}"
grade=("$star" "$paired" "$refs" "$(receipt early_gather_draw)")
stages grade_early_gather "${grade[@]}"
run early_gather_draw "${args[@]}" --full --published
run grade_early_gather "${grade[@]}" --full --published
python -B scripts/plot_gather_timing.py --check
python -B -m pytest -q -p no:cacheprovider tests/test_early_gather*.py
```

The drawing receipts begin 0cc05a52 and 9230d1e1. The grade receipts begin d38d1752 and 330d5cc2. Both complete replays matched.
