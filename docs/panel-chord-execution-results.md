# Better local coordinates did not improve garment verification

The [local screen](panel-chord-results.md) used a subset on which we could directly compare vertex indices. We now evaluate every development image under the [frozen whole-design criteria](panel-chord-execution.md). All methods start with the Program-guided planner, one 8B draft and Separate's fixed instructions. Only the initial geometry changes. A complete match requires an independent one-to-one correspondence of all predicted and reference seams. Verification also requires directed residuals within 3 mm, cutting validity, T2 and stable rematching after projection. Joint success requires the whole reference program to be recovered within tolerance and the output to satisfy its own instructions.

| Method | Complete | T2 | Verified | Self-pass | Joint success | Cut failures | Panel IoU | Stitch F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 183 | 181 | 114 | 475 | 58 | 80 | .741868 | .768626 |
| Aligned | 185 | 180 | 112 | 475 | 57 | 77 | .744315 | .768550 |
| Shift | 181 | 181 | 111 | 474 | 55 | 77 | .733513 | .762705 |
| Scale-only | 186 | 181 | 115 | 475 | 58 | 79 | .742166 | .769665 |

All 500 inputs produced valid drawings and solutions in each arm. Of those, 184 were unchanged across arms. We scored 901 additional distinct drawings after within-design reuse. Original reproduced the sealed pilot and prior totals. The four arms repaired 50, 48, 52 and 48 reference violations and introduced 5, 7, 4 and 3, respectively, during final projection. These are seam counts under each drawing's own initial correspondence. The number and identity of matched seams can differ across drawings.

## Paired changes from Original

Aligned raised mean panel IoU by .002447 (paired 95% interval .000868 to .003853). Stitch F1 changed by −.000076 (−.006564 to .006174). The change in verification was −0.4 percentage points (−1.2 to +0.4), or −1.245 to +.388 points when resampling the 325 signed contour groups. These exploratory intervals condition on fixed proposals and omit repeated model selection and seed variation.

There were six new complete matches and four losses. One new complete match verified. Three losses had previously verified. All three still satisfied the model's own instructions. Only one of the three was in the subset with no spillover to other panels. There were three fewer cutting failures and none added. No design changed its self-pass status. Of the 49 initially incomplete designs with identical drawing actions, two gained complete matches and neither verified. None of the 13 incomplete graph gains acquired a complete match. Verification on the 111 unseen signed contours declined from seven to six. All arms had zero complete matches on the 42 unseen graphs.

## Motion

We computed the maximum vertex L1 change per design, then averaged across all 500. Generation includes the mixture and differential closure. Total motion measures the projected solution against the original generated start. The maximum can fall on different vertices at different stages.

| Method | Generation mean (mm) | Generation max (mm) | Solver mean (mm) | Total mean (mm) | Total max (mm) | Designs with total above 10 mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 0 | 1.276 | 1.276 | 10.000 | 0 |
| Aligned | 12.915 | 131.339 | 1.328 | 13.549 | 138.269 | 233 |
| Shift | 22.718 | 170.826 | 1.330 | 23.323 | 170.826 | 267 |
| Scale-only | 5.743 | 114.580 | 1.295 | 6.523 | 122.966 | 91 |

Every solver respected the 10 mm cap from its own start. For Aligned, 230 drawings exceeded 10 mm during generation alone. Equal solver limits do not imply equal total motion.

## Did the changed matches hide a change in sewability?

After seeing the results, we [replayed](../scripts/projected_chord_addresses.py) every pair that changed complete status. Both drawings use identical generated stitch addresses and instructions. We transferred the reference operations from the fully matched member to both final drawings, using its initial mapping. This is a privileged, retrospective diagnostic. It checks the same directed 3 mm residuals on both sides. It cannot validate the borrowed mapping, grant a verification, or establish physical sewability.

| Aligned vs Original | Designs | Panel conflicts on incomplete side | Ties | Complete side verified | Incomplete side exceeds tolerance under that verified map |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gained complete match | 6 | 5 | 1 | 1 | 0 of 1 |
| Lost complete match | 4 | 4 | 0 | 3 | 0 of 3 |

For **all four verification changes**, both final drawings satisfied the same borrowed reference operations. In all four complete-match losses the set of out-of-tolerance seams was unchanged, including the fourth design that had already failed verification. Across the six gains, the newly complete drawings had 35 failing seams under the fixed comparison against 33 before. This is evidence of assignment sensitivity on selected transitions. It says little about all unmatched designs. In the [earlier neutral experiment](neutral-correspondence-results.md), many designs still had directed violations even when allowed favorable correspondence.

The [transition table](../reports/projected_chord_traces.csv) uses the failing side for verification gains and losses. For cases failing both times it uses the new drawing. The first recorded obstacle is invalid prediction, incomplete mapping, directed residual, cutting, T2 or rematching, in that order. Obstacles may coexist. The spread and direct-only subsets are defined by Aligned. The duplicate subset overlaps these groups. The [common-address table](../reports/projected_chord_addresses.csv) instead groups by complete-match transitions. In that table, one Shift loss reached the assignment search limit and remains unclassified.

## Decision and scope

The [decision](../reports/projected_chord_gate.csv) fails both the verification and joint requirements. We stop this mixture without changing its weight or expanding it to singleton keys. Scale-only verified one more design than Original and three more than Aligned. These small exploratory counts do not establish a scale intervention. The experiment isolates coordinate transfer on fixed predicted programs. It does not compare program supervision against geometry-only training. The [reserved comparison](reserved-e1.md) remains separate.

[All scores](../reports/projected_chord_scores.csv) · [Paired changes](../reports/projected_chord_pairs.csv) · [Vertex motion](../reports/projected_chord_motion.csv)

## Reproduction

Start with the private paths and archives from [single-draft replay](single-draft-results.md#reproduction). Use CPU and one numerical thread. For each command run first with `--first`, then without it. This checks ranks 1–8 and 113–120 again during the 500-design pass. To compare archived rows with the published aggregate tables, use `--published` on each command except the two prediction steps, panel_chord_transfer and project_panel_chords. Keep the archives under the researcher's home directory. [Daily log](../reports/daily/2026-12-18.md) records the receipts.

```bash
nice -n19 "$py" -B scripts/drawing_context_identity.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/panel_chord_transfer.py "$star" "$val"
nice -n19 "$py" -B scripts/grade_panel_chord_transfer.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/project_panel_chords.py "$star"
nice -n19 "$py" -B scripts/audit_panel_sources.py "$star" "$val"
nice -n19 "$py" -B scripts/grade_projected_chords.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/trace_projected_chords.py "$star"
nice -n19 "$py" -B scripts/projected_chord_addresses.py "$star" "$paired" "$refs"
```
