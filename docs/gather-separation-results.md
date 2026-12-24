# S209. What the 23 wins establish about the gather amount

[Protocol](gather-separation.md) · [Counts](../reports/gather_separation_counts.csv) · [Ordered checks](../reports/gather_separation_flow.csv) · [Overlap](../reports/gather_separation_overlap.csv) · [Clusters](../reports/gather_separation_groups.csv) · [Decision](../reports/gather_separation_gate.csv)

All 23 Predicted wins over equality on the [initial 20 mm screen](closure-localization-results.md) recovered the reference gather sites, donors and amounts within the existing instruction tolerance. Regrading the same measured seam lengths under equality ruled out all 23. Replacing the target gather ratios by 1.10 ruled out only **one**. This intervention leaves the drawings unchanged. The [separate reconstruction experiment](closure-lookup-location-results.md) actually ran construction with 1.10 and reproduced 22 wins.

We [joined the two interventions by the initial drawing receipt](../reports/gather_win_identity.csv). The single win that ruled out 1.10 was exactly the case missed by both Local and Fixed during reconstruction. The remaining 22 passed under both controls, and 19 of these also won under neutral projection. Thus the exceptional win supplies evidence about the amount on one design. It did not win under the independent neutral comparison. Run `python -B -m experiments.structure.compare_gather_wins "$star"` on the server to print the aggregate table.

## Distinguishing a ratio from 1.10

For receiving length y, tolerance 3 mm and declared ratio r, the donor must lie between r(y − 3) and r(y + 3), restricted to nonnegative lengths. Two such intervals at r and c are disjoint if and only if |r − c| y > 3(r + c). Touching counts as overlap. We used the reference receiving length to partition images before checking any generated coordinates. Separately, the instruction test uses |predicted ratio − r| y / r ≤ 3. Its passing region differs from the overlap condition. Neither test assumes the generated receiver has the target length.

![Tolerance intervals and sequential losses](../paper/gather_separation.svg)

| Reference group | Images | Compatible order | Unclosed within 20 mm | Predicted within 20 mm | Predicted passes | Equal passes |
|---|---:|---:|---:|---:|---:|---:|
| At least one gather separated from 1.10 | 296 | 143 | 26 | 22 | 1 | 0 |
| Separated from equality only | 42 | 33 | 25 | 24 | 22 | 0 |
| No gather | 162 | 125 | 36 | 38 | 37 | 38 |
| All | 500 | 301 | 87 | 84 | 60 | 38 |

The group overlapping both alternatives on every gather was empty. The 42 cases exclude any design already counted in the first row. Passes require a single signed map for position, all reference lengths and passing cuts. The 23 gains all had gathers. The single loss did not.

Among the 296 separated cases, 153 failed order recovery and another 121 failed placement. Of the 22 left, six missed a gather site or added a spurious one, zero more missed a donor and 15 missed an amount. One passed everything. The ordering of these checks matters. Even if we drop placement entirely, only **two** of the 143 compatible designs recovered all gather commands. Of those 143, 76 had exactly the right gather sites and 70 also recovered all donors. This residual numerical failure limits the benefit of improving geometry alone.

## Overlap with neutral projection

The initial screen and [late independent verification](gather-opportunity-results.md) had 19 wins in common. Four wins occurred only on the initial screen and three only under neutral verification. The two losses involved different images. Among the 296 separated designs each endpoint gained one design, on different images.

| Endpoint | Resampling unit | Groups | Positive / negative | Largest net contribution | Equal-group effect (points) | 95% image-weighted effect by cluster (points) |
|---|---|---:|---:|---:|---:|---:|
| Initial screen | Full contour | 325 | 6 / 1 | 10 | 1.33 | 0.40 to 9.59 |
| Initial screen | Signed sewn order | 262 | 6 / 1 | 10 | 1.65 | 0.39 to 9.75 |
| Neutral verification | Full contour | 325 | 4 / 1 | 11 | 0.77 | 0 to 9.73 |
| Neutral verification | Signed sewn order | 262 | 3 / 0 | 11 | 0.92 | 0 to 9.82 |

Full contour preserves free edges. Signed sewn order removes them before comparison. The image-weighted effects are respectively 4.4 and 4.2 points irrespective of partition. Leaving out the single most favorable cluster leaves 12 and 10 net gains respectively under either partition. Combining structures changes the number of signed effects because gains and losses can cancel. These exploratory analyses share the same 500 development inputs.

## Decision and replay

The registered comparison of 274 losses before command checks with 21 at command checks prioritizes recovery of shape and addresses. A second scalar-only adjustment would leave the first 274 losses untouched. For the next geometry comparison keep the 296 cases fixed and track how many are simultaneously well located and correctly instructed.

Use the [server variables](sewn-spacing-replay.md) and run `taskset -c 27 "${cpu[@]}" -m experiments.structure.gather_separation "$star" "$paired" "$refs" --published`. Code 7619df85, pilot digest `064c6c580999d717646ed54a072024e68f10af099820662bbfd776bcbdd973b5`, full digest `0e9a7c30129165ff8e3644728fefc0b6f9e2da79583f75ab4313dd15ec7d83ef`. The figure uses public counts only. Regenerate it with `python -B -m paper.plot_gather_separation`.
