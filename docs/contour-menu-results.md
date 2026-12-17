# A ceiling for construction choices on fixed generated plans

The [diagnostic](contour-menu.md) reuses each of the archived drawings with its own independently measured assignment. Every drawing inherits the same predicted Typed program even if construction ignored some instructions. No variant here has received the final 10 mm projection. The results have no direct T2 or simulation interpretation.

| Method | Complete | Safe | Clean | Own | Recovered | Together | Together and exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| NoEase | 181 | 173 | 111 | 421 | 94 | 89 | 58 |
| Isotropic | 178 | 169 | 108 | 315 | 92 | 87 | 58 |
| Diagonal | 186 | 177 | 106 | 268 | 93 | 84 | 57 |
| Prior | 184 | 184 | 4 | 3 | 93 | 3 | 3 |
| Equal | 179 | 177 | 79 | 115 | 92 | 62 | 40 |
| Full | 180 | 180 | 100 | 213 | 93 | 81 | 57 |
| Strong | 180 | 180 | 118 | 488 | 93 | 93 | 60 |
| Same-image vote | 183 | 182 | 119 | 469 | 94 | 94 | 61 |
| Best of NoEase and Strong | 190 | 188 | 119 | 489 | 96 | 94 | 61 |
| Best of seven | 208 | 205 | 123 | 489 | 99 | 94 | 61 |

Every row includes the same 500 development inputs. Complete requires all predicted and reference stitches to match. Safe adds the cut check. Clean adds all independent directed residuals within 3 mm. Own checks the proposals' instructions alone. Recovered requires the entire reference program, checking type, donor and parameter with the existing 3 mm tolerance at the reference receiver. Together requires Clean, Own and Recovered on one drawing. Exact adds isomorphism of signed cyclic boundaries including free edges. The last two rows require privileged selection, which may select a different drawing for each column. [All counts](../reports/contour_menu.csv)

Allowing five more constructions adds 18 complete matches and four clean designs to the best of two but zero further simultaneous successes. The [image vote](panel-vote-results.md) reaches the same ceiling of 94. Since the same two choices are in the seven-way set, this also identifies the full set of attainable successes. Another ranker on this menu cannot increase that number. This conclusion concerns the present discrete plans, predicted instructions and available drawings only.

## Where the seven-way menu first fails

| First failure or success | All 500 | Unseen signed contours (111) | Unseen panel graphs (42) |
|---|---:|---:|---:|
| Incorrect panel multigraph | 184 | 74 | 36 |
| No complete correspondence | 108 | 23 | 5 |
| Cut check | 3 | 1 | 0 |
| Directed seam lengths | 82 | 7 | 1 |
| Reference program recovery | 29 | 1 | 0 |
| Own instruction compliance | 0 | 0 | 0 |
| All three requirements | 94 | 5 | 0 |

The [partition](../reports/contour_funnel.csv) assigns each design to its earliest failure. Subsequent criteria can fail on those designs too. The graph and correspondence stages already exclude 292 of 500 and 41 of 42 unseen graphs. The [full training support audit](full-incidence-results.md) attributes 19 of the 36 unseen graph misses to panel count, another 15 to stitch count and two to degree. The plan is fixed across all seven drawings. This gives a concrete reason to leave construction selection and return to the generation of boundaries and their partners.

## Does the independent assignment preserve the sewn boundary?

A [post hoc check](../reports/sewn_map_audit.csv) follows each generated stitched edge to the target edge actually used for its score. Within a panel compare cyclic order up to rotation, then stitch reversal flags, then the presence of a run of unsewn edges between consecutive sewn ports, then its subdivision count. For a panel with a single sewn port the gap runs around the rest of the boundary. Isolated panels are checked by edge count as an unordered collection. No isolated panel occurs among the 94 simultaneous successes. For the seven-drawing upper bound prefer the eligible drawing passing the most successive checks.

Among 94 same-image vote successes, 61 preserve all four conditions. Thirty differ only in how many unsewn edges make up a run. The remaining three contain eight reversal disagreements among the 1,682 matched seams of the 94 designs. None first fails on order or on the presence of an opening. The same partition holds even with privileged selection among seven drawings. Of the five simultaneous successes on unseen signed contours, three have reversal errors and two differ in subdivision. A difference in subdivision alone need not alter sewing, but this audit does not establish identical free-boundary geometry. A reversal disagreement can change which mesh vertices the assembler pairs, and calls for a separate assembly test.

```bash
for script in contour_menu check_sewn_map; do
    for flag in --first "" --published; do
        python -B "scripts/$script.py" "$star" "$paired" "$refs" $flag
    done
done
```
