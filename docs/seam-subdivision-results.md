# S284. Subdivision explains few count mismatches

[Protocol](seam-subdivision.md) · [Counts and original grades](../reports/seam_subdivision.csv) · [Run construction](../experiments/structure/seam_subdivision.py) · [Audit](../experiments/structure/grade_subdivision.py)

Across the 42 unfamiliar panel multigraphs, Height generated the right stitch count on eight. All eight also had the right number of panels and the right panel multigraph. Six matched signed sewing order, four matched the complete discrete boundary and just one Coupled drawing achieved complete geometric correspondence. No drawing passed jointly. The other 34 had different stitch counts. Eighteen also had different panel counts.

| Right panel count, wrong stitch count | Designs | Same contact graph | Same run multigraph | Same signed run contours |
|---|---:|---:|---:|---:|
| All development | 71 | 14 | 12 | 11 |
| Unfamiliar contour | 29 | 3 | 2 | 2 |
| Unfamiliar multigraph | 16 | 2 | 2 | 2 |

The groups overlap. Within the 16, the generator supplied 765 stitches against 762 intended. Aggregate counts hide changes of connectivity. On 14 of the 16, even permitting arbitrary edge subdivisions and ignoring multiplicity would leave a different contact graph. Contacts include a loop for a panel joined to itself. A follow-up must distinguish loop errors from changes of partner. On the two compatible designs, run agreement does not guarantee correct instructions or geometry. No extra successes enter any score.

In particular, across the full 500, collapsing consecutive free edges raises structural equivalence from 195 to 320. Also merging synchronized stitched runs raises it to 331. The latter is coincidentally the same count as original multigraph agreement. Eleven original multigraph hits lack signed run agreement and eleven signed run matches have different stitch counts.

## Replay

Use the [S272 archives and environment](corner-requests-replay.md) at `7641d4d9`. The check uses only the autonomous drawings. Flips follow the [partner vertex convention](../sewable/check/t2_seams.py). Contracting a through-run retains one paired stitch and erases all others from both rings. Which stitch survives cannot change its cyclic position relative to anything outside the run. Self joins keep every stitch. Free markers preserve whether any unsewn interval lies between successive runs.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -p no:cacheprovider -q tests/test_seam_subdivision.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_subdivision "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_subdivision "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_subdivision "$star" "$paired" "$refs" --full
sha256sum "$star/seam_subdivision"/{first,all}/done.json
```

Pilot receipt `e26cb4ea5b72df25e0721964a15d1184e748117d5d2873be3ae526b50d41f6b7`. Full receipt `296514ab59a77fb166f9ce3c7362b3cba243196b9adc9ba08fd4b9eba99d2fd2`.
