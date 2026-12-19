# Less movement preserves some matches but leaves verification tied

[Protocol](closure-choice.md) · [Group totals](../reports/cchoice_scores.csv) · [Paired changes](../reports/cchoice_pairs.csv) · [Prior intervention](orbit-results.md#moving-the-same-request-upstream)

The 14 designs were selected because Adaptive recovered complete correspondence against Graph. We use reference instructions transferred onto Adaptive's own stitches. Both endpoints of each interpolation are generated drawings. The reference coordinates and grades are unavailable to selection. This diagnostic addresses motion given the correct instructions. It cannot establish that an image model can predict them.

## The eight previously outside the projection budget

| Choice | Pinned passes | Original map at entry | T2 | Cutting failures | Retained | Final IoU | Final stitch F1 | Mean path (mm) | Largest path (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Late | 0 | 8 | 0 | 2 | 0 | .7747 | .8460 | 5.383 | 10.000 |
| Early | 8 | 4 | 4 | 2 | 3 | .7779 | .8353 | 9.617 | 82.322 |
| Uniform | 8 | 4 | 4 | 2 | 1 | .7805 | .7925 | 9.097 | 79.672 |
| Local | 8 | 6 | 6 | 2 | 3 | .7810 | .8744 | 8.122 | 67.997 |

Pinned passes test every original instruction at its original generated address. The entry map is measured before final projection. Retention also requires independent verification, including the cutting check and stable correspondence across projection. Mean path averages vertices within a design and then designs. Each path adds travel to the intermediate drawing and travel during projection. This explains why Early's peak exceeds its previously reported closure-only 79.672 mm. No alternative kept every vertex path within 10 mm on any of these eight. Uniform and Local each kept two designs within 20 mm and six within 30 mm, versus zero and three with Early.

Local chose multiple fractions on every design. The two new arms returned no fallbacks. Relative to Early, Local reduced mean movement on seven of the eight. It rescued two designs with incomplete entry maps, preserved one success, and lost two. Of the two losses, one had incomplete matching already at entry. The other entered with all 44 matches. After projection two disappeared and two changed partners in the evaluator. All remaining matched requirements passed, illustrating why the stability check matters. Of the three cases that failed both Early and Local, two failed cutting and one lacked a complete map at entry under Local. Inspect the sealed initial and final per-stitch maps with [changes](../scripts/rematch_coupled_images.py), keyed by generated stitch, to reproduce the transitions.

The other six kept the same five passes in every arm. Across 14, Late retained five, Early eight, Uniform six and Local eight. Local does not clear the preregistered strict improvement over both alternatives on the eight. Keep the existing method. Optimizing movement alone permits the matcher to lose the panel identity it recognized before projection. We do not pick a different arm per case after grading.

## Reproduction

Use the same private Adaptive root, paired dataset and validation references as [the earlier intervention](orbit-results.md). Start with the three completed inputs, including the interval-aware Early run. For a fresh run use `--first` and then no option for each command, in order. For sealed runs use the following checks.

```bash
nice -n19 "$py" -B scripts/draw_closure_choice.py "$root" --published
nice -n19 "$py" -B scripts/grade_closure_choice.py "$root" "$paired" "$refs" --published
"$py" -B -m pytest -p no:cacheprovider -q tests/test_{closure_choice,free_boundary_lengths,published_closure_choice}.py
```

Drawing receipts start with `2e5497f4` and `53285a08`. Grading receipts start with `92aab05c` and `27fbb35d`. Only aggregate tables are published.
