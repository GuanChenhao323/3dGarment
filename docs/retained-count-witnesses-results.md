# S453. How much can be corrected without disturbing other counts?

[Diagnostic protocol](retained-count-witnesses.md) · [Count table](../reports/retained_count_witnesses.csv) · [Solver](../experiments/structure/retained_count_witnesses.py) · [Image predictions](cover-count-marginals-results.md)

**Reference counts allow 388 of 444 wrong retained pairs to be repaired simultaneously across 500 designs.** Each design gets one legal solution. The image model by itself has no access to these targets or to which pairs were wrong.

![Jointly attainable count corrections and the effect of global scoring on local preferences](../paper/count_witnesses.svg)

## Same panels, correct counts locked

We kept every panel selected by Height, even an incorrect one, and could add no others. A retained pair has both panel names in the predicted and target sets. It can be a self seam. The count includes zero, so a missed connection between two retained panels contributes an error. Omitted panels and their incident stitches are outside this diagnostic. We locked the multiplicities of all already correct pairs and minimized the remaining number of wrong retained pairs under the boundary coverage equations. The solver could replace masks, change edge addresses and choose different stitch bundles. It checked each witness by compiling the selected structural choices. All searches finished with no unresolved limits.

| Inputs | Designs with errors | Wrong retained pairs | Feasible corrections | Designs with all retained counts fixed |
|---|---:|---:|---:|---:|
| All 500 |132|444|388|98|
| Unfamiliar contours, 111 |62|228|204|46|
| Unfamiliar graphs, 42 |31|121|112|24|
| Common count misses, 26 |24|92|84|18|

Rows overlap. Every erroneous pair's desired count occurred in its individual vocabulary. Some choices cannot coexist with the constraints. Of the 444 errors, 56 remained in a minimum-error solution. Other optimal solutions may leave different errors. The calculation allows unscored changes involving extra panels if they do not break previously correct counts. A complete recovery of retained counts does not imply a correct anonymous graph, edge correspondence, operation or drawing.

## When local evidence was right

On the 418 S452 completions, the locked solver recovered 242 of 279 errors. On the 82 resource rejections it recovered 146 of 165. The second group has no posterior comparison.

For the completed group, Local preferred the reference count to the old count at 58 errors on 31 images. Cover reversed 57 of these preferences. The reference count still had positive Cover probability on 52 of 58, which proves the existence of a compatible assignment for each such event. We do not infer impossibility from numerical zeros.

We also required all locally favored corrections within a design to hold at once, with every previously correct count still locked. This was feasible on 26 of 31 designs, containing 44 of the 58 errors. Consequently at least 43 of the reversals concern counts that could be corrected together with the other locally favored corrections in their design. This is a lower bound by intersection. No assumption about the single unreversed case is needed.

This eliminates lack of a legal representation as a sufficient explanation for most of those reversals. The score also depends on every other mask and link needed to realize the proposed change. A future scoring test should isolate the cost contributed by the changed pair from the cost contributed by its required surroundings, with the same test on currently correct counts. Choosing the local decision unconditionally already failed in S452.

## Reproduction

Use the [S450 environment and run_stage](repeated-presence-results.md#reproduction) and the sealed [S452 predictions and grades](cover-count-marginals-results.md#reproduction). No reserved images enter this computation.

```bash
run_stage experiments.structure.retained_count_witnesses "$ROOT" "$PAIRED" "$REFS"
python -B -m pytest -q -p no:cacheprovider tests/test_retained_count_witnesses.py tests/test_retained_count_tables.py
python -B paper/plot_count_witnesses.py
```

Protocol 1d4310ea, solver cb9ef19a, tables f091e7a5. The private archive retains all indexed witness choices, including the separate constrained solutions. Full receipt `781a4e1778006c53da90b4263222e8795214308eb9a450ae950476be04550962`.
