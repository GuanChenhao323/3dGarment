# How much can the last 10 mm repair?

[Analysis plan](shared-reach.md) · [Counts](../reports/sreach_counts.csv) · [Paired outcomes](../reports/sreach_pairs.csv) · [Implementation](../scripts/shared_reach.py)

On 500 image-conditioned designs, Graph and Adaptive had 191 and 200 complete initial assignments. Of these, 186 were complete under both heads. The remaining 309 and 300 incomplete outputs respectively cannot verify and lack sufficient correspondence for this length test. The analysis also retains the five and fourteen complete designs unique to one head in the published breakdown.

Both heads missed at least one directed reference length on **the same 67 of the 186**. The 119 remaining shared designs already satisfied the directed measurements under each head. Of these, 116 verified in each arm. Both heads use the same image planner and predicted instructions. The paired counts are a sensitivity check to the coordinate head within a single training setup.

## First obstruction on the same 67 failures

For each drawing, freeze its own original map to the reference. Recover the final coordinates, recheck all residual counts, and test reachability from the closed drawing before projection. Use the same 10 mm L1 bound per vertex and 3 mm seam tolerance. For finite solutions restore vertices and check residuals and movement.

| First obstruction or remaining possibility | Graph | Adaptive |
|---|---:|---:|
| At least one target impossible even with independent endpoint motion | 39 | 39 |
| Additional exclusion by fixed directions and support | 0 | 0 |
| Additional exclusion by joint constraints | 1 | 1 |
| Targets feasible but incompatible with also obeying predictions | 25 | 25 |
| Both sets of requests feasible together | 2 | 2 |
| Total | 67 | 67 |

Every row has identical design membership across the two heads. The endpoint relaxation permits rotations and ignores both shared vertices and interior curve movement, preserving normalized edge controls. It excludes 68 seams per head, comprising 52 gathers, 13 ease relationships and three equalities. These are seam counts, with several possible per design. Reparameterizing curves or changing the original drawing could change the bound.

With only the transferred requests, the joint program found feasible lengths within budget on 27 designs. In each arm 26 returned witnesses also passed the cutting check. No witness was scored as a newly verified drawing. The diagnostic omits rematching. The 25 conflicts are conditional on this budget and deformation family. They require changing some predicted instructions or the geometry available before projection to satisfy both sets of lengths. On the 40 beyond budget, Adaptive required at most 20 mm on 14 and more than 20 mm on 26. The Graph counts were 12 and 28.

The endpoint exclusion exceeds half of the 67 cases in the [decision group](shared-reach.md). Prioritize learning the lengths needed before closure, especially gathers. Preserve a separate test for correctly predicting donor side and amount. Merely changing the last projection objective while requiring every predicted and reference length to hold could recover at most two of these 67 in the tested family. This result is conditional on complete initial matching and cannot address missing panels or incorrect stitch partners.

## Reproduction

Use the private output root from [the assignment experiments](orbit-results.md). The pilot and full receipts begin with `66e05407` and `889d0e3e`. For a fresh run use the first two lines. The third checks the archived solutions and both public tables.

```bash
nice -n19 "$py" -B scripts/shared_reach.py "$root" --first
nice -n19 "$py" -B scripts/shared_reach.py "$root"
nice -n19 "$py" -B scripts/shared_reach.py "$root" --published
```
