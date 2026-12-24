# Existing candidates miss most of the 159 target orders

[Protocol](interface-split.md) · [Counts](../reports/interface_split_counts.csv) · [Decisions](../reports/interface_split_gate.csv)

Of 159 self-compliant Shared drawings that lacked a complete correspondence and had the wrong stitch count, 102 predicted too few stitches and 57 too many. The Joint action stream fixes the stitch count before drawing. For 80 of these 159, even the number of panels differed.

## Adjacent subdivisions

Of the 79 remaining designs, **13** matched the reduced directed interface contours when both free runs and compatible stitched chains could contract. Six matched when the exact numbers of free edges were retained. Even the 13 ignore any corners and changes of command within the joined segments. This misses the threshold of half the 79. We keep the edge-level test.

## Could a better selector recover the plan?

| Proposals on the 159 cases | Stitch count | Both counts | Graph | Signed order | Exact contour |
|---|---:|---:|---:|---:|---:|
| Joint first | 0 | 0 | 0 | 0 | 0 |
| Existing plurality choice | 25 | 25 | 23 | 21 | 14 |
| Original four, any | 65 | 63 | 54 | 44 | 30 |
| Nine trained variants, any | 59 | 58 | 54 | 51 | 38 |
| Either bank, any | 87 | 84 | 74 | 64 | 47 |

Even selecting by the reference leaves **95/159** without a signed order in either bank. Of these, 75 lacked both counts on the same proposal. The other 20 had the counts but failed to supply the right graph (ten) or signed order (ten). Of the 72 with no correct stitch count, all predictions were low in 45, high in 11, and straddled the missing count in 16. On all 500 designs the union covered 381 signed orders, including 47/111 unfamiliar contours and 11/42 new multigraphs. No selector using those plans intact can exceed that coverage. None of these structural matches guarantees a successful drawing.

**Decision.** Generate alternatives with different stitch counts. Evaluate list coverage before training a selector. Check whether greater numerical variety reaches the signed order and the program.

## Replay

Use the [private directories](redraw-replay.md) with `python -B -m experiments.structure.interface_split "$star" "$paired" "$refs" --published`. Code `8207b430`. First eight `4202ff082599e135f77f695e3c13ac9694acee11d671cae106f52e9c041f6314`. All 500 `140c58834f29c650b8dacd6c9418db8f22efc9e2ac54a8afdbb2625776707c27`.
