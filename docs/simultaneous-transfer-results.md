# S345–346. Which instructions survive projection on the same sewn edges?

[Simultaneous check](simultaneous-transfer.md) · [All counts](../reports/simultaneous_transfer_scores.csv) · [Paired transitions](../reports/simultaneous_transfer_moves.csv) · [Exact assignments](optimal-transfer-ties.md) · [Costs](../reports/optimal_transfer_ties.csv)

We kept the 500 [Joint drawings](boundary-to-geometry-results.md) and five archived command lists per image. Here Aligned uses [image-based operation counts](learn-command-totals-results.md). None of the five readers uses descriptions. One correspondence must preserve the order and direction of sewn edges, command types, donors and numerical requests within 3 mm at reference length. We then require the actual projected edges to satisfy the same reference instructions and the generated commands. The correspondence search is target-assisted and has no shape cost. We compare it with the original independent score, which requires stable geometric transfer after projection.

| Policy | Signed program | Also obeys own commands | Also satisfies reference | Also passes cutting | Original joint |
|---|---:|---:|---:|---:|---:|
| Mode |112|88|88|86|76|
| Emitted |117|92|92|89|79|
| Aligned |122|95|95|92|82|
| Layout |120|95|95|92|81|
| Shift |108|87|87|84|75|

In these five comparisons every original joint pass also had a simultaneous sewn-cycle witness. Preserving unsewn subdivisions breaks this empirical inclusion. Aligned then had 63 witnesses passing cutting. Only 59 were also joint passes, leaving four witness-only and 23 joint-only cases. Of the 11 new signed programs Aligned gained over Mode, eight satisfied their own instructions, seven also passed cutting and six became joint passes. One original signed program was lost. No original joint pass was lost.

On the 111 unfamiliar contours Aligned recovered seven signed programs. Three satisfied the issued commands, two also passed cutting and one passed the original joint evaluation. That one is also the only joint pass for the 42 unfamiliar graphs.

## Is the gap a tie in the panel cost?

All ten Aligned witnesses missed by the original joint test lacked complete geometric correspondence. We used the same centroid-aligned Chamfer samples and solved assignments with exact integer costs after scaling each binary floating-point matrix by a common denominator. We checked dual feasibility and equality of both objective values. Every production panel assignment checked attained the exact minimum for its matrix. Exactness refers to the computed entries, which depend on the original sampling.

Three of ten admitted a compatible panel assignment optimal before and after projection. None kept the corresponding production within-panel edge assignments at both stages. The other seven required positive initial excess cost, each above 1e-8 mm. Their minimum excess costs summed to 43.776 mm across designs. This is a sum of panel costs and has no interpretation as a per-seam gap. Every other policy yielded three common panel optima and zero witnesses retaining both edge assignments. We kept the original evaluation. [S347](flexible-control-motion.md) addresses the 27 failures of the issued requests.

## Reproduction

Use the [S329 environment](boundary-to-geometry-results.md#reproduction) and S321 grade c1aa92a7. Test the synthetic component permutations and integer cost certificates. For each study run without flags, then with `--published`, `--full` and `--full --published`. The tie study additionally replays its first eligible example.

```bash
python -m pytest -q -p no:cacheprovider tests/test_simultaneous_transfer.py tests/test_optimal_panel_cost.py
python -m experiments.structure.grade_simultaneous_transfer "$star" "$paired" "$refs"
python -m experiments.structure.optimal_transfer_ties "$star" "$paired" "$refs"
```

Commits 77532563 and b7a4abf2 produced full receipts a0707dda and 2dcd4a10. Both reproduced from the original per-design files.
