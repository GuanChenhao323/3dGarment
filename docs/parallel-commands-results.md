# S423 · Does the reader need the generated prefix?

[Protocol](parallel-commands.md) · [Outcomes](../reports/parallel_scores.csv) · [Paired contrasts](../reports/parallel_pairs.csv) · [Coverage](../reports/parallel_coverage.csv) · [Independent endpoint audit](parallel-address-audit-results.md)

We used the original 500 paired 8B image decodes and kept every Geometry panel, edge and partner before solving. Each independent Program proposal supplied its commands wherever both generated panel identifiers, edge indices, panel edge counts and the flip agreed. Elsewhere we kept the Geometry Procedure lookup. A transported lookup control applied the identical routing with Procedure commands computed on the other draft. The continuation baseline instead read the actual Geometry prefix before generating its commands.

Both transfer and continuation involve two trained adapters and two image decodes. They differ in the drawing context the instruction reader saw, the generation procedure and the use of fallback. This compares two ways of obtaining a command stream. It cannot identify the causal effect of exposure to the prefix alone.

The 26 rejected Geometry drawings remain in the denominator. Of 474 accepted recipients, 452 had an accepted donor. The transfer found 8,046 of 12,452 recipient addresses and changed 1,761 operations on 273 designs. Transporting the lookup changed four operations on three designs. Equalities retain the recipient ordering and directional operations carry the donor's designated edge. Every distinct proposal uses the same local solver with a 10 mm movement bound. All grades use the unprotected projection.

| Method | T2 | Complete T2 | Verified | Joint | All rules | Mean panel IoU | Mean stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Geometry lookup | 109 | 81 | 76 | 63 | 70 | .680168 | .626655 |
| Transported lookup | 109 | 81 | 76 | 63 | 70 | .680181 | .626655 |
| Program on its own draft | 108 | 78 | 76 | 64 | 67 | .671157 | .610480 |
| Independent transfer | 112 | 82 | 78 | 68 | 71 | .679811 | .627494 |
| Continued on Geometry | 114 | 81 | 78 | 69 | 72 | .679628 | .627799 |

Joint requires independent verification, all reference commands recovered and compliance with the proposed commands. Against Geometry lookup, transfer gained six T2 passes and lost three. The change was +0.6 percentage points with a 95% contour bootstrap interval of −0.43 to +1.81. Verified gained four and lost two. Joint gained five and lost none. As the table shows, the number of full rule recoveries increased by just one, with five gains and four losses. Those four losses occurred on drawings that had already missed Joint under lookup.

## How much evidence do five passes provide?

All five Joint gains had full generated address overlap. The reference accepted 42 commands under lookup and 50 under transfer across those five drawings. Three drawings already passed verification under lookup. Two gained both verification and complete instruction recovery. The continuation reader passed Joint on four of the five.

The Joint difference is +1.0 percentage point. Its percentile interval from resampling 325 target contour groups is +0.20 to +2.02 points. With only four nonzero groups, all favorable, the bootstrap cannot generate losses. As a sensitivity check under equally likely independent signs, the exact two-sided probability of signs this extreme is 2/32 at the image level and 2/16 at the contour level. We treat the gain as exploratory. The comparison against independent Program changes drawing and computation together.

## Is conditioning on the prefix necessary?

Across all 500 attempts transfer gained two Joint passes over continuation and lost three, a difference of −0.2 points [−1.16, +0.60]. Two losses had no shared address, one had partial coverage and none had full coverage. The one gain at full coverage differed in eight values with identical kinds and directions. There is no evidence of equivalence from these small differences. The inability to route a command explains only part of the remaining disagreement, as the [target-assisted diagnostic](parallel-address-audit-results.md) shows.

For the next model, retain one generated drawing and test command supervision with a shared representation against the same backbone without those labels. Track initial coverage and command recovery separately. The two-pass result cannot replace that comparison or the held-out primary test.

## Reproduction

The private inputs are the same validation root VAL, address study ADR, paired reference file REFS and private experiment root ROOT used for the [fidelity analysis](fidelity-survival-results.md). The continuation comparison additionally requires the archived [full Geometry continuation and grading](protection-transfer-results.md). No retrieved analogues, target patterns or evaluator assignments enter the transplant. The target files enter grading and the [separate identity diagnostic](parallel-address-audit-results.md).

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
for f in "" "--published" "--full" "--full --published"; do
  python -B -m experiments.structure.parallel_commands "$ROOT" "$VAL" "$ADR" $f
done
for m in grade_parallel_commands parallel_address_audit; do
  for f in "" "--published" "--full"; do
    python -B -m experiments.structure.$m "$ROOT" "$VAL" "$ADR" "$REFS" $f
  done
done
python -B -m experiments.structure.parallel_address_audit "$ROOT" "$VAL" "$ADR" "$REFS" --full --published
python -B -m experiments.structure.verify_parallel_commands "$ROOT" "$VAL" "$ADR" "$REFS"
python -B -m pytest -q -p no:cacheprovider tests/test_parallel_{commands,command_tables,address_audit,address_tables}.py
```

We replayed all 500 proposals and the endpoint audit. The final verifier rebuilds all six tables from the sealed rows, checks all instruction scores against the separate audit for lookup, transfer and continuation, and reruns the first eight grades plus every Joint disagreement with the same-drawing controls. A full second geometry grading pass is available with `grade_parallel_commands` and `--full --published`.

```text
parallel_commands        e562fc840fbf8533ac5b26292691073cdf7c8a08e6add4794c64bb351b2dcfb1
grade_parallel_commands  62803e2180af630bb2904fe9834bdfebd1ef91a23bf546aa517ab568b4fd95f7
parallel_address_audit   0cfe654a1b81505770c9476e5cdb647eadca91f02d24c80f329b4e93ebb43255
```
