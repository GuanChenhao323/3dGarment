# Which instructions does the finished pattern satisfy?

The [role and amount generator](role-amount.md) predicts both the geometry and which edges to sew. Once it declares a gather, there are three separate questions.

1. Does the final drawing implement the model's request?
2. Does the garment verify against the independent reference, including stable matching and valid cuts?
3. Does the model name the right kind, side and amount at every reference seam?

We replayed the same 388 development images at ranks 113–500. The original model weights, selected plans and projected coordinates are unchanged. Seventeen rejected generations remain in all overall denominators. These are policy interventions on a small image model, separate from the [paired adapter experiment](paired-validation.md) and the reserved 2,000 inputs.

## Measure the actual final coordinates

[Replay](../scripts/check_drawn_requests.py) restores the stored projection and remeasures every request on that geometry. It checks the 10 mm vertex budget and reproduces the archived number of independent directed failures. The projection can scale curve controls along with edge length. The [fixed-control diagnostic](shared-endpoint-bounds.md) uses a different motion model.

| Policy | All own requests within 3 mm | Independently verified | Both | Both and full rule recovery |
|---|---:|---:|---:|---:|
| Late equality | 100 | 42 | 40 | 22 |
| Late fixed 1.1 | 107 | 58 | 57 | 35 |
| Late predicted | 124 | 59 | 58 | 36 |
| Early predicted | 364 | 75 | 75 | 41 |

![Cumulative execution, reference checks and rule recovery](../paper/request_execution.svg)

The [execution counts](../reports/drawn_requests.csv) show that early closure leaves 40 of 9,740 predicted requests over tolerance, compared with 1,921 using late prediction. Yet of the 364 drawings meeting every own request, 245 lack complete initial reference correspondence. Of the 119 with complete correspondence, 44 fail verification. Among the remaining 75, 34 lack full recovery of the reference rules. Two different instructions can agree on acceptable coordinates. The [semantic check](rule-recovery.md) uses the reference receiver length R. For predicted ratio p and reference ratio t the gather discrepancy is R |p/t − 1|. Ease compares the upper bounds using 1+p and 1+t.

Of 76 designs with an unsigned cyclic graph absent from the training sample, 68 execute all their own instructions after early closure. Only one verifies. Unseen here measures training coverage. It gives no evidence of expressiveness outside the component library.

## Keep the original reference fixed

We took all 122 complete Free assignments and applied their original reference operations to both Free and Closed. With a fresh geometric match, 115 of these remain complete and 114 retain identical operations. For this diagnostic only, both the reference and predicted request must be satisfied on a common drawing under the [fixed-control endpoint budget](shared-endpoint-bounds.md). We retain the independent 3 mm directed tolerance for each. [The transition table](../reports/endpoint_transitions.csv) accounts for every original complete case.

| Free result | Closed, one or both excluded | Closed, common witness | Closed, individually feasible but incompatible |
|---|---:|---:|---:|
| One or both excluded | 27 | 21 | 11 |
| Common witness | 0 | 56 | 0 |
| Individually feasible but incompatible | 1 | 0 | 6 |

All 56 common witnesses remained possible. The 11 new conflicts appeared where the original geometry already ruled out at least one instruction set. In the 114 unchanged-operation cases the number with a common witness rises from 54 to 74. This is a diagnostic on a fixed subset, with no claim that the actual solver will find the witness or that the cut is valid.

For one pair of edges, each instruction implies lower and upper affine bounds on one length given the other. [Eliminating that length](../scripts/seam_disagreement.py) requires each lower line to stay below every upper line at a common value of the remaining length. We intersect the resulting half-lines with the optimistic length interval. A conflict requires the two requests to be individually attainable in the interval model. All [17 Closed conflicts](../reports/endpoint_pinned.csv) admit this single-pair explanation. Eleven involve incompatible amounts on the same donor and six involve a different instruction type. No reversed donor was needed. These counts are conditional on individual feasibility.

## Which errors need a different plan?

[SewFusion](https://arxiv.org/abs/2609.23548) separates autoregressive topology prediction from continuous panel geometry. [Learning-based Seam Correspondence Reconstruction](https://arxiv.org/abs/2607.21213) infers a panel graph before finer seam correspondence on supplied panels. Our experiment starts with generated panels and uses panel incidence as a necessary test before measuring directed sewing instructions.

Of 249 incomplete Free drawings, 178 have the wrong seam count and 14 have the right count but a different undirected panel multigraph. We preserve parallel seams and self-seams and ignore unstitched panels. A bijective assignment of the sewn panels and seams requires this graph to match. The other 57 have compatible incidence but lack complete geometric transfer. These [Free counts](../reports/drawn_incidence.csv) corroborate the [early-closure audit](contour-audit.md) of the same selected plans. The original beam contains a compatible graph for only 27 of those 192 structural failures. Even a perfect selector cannot reach the remaining 165 from these candidates.

## Reserve paths with different seam counts

For each partial plan the number of stitches started is the sum of the number already closed and the number of outstanding endpoints. Closing a stitch preserves this quantity. Opening one increments it. The [search](../scripts/draw_count_reserve.py) keeps the highest four expansions by cumulative log probability. Among the best 32 expansions it prioritizes the first occurrence of each additional count if its probability is at least one eighth that of the ordinary eighth path. It then fills remaining slots by the original score. The recurrent batch width stays at eight. This adds pruning work, and a different completion time can change the number of steps. The final choice still maximizes mean action log probability.

We replay the first eight baseline beams exactly. Unchanged selected actions reuse the archived drawing. Changed selections run the original geometry, stitch and rule readouts. The [grader](../scripts/grade_count_reserve.py) opens the reference after the new drawings are sealed. It grades both late projections on Free, and both early closures. The primary guard against a misleading coverage gain is performance of the selected drawing.


## Count diversity only partly transfers to garment structure

The alternative selection changes 58 of the 388 action sequences. The number of distinct stitch counts summed over inputs increases from 902 to 1,668. This is a count of options across images, not a count of distinct global topologies.

| Development outcome | Original | Reserved | Gained | Lost |
|---|---:|---:|---:|---:|
| Any correct stitch count | 232 | 255 | 31 | 8 |
| Any isomorphic panel multigraph | 206 | 209 | 8 | 5 |
| Selected count correct | 193 | 190 | 4 | 7 |
| Selected multigraph correct | 179 | 179 | 2 | 2 |
| Selected exact signed graph | 112 | 112 | 1 | 1 |
| Complete assignment, early predicted | 120 | 120 | 1 | 1 |
| T2, early predicted | 126 | 132 | 7 | 1 |
| Verified, early predicted | 75 | 76 | 1 | 0 |
| Verified, early equality | 61 | 62 | 1 | 0 |
| Verified, late predicted | 59 | 59 | 0 | 0 |

[Structure totals](../reports/count_reserve_structures.csv), [paired gains and losses](../reports/count_reserve_pairs.csv) and [garment scores](../reports/count_reserve_scores.csv) include all failed draws. Of the 31 designs newly offering a correct count, only eight offer a compatible multigraph. The same design accounts for both early verification gains. It changes from incompatible incidence to the exact signed graph. Thus this extra success also occurs under equality. The early predicted mean IoU changes from .6648 to .6664 and F1 from .6713 to .6801. On the 76 unseen cases, early verification stays at one and IoU decreases from .5172 to .5070. We retain the original search. A future proposal should preserve plausible contacts while varying the number of stitches, then test whether the selected structure improves on unseen designs.

The following private cross-check reproduces the two intersections not available from the marginal counts.

```python
from collections import Counter
from pathlib import Path
from predict_stitch_program import read, digest

def cross_check(root):
    root = Path(root)
    files = read(root / "all/done.json")["files"]
    hits = Counter()
    for i in range(113, 501):
        path = root / f"case_{i:03d}.json"
        assert digest(path) == files[path.name]
        r = read(path)
        a, b = r["original"], r["reserve"]
        u, v = a["levels"], b["levels"]
        if v["beam_count"] > u["beam_count"]:
            hits["count_and_graph"] += v["beam_graph"]
        if all(b["methods"][m]["verified"] > a["methods"][m]["verified"]
               for m in ("equal", "learned")):
            hits["both_early"] += 1
            assert u["drawn"] and not u["graph"] and v["signed"]
    assert hits == {"both_early": 1, "count_and_graph": 8}
```

## Reproduce from server-only archives

Use the development paths from [role and amount](role-amount.md#replay), [closed readout](closed-readout.md) and [endpoint bounds](shared-endpoint-bounds.md). Set X to an empty directory under the research account's home. BOUNDS contains the shared-endpoint diagnostic, including its all/done.json file. Each two-stage command persists its first eight cases. The scoring stage must follow the completed generation stage.

```bash
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
both_stages() {
    nice -n 19 "$PY" -B "$@" --first && nice -n 19 "$PY" -B "$@"
}
both_stages scripts/pin_endpoint_requests.py "$Z/draw" "$Z/graded" "$M/control" "$BOUNDS" "$X/pin"
both_stages scripts/check_drawn_requests.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$M/control" "$M/constant" "$X/replay"
both_stages scripts/draw_count_reserve.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$F/full" "$W/fit" "$Z/draw" "$X/draw"
both_stages scripts/grade_count_reserve.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$X/draw" "$X/grade"
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{request_execution_tables,count_reserve,seam_disagreement,measure_paired_execution}.py
```

For the [paired 8B development comparison](paired-amounts.md), the [separate measurement](../scripts/measure_paired_execution.py) reads saved vertex coordinates, preserves each method's own operations even when it reuses another solution, and includes no-match and rejected inputs. The short archive tests the interface. The [read-only queue](../scripts/run_paired_execution.sh) waits for the complete constant control. Its new measurements leave the primary scores unchanged.

```bash
"$PY" -B scripts/measure_paired_execution.py "$Trial/pred" "$Read/pilot" "$Read/constant_pilot" "$X/short" --first --smoke
mkdir -p "$X/execution"
bash scripts/run_paired_execution.sh "$PY" "$Validation" "$Live" "$Constant" "$X/execution" "$(git rev-parse HEAD)"
```
