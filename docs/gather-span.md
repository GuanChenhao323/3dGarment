# Can better gather dimensions survive the rest of the pattern?

The [action replay](gather-risk.md#where-the-missing-donor-length-enters) isolates a substantial endpoint error even when the frozen image model is given the right structural actions. This experiment changes vertex training and then tests whether a local gain survives the incident edges and the global solver. It uses one development split and one training seed. The 2,000-design primary comparison remains sealed.

## Training and information access

We use the [independent receiver model](receiver.md). The fixed image decoder emits an anonymous ordered panel and stitch sequence, local geometry and placement. The frozen relation head predicts the operation and direction. We keep the independent amount head for every new drawing, including the equal-length control's corresponding learned policy. The equal-length control itself ignores all predicted types and amounts. The policies share the same generated coordinates, stitch addresses and 10 mm projection budget within a drawing. Each projection is checked against independently transferred program declarations.

Training uses the same frozen features with the training action history. In each mini-batch, let e₁ and e₂ be predicted minus target chord lengths for the two edges of a training gather, divided by 120 mm. Let h be smooth L1 with transition 0.1. The extra loss is averaged over all declared gathers, including the common ratio. Empty batches contribute zero.

| Vertex model | Added loss per gather |
|---|---|
| Base | 0 |
| Span | 0.25 [h(e₁) + h(e₂)] / 2 |
| Contrast | 0.25 h((e₁ − e₂) / 2) |

The half-difference matches the maximum derivative per side and ignores common offsets. It is invariant to reversing both edge assignments because h is even. A chord is a proxy for the material amount. The original curve-aware residual and coordinate losses remain active. Neither added term supplies dimensions at inference. In the independent model the amount head has separate gradients and clipping, so we reused it. We retrained the baseline vertex head from the same seed (1212) and matched every weight exactly at both scales. The full run uses 10,000 designs, 18 epochs and 301,662 stitches per epoch.

## What happens at an adjacent seam?

We kept the original 8,947 matched addresses across 493 designs. Each row compares a new solution with its corresponding base stage. A fix moves from above 3 mm to at most 3 mm under the original reference. A harm crosses the same threshold in the opposite direction. These are paired errors on the old addresses. End-to-end scores below use fresh matches.

| Drawing | Stage | Over tolerance | Fixed | Harmed | Nonmodal seam violations out of 711 |
|---|---|---:|---:|---:|---:|
| Base | Before projection | 4,010 | — | — | 644 |
| Span | Before projection | 4,523 | 922 | 1,435 | 637 |
| Contrast | Before projection | 4,448 | 965 | 1,403 | 627 |
| Base | Predicted projection | 1,317 | — | — | 615 |
| Span | Predicted projection | 1,428 | 143 | 254 | 610 |
| Contrast | Predicted projection | 1,472 | 151 | 306 | 598 |

The [fixed-address audit](../reports/gather_span_transfer_500.csv) partitions the seams into 711 nonmodal and 117 modal correct-direction gathers, 213 other predicted gathers, 2,615 adjacent joins, 3,117 remote joins and 2,174 joins on designs with no predicted gathers. Directly splicing the four predicted endpoints per gather into the original drawing reproduces the two new models' raw pass flags on predicted gathers and leaves remote edges unchanged. On adjacent joins alone the contrast splice fixes 265 and breaks 550. The splice has 4,271 total violations before solving. This motivates a different way to change a closed panel.

## Transporting edge changes around a panel

We selected the contrast proposal after examining the fixed-address diagnostic. This intervention is exploratory and requires two vertex heads. It changes the drawing before either solver runs. Its generator displacement is reported separately. A combined displacement cap relative to the old drawing would define a different experiment.

For a cyclic panel with original positions x and contrast proposal y, let dᵢ = (yᵢ₊₁ − yᵢ) − (xᵢ₊₁ − xᵢ). Classify each edge as a predicted gather side G, an unstitched straight edge F, or protected. We seek changes zᵢ to the edge vectors. Protected edges have zᵢ = 0. Closure requires ∑zᵢ = 0.

1. Minimize ∑ over G of ‖zᵢ − dᵢ‖². With a free edge, every gather request can be met. Without one, subtract the mean request over G from each dᵢ. An isolated gather on a fully protected loop cannot move.
2. Among minimizers, minimize ∑ over F of ‖zᵢ‖². Each free edge absorbs the same vector −∑ over G of zᵢ divided by |F|.
3. Integrate z along the cycle. Subtract the mean vertex displacement for the least squared motion among translations.

The first two projections follow by a constant Lagrange multiplier for the vector sum. The last step removes the translation null space. This takes linear time in the panel size. A protected edge's endpoints undergo the same translation. Because the curve parameters are relative to the endpoints, this preserves its entire curve up to translation. We explicitly remeasure every protected sewn edge to 10⁻⁶ mm. The construction preserves the centroid but can change area, silhouette and the independent panel assignment. We check for new cut failures and degenerate edges, trying global factors 1, 1/2, 1/4, 1/8 and then reverting. The later sewing solver is free to change protected lengths within its own budget.


## What changes when the evaluator rematches the garment?

The [end-to-end scores](../reports/gather_span_500.csv) retain all 500 images, including two rejected generations. We recompute initial panel matching for each drawing, transfer the external reference, evaluate projection and independently rematch the result. T2 alone permits incomplete matching. Verification additionally requires complete correspondence, stable matches and cut checks. IoU and F1 average over all designs, scoring rejections zero. Chamfer distance is the mean over valid results, in mm. The [paired table](../reports/gather_span_paired_500.csv) gives 10,000 design bootstrap draws. Differences and intervals are descriptive on this repeatedly inspected development set.

| Drawing | Policy | Complete | T2 | Verified | Matched over tolerance | IoU | F1 | CD |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Base | Equal | 167 | 138 | 79 | 1,473 / 8,947 | .7173 | .7091 | 17.908 |
| Base | Predicted | 167 | 158 | 102 | 1,317 / 8,947 | .7202 | .7059 | 17.799 |
| Span | Equal | 173 | 129 | 78 | 1,617 / 9,053 | .7183 | .7133 | 21.742 |
| Span | Predicted | 173 | 153 | 102 | 1,465 / 9,053 | .7203 | .7157 | 22.528 |
| Contrast | Equal | 176 | 127 | 76 | 1,633 / 9,012 | .7185 | .7087 | 19.568 |
| Contrast | Predicted | 176 | 150 | 99 | 1,485 / 9,012 | .7207 | .7092 | 20.766 |
| Transport | Equal | 168 | 136 | 79 | 1,460 / 8,953 | .7184 | .7073 | 17.802 |
| Transport | Predicted | 168 | 159 | 102 | 1,300 / 8,953 | .7205 | .7072 | 17.808 |

On the [original nonmodal addresses](../reports/gather_span_dimensions_500.csv), span reduces donor MAE by 6.469 mm (95% interval 4.078 to 8.841) and contrast by 4.529 mm (3.045 to 6.086). The receiver MAE changes by +0.385 and +0.356 mm with intervals including zero. Span gains five verified designs and loses five. Its F1 increases by .00974 (.00138 to .01819) but CD worsens by 4.729 mm. Contrast gains three verifications and loses six. On 111 training-unseen contour structures each verifies two designs under the learned policy compared with four for base. None of those verified cases also recovers the exact structure. Training-unseen is a property of the frozen split and makes no claim about exclusion from a procedural library.

At fixed base coordinates, predicted projection gains 23 verifications and loses none against equality (+4.6 percentage points, interval 3.0 to 6.6). The contrast with equality includes the effect of recognizing gather roles. Previously, the [constant 1.10 control](receiver.md) already captured much of this benefit. Across base, span and contrast, the predicted policy verifies zero of 57, 59 and 62 completely matched designs containing nonmodal gathers respectively. The current evidence does not establish a benefit from predicting continuous amounts on such designs.

The [transport comparison](../reports/gather_transport_500.csv) gives one additional T2 pass and no changes in which designs verify. Its [paired changes](../reports/gather_transport_paired_500.csv) in IoU (+.00025) and F1 (+.00132) both have intervals including zero. Of 58 complete designs with nonmodal gathers, none verifies. On the training-unseen split, violations under rematching rise from 378 / 2,186 to 396 / 2,200. The four verifications are unchanged.

Transport reduces [raw donor MAE](../reports/gather_transport_dimensions_500.csv) by 3.263 mm (2.031 to 4.519) across the original 711 matches. The [fixed-address audit](../reports/gather_transport_fixed_500.csv) finds 71 raw repairs and 56 harms, with zero flips on all 7,906 addresses outside predicted gathers, including the 2,615 neighbors. After solving, 69 fixes and 49 harms yield 1,297 violations at fixed addresses. Neighbors gain 38 passes and lose 18, remote joins gain six and lose 12. Rematching counts 1,300 violations across a slightly different set of 8,953 addresses.

The [closure counts](../reports/gather_transport_motion_500.csv) give 1,850 predicted gather sides with free straight edges available, 2,170 sharing a closed panel with other gather sides, and 796 locked as the only gather on a panel without a free straight edge. Of 333 changed designs, 15 needed backtracking. Another two reverted. The [displacement audit](../reports/gather_span_motion_500.csv) compares raw vertices against the base using maximum L1 displacement per design. Among changed designs, the median is 13.137 mm and maximum 228.353 mm. Of these, 229 exceed 10 mm. They account for the additional T2 pass and 21 fewer rematched violations. The other 104 changes add four violations. These are selected strata and do not estimate performance under a 10 mm cap. The result does not establish a better fixed-budget repair.

## Do the two instruction sets admit a common solution?

This privileged check uses the previous [receiver feasibility protocol](receiver.md). Among complete designs containing nonmodal gathers, the same 57 designs and their reference addresses survive the drawing change. One newly complete design fails the reference test. All feasibility counts use the same 10 mm family of closed panels. They do not count as verified generations.

| Drawing | Complete nonmodal | Blocked on an individual reference | Blocked only jointly | Reference feasible | With predicted operations | With correct amounts on correctly directed gathers |
|---|---:|---:|---:|---:|---:|---:|
| Base | 57 | 35 | 1 | 21 | 1 | 14 |
| Transport | 58 | 33 | 2 | 23 | 2 | 14 |

On unchanged addresses five designs gain reference feasibility and three lose it. Both common solutions after transport have a witness passing the cut checks. The blind solver satisfies every predicted operation on both but leaves three reference violations on one and one on the other. Across all 58, replacing only the amounts of correctly directed gathers increases simultaneous feasibility from two to 14. The remaining gap to 23 includes errors in type and direction. Even a perfect numerical optimizer cannot reconcile incompatible sets of instructions in this movement family.

**Decision.** Retain the original single vertex head. Test whether a frozen image model can distinguish sets of amounts that must vary together, especially on long donors. Compare a joint prediction against independent amounts on identical generated addresses and frozen moves, with a shuffled grouping control. Separately test the solver's choice among feasible movements on the two witnessed designs, without supplying reference constraints to the blind solver. Do not promote any intervention using these development cases to a primary result.

## Relation to recent systems

[Learning-based Seam Correspondence Reconstruction in Sewing Patterns](https://arxiv.org/html/2607.21213v1) estimates coarse panel connectivity and detailed seam matches from given pieces and evaluates relative length error. [Towards automatic digital garment assembly](https://arxiv.org/html/2610.20651v1) addresses ordered segment groups, hems, construction properties and placement from supplied vector panels. Its Section VII-A2 reports no improvement after adding a bundle of geometric input features including chords and arc lengths. That ablation concerns prediction from existing geometry. Our intervention supervises the output positions and constrains their joint change. Here the generated coordinates themselves can change and the predicted operation constrains which edge vectors are allowed to absorb closure. [DressAgent](https://arxiv.org/html/2610.15582v1) uses iterative simulation and critique with an enhanced GarmentCode representation. Our measurements cover the 2D geometric stage and give no evidence about visual drape quality.

## Reproduction

Use the private environment and paths in [receiver training](receiver.md) and [the inverse ratio study](inverse-gather.md). All paths belong under the research account's home directory. The commands below use fresh directories and no test labels. Each first pass uses eight cases. The full pass verifies identical outputs on that prefix.

```bash
set -e
S="$Rcv/span"
for m in small full; do
  flags=()
  if test "$m" = small; then flags=(--small); fi
  "${py[@]}" scripts/train_gather_span.py "${args[@]}" "$Rcv/$m/fit" "$S/$m/fit" "${flags[@]}"
  for flag in --first ""; do
    if test "$m" = small && test -z "$flag"; then continue; fi
    "${py[@]}" scripts/predict_gather_span.py "${args[@]}" "$Q/full/decode/blind" "$Rcv/full/fit" "$Rcv/$m/fit" "$B" "$S/$m/fit" "$S/$m/draw" --workers 2 $flag
    "${py[@]}" scripts/grade_gather_span.py "$PAIR" "$REF" "$B" "$G" "$S/$m/draw" "$S/$m/grade" --workers 3 $flag
  done
done
for flag in --first ""; do
  "${py[@]}" scripts/audit_gather_span.py "$B" "$G" "$S/full/draw" "$S/audit" $flag
  "${py[@]}" scripts/transport_gather_span.py "$B" "$S/full/draw" "$S/transfer" $flag
  "${py[@]}" scripts/grade_transport_span.py "$PAIR" "$REF" "$B" "$G" "$S/transfer" "$S/verification" --workers 2 $flag
done
"${py[@]}" scripts/verify_span_study.py "$B" "$G" "$S/full/draw" "$S/full/grade" "$S/audit" "$S/transfer" "$S/verification" "$S/check"
```

## A complete nonmodal design that equality appears to solve

With the contrast drawing, one complete design containing nonmodal gathers verified under the equal-length control and failed with learned instructions. This is the only such control success among the 62 complete nonmodal designs on this drawing. Both predicted directions are correct. The first requested ratio is 1.306, the prediction is 1.32897 and the projected donor is 551.327 mm. The predicted request is met exactly, yet its reference residual is 7.296 mm. The other gather passes at 1.318 mm.

The equality attempt leaves edge-length gaps of 130.033 and 134.970 mm. Its own equalities fail badly. It happens to reach residuals of 2.364 and 0.934 mm under the independent reference. The original straight donor measures 564.777 mm. Moving each endpoint at most 10 mm leaves length D ≥ 544.777 mm. The two requests differ by D |1/1.306 − 1/1.3289683| ≥ 7.209 mm, exceeding the sum of their two 3 mm tolerances. No joint solution exists at this budget. This example distinguishes reference success from execution of the predicted instruction.

The following audit uses only the completed development archives.

```bash
"${py[@]}" - "$S/full/grade" "$S/full/draw" <<'PY'
from pathlib import Path
import json, sys
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from audit_gather_span import states
from solve_local_seam_graph import residual
from free_boundary_lengths import restore
from sewable.gen.stitch_program import expand
from compare_visible_repairs import pair

a, b = map(Path, sys.argv[1:])
_, af = inputs(a, "all", "grade_gather_span")
_, bf = inputs(b, "all", "predict_gather_span")
for i in range(1, 501):
    r = checked(a, af, i)
    if not (r["other"]["contrast"] and r["checks"]["contrast"]["equal"]["verified"]):
        continue
    s = checked(b, bf, i)
    p, q = states(s["contrast"])
    u = restore(p, **s["contrast"]["solutions"]["equal"]["step"])
    ops = r["proof"]["contrast"]["initial"]["ops"]
    rules = {
        pair(*v[1:3]): v
        for v in expand(s["contrast"]["drawing"]["geometry"], s["rules"]["independent"])
    }
    print(
        "complete",
        r["checks"]["base"]["raw"]["complete"],
        "baseline",
        r["checks"]["base"]["independent"]["verified"],
        "after",
        r["checks"]["contrast"]["independent"]["verified"],
    )
    for op in ops:
        v = rules[pair(*op[1:3])]
        if op[0] == "gather" or v[0] == "gather" or residual(q, op) > 3:
            print(
                type(p.edge(tuple(op[1]))).__name__,
                op[0],
                op[3:],
                v[0],
                v[3:],
                tuple(op[1]) == tuple(v[1]),
                [round(residual(g, op), 4) for g in (p, u, q)],
                [round(residual(g, ["seam_equal", *op[1:3]]), 3) for g in (p, u, q)],
                [round(residual(g, v), 3) for g in (p, u, q)],
                [round(g.edge(tuple(op[1])).length(), 3) for g in (p, u, q)],
            )
PY
```

## Reproducing the joint feasibility check

```bash
"${py[@]}" - "$B" "$G" "$S/transfer" "$S/verification" <<'PY'
from pathlib import Path
import sys
from collections import Counter
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from audit_direct_feasibility import solve, correct_amount
from audit_gather_conflicts import merge
from score_stitch_program import parse_output
from sewable.gen.stitch_program import compact, expand
from predict_inverse_gather import prior
from solve_local_seam_graph import residual
from free_boundary_lengths import restore

paths = list(map(Path, sys.argv[1:]))


def seals(path, script):
    return inputs(path, "all", script)[1] if script else prior(path)[1]


files = [
    seals(p, n)
    for p, n in zip(
        paths,
        [None, "grade_receiver", "transport_gather_span", "grade_transport_span"],
        strict=True,
    )
]
sides = ["base", "transfer"]
both = Counter()
out = {m: Counter() for m in sides}
for i in range(1, 501):
    b, o, t, g = [checked(p, f, i) for p, f in zip(paths, files, strict=True)]
    key = "case_%03d.json" % i
    assert t["base"] == o["input"] == files[0][key] and g["input"] == files[2][key]
    if not any(g["other"].values()):
        continue
    a = []
    for m, d in zip(sides, [b["independent"], t], strict=True):
        if not g["other"][m]:
            a.append(None)
            continue
        obj = d["drawing"]["geometry"]
        p = parse_output(compact(obj), "geometry")[0]
        truth = g["proof"][m]["initial"]["ops"]
        assert len(truth) == len(p.stitches)
        ops = expand(obj, b["rules"]["independent"])
        r, _ = solve(p, truth)
        ok = r["feasible"]
        j = fix = 0
        if ok:
            joint, _ = solve(p, merge(truth, ops))
            j = joint["feasible"]
            if j:
                s = g["checks"][m]["independent"]
                q = restore(p, **d["solutions"]["independent"]["step"])
                print(
                    m,
                    "witness cut",
                    joint["cut"],
                    "solved cut fail",
                    s["t1_fail"],
                    "reference errors",
                    s["over"],
                    "own errors",
                    sum(residual(q, v) > 3 for v in ops),
                    "T2",
                    s["t2"],
                )
            fix = solve(p, merge(truth, correct_amount(ops, truth)))[0]["feasible"]
        assert j <= fix <= ok
        if m == "base":
            z = o["diag"]["independent"]
            assert ok == z["reference"] and j == z["by"]["independent"]["feasible"]
        out[m].update(
            n=1,
            isolated=r["single"],
            joint_block=r["joint"],
            reference=ok,
            with_predictions=j,
            correct_amount=fix,
        )
        a.append((ok, j, fix))
    if all(g["other"].values()):

        def mapping(k):
            return g["proof"][k]["initial"]["correspondence"]

        same = tuple([v["gt"] for v in mapping("base")]) == tuple(
            [v["gt"] for v in mapping("transfer")]
        )
        both[("same" if same else "changed", *a)] += 1
    else:
        both[("one", *a)] += 1
print(out)
print(both)
PY
```

The [within-design exchange and tolerance study](gather-peers.md) follows up on joint prediction and choice of a solution for the two witnesses.
