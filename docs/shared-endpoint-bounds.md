# Can the seam instructions be satisfied within 10 mm?

We distinguish three outcomes. A lower bound above 3 mm excludes a solution under the stated motion model. A set of coordinates with measured directed errors at most 3 mm demonstrates feasibility for the seams. All other cases remain unresolved. A seam witness may still change the panel assignment or produce an invalid cut.

## Motion model and numerical check

Each vertex can move in a 10 mm L1 ball. Circular arc endpoints stay fixed and Bézier control points stay fixed in world coordinates. This is the domain of the [local endpoint solver](../scripts/solve_local_seam_graph.py), extended to allow motion at any seam endpoint. The generated drawings below originally used [a different closure procedure](closed-readout.md). These bounds describe a hypothetical local edit to each saved drawing.

We first evaluate [independent edge intervals](../scripts/seam_reach.py). To test shared endpoints we represent each vertex displacement by a probability distribution on the four corners of its ball. Each edge has a joint distribution whose marginals equal its two vertex distributions. Any admissible set of displacements admits such a representation by taking products. Convexity of the positive quadrature sum of speed norms gives an upper bound on length from the joint mean of the corner lengths. Tangents at each corner pair and at the initial drawing give lower bounds. Both incident edges share one vertex distribution.

The [linear program](../scripts/shared_endpoint_bound.py) minimizes the maximum directed error. The two inequalities are `lo * A - B <= t` and `B - hi * A <= t` for oriented lengths A and B. Equal seams use slopes (1, 1), gathers (1/r, 1/r), and ease (1/(1+e), 1). The zero-displacement drawing gives a finite upper bound on the optimum. We replay signed inequality and equality multipliers, minimizing the residual linear objective over the variable box. Only a recomputed bound above 3.00001 mm adds an exclusion. This floating-point check uses the evaluator's length convention. Solver failure or slack in the relaxation leaves the case unresolved unless direct nonlinear measurement supplies a witness.

## Given targets

On the [500 development targets](paired-amounts.md), after the common ease refinement, 462 met the directed tolerance. Of the remaining 38, 30 had an individually impossible seam. We found coordinates for all other eight. No extra shared-endpoint exclusion was needed on these targets.

[Independent grading of the eight recovered witnesses](../reports/shared_endpoint_retraction.csv) uses the original assignment and a fresh match. Verified requires T2, no T1 failure, directed tolerance, complete rematching and unchanged matches.

| Method on these eight | Directed | T2 | Same matches | T1 failures | Verified | Mean IoU | Mean Chamfer (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous endpoint result | 0 | 1 | 8 | 2 | 0 | .9955 | .272 |
| LP coordinates | 8 | 8 | 2 | 5 | 1 | .9241 | 3.080 |
| Shorter motion along the same ray | 8 | 8 | 2 | 2 | 2 | .9396 | 2.445 |
| Retract vertices individually | 8 | 8 | 4 | 2 | 4 | .9695 | 1.218 |

We tested individual retraction after inspecting the uniform shortening result. It visits vertices once in panel name and vertex order, tries restoring each original position, then bisects the motion 16 times if needed. Only incident directed constraints decide which moves to keep. The eight cases were selected on previous failure with supplied declarations. This exploratory result cannot estimate an image generator's success rate. In particular, IoU remains below the previous endpoint result.

## Generated drawings

[Full counts](../reports/shared_endpoint_bounds.csv) retain all 388 designs per stage. Each stage rejected 17. Incomplete correspondence excluded 249 Free and 251 Closed from the joint test. Among complete maps, we tested the reference instructions, the predicted instructions and their conjunction on identical starting coordinates. The reference assignment is fixed within each stage.

| Complete cases | Reference excluded | Predicted excluded | Either excluded | Separately feasible but incompatible | Common witness |
|---|---:|---:|---:|---:|---:|
| Free (122) | 58 | 53 | 59 | 7 | 56 |
| Closed (120) | 27 | 7 | 27 | 16 | 77 |

One of the 58 Free exclusions required the shared bound. Separate Free tests left one reference and two predicted cases unresolved. Their conjunction could still be excluded through the other instruction set. In every additional joint conflict we measured feasible coordinates for each instruction set separately. Changing vertex coordinates alone cannot reconcile those requests under this budget. The complete sets and assignments may change between stages, so these counts do not estimate a causal effect of closure. The next comparison should preserve a common assignment when separating request errors from geometry errors.

## Reproduction on the research server

Use the validation inputs and sealed archives from [paired amounts](paired-amounts.md) and [closed readout](closed-readout.md). The audit checks source hashes and reuses the first eight cases in each cohort. Use new output directories under the user home. The final check replays all eight witnesses. The public tables contain aggregate counts and means only.

```bash
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
args=("$paired" "$refs" "$targets" "$margin" "$draw" "$grade" "$readout" "$bounds")
python -B scripts/audit_shared_endpoint_bound.py "${args[@]}" --first
python -B scripts/audit_shared_endpoint_bound.py "${args[@]}"
python -B scripts/check_endpoint_witnesses.py "$paired" "$refs" "$targets" "$margin" "$bounds" "$checks"
```
