# S348. Six of thirteen candidate repairs violate a motion bound

[Design](nonlinear-command-reach.md) · [Scores](../reports/nonlinear_command_reach.csv) · [Decision](../reports/nonlinear_command_gate.csv) · [Solver](../experiments/structure/nonlinear_motion.py)

Of the 27 full signed programs that failed their own requests in S329, ten had incomplete initial matches and four more were ruled out by the S347 isolated screen. We kept the remaining 13, including all three new joint passes. These cases were selected with reference access. They cannot be added to a generator score.

We applied the [mobile control relaxation](cross-motion-results.md) separately to the issued requests and to their union with the independently transferred declarations. The relaxation fixes arc lengths, allows interior Bézier controls to move, and shares endpoint distributions across adjacent edges. It uses corner mixtures to bound lengths from above and supporting planes from below. We replayed both sets of numerical dual bounds. The earlier S347 screen used a looser chord bound for arcs.

| S347 outcome | Designs | Excluded by isolated bounds | Additional joint exclusions | Direct fit satisfies issued list | Independently passes |
|---|---:|---:|---:|---:|---:|
| Accepted |3|0|0|3|3|
| Infeasible linear step |6|4|2|0|0|
| Iteration limit |4|0|0|4|1|

The same six designs were excluded under both lists. These bounds apply to 10 mm L1 motion with the given edge families and translating circular arcs. Rejection of a linearization alone would be insufficient evidence. For these six cases the separately replayed lower bounds exceed 3.00001 mm.

The direct fit used the two diagonal coordinates of each displacement, bounded independently by ±10 mm. We evaluated the actual directed residuals and analytic derivatives. Of the four new placements satisfying all issued requests, one passed jointly, one missed a reference length, one failed T2 despite clearing the directed residual test and one failed stable verification. None of these last three failures proves that a different solution is impossible. The single new success did not reach the two-case threshold for a blind retry. We turn to generating the starting coordinates.

## Reproduction

After [S347](flexible-control-motion-results.md#reproduction) use the same environment. Run the second command without flags, then with `--published`, `--full`, and `--full --published`. The first stage also checks an eligible case. Code 1e845f05 yielded pilot b0400785 and full receipt 26d40b81.

```bash
python -m pytest -q -p no:cacheprovider tests/test_nonlinear_motion.py
python -m experiments.structure.nonlinear_command_reach "$star" "$paired" "$refs"
```

The private grade files retain the dual multipliers, optimizer outputs and nonlinear checks. For accepted outputs use the ordered checks in `proof.over`, `scores.t1_fail`, `scores.t2` and `scores.verified` to reconstruct the remaining failures.
