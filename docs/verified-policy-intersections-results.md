# S382. Which five drawings benefit from executing a non-equality instruction?

[Design](verified-policy-intersections.md) · [All observed profiles](../reports/policy_intersections.csv) · [Counts by condition](../reports/policy_survival.csv) · [Four policies](reader-paths-results.md) · [Execution ablation](exempt-seams-results.md)

The [replay](../experiments/structure/verified_policy_intersections.py) joined four sealed archives by record digest and rank. All use the same Program drawing for each of 500 image attempts. The verifier still checks every original reference join even when a solver omits an operation.

Exactly five designs verified under Emitted but failed under Equal, Length and Procedure. These were **the same five designs** that lost verification when we kept only the equalities from the emitted program. We checked the intersection directly, including the other 495 cases. The five span just three contour groups and three sewn-order groups.

| On the five designs | Verified |
|---|---:|
| Original drawing without projection |0|
| Equal, Length or Procedure |0|
| Exempt using measured 1.1 ratio |0|
| Exempt using Procedure or Emitted labels |0|
| Emitted equalities plus ease |4|
| Emitted equalities plus gathers |1|
| Full emitted program |5|

The two partial programs recovered disjoint designs. No design required the simultaneous execution of both families to meet this endpoint among the tested policies. The experiment does not show that exact numerical values are essential. It compares specified projections and does not rule out other ratios, solvers or instructions.

Across the remaining designs, 71 of the 76 Emitted verifications passed with its equality mask alone. Every raw verification also survived under Emitted. Four designs failed Emitted but passed at least one of Equal, Length, Procedure or Ratio. Thus the union of those simpler controls, raw drawings and the two masks covered 75 designs, with 71 in common with Emitted. A union selected by verification is an oracle. It cannot be deployed as a reader.

These five gains are the same observations as the earlier mask comparison, whose two-sided exact p-value was 0.0625. The overlap explains the original observation. It supplies no independent replication. The controls were evaluated on generated drawings from the same model. Dropping non-equalities after generation does not measure the cost or accuracy of a separately trained mask model.

## Reproduction

Use the generated lookup grades and training-independent grouping archive from [S380–381](reader-paths-results.md#reproduction), the [raw fidelity archive](paired-fidelity-results.md) and the [mask ablations](exempt-seams-results.md). No new predictions or reassignment are made. Only aggregate counts are released.

```bash
python -B -m experiments.structure.verified_policy_intersections "$Lookup" "$star"
python -B -m experiments.structure.verified_policy_intersections "$Lookup" "$star" --published
python -B -m pytest -p no:cacheprovider -q tests/test_verified_policy_intersections_tables.py
```

The complete receipt begins 0eee2a1a.
