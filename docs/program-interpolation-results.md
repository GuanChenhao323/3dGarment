# S490. Continuous mixtures of programs from the same group

[Protocol](program-interpolation.md) · [Implementation](../experiments/structure/program_interpolation.py) · [Counts](../reports/program_interpolation_scores.csv) · [Observed controls](program-conflicts-results.md)

We held out each target from its own set of eligible numerical examples. Each source had the same true named program including the fixed or variable gather distinction. The evaluator can select two examples and any convex combination of their numerical parameters in physical units. For each coordinate we intersect the segment with the acceptable interval in the target's receiving-length test, retaining only coefficients common to the whole unit being mixed. Zero differences remain fixed. Each positive decision was checked by substituting a stored witness. Separate single-coordinate mixing was also checked against the minimum and maximum of the other examples.

| Target subset | Designs | Whole observed | Whole mixed | Panel pair observed | Panel pair mixed | Per stitch observed | Per stitch mixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Any named peer | 5,270 | 3,253 | 3,834 | 3,364 | 3,982 | 3,364 | 3,982 |
| Conflicting groups | 2,758 | 795 | 1,376 | 906 | 1,524 | 906 | 1,524 |
| Conflicting with at least two other examples | 2,182 | 795 | 1,376 | 906 | 1,524 | 906 | 1,524 |

## Consequences of coupling the coefficients

On the last subset, a single segment per garment restored 581 of 1,387 losses (41.9%). This fell short of the proposed half-recovery threshold. Allowing independent choices per panel pair recovered 148 more designs. Independent choices per stitch reached the same 1,524. Since each feasible set contains the preceding one and we checked each row, the last two results also agree at the individual design level. This equality is specific to the observed groups.

Even with separate choices and continuous interpolation, 658 designs in this subset had at least one target interval entirely outside its peers' range. This affected 2,691 of 11,077 gather requests and 218 of 3,503 ease requests, counting individual commands. Some groups have few peers. All 576 conflicting designs with just one peer necessarily fail transfer from that peer.

**Decision.** Preserve panel-pair coupling as a candidate when testing continuous predictions. The data do not justify fitting one common interpolation coefficient to the entire garment. The upper bounds use true group membership and target answers. Neither the ability to predict the coefficient from a design nor the value of extrapolating outside the observed range has been demonstrated.

## Reproduction

Use the [S489 environment](program-conflicts-results.md#reproduction). Keep the selected pairs, coefficients and target indices on the research server. Both the 128-design and 10,000-design evaluations were replayed.

```bash
run_stage experiments.structure.program_interpolation "$ROOT" "$PAIRED"
python -B -m pytest -q -p no:cacheprovider tests/test_program_interpolation*.py
```

Protocol 121e28b3, implementation 2eda6f23, aggregates cd65fdca. Full receipt `c17283cd51fc3ee8c31ce361634e01e7102b8c9b8e1e29d301dc6dc635284126`.
