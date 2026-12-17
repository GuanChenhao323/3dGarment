# Which local decisions can transfer together?

Among 42 development targets with panel graphs absent from training, the expanded menu admits 23 correct graphs given reference access. The [registered test](incident-groups.md) asks what remains possible if every panel must reuse a combination seen in one of the 10,000 training designs. Adjacent panels must agree on their shared links but can use different examples.

| Joint training class for each panel slot | Feasible / 23 | Feasible among 12 added | Sum allowed / 23 | Sum allowed among 12 added |
|---|---:|---:|---:|---:|
| Presence and partner multiplicities | 23 | 12 | 23 | 12 |
| Boundary mask and partner multiplicities | 23 | 12 | 23 | 12 |
| Boundary mask and exact incident bundles | 20 | 9 | 17 | 8 |

[Aggregate](../reports/incident_groups.csv) · [Implementation](../scripts/incident_groups.py). The finest class removes four wrong Sum selections among the 12 but leaves a correct graph feasible on only two of those four. It fails the minimum of ten retained opportunities. The middle class passes both thresholds. On all 23 designs it leaves the existing Sum optimum feasible and therefore still optimal for that objective. An image score for the combination is needed to change the ranking. This diagnostic measures existence, without drawing coordinates or predicting rules.

## Replay

Use the [private environment](typed-links-results.md#replay) after the [blind selection comparison](second-choice-results.md#replay). The first command is for fresh archives. The second checks a completed archive.

```bash
twice scripts/incident_groups.py "$f/data" "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/incident_groups.py "$f/data" "$star" "$paired" "$refs" --published
```
