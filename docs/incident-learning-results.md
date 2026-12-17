# Learning the whole combination seldom reverses the wrong decision

[Protocol](incident-learning.md) · [Training](../scripts/train_incident.py) · [Frozen images](../scripts/predict_incident.py) · [Constrained comparison](../scripts/compete_incident.py) · [All counts](../reports/incident_competition.csv)

Both models received the same 10,000 training examples in the same order for 18 epochs. Each had 976,202 learned parameters, 75 slots and 1,802 classes in total. The 16-image pilot outputs replayed exactly. The predictions were sealed before reference-guided search. Factorized reads the Joint model by averaging field costs within each slot. Marginal trains and reads with this field objective.

For each of 23 targets the solver found the cheapest correct anonymous panel graph in the supported second-choice menu. We compared that cost to the original blind Sum plan. Seven of those plans were already correct. A cheaper correct realization on those seven is not a newly recovered graph.

| Readout | Beats Sum when Sum is wrong / 16 | Beats Sum on added graphs / 12 | Loses on added graphs | Ties on added graphs |
|---|---:|---:|---:|---:|
| Joint | 5 | 2 | 10 | 0 |
| Marginal | 5 | 1 | 11 | 0 |
| Factorized | 1 | 0 | 12 | 0 |

All 69 searches completed and their proposed costs and graphs replayed. The first two pilot designs were the only added opportunities where Joint won. Using the complete pilot result alone would have suggested a misleading direction. A win here still leaves other wrong rivals. Neither trained score met the requirement of three added wins for blind decoding. We end this branch at the diagnostic. The result is conditional on one fit per objective, these input features and this restricted menu. It leaves open whether a garment-specific instruction can improve a drawing after its partners are chosen.

## Replay

Use the [private paths and twice function](typed-links-results.md#replay) after [incident grouping](incident-groups-results.md#replay). Use the first three commands on fresh archives and the last to verify the saved results.

```bash
twice scripts/train_incident.py "${d[@]}" "$paired" "$star"
twice scripts/predict_incident.py "${d[@]}" "$star"
twice scripts/compete_incident.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/compete_incident.py "$star" "$paired" "$refs" --published
```
