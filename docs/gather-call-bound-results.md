# S228. Component joins need separate amounts within the same sewing call

[Protocol](gather-call-bound.md) · [Code](../experiments/structure/gather_call_bound.py) · [Origins](../reports/call_bound_origins.csv) · [Errors](../reports/call_bound_errors.csv) · [Decision](../reports/call_bound_gate.csv)

The [named-parameter intervention](gather-parameter-bound-results.md) missed most failed requests. We identified the constructor that issued each reference gather. Of 2,592 declarations, 1,258 came from MetaGarment joining adjacent parts of an outfit. All 1,258 lie outside the eligible named groups. The call can combine two nonunit coefficients, as it did on 456 declarations.

## Where does a correction matter?

We held the drawing and predicted donor decisions fixed. Only designs with every direction correct qualify for numerical repair. Of the 296 separated cases, Original qualified on 70 and CE on 86. Two in each already passed every amount check. The table counts **additional whole designs** a reference-assisted correction can recover. Each family can change only its own requests. Mixed counts designs requiring this family and at least one other. Mixed counts overlap across rows.

| Emitter | Original failed seams | Mixed | Recovered | CE failed seams | Mixed | Recovered |
|---|---:|---:|---:|---:|---:|---:|
| MetaGarment |234|5|53|276|8|59|
| Sleeve or BodiceHalf |44|2|7|82|7|12|
| SkirtLevels |10|1|2|11|1|2|
| Cuff classes |4|0|1|14|3|1|
| Remainder |10|2|0|10|2|0|

The arms selected different cases. Among the 20 newly directed designs under CE, changing component joins alone could recover eight. No failed request lay outside the permitted numerical range.

## Which requests can share an amount?

Each changed group must admit a common ratio in the intersection of the 3 mm acceptance intervals of **all** its members. A passing group may retain its original predictions. These bounds use the target program to select the edits and amounts.

| Allowed changes | Reader | Missing | Independent | One per call | Per ordered panel pair within call | Last policy, one changed call only |
|---|---|---:|---:|---:|---:|---:|
| MetaGarment |Original|68|53|14|53|50|
| MetaGarment |CE|84|59|19|59|55|
| All emitters |Original|68|68|26|68|52|
| All emitters |CE|84|84|40|84|59|

Component joins alone cover 78% and 70% of the numerical misses. Sharing across an entire join retains 26% and 32% of the recoveries, below the registered 90% threshold. Splitting by ordered donor and receiver panel preserves every recovery here. A call identifier comes from the construction program. A generator would have to infer the grouping or approximate it with its own panel addresses. The test does not tell us whether the latter approximation works, how often the groups are singletons or how accurately a model can estimate the ratios.

## Reference geometry

Of 2,592 encoded reference seams, 213 missed the 3 mm test on their own coordinates at the declared ratio. These include 62 MetaGarment cases. Among failed numerical estimates on the directed separated designs, none of the 234 or 276 MetaGarment failures had this discrepancy. This check compares encoded geometry to the declaration and does not establish the physical accuracy of either.

## Reproduction

Complete [S227](gather-parameter-bound-results.md#reproduction). In the same server environment run

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_gather_call_bound.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.gather_call_bound "$star" "$paired" "$refs" "$HOME/sim_outputs/shards_full/shards"
python -B -m pytest -q -p no:cacheprovider tests/test_gather_call_bound_reports.py
```

Append `--published` to the second command for replay against the reports. The new trace requires exact recovery of S227 for both readers. The public tests cross-check source totals, design denominators, nesting and the decision. First eight `3b7955fd`, full `10a1c1b1`.
