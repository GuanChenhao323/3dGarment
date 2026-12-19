# How much can a better assignment recover?

[Protocol](native-matching.md) · [Native drawing results](native-forest-results.md) · [Checker](../scripts/audit_native_matching.py) · [Tests](../tests/test_native_matching.py)

**Only two of the 111 unfamiliar designs remain candidates for rescue by reassignment under the current predictions and motion model.** This is an upper bound among initial misses. It allows either Original or Pair to win on any of the three Typed fits. Even the two remaining designs may be impossible to construct. We keep the independent geometric evaluator unchanged.

![First structural failures and distinct designs surviving a relaxed test](../paper/native_matching.svg)

## Failed counts and failed geometry

The unit in the left panel is a design within one fit. We counted the first mismatch in a fixed order, starting with panel count, then stitch count and finally incidence. For an incidence-compatible drawing with an incomplete match, we computed the geometric cost of preserving the complete set of connections. We enumerated panel isomorphisms and minimized edge costs subject to a connection bijection within each minimum-cost panel map. All unconstrained hit counts agreed with the native archive. The 20,000-map cap was never reached.

| First outcome on 111 unseen contours | Typed 1212 | Typed 1214 | Typed 1215 | Marginal 1212 | Marginal 1214 | Marginal 1215 |
|---|---:|---:|---:|---:|---:|---:|
| Different panel count |45|45|44|41|47|40|
| Different stitch count |32|37|31|32|30|34|
| Different partners or multiplicities |5|3|7|3|5|4|
| Higher panel cost required |21|19|22|26|22|24|
| Higher edge cost at panel optimum |3|2|0|1|2|1|
| Reordering ties could suffice |1|1|1|1|1|1|
| Complete initial match |4|4|6|7|4|7|

An increased cost means that the geometric metric prefers a different correspondence. It gives no direct measure of physical plausibility. The [full results](../reports/nativemap_first.csv) include all 500 designs and the nested 42 novel panel multigraphs. The unfamiliar groups measure training support. They are not a test of designs outside GarmentCode.

## Could geometry and the program agree on the same assignment?

For every predicted edge we calculate independent intervals under 10 mm endpoint L1 movement. The broader interval allows the edge to rotate, with the shape carried by endpoint similarity. The narrower one restricts the original direction and bounds control support. We ignore closure between adjacent edges and even allow separate positions for a shared vertex. These relaxations can overestimate recovery.

Let donor and receiver lengths lie in intervals X and Y. Each instruction admits a lower and upper receiver slope. For equality both are one. For gathering both are the reciprocal of the declared ratio. For ease they are the reciprocal of one plus the allowed excess, and one. Let L be the largest lower slope and U the smallest upper slope of the reference and emitted instructions together. With tolerance t, one donor length x must satisfy

```text
x in X
x >= (min(Y) - t) / U
x <= (max(Y) + t) / L
(L - U) x <= 2t
```

These conditions follow by intersecting Y with the interval from Lx − t to Ux + t. We allow 0.00001 mm numerical slack beyond 3 mm. This calculation tests a common pair of lengths, which is stricter than giving each instruction its own feasible lengths. We also require the type, donor and numerical request at the independent reference receiver to be correct. A loop stitch may swap sides only if a single orientation meets both tests.

For this bound we discard isolated panels and ignore geometric costs, cyclic order and flip. Enumerate isomorphisms of the stitched core. Use a minimum-cost assignment for permuting parallel seams and a second one for interchangeable pendant panels of equal multiplicity. Give an incompatible pairing cost one. A zero minimum means there exists a common assignment surviving these necessary tests. We reproduced all previous program-only feasibility decisions and checked that no observed joint successes were ruled out. Independent tests check the inequalities against linear programming and the assignment against exhaustive permutations.

## Distinct designs across fits

Count each design once when at least one incomplete prediction survives. The passing fit may vary across designs and tests. An image can also have a complete prediction in another fit. The words “graph” and “length” in this table refer to the relaxed tests above.

| Original or Pair on Typed | Initial miss in any fit | Compatible stitched graph | Reference lengths with rotation | Correct program alone | Same assignment, program and lengths |
|---|---:|---:|---:|---:|---:|
| All 500 |334|174|47|31|19|
| 111 unseen contours |108|34|3|2|2|
| 42 novel graphs |42|9|0|0|0|

For Marginal with its own training mode, 37 distinct unseen designs had an incomplete but compatible stitched graph. Five could meet the reference length intervals, one could recover a program, and none could meet both tests together. On the 42 novel graphs, one drawing could meet the reference length intervals and none could recover the training-mode program.

[Per-fit bounds](../reports/nativemap_tests.csv) · [Distinct designs](../reports/nativemap_unique.csv)

**Decision.** Both predeclared thresholds direct the next test toward the generator. Across fits, count errors alone account for 75–82 of 111 unseen images in each Typed fit. Once the correct incidence is attainable, independent length feasibility can still fail on the generated curves. The [next screen](structural-frequency.md) separates degree and multiplicity priors from within-count preferences. Any improvement in graph selection must still be checked on actual drawings.

## Reproduction

Use [the private native archives](native-forest-results.md#replay-and-interpretation-of-the-tables). Run a new audit on a single CPU thread with the original 16 ranks first. The private case records include the cost-minimizing assignments and minimum violation counts. The original case receipts start e92b80f2 / 5543ef98 and the corresponding table receipts start 0bb5d24d / 10ffdb68.

```bash
twice scripts/audit_native_matching.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/audit_native_matching.py "$star" "$paired" "$refs" --published
"$py" -B -m pytest -q -p no:cacheprovider tests/test_native_matching.py
python -B scripts/plot_native_matching.py
```

Use `--replay` in place of `--published` to recompute all 500 private rows, including the geometric costs. This is a development audit only. No reserved input or evaluation rule changed.


The first replay matched all 500 rows, then the summary writer attempted to create an existing CSV and stopped. Revision bdee0516 compares the existing tables in replay mode. Its independent repeat in native_maps_v2 and native_map_summary_v2 reproduced all three published tables byte for byte. The current case receipts start e1457a9b / a2df50e8 and the corresponding table receipts start 527f2cdd / 4a91be8c.
