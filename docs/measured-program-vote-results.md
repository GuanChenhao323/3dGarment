# S427 · What information do drafting declarations add?

[Design](measured-program-vote.md) · [Scores by support](../reports/measured_vote_scores.csv) · [Paired effects](../reports/measured_vote_pairs.csv) · [Whole program retrieval](program-vote-results.md) · [Candidate limits](program-availability-results.md)

![Same drawings and two sources of instruction supervision](../paper/program_supervision.svg)

We kept the single Geometry image decode, training split, distances, selected training indices, voting objective, movement limit and independent verifier fixed. In one arm the training program supplied the requests. In the other, we discarded those labels and inferred requests from the two training arc lengths. The latter uses the longer side, 1 mm equality tolerance and a ratio threshold of 1.1 between ease and gather. This is one concrete alternative to supervision by declarations.

The same 216 drafts had a matching training key under both conditions. We checked the ordered neighbor indices in every covered case. For 258 unsupported drafts, the corresponding per-stitch training lookup used either recorded or measured labels. Both arms retained 26 rejected generations. We report the whole-system contrast and the supported cases separately because the fallbacks also differ.

| Reader | Labels | T2 | Strict | Verified | Joint | All requests | Repairs | New errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Lookup | Measured |91|70|66|47|51|146|65|
| Lookup | Declared |109|81|76|63|70|259|68|
| Whole | Measured |92|70|66|52|60|159|77|
| Whole | Declared |110|81|77|70|80|270|74|

## Matched outcomes

Of the 500 attempts, the declared Whole reader gained 18 Joint passes and lost none, a change of +3.6 percentage points. All 18 gains came from the 216 supported drafts. The difference spans ten target contour groups. The paired 95% percentile interval from 10,000 resamples of 325 groups was +1.41 to +6.36 points. All nonzero groups favor declarations, so the empirical resamples cannot show losses. Under independent equiprobable group signs the unadjusted two-sided probability is .00195.

The declared reader gained 20 T2 passes and lost two. Fifteen net passes came from the supported subset and three from changing fallback labels. It gained 12 verified designs and lost one, all on supported drafts. The positive verification difference of +2.2 points has a group bootstrap interval of +0.23 to +4.69, but just six positive groups and one negative group. The unadjusted two-sided group sign probability is .125. Verification therefore has thinner support than Joint.

On the supported drafts the declared reader repaired 126 reference seams versus 90, introducing 44 new errors in each arm. Across all attempts it recovered 393 additional individual requests. Mean panel IoU moved from .680064 to .680075, while mean stitch F1 fell from .627609 to .625798. The grouped difference intervals in percentage points were [−0.027, +0.032] for IoU and [−0.578, +0.199] for stitch F1. Neither is an equivalence test.

## Interpretation

Only two of the 18 net Joint gains exceed the label advantage already observed with per-stitch lookup. The difference in differences was +0.4 points [−0.40, +1.17]. T2 had the same 18-image net gain under both readers. The data provide evidence for the source of supervision under these readers. They give limited evidence for the contribution of the new voting objective. A model that generates its drawing and commands together must still compete with this one-decode control. Both methods leave the original stitch graph untouched, and these development images cannot support a claim about new graph coverage.

## Replay

Start from the [S425 archives and environment](program-vote-results.md#reproduction). All case records and the fitted bank stay private.

```bash
for f in "" "--published" "--full" "--full --published"; do
  python -B -m experiments.structure.measured_program_vote "$ROOT" "$VAL" "$ADR" $f
done
for f in "" "--published" "--full" "--full --published"; do
  python -B -m experiments.structure.grade_measured_program_vote "$ROOT" "$VAL" "$ADR" "$REFS" $f
done
python -B paper/plot_program_supervision.py
python -B -m pytest -q -p no:cacheprovider tests/test_measured_{program_vote,vote_tables}.py
```

SHA-256 of private completion manifests

```text
measured_program_vote        b1d8067552e4880b647b512ce1f00ca66e6eb3a72313207d80d3f31eaf947e9a
grade_measured_program_vote  d25e82554b42d904223f965ef3cc60acb5e3f8ff8cb102876ccdc93dbbbbd900
```
