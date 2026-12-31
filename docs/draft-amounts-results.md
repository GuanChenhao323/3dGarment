# S439. The wrong amounts also occur on seams whose roles stayed fixed

[Protocol](draft-amounts.md) · [Scores](../reports/draft_role_amounts_scores.csv) · [Paired changes](../reports/draft_role_amounts_pairs.csv) · [Scope limits](../reports/draft_role_amounts_bounds.csv) · [Decision](../reports/draft_role_amounts_gate.csv)

We kept Graph fusion's complete label and donor predictions. Inference used only observable differences from Height. In 153 of 500 designs at least one ordered bundle label changed. In 121 of those, at least one changed bundle had multiple amount vectors. Local could revise amounts in those bundles alone. Context could also revise other amounts in any of the 153 designs. All remaining images stayed in the denominator. Each policy selected intact vectors from the same training dictionary.

## Blind selection

The three counts require every seam to pass. Signed and Exact use a common cyclic correspondence. Geometric checks the transferred instructions on the original geometric correspondence, before any new projection. None of these counts imply that a drawing passes verification.

| Reader | Local signed | Local exact | Local geometric | Context signed | Context exact | Context geometric |
|---|---:|---:|---:|---:|---:|---:|
| Median | 120 | 78 | 97 | 120 | 78 | 97 |
| Pair | 120 | 78 | 97 | 119 | 78 | 96 |
| Proxy | 119 | 78 | 96 | 119 | 78 | 96 |
| Graph | 120 | 79 | 97 | 120 | 79 | 97 |
| Raw length ratio | 121 | 79 | 98 | 120 | 78 | 97 |
| Separate image votes | 121 | 79 | 98 | 120 | 79 | 97 |

The primary Context Graph comparison gained one and lost one signed program versus Median (95% paired interval −0.60 to +0.58 percentage points). The same counts and interval held for geometric agreement. Exact gained one with no losses. Context Graph tied both Context Ratio and Context Separate in signed programs. It failed the registered decision and we did not project the new proposals. Local Ratio and Local Separate each gained two and lost one signed program.

## Which amounts could a reference recover?

When a reference can choose amount vectors but only within the intervention scope, Local admits 124 signed, 79 exact and 100 geometrically matched programs across the 500. Context admits 138, 87 and 106. The [S438](draft-role-projection-results.md) ceiling of 204 signed programs allows changes in the other 347 designs too. These are separate diagnostics.

Of the 21 new directed successes, 10 had a complete initial geometric correspondence. All 10 had the correct types and donors on that map. Local admits five signed programs, one exact and four geometric among the 21. Context admits 19 signed, nine exact and all 10 geometric. On a fixed geometric map each bundle owns a disjoint set of stitches. We maximize its simultaneous hit count over whole vectors, then add the independent improvements. No numerical change can supply the absent maps for the other 11. Among the 42 unfamiliar graphs, Context admits two signed and one geometric success in this diagnostic.

## Where the numerical errors occurred

We [traced all bundles](../reports/draft_role_amounts_trace.csv) in the 10 designs with a complete geometric correspondence among the 21 gains. We tested every retained candidate jointly across its bundle and verified that at least one fully compatible choice existed for each. With medians, one design passed, three failed only in relabeled bundles, two only in unchanged bundles and four in both. The 12 relabeled bundles had eight failures, involving nine gather errors and one ease error. The 109 unchanged bundles had 19 failures, involving 28 gather errors. Counts of erroneous seams and bundles differ because one bundle can include multiple seams.

Context Graph fixed three previously wrong unchanged bundles but broke two. It fixed one relabeled bundle and broke another. This explains why reselecting numbers across the drawing did little for whole-program recovery. A useful next diagnostic is whether several wrong gathers on one drawing share a physical parameter. Inspect the source declarations for shared provenance and compare training examples before imposing equality. This small subgroup alone cannot show that repeated numeric values are meant to be linked.

## Reproduction

Use the [S437 environment and stage runner](draft-role-graph-results.md#reproduction). Reuse [S438](draft-role-projection-results.md#reproduction). The amount predictor receives training data and the same visual features as before. Only the two evaluation stages receive references. Evaluation archives contain the original index for each design, the selected vectors and the compatible indices. The public tables omit these entries.

```bash
run_stage experiments.structure.draft_amounts "$FT" "$DATA" "$PAIRED" "$ROOT" "$TOWER" "$CELLS"
run_stage experiments.structure.grade_draft_amounts "$ROOT" "$PAIRED" "$REFS"
run_stage experiments.structure.trace_role_amounts "$ROOT" "$PAIRED" "$REFS"
python -B -m pytest -q -p no:cacheprovider tests/test_draft_amounts.py tests/test_draft_amounts_tables.py tests/test_trace_role_amounts_tables.py
```

| Stage | Revision | Full receipt SHA-256 |
|---|---|---|
| Prediction | 1b2e3f45 | `3640b1e712b8d3a1f74639389bf7f4262ea1f34f33e5abfaa4c0bd3dd43ce6e1` |
| Scoring | 1d5e9f8d | `cecfebd53fe53f2038d9b05d0245bc319a1323dcd293813ec770b678fb8d5183` |
| Trace | 70f3d5e7 | `90855bf274a508b934cbf38eec9000ddd90f207497e568cf7eafe466d38c1136` |

The initial scoring run at 6885ddd5 collided with two older report names during publication checks. The new stage uses the prefix `draft_role_amounts_`. The four aggregate files matched the original run byte for byte under their new names. Older reports were left intact.
