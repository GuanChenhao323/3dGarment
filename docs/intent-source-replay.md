# Fixed-geometry checks and use of predicted rules

## What the endpoints mean

The [formal proposal](proposal/FYP-2026-038_Proposal_v5_EN.pdf) specifies a paired comparison of the constrained and geometry-only arms on T2 pass for 2,000 inputs on pages 9 and 18. The [evaluation protocol](eval.md) specifies the exact two-sided McNemar test. All observations here are development data. No confirmatory test is reported.

The generic E1 code checks the pattern against the graph supplied with it. D-003 in [the decision record](DECISIONS.md) describes an independent transfer of intent for the seam census. Our free-form generation studies use an independent reference map computed before solving. These choices can yield different results even at identical vertices. We leave all existing scores unchanged. For each valid output, we restore its final vertices from the solver trace and replay the following five definitions. Failed outputs score zero.

1. **Native** checks the relations delivered for the specified variant. Plain drawings and equality projections use equality. Program projection uses predicted declarations. Here program raw is a geometry-only view of the unsolved drawing.
2. **Transferred** replaces each matched declaration with the independent reference type, side and amount. It uses equality on unmatched generated seams.
3. **Independent** also requires at least one matched reference declaration. The replay must reproduce the original independent T2 bit on every design.
4. **Strict** additionally requires complete correspondence in both directions.
5. **Verified** intersects strict with the independently recorded stable cut endpoint. The latter requires original and rematched directed residuals to pass, identities to remain fixed and T1 to pass.

Native and transferred can disagree in either direction. The remaining steps are nested. Native-only and transfer-only are design counts. Gate loss and partial count designs lost at steps three and four. Missing-reference and extra-stitch flags can overlap. Native and reference orientation warnings count passing designs with a reversed side warning. The legacy check can exchange the two sides before grading the magnitude. The directed test retains the stated order. Stable cut alone need not imply T2. We report its intersection with strict as an additional diagnostic. The exact test uses the complete paired vectors, checks both discordant counts and verifies the two-sided binomial sum against the repository implementation. The development tables store the rounded exact probability in billionths. Values rounding to zero are below the display precision.

## Comparing the same drawing at the same budget

We replay five outcomes using only the independent drawing and the final 10 mm endpoint budget. For slots the control is the plain arm. For joint and serial studies it is the geometry-supervised network, which also has an auxiliary head and cannot substitute for the pure control. Program and equality use the same unmodified starting coordinates within each source.

```bash
# KIND is slots, serial or joint. PRED is the closed prediction folder.
# GRADE is the existing per-design evaluation. For joint set PRED to the joint study root.
python -B scripts/replay_t2_sources.py "$KIND" "$PRED" "$GRADE" "$OUT/replay" --first
python -B scripts/replay_t2_sources.py "$KIND" "$PRED" "$GRADE" "$OUT/replay"
python -B scripts/audit_program_use.py "$KIND" "$PRED" "$GRADE" "$OUT/use"
```

The [pilot replay](../reports/t2_sources_summary_pilot_32.csv) and [paired table](../reports/t2_sources_paired_pilot_32.csv) show why matched coverage matters. On the parallel pilot, 25 of 32 solved program drawings passed native T2 against five plain raw drawings. Zero and one, respectively, passed the independent check, with no strict passes. All [357 emitted program seams](../reports/program_use_slots_pilot_32.csv) requested equality. The program solver changed 27 of 30 valid drawings. Every final coordinate matched its equality-only counterpart.

## Named panels and attribution

Use the conditioned image folder produced by [the image incidence study](image-incidence-study.md), including old, panels, score and shape. Both alternatives reuse the same predicted topology and initial drawing. The morphology is limited by the generator's named candidate inventory.

```bash
for part in first full; do
  opt=()
  if [[ "$part" == first ]]; then opt=(--first); fi
  python -B scripts/audit_conditioned_use.py "$CONDITIONED" "$OUT/use/$part" "${opt[@]}"
  python -B scripts/trace_rule_switch.py "$CONDITIONED" "$OUT/use/$part" "$OUT/switch/$part" "${opt[@]}"
done
```

The [use table](../reports/program_use_conditioned_summary_500.csv) counts type-and-side hits separately from amount accuracy. The [comparison](../reports/program_use_conditioned_paired_500.csv) reports paired design differences for program minus equality. The [transition table](../reports/conditioned_switches_500.csv) groups matched seams by reference type and prediction. Unchanged means both programs requested equality on this seam. A correct role means matching non-equality type and side, regardless of amount. A new repair and a protected seam both pass only with the program projection. The former failed in the unsolved drawing, and the latter passed. A lost repair and new damage both pass only with equality projection. The former originally failed, and the latter originally passed. A tie includes both-pass and both-fail cases.

## Panel exchange

Each predicted panel has two coordinate alternatives from the equality and learned projections on the same drawing. The learned solution is the starting point. For each predicted stitch we evaluate the four possible residuals across its endpoint panels. An alternative combination is disallowed when it exceeds the larger of 3 mm and the starting residual. If changing one panel alone is disallowed, that choice implies changing the other. A forbidden double change is a conflict. Self-seams allow only the two same-panel choices.

For each unsatisfied predicted equality we take the transitive closure of each proposed repair under these implications. We reject conflicts, preserve every already passing prediction and require the set of predicted failures to shrink strictly. We choose the candidate leaving the fewest failed seams, then the fewest replaced panels and finally deterministic panel order. We exclude donor panels introducing a new T1 issue relative to the program solution and repeat selection if necessary. Every output is checked for the original 10 mm L1 bound. This greedy search can miss combinations and can retain prior defects. The timing column includes the exchange and its guards. Generating the two initial solutions, matching and validation are additional costs.

The proposal function receives no reference labels. The grader retains the original independent attachment and recomputes matching after exchange for changed outputs. Unchanged drawings retain their exact archived score. Recovered counts seams passing under equality, failing under the original program and passing after exchange. Escaped counts seams failing under equality, passing under the original program and failing after exchange. Fixed and harmed count all changes relative to the program. A passed predicted constraint can still disagree with the reference.

```bash
python -B scripts/score_panel_exchange.py "$PAIR" "$REF" "$CONDITIONED" "$OUT/exchange" --first
python -B scripts/score_panel_exchange.py "$PAIR" "$REF" "$CONDITIONED" "$OUT/exchange"
```

## Replication on joint model proposals

The second replay uses the program arm of the separately trained joint image generator on the same validation images. Use the completed evaluation from the [incidence study](image-incidence-study.md). JOINT contains the geometry and program fits and the evaluation folder. Keep the original panel exchange method and thresholds.

```bash
python -B scripts/score_joint_exchange.py "$PAIR" "$REF" "$JOINT" "$OUT/joint_exchange" --first
python -B scripts/score_joint_exchange.py "$PAIR" "$REF" "$JOINT" "$OUT/joint_exchange"
```

The second run re-solves both projections without reference inputs. It requires agreement with the archived endpoints within 0.0000001 mm of maximum vertex L1 difference before scoring. The [timing table](../reports/joint_exchange_timing_500.csv) starts at the first projection and ends after guarded exchange. It excludes model inference, parsing, construction of the equality plan and all independent grading. The 500 complete solves all took less than one second on the shared server with a single CPU thread. This sample covers only the named joint model's outputs.

| Source on the same 500 inputs | Changed designs | Predicted violations resolved | Reference fixes | New reference violations | Stable cut before and after |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Conditioned](../reports/panel_exchange_summary_500.csv) | 46 | 153 | 79 | 0 | [61 to 63](../reports/panel_exchange_paired_500.csv) |
| [Joint](../reports/joint_exchange_summary_500.csv) | 37 | 73 | 39 | 0 | [64 to 64](../reports/joint_exchange_paired_500.csv) |

Reference fixes count the initially matched reference stitches whose residual crosses the 3 mm threshold. These are seam counts. The stable cut column counts complete designs and additionally checks matching after the move. A zero count of new violations in these rows does not guarantee that other inputs are safe. The two runs share designs and training sources.
