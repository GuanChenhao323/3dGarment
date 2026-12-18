# Do the instructions fit their own drawing?

We held the 8B Program model's generated panels and stitch pairs fixed. We [exchanged entire programs](paired-program-peers.md) only where every named panel size in edges, pair of edge addresses and flip agreed. We preserved donor identity across changes in operand order. Procedure, the training-only lookup, returned the same physical operations within every key. Each solve started from the original recipient coordinates with the same 10 mm per-vertex L1 budget. The independent checker used the same recipient reference and initial assignment.

## Coverage of the control

Of 500 development images, 32 generations failed and 284 drawings had a unique key. The remaining 184 drawings belonged to 39 repeated keys. Of these, 78 had no variation in emitted operations across their key. Only **106 designs** could receive a different program. Among those, 54 had complete initial correspondence. This selection strongly favors familiar structures. Among all repeated keys, 110 of 184 drawings matched completely, compared with only 16 of 284 singletons.

We solved each distinct intervention once per recipient and counted every donor. The 1,204 ordered exchanges required 327 new solves. We first averaged over all other members of a key for each recipient. For singletons we retained Emitted. Rejections still counted as failures. Fractional counts below are exact expectations for that finite control, displayed to two decimals. A member of a large group receives the same weight as a member of a small group. The control has access to other development predictions and is unsuitable as a standalone inference baseline.

| On 500 inputs | All instructions | T2 | Verified | Joint | Cut failures | Panel IoU | Stitch F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal | 32 | 96 | 59 | 32 | 50 | .6703 | .6129 |
| Procedure | 64 | 104 | 73 | 58 | 30 | .6719 | .6097 |
| Emitted | 67 | 108 | 76 | 64 | 38 | .6712 | .6105 |
| Peer | 66.17 | 101.85 | 73.03 | 63.06 | 39.26 | .6710 | .6131 |

Compared with Peer, keeping each design's own program gained 2.16 full instruction sets and lost 1.33 in expectation, a net **0.83**. For independent verification the corresponding counts were 3.89 and 0.92, a net **2.97**. The mean F1 was lower for Emitted. On the 106 variable cases, Procedure and Emitted each recovered six complete instruction sets. They verified 13 and 15 designs and achieved three and five joint successes. The overall advantage of three complete instruction sets over Procedure came from the invariant keys (+2) and singletons (+1). This contrast alone does not demonstrate successful prediction of design-specific instructions.

## Incompatible requirements

Among the 18 keys with at least two complete matches, we enumerated 348 unordered pairs with both drawings matched completely. In **185 pairs**, at least one address had incompatible reference requests. Across those pairs 142 had a type conflict, 33 had a donor conflict at a shared type and 48 had disjoint acceptable amount intervals at the same directed type. These sets overlap. The test uses the [original receiver tolerance](instruction-capacity.md) and compares interval endpoints with rational arithmetic. A deterministic program based only on that discrete key must fail at least one full instruction set in each such pair. Pairs share designs, so their counts cannot be interpreted as independent observations or summed into a count of distinct failures.

Both designs verified in 21 of the 185 pairs. No pair had both full instruction sets recovered by Emitted. Independent geometric verification checks residuals and correspondence. Different operations can accommodate the same solved lengths. The experiment neither establishes that the inputs visually disambiguate all requests nor separates image conditioning from geometry and serialization.

## What changes when we restore the original fields?

The [field diagnostic](peer-fields.md) restores differing types together with their required parameters, then varies donor and amount independently at shared directed types. We evaluated all eight combinations, adding 93 distinct projections. Each entry below averages the marginal change over all six orders in which fields can be restored. Numbers are expected changes in designs, except for the matched-stitch row.

| Own minus Peer | Type with its parameters | Donor | Amount | Net |
| --- | ---: | ---: | ---: | ---: |
| Correct matched instructions | +31.64 | 0 | −1.47 | +30.17 |
| Complete instruction sets | +1.27 | 0 | −0.44 | +0.83 |
| Verified | +2.89 | 0 | +0.08 | +2.97 |
| Joint success | +0.94 | 0 | 0 | +0.94 |
| T2 | +5.73 | 0 | +0.42 | +6.15 |

Donor restoration at shared types improved correct type-and-side counts by 1.6 individual stitches in expectation. It added no net full successes. The full-set difference reverses sign on omitting one key (range −0.03 to +1.75 designs). The verification difference remains positive (range +1.77 to +3.22). These are deletion diagnostics on the fixed control, not confidence intervals.

Within each of the 39 repeated keys we also let an oracle choose **one observed program** to use for every member. Across the 184 repeated designs it could cover all 61 existing full recoveries. Separate choices for verification and joint success could retain all 69 and 58 existing hits respectively. Maximum counts for those three objectives were 62, 71 and 59. Outcome-based selection is unavailable at inference. The result concerns each endpoint separately.

## Where numerical recovery failed

Among the 185 conflicting pairs, Emitted got all operation types right on both designs in 63 pairs. When correct direction was required as well, 41 pairs remained, compared with 17 for Procedure. These 41 involve **29 distinct designs in seven keys**. Each drawing agrees with its own reference on type and side. That does not require the two designs to request the same type. In 22 pairs an address required different types, and in 23 pairs at least one common directed type required disjoint amounts. Four pairs had both.

All 41 pairs had an amount miss at an address where the two reference instructions were incompatible. Four pairs also had a miss outside those addresses. Across the 23 pairs with disjoint numerical ranges we found 72 comparisons of one common directed address, 61 gathers and 11 ease caps. The predictions ordered the two amounts correctly 34 times, tied 16 times and reversed them 22 times. Neither value passed in 47 comparisons, only one passed in 25 and both passed in zero. The 72 comparisons can repeat an address from a given design.

We [read amounts from the generated curves](../scripts/peer_amount_pairs.py) before solving, keeping the model's own type and donor. The measured ratio is clipped at the 1.1 gather floor or converted to an ease cap clipped to [0, .5], then rounded to three decimals. Across the 168 unique design-address positions implicated in any of the 41 pair conflicts, emitted values passed 68, measured values 60, reading just gathers 59 and reading just ease 69. Measurement alone succeeded on both sides of two of the 72 disjoint comparisons. None of the four variants recovered both complete programs on any of the 41 pairs. This is a selected, retrospective instruction audit with no claim about a new solve.

## Beyond the best discrete lookup

![Emitted recovery and discrete-key ceilings on the same repeated structures](../paper/peer_bounds.svg)

Could any deterministic table keyed by the generated structure match these results? For each set of completely matched drawings with the same key, connect two recipients whenever their reference requests cannot share a single program. Count type conflicts only for Type, add donor conflicts for Side, then add disjoint numerical intervals for Amount. A compatible set admits a common answer at every address because closed intervals with pairwise overlaps share a point. We use the [exact search and independent proof verifier](instruction-capacity.md) and add the group optima. This oracle may choose **any** admissible instruction vector after inspecting the answers. It bounds instruction recovery, not the performance of the geometric solver.

On 110 complete matches with repeated generated keys, the graph-only ceilings for Type, Side and Amount were 86, 84 and 74. The model recovered 92, 86 and 61. Keeping the original panel order, directed operand order and stitch serialization did not change the ceilings. After including curve types the ceiling for Type rose to 87. Adding parsed metadata and the panel JSON structure with numeric panel values removed did not change the counts further. The latter lookup has 28 distinct keys on these 110 complete cases. It sees neither the continuous drawing nor the image. This experiment does not control exact textual formatting.

Under that richest key, 18 unordered pairs had incompatible type or donor requirements while Emitted recovered all types and donors correctly on both drawings. A fixed answer per key must lose at least six of the model's existing 86 successes, even if it recovers other cases. These conflicts occur in five keys. With the amount test included, none of the 61 hits conflict and a fixed lookup can cover them all. This is evidence of context-sensitive **discrete** decisions on a finite subset.

Two restrictions matter. First, including the 16 completely matched singleton cases gives 96 complete type-and-side hits versus an oracle ceiling of 100 under the original graph key. Second, selecting the 69 repeated-key designs verified under Emitted leaves 61 type-and-side hits versus 63 possible under the richest key. No incompatible pair retains two successful type-and-side recoveries there. This latter diagnostic conditions on success of the model being evaluated. The evidence does not show a general advantage over fixed programs at full numerical recovery or at the end of the pipeline.

## Reproduction and tables

Follow the [8B study](paired8-results.md#reproduction) for Validation, Refs, Draw and Lookup. Peers is a fresh private directory under the researcher's home sim_outputs. Run in the research environment with GPU visibility disabled and one numerical thread. Run each command with `--first` then again without that flag before starting the next command. The exchange pilots use recipients 1–8. The proof pilots expand all groups touched by the first eight input ranks or first eight eligible complete recipients, respectively. Rerun the five grade and audit commands with `--published` to compare archived results and public aggregates. See the [daily record](../reports/daily/2026-12-18.md) for hashes.

```bash
nice -n19 "$py" -B scripts/paired_program_peers.py "$Validation" "$Draw" "$Peers"
nice -n19 "$py" -B scripts/grade_program_peers.py "$Validation" "$Refs" "$Draw" "$Lookup" "$Peers"
nice -n19 "$py" -B scripts/exchange_peer_fields.py "$Validation" "$Draw" "$Peers"
nice -n19 "$py" -B scripts/grade_peer_fields.py "$Validation" "$Refs" "$Draw" "$Lookup" "$Peers"
nice -n19 "$py" -B scripts/peer_amount_pairs.py "$Validation" "$Draw" "$Peers"
nice -n19 "$py" -B scripts/peer_key_capacity.py "$Peers"
nice -n19 "$py" -B scripts/peer_key_refinement.py "$Validation" "$Peers"
"$py" -B scripts/plot_peer_bounds.py
```

[Whole scores](../reports/program_peer_scores.csv) · [Paired changes](../reports/program_peer_changes.csv) · [Conflicts](../reports/program_peer_conflicts.csv) · [Field combinations](../reports/peer_field_scores.csv) · [Effects](../reports/peer_field_effects.csv) · [Observed choices](../reports/peer_field_constants.csv) · [Jointly correct roles](../reports/peer_field_conflicts.csv) · [Amount errors](../reports/peer_amount_pairs.csv) · [Exact bounds](../reports/peer_key_capacity.csv) · [Stricter keys](../reports/peer_key_refinement.csv)

In the whole and field score tables, counts are multiplied by one million before rounding. Sample sizes, masks and all certificate counts remain integers. IoU and F1 are means in parts per million. The field effects use the same units as the scores. Leave-one-key changes to these means retain the original 500-image denominator. The variable subset includes complete and incomplete cases. In the whole score table the complete and incomplete rows subdivide only that variable subset. Field masks use bits 1, 2 and 4 for Type, Side and Amount respectively.
