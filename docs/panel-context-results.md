# Training on rare panel combinations

[Prespecified comparison](panel-context-balance.md) · [Local exposure check](panel-rebalance-exposure.md) · [Training](../scripts/train_panel_rebalance.py) · [Generation](../scripts/plan_panel_rebalance.py) · [Independent scoring](../scripts/grade_panel_rebalance.py)

## Why change the examples behind each local decision?

In the independent 8B study, Program had [too few panels or edge slots](../reports/reach8_inventory.csv) on 66 of the 111 unfamiliar signed contours. We test a training mechanism in the smaller [Typed planner](typed-links-results.md), where the individual panel and pair scores are accessible. It has named panel slots and a learned set of local choices. Its tests of graph structure exclude physical dimensions. The 8B results are motivation, with no transfer of new scores to that generator.

The [distribution-balanced loss](https://arxiv.org/abs/2007.09654) addresses label co-occurrence and negative-label dominance in multi-label recognition. Here each local categorical prediction has a separate example weight. Consider a panel mask that occurs 90 times with a second panel present and 10 times without it. The two raw weights are 100/180 and 4, the latter capped from 5. Normalizing within this mask gives weights of 0.6173 and 4.4444. The total stays at 100. The multiplier changes which contexts contribute to the mask prediction while preserving its total label mass. Other masks in that slot receive their own calculation.

We reconstructed 277 local categorical decisions on each of 10,000 training images. For 153 decisions, the presence of another panel met the correlation and support requirements. The intervention changed 666 structural options and 1,497,443 of 2,770,000 training weights, including 204,749 positive instances. The smallest and largest normalized weights were 0.5714 and 7.8117. The cap of four is applied before normalization. Permuting within structural options changed 250,554 weights relative to the intervention. We preserve mass separately for every structural label. Within a structural label, the incidence of its individual operation vectors can still change.

All four models use seed 1212, the same frozen image features, the same 4,350 logits, 18 epochs, training order and exact cover. Typed supervises real operations, Shuffled permutes operation labels within a structure, and Marginal supervises only the pooled structure. Placebo uses the same operations as Typed and permutes the weights within structural options. Only the training step sees the association between target slots. Validation plans are saved before independent scoring.

## Primary result

**The mix of training contexts reduced panel omissions but missed the graph criterion.** On the 42 novel multigraphs, Typed recovered four, versus five before reweighting and three with Placebo. It gained two and lost three against Original (−2.38 percentage points, paired 95% interval −11.90 to 7.14). Against Placebo it gained two and lost one (+2.38 points, −4.76 to 11.90). The protocol required at least two net gains over each. Every arm returned 500 valid plans.

| Subset | Training | Both counts | Multigraph | Signed sewn order | Signed contour | All instructions |
|---|---|---:|---:|---:|---:|---:|
| 500 | Original Typed | 319 | 308 | 296 | 180 | 113 |
| | Placebo | 315 | 305 | 296 | 176 | 109 |
| | Balanced Typed | 329 | 318 | 305 | 184 | 111 |
| | Balanced Shuffled | 329 | 316 | 304 | 182 | 95 |
| | Balanced Marginal | 328 | 317 | 307 | 178 | 104 |
| 111 unseen contours | Original Typed | 34 | 29 | 24 | 5 | 2 |
| | Placebo | 31 | 28 | 25 | 6 | 3 |
| | Balanced Typed | 37 | 33 | 28 | 6 | 2 |
| | Balanced Shuffled | 39 | 33 | 28 | 4 | 1 |
| | Balanced Marginal | 36 | 31 | 27 | 4 | 1 |
| 42 novel graphs | Original Typed | 6 | 5 | 4 | 3 | 0 |
| | Placebo | 4 | 3 | 3 | 3 | 0 |
| | Balanced Typed | 6 | 4 | 4 | 3 | 0 |
| | Balanced Shuffled | 5 | 3 | 3 | 2 | 0 |
| | Balanced Marginal | 4 | 2 | 2 | 2 | 0 |

Both counts requires the original numbers of panels and stitches. A multigraph retains multiplicities and loops but ignores names. Signed sewn order also checks cyclic order and flip. Signed contour includes free edges. All instructions checks the operations, donors and numerical requirements together on a common ordered correspondence. This last column does not require a continuous drawing. The 42 are included in the 111 and both are part of the 500. See all [scores](../reports/rebalance_scores.csv) and [paired changes](../reports/rebalance_effects.csv).

On 500 inputs, graph gains and losses were 33 and 23 (+2.0 points, −0.8 to 5.0), but whole ordered instructions gained three and lost five (−0.4 points, −1.6 to 0.6). The latter violates the full-cohort condition. On the 111, graph gains and losses were 11 and seven. The same two designs passed all instructions before and after reweighting. The intervals resample images 10,000 times with seed 1212. The graph-cluster intervals in the CSV are a sensitivity check. Neither measures variation across training seeds.

## Why more complete sets did not give more correct graphs

Among 828 named panel instances on the 42, the local model now missed 59 and added 26, versus 80 and 34 originally. Placebo missed 67 and added 28. After exact cover, Balanced missed 66 and added 27. The unmodified model missed 72 and added 34. The shifted-image check recovered zero exact local sets for all three on the 42. See the [set counts](../reports/rebalance_rosters.csv).

A [post hoc paired check](../reports/rebalance_transitions.csv) shows where the gains disappeared. After decoding, 21 designs had exactly the right named panels, up from 19. Of those 21, **16 still had the wrong total number of stitches**. Of three newly correct named sets, only one gained a correct graph. Among 18 whose panel sets were correct in both runs, one gained a correct graph and three lost one. Across all 500, the model recovered 27 previously incorrect sets. Eighteen of these gave a correct graph, but none recovered all instructions. An exact named set and a correct anonymous graph are different tests.

## What the increased weights actually covered

The [exposure audit](../reports/rebalance_exposure.csv) assigns the training weight direction to the reference local option after generation. A panel hit requires its full mask, including the sewn positions. A bundle hit requires the exact pair of named panels and all their linked edge positions and flags. These local tests have no operation requirement. An absent label is correct when the model omits that slot or pair.

| Upweighted targets on the 42 | Images | Decisions | Original | Balanced | Placebo | Balanced fixes / losses |
|---|---:|---:|---:|---:|---:|---:|
| Panel present | 19 | 64 | 28 | 28 | 31 | 0 / 0 |
| Panel absent | 27 | 128 | 122 | 126 | 126 | 4 / 0 |
| Bundle present | 27 | 158 | 82 | 86 | 84 | 7 / 3 |
| Bundle absent | 38 | 662 | 624 | 632 | 629 | 10 / 2 |

These cells overlap in image membership. Across all 500 images, for upweighted present panel masks, 31 decisions improved and 41 deteriorated, from 390 to 380 correct out of 566. Among 1,403 upweighted nonempty bundles, 79 improved and 69 deteriorated. The much larger gains on absent labels cannot establish that the model learned missing attachments. Four panel masks and two bundle options on the 42 were absent from the training vocabulary. These counts are local occurrences, with no inference of global impossibility under a different naming.

## Decision

Stop this weighting method after one seed. Do not advance it to geometric solving. The residual split suggests a specific next question. Given the same predicted panel set, which stitch-count errors arise from self seams and which from joins between panels? A change in panel selection alone cannot repair a wrong count when the roster already agrees. The strongest test would keep the generated panel set fixed at inference, predict multiplicities and check complete ordered programs. A reference panel list would answer a different question.

## Reproduction

Use the private [Typed study environment](typed-links-results.md#replay) with its saved fits and plans and the [interval grade](interval-drawings-results.md#reproduction). Set `star` to the existing Joint study directory. All stages are CPU only. Run the four creation commands once on a fresh study. With sealed records use the three checks and tests below. Training starts with two epochs on 128 examples and replays the original three fits with uniform weights, including every parameter. The plan and grading pilots use ranks 1–8 and 113–120. All 500 ranks are graded in order after the pilot.

```bash
export CUDA_VISIBLE_DEVICES=""
twice scripts/train_panel_rebalance.py "${d[@]}" "$paired" "$star"
twice scripts/plan_panel_rebalance.py "${d[@]}" "$star"
twice scripts/grade_panel_rebalance.py "$star" "$paired" "$refs"
twice scripts/audit_rebalance_exposure.py "${d[1]}" "$paired" "$refs" "$star"

nice -n19 "$py" -B scripts/plan_panel_rebalance.py "${d[@]}" "$star" --replay
nice -n19 "$py" -B scripts/grade_panel_rebalance.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/audit_rebalance_exposure.py "${d[1]}" "$paired" "$refs" "$star" --published
nice -n19 "$py" -B scripts/check_rebalance_transitions.py "$star/panel_rebalance_grade" | cmp - reports/rebalance_transitions.csv
nice -n19 "$py" -B -m pytest -q -p no:cacheprovider tests/test_panel_rebalance.py tests/test_panel_rebalance_reports.py
```

The [daily log](../reports/daily/2026-12-20.md) records archive hashes and revisions. The named-slot analysis checks each selected option against the generated action sequence, independently reconstructs weight directions and verifies the within-option placebo histogram. It uses the same 500 images as earlier development decisions. No held-out designs or new GPU inference are involved.
