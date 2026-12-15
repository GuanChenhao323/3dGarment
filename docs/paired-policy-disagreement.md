# Why the two readers disagree on the same 8B drawings

We replay the [500 development images](paired8-results.md) of the Program arm. Each image has one generated drawing, one set of stitch addresses and two readers. Emitted uses the model's instruction sequence. Procedure retrieves declarations at generated addresses from the [10,000 training designs](instruction-capacity.md). All measurements use the original geometric correspondence for initial transfer. A rejection stays in the 500. The 374 incomplete cases include 32 rejections. The other 126 designs have a nonempty one-to-one correspondence for every requested and generated join.

![Counts and reordering ceilings on the same drawings](../paper/paired8_request_order.svg)

## Checking one join at a time

We replayed the independent checker before solving and on both sets of stored vertices. The [trace](../scripts/trace_paired_policy_disagreement.py) verifies the original correspondence, pass count at design level, repaired and harmed joins, and the number of recovered reference instructions for every design. We separate the 7,632 matched joins from the 4,820 unmatched predictions graded by the equality fallback. A join is repaired if its checker outcome changes from failure to pass or warning. Harm is the reverse. A correct instruction additionally requires the reference type, donor if applicable and amount within the [receiver test](rule-recovery.md). A correct instruction can accompany a failed solve.

| Initial pairing | Matched joins | Procedure repaired | Emitted repaired | Procedure harmed | Emitted harmed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complete | 1,854 | 67 | 85 | 22 | 18 |
| Incomplete | 5,778 | 229 | 247 | 37 | 122 |
| All | 7,632 | 296 | 332 | 59 | 140 |

Among the 140 harms under Emitted, 115 occur where Emitted predicts a gather and Procedure predicts equality (51) or ease (64). Of these, 105 belong to incomplete drawings. Conditioning on complete pairing changes the apparent trade-off. No method receives this partition at inference. The [stitch table](../reports/paired8_disagreement_seams.csv) lists Procedure first in each pair of types. The rows for a 1.1 gather and other gather ratios are disjoint. The design, match and axis fields specify each denominator.

Even among 6,305 matched joins with identical operations, 38 pass only after Procedure and 45 only after Emitted. Other requests can move shared vertices or affect the global acceptance of a step. The counts alone cannot distinguish those mechanisms.

## How much can instruction selection recover?

An oracle that reads the reference after inference could choose either entire instruction sequence. The resulting ceiling on full instruction recovery is 71 designs, versus 67 for Emitted and 64 for Procedure. Allowing a different choice at every stitch still gives 71. Separately, selecting one of the two already solved drawings can verify 78 and reach joint success on 64. These are different selections for distinct objectives. The [design table](../reports/paired8_disagreement_designs.csv) counts these unions without claiming that a single selector attains all of them.

## Was the sequence shifted?

The serialized program contains one instruction per predicted stitch. Keep every complete code intact, including its amount and donor bit relative to operand order. Assigning a code elsewhere rebinds that bit to the new ordered pair. We do not exchange codes between designs.

* **Align** tries removing one code and inserting it elsewhere. It maximizes agreement with Procedure on type and donor bit. Identity wins ties, followed by shortest move and scan order. Only training lookup and generated outputs enter selection. We store all orders before grading.
* **Best move** makes the same search with access to the true count of independently correct requests.
* **Any order** solves a maximum weight bipartite matching. Give a code and slot weight one exactly when the instruction recovered at that slot passes the independent request test. Unmatched slots contribute zero. A permutation is a perfect matching between codes and slots, so the optimum is the exact maximum number of recovered requests on that drawing. A full set is attainable exactly when correspondence is complete and this optimum equals the number of stitches. Other columns such as gather hits describe one maximizer and need not be optimal individually.

| Assignment | Correct on complete drawings | Correct on incomplete drawings | Full designs / 500 |
| --- | ---: | ---: | ---: |
| Original | 1,582 | 4,975 | 67 |
| Align | 1,582 | 5,011 | 67 |
| Best move, diagnostic | 1,584 | 5,063 | 67 |
| Any order, diagnostic | 1,585 | 5,136 | 67 |

[Align](../reports/paired8_request_order_scores.csv) changes 56 sequences, all on incomplete drawings. It gains requests on 24 designs and loses on seven. Of the 115 harmed gather disagreements, only 47 slots have even one acceptable code anywhere in their drawing, ignoring competition for codes. This includes two already correct. All 59 complete drawings missing a full instruction set require changes to the content under this metric. We stop pursuing reordering alone. These tests concern declarations before projection and give no credit for a geometric repair.

## Protecting both predictions during projection

The CAD work of [Casey et al.](https://arxiv.org/abs/2504.13178) studies solver feedback as a training signal for constraint generation. [SewFusion](https://arxiv.org/abs/2609.23548) trains a geometric predictor on generated topology. Here two plausible requests at the same address can conflict even when each has a feasible solution. We test using both requests in the projection of a frozen drawing, holding topology and network weights fixed.

The [solver](../scripts/solve_stitch_alternatives.py) allocates one nonnegative slack per stitch. The two linearized residual bounds of each candidate operation must lie below 2.99 mm plus the same slack. Minimizing the sum of slacks thus penalizes the larger violation at each pair. Motion retains the original coefficient 0.02 and 10 mm L1 limit per vertex. As in the original solver, arc endpoints remain fixed. Only endpoints incident to a violated request can move. We test the four original step scales against the actual curves. We require a reduction in summed worst excess and reject any step that breaks a previously satisfied candidate request at 3 mm. This protects the predicted alternatives only. A disagreement with the independent reference can still arise.

We retain the emitted instructions for recovery, own and joint scoring. Procedure is auxiliary information for the solver. Both policies use the same initial correspondence as Shared. Solving with a duplicated single policy must reproduce the original stored solution on the pilot. The full experiment uses the same 500 outputs, including the pilot, and cannot establish held-out generalization.

### Projection outcomes

| Solver input | T2 | Verified | Own | Joint | Repairs | New failures | Cut failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Procedure | 104 | 73 | 154 | 58 | 296 | 59 | 30 |
| Emitted | 108 | 76 | 156 | 64 | 332 | 140 | 38 |
| Shared | 108 | 76 | 134 | 63 | 246 | 65 | 18 |

All counts use the same 500 images. Repairs and new failures refer only to the 7,632 matched stitches. In the [paired comparisons](../reports/paired8_alternatives_pairs.csv) Shared gained and lost one verified design against Emitted, with a paired percentile interval of −0.6 to +0.6 percentage points (10,000 bootstrap samples, seed 1212). Satisfying every emitted operation fell by 22 designs, one gain and 23 losses. Mean IoU increased by .000840 and stitch F1 by .002822. The latter interval included zero.

The [partition](../reports/paired8_alternatives_scores.csv) explains why the aggregate reduction in harm failed to transfer. Incomplete designs contributed 76 fewer new failures (122 to 46) and 83 fewer repairs (247 to 164). Among complete designs Shared introduced one more failure (18 to 19) and repaired three fewer (85 to 82). The guard does not guarantee independent validity, including cutting checks. Keep the original solver. The experiment cannot determine whether alternative programs could improve the generated graph because its operands never change.

## Reproduction

Use the sealed Program validation directory, private reference file and generated address projection and grade directories from the [paired study](paired8-results.md#reproduction). Set Trace, Moves and Shared to separate, fresh directories under the server user's sim_outputs folder. Use the project environment and one CPU thread. All per-design records remain private.

```bash
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
common=("$Validation" "$Refs" "$Draw" "$Lookup" "$Trace")
for flag in --first ""; do
    python -B scripts/trace_paired_policy_disagreement.py "${common[@]}" ${flag}
done
for flag in --first ""; do
    python -B scripts/reorder_stitch_requests.py "${common[@]}" "$Moves" ${flag}
done
project=(python -B scripts/compare_stitch_alternatives.py "$Validation" "$Draw" "$Shared")
for flag in --first ""; do
    "${project[@]}" ${flag}
    "${project[@]}" --refs "$Refs" --lookup "$Lookup" ${flag}
done
cmp "$Trace/all/seams.csv" reports/paired8_disagreement_seams.csv
cmp "$Trace/all/designs.csv" reports/paired8_disagreement_designs.csv
cmp "$Moves/all/scores.csv" reports/paired8_request_order_scores.csv
cmp "$Shared/grade/all/scores.csv" reports/paired8_alternatives_scores.csv
cmp "$Shared/grade/all/pairs.csv" reports/paired8_alternatives_pairs.csv
python -B -m pytest -q -p no:cacheprovider tests/test_{stitch_alternatives,reorder_stitch_requests,paired_policy_trace_tables,shared_slack_tables}.py
python -B scripts/plot_request_order.py
```
