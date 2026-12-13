# Selective ease and the limits of reranking

All comparisons reuse the 500 development images and the [completed-pair study](completed-pairs.md). They are exploratory. No reserved test examples entered the study.

## What the score predicts

We recomputed the original five logits from both edge states on the selected, self-generated sequence. All decoded operations including amounts had to reproduce the frozen predictions. For a predicted ease instruction, its score is the softmax value for that specific direction among equality, two ease directions and two gather directions. We chose 0.90 before running the comparison. These scores have no calibration guarantee.

In Joint, 342 of 784 ease calls passed the threshold. Among these, 103 lacked reference correspondence and 233 of the remaining 239 had the correct type and direction. Among the lower-scoring calls, 125 lacked a match and 159 of 317 matched calls were correct. High scores provide incomplete information about quantity. In 94 of the 233 aligned high-scoring cases the predicted cap exceeded the reference. A larger cap need not cause an error if the final drawing does not use it. See the [confidence table](../reports/selected_ease_confidence.csv). Its fix, harm and excess columns partition **Full** outcomes on predicted ease edges before gating.

## Same starting drawings, same external declarations

The factorial either retains all predicted ease calls or retains only high-scoring calls, and separately uses the predicted cap or half that cap. A suppressed call uses equality in the solver. We preserve predicted gathers and their amounts. Every native check receives the original full declarations, including for Zero, where all ease calls are suppressed. The independent checks keep the initial reference transfer. The 10 mm motion budget and all 500 denominators are unchanged.

| Joint policy | Independent T2 | Complete T2 | Verified | Exact and verified | Fixed / harmed vs Zero | Newly usable / lost |
|---|---:|---:|---:|---:|---:|---:|
| Zero | 126 | 87 | 86 | 60 | 0 / 0 | 0 / 0 |
| Full | 119 | 86 | 80 | 56 | 16 / 79 | 212 / 2 |
| Half | 119 | 86 | 83 | 60 | 6 / 32 | 164 / 0 |
| Gate | 123 | 89 | 89 | 60 | 9 / 28 | 158 / 2 |
| Gate and half | 122 | 87 | 86 | 60 | 3 / 6 | 139 / 1 |
| Protected Gate | 123 | 89 | 89 | 60 | 8 / 7 | 156 / 1 |

[Factorial scores](../reports/selected_ease_500.csv), [paired changes](../reports/selected_ease_pairs.csv) and [protection](../reports/protected_ease_500.csv) distinguish fixes and harms against Zero (`fix`, `harm`) from those against the raw drawing (`fixed`, `harmed`). Usable excess requires a correctly directed reference ease, positive excess over 3 mm and directed residual within 3 mm. The reference permits such excess. It need not require it.

Gate added three verified designs and lost none versus Zero in each arm (two-sided exact McNemar p = 0.25 per arm, dependent comparisons). All three Joint gains had newly usable excess. None had an exact graph, none was unseen, and none came from the 303 nonmodal designs. Two gained a corrected reference seam. The other design also changed verification without correcting a previously excessive directed residual. [Decision counts](../reports/selected_ease_decisions.csv) do not establish a causal effect of any single join.

Of the 28 Joint regressions, five were accepted ease calls and 23 were on other edges. In 20 of those 23 the active rule already agreed with the reference. This motivated a **post-hoc** check. Using only the blind archive, compare the two solutions under the Gate solver rules. Revert the whole design to Zero if a non-target edge newly exceeds 3 mm, including a suppressed call treated as equality. Four Joint designs reverted. [Harm attribution](../reports/selected_ease_harm.csv) counts reference errors, while the protection table counts triggers under predicted rules. These are distinct sets.

The protected result has IoU 0.685450 and stitch F1 0.694701, compared with 0.685399 and 0.694409 for Zero. It keeps the same 89 verified designs as Gate but still loses three net independent T2 passes against Zero (two gains, five losses). In Detached, protection reverts three designs, reduces harms from 28 to 8 and retains 81 verifications against 78 for Zero and 80 for the earlier fixed 1.10 baseline. We keep the simpler baselines. We lack evidence for a superior generation method.

## Can ranking recover unseen nonmodal designs?

On the 93 designs with unseen cyclic graphs and nonmodal gathering, we examined both frozen width-eight lists. This is a privileged diagnostic. We use reference stitch count to avoid drawing provably incomplete candidates. Every other candidate is redrawn from the input image and its own actions, using the same Free model. Selected cases with correct count reproduce their original coordinates, rules and initial scores. For complete candidates we evaluate predicted gathers with ease suppressed, Full, and privileged reference substitution. Every column counts designs independently, and a union allows either decoder. Candidate counts include repeats between arms.

| Pool | Finished | At least one correct stitch count | Exact graph | Complete correspondence | Verified in any of the three projections |
|---|---:|---:|---:|---:|---:|
| Detached selection | 83 | 10 | 0 | 0 | 0 |
| Joint selection | 79 | 13 | 1 | 0 | 0 |
| Any Detached | 83 | 29 | 3 | 5 | 0 |
| Any Joint | 79 | 28 | 3 | 2 | 0 |
| Either list | 84 | 35 | 3 | 5 | 0 |

Of 1,283 paths, 163 had the correct stitch count. Nine paths over five designs had complete correspondence, which uses geometric assignment and does not require every cyclic or flip detail. All nine still violated reference residuals after reference projection, with no cut failure. Minimizing the maximum L1 displacement with hard 3 mm seam constraints found finite solutions outside 10 mm on all nine. Six already had an individually unreachable seam even with a relaxed chord bound permitting rotation and ignoring curve interior motion. These limits concern the current deformation family. A richer drawing model could change the starting coordinates.

The [coverage](../reports/unseen_candidates.csv) and [radius audit](../reports/unseen_radius.csv) rule out reranking alone on these fixed lists. For 58 of 93 designs both decoders miss even the stitch count on every candidate. [SewFusion](https://arxiv.org/html/2609.23548v1) exposes geometry training to generated topology. For our setting a corresponding experiment should separate recovery of the missing links from changes in geometry. A changed topology needs a valid mapping to supervise geometry and seam rules. Matching panels by index alone can silently attach a declaration to the wrong seam.

## Reproduction

Start after the bounded study, using the same shell variables and private data. Each command verifies its inputs. The first beam run selects eight count-eligible designs to exercise the drawing path. Other pilots use the first eight designs.

```bash
Z="$C/select"
J="$C/select_grade"
for flag in --first ""; do
  "${py[@]}" scripts/select_ease.py "${base[@]}" "$A/full/fit" "$C/full" "$P" "$D" "$Z" $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/grade_selected_ease.py "$PAIR" "$REF" "$Z" "$C/bounds_grade" "$P" "$D" "$G" "$E" "$J" --workers 3 $flag
  "${py[@]}" scripts/audit_selected_ease.py "$P" "$D" "$E" "$Z" "$J" "$C/trace" $flag
  "${py[@]}" scripts/protect_selected_ease.py "$P" "$D" "$Z" "$C/protect" $flag
  "${py[@]}" scripts/grade_protected_ease.py "$C/protect" "$J" "$C/protect_grade" $flag
  "${py[@]}" scripts/audit_unseen_beams.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$A/full/fit" "$C/full" "$P" "$S" "$D" "$E" "$PAIR" "$REF" "$C/unseen" $flag
  "${py[@]}" scripts/check_unseen_radius.py "$C/unseen" "$C/radius" $flag
done
python -B -m pytest -q -p no:cacheprovider tests/test_select_ease.py tests/test_selected_tables.py
```
