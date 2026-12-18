# Selecting a second drawing under executable constraints

**A smaller solver correction helped choose between drawings that both satisfied their own instructions.** Among 500 development inputs, this rule verified 87 designs using emitted instructions on the Program candidate and 86 using a training lookup on both. The extra drawing and the decision rule account for most of the observed gain over a single generation.

![Two-proposal verification and sources of supervision](../paper/redraft.svg)

## Which successes can a second drawing recover?

The [paired study](paired8-results.md) produced one free drawing per adapter from the same image and prompt. G is the Geometry adapter with the Procedure lookup, E the Program adapter executing its emitted instructions and P the same Program drawing with Procedure. The lookup uses the address of each generated stitch and votes from training declarations. The two generators have different training targets. All candidates keep their own generated contours, pairs and original 10 mm vertex L1 projection budget. No method sees a target drawing at selection time.

In the [first comparison](paired-redraft.md), a candidate is accepted if generation and projection succeeded, the structural and cutting checks pass without failure and all its nonempty predicted operations hold within 3 mm. Keep Geometry unless Program alone is accepted or Geometry is unusable and Program is usable. Failure to pass the self-check does not remove a design from the denominator. The outputs face independent correspondence, directed seam and cutting checks. Joint additionally requires recovery and satisfaction of every instruction.

| Candidates and decision | Program draws used | T2 | Complete | Verified | Joint | Cut failures |
|---|---:|---:|---:|---:|---:|---:|
| G alone | 0 | 109 | 141 | 76 | 63 | 28 |
| E alone | 500 | 108 | 126 | 76 | 64 | 38 |
| G then P on unusable G | 16 | 109 | 142 | 76 | 63 | 30 |
| G and P, Geometry priority | 39 | 118 | 146 | 81 | 68 | 27 |
| G and E, Geometry priority | 41 | 119 | 146 | 81 | 68 | 27 |
| G and P, Program priority | 445 | 118 | 135 | 79 | 63 | 29 |
| G and E, Program priority | 445 | 122 | 134 | 82 | 69 | 37 |

The first column of counts includes selections that failed. Both two-drawing policies had ten generation rejections remaining. Relative to G, accepting an alternative recovered five verified designs without losing any. Simply covering unusable inputs added none. Lookup and Native (G and E) passed Verification and Joint on identical designs under Geometry priority. The same held after crossing their execution rules and retaining the other decision. [Scores](../reports/redraft_scores.csv), [paired changes](../reports/redraft_pairs.csv) and [decision](../reports/redraft_gate.csv) include the fixed switches.

G and E shared 61 successes and each verified 15 additional designs. For the 15 E-only successes, G had seven incomplete matches, six T2 failures despite full matches and two other verification failures. Native recovered three of the seven and two of the six. All ten misses passed both candidate self-checks. For the 15 G-only successes, nine E drawings also passed their own checks. The [overlap table](../reports/redraft_overlap.csv) reports each side separately. The [union](../reports/redraft_upper.csv) is a reference-assisted upper bound for each endpoint. It is not a deployable selector.

## Resolving double acceptance

The [second comparison](redraft-ties.md) uses only the recorded peak L1 correction in micrometres when both candidates pass their own checks. Smaller wins and Geometry wins exact ties after rounding. This follow-up was motivated by the observed errors above. All results are exploratory.

Among the 19 doubly accepted inputs where only one candidate verified, E moved less on eight, winning seven and losing one. On the other eleven, movement tied and G won eight. Four of E's seven gains and the single loss had identical signed contour topology between predictions. Size of correction carries information even when this discrete key does not distinguish the candidates.

On all 500 inputs, preferring smaller corrections gained seven verified designs and lost one against Geometry priority (+1.2 percentage points, 95% design interval +0.2 to +2.4). The reverse ordering retained 81. Versus G alone, the smaller-correction policy gained 12 and lost one. Versus E it gained 14 and lost three. Versus the matched lookup, it gained two and lost one (+0.2 points, design interval −0.4 to +0.8, topology-group interval −0.43 to +0.87). The [adoption rule](../reports/tie_gate.csv) failed. Intervals use 10,000 paired resamples of designs or 325 reference contour groups, seed 1212. [Scores](../reports/tie_scores.csv), [contrasts](../reports/tie_pairs.csv) and [tie outcomes](../reports/tie_trace.csv) retain the alternative ordering.

For a deterministic selector whose only inputs are each candidate's usability and acceptance, partition the designs by those flags. Each cell must receive a common decision, so its best verified count is the larger of the two counts. Summing gives 82. Splitting doubly accepted cells by the sign of the motion difference raises this bound to 87. The actual smaller-motion rule attains this [finite bound](../reports/tie_bound.csv) on the observed set. The unrestricted union is 91. For Joint the three bounds are 69, 70 and 74. This argument places no bound on a rule that reads continuous motion values, image features or local geometry.

## Changing only the source of rule supervision

The [third comparison](redraft-supervision.md) held the candidate pool and selection algorithm fixed. Measured and Procedure use [the same address table construction](../scripts/fit_stitch_address_table.py), 10,000 training geometries, voting rule and fallback. Measured derives its labels from curve lengths. Procedure uses the declarations made during drafting. The Program generator already had access to supervision from declarations during training in every arm. This study tests which downstream rule messages to execute on these drawings.

| Downstream rule | Complete | T2 | Strict | Verified | Joint | Repairs / harms | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Equal length | 145 | 115 | 72 | 70 | 34 | 403 / 158 | 50 | .6988 | .6454 |
| Measured | 148 | 102 | 78 | 73 | 51 | 163 / 61 | 29 | .7017 | .6452 |
| Procedure | 149 | 123 | 90 | 86 | 68 | 285 / 64 | 27 | .7021 | .6474 |
| Native | 149 | 126 | 91 | 87 | 69 | 284 / 62 | 27 | .7032 | .6508 |

Procedure gained 13 verified and 17 joint successes over Measured, with no losses on either endpoint. The differences are +2.6 percentage points (design interval +1.4 to +4.0, cluster +0.69 to +5.15) and +3.4 points (+1.8 to +5.0, cluster +1.18 to +6.22). Two fewer drawings failed cutting. Three newly failed and five recovered. Mean IoU and F1 rose by .000364 and .002197. Both intervals include zero. The [registered comparison](../reports/rule_source_gate.csv) passed its criteria. Relative to equality, Procedure gained 21 and lost five verified drawings, with a cluster interval spanning zero. Repairs and harms count initially matched seams. The selected drawings and the sets of matched seams can differ across arms.

### Holding the chosen drawing and pairs fixed

| Drawing selection | Execute Measured | Execute Procedure | Execute Native |
|---|---:|---:|---:|
| Measured | 73 / 51 | 85 / 68 | — |
| Procedure | 74 / 51 | 86 / 68 | 88 / 69 |
| Native | — | 86 / 68 | 87 / 69 |

Cells give Verified / Joint on 500 inputs. Each row holds the pre-solve coordinates and stitch pairs fixed while changing the rule source and rerunning or retrieving the corresponding projection. Crosses are explanatory and can require extra work. For example, choosing by Procedure then returning Native yields 88 verifications. This is a secondary comparison with two gains and zero losses against Procedure. Its lower confidence bounds are zero. We keep the primary Native result at 87.

Under either fixed choice, Procedure gained the **same twelve** verified designs and lost none (+2.4 points, cluster interval +0.58 to +4.91). These cases cover six signed contour groups. Eleven failed T2 with Measured and eleven newly recovered every reference instruction. The thirteenth verification gain arose only when the choice changed. All 17 joint gains also occurred under both fixed choices. The counts come from [per-design intersections](../reports/rule_source_overlap.csv), which distinguish identical outcomes from equal totals.

For a single drawing per image, Procedure versus Measured raised verification from 66 to 76 on Geometry alone (12 gains, two losses) and from 62 to 73 on Program alone (11 gains, no losses). Joint rose from 47 to 63 and 44 to 58. These repeated measurements use the same designs. [All comparisons](../reports/rule_source_pairs.csv) and [all scores](../reports/rule_source_scores.csv) include the two single-drawing runs.

### Support of the effect

We partitioned the reference designs after grading according to whether any declared gather ratio differed from 1.1 by more than 1e−6.

| Reference gathers | Designs | Verified Measured / Procedure | Joint Measured / Procedure |
|---|---:|---:|---:|
| None | 162 | 56 / 67 | 40 / 54 |
| Only 1.1 | 35 | 16 / 18 | 11 / 14 |
| At least one other ratio | 303 | 1 / 1 | 0 / 0 |

[All verification gains](../reports/rule_source_groups.csv) fall in the first two groups. The largest single contour group contributed four of the 13. On 111 previously unseen signed contours and 42 novel multigraphs, neither Measured, Procedure nor Native ever completely matched. These groups can overlap. The gain supports learning from program annotations on familiar designs. It leaves open how to recover a specific gather amount, how to draw a missing panel and how to outperform Procedure using a model's own instructions.

The [earlier reference intervention](../reports/paired8_failures.csv) gives a useful limit on this branch. Within the 303, Geometry and Program had 47 and 37 complete drawings. Executing all reference declarations on the fixed assignments with the archived solver verified just 15 and 11 respectively. Even choosing the successful reference intervention per image can therefore verify at most 26 of the 303, before accounting for overlap. This is a union bound for two specific solved outputs. An alternative solver or different predicted requests could do better. A next experiment should test whether the failures with correct requests reflect inadequate generated lengths or the solver's limited ability to change them.

## Replay

Use [the common setup](typed-links-results.md#replay) for `star`, `refs`, `py`, the numerical thread limits and `twice`. Use [the 8B replay paths](paired-contour-results.md#replay) for `draw`, `lookup` and `val` and the [cross-generator archive](cross-generator-results.md#replay) for the two novelty labels. From the research checkout use fresh destinations for the first block only. The scripts bind to the development manifests and reject changed inputs. They reuse generated outputs, solver coordinates and independent score records. No project dataset or per-design results are distributed.

```bash
export CUDA_VISIBLE_DEVICES=""
twice scripts/select_paired_redraft.py "$val" "$draw" "$star/redraft_select"
twice scripts/grade_paired_redraft.py "$val" "$refs" "$draw" "$lookup" "$star"
twice scripts/break_redraft_ties.py "$star"
twice scripts/grade_redraft_ties.py "$val" "$star"
twice scripts/select_redraft_controls.py "$val" "$draw" "$star"
twice scripts/grade_redraft_controls.py "$lookup" "$star"
twice scripts/trace_redraft_gains.py "$val" "$refs" "$draw" "$lookup" "$star"
```

To verify all four sets of summaries from existing private archives, use the following commands. The [log](../reports/daily/2026-12-18.md) gives pilot and full archive hashes.

```bash
nice -n19 "$py" -B scripts/grade_paired_redraft.py "$val" "$refs" "$draw" "$lookup" "$star" --published
nice -n19 "$py" -B scripts/grade_redraft_ties.py "$val" "$star" --published
nice -n19 "$py" -B scripts/grade_redraft_controls.py "$lookup" "$star" --published
nice -n19 "$py" -B scripts/trace_redraft_gains.py "$val" "$refs" "$draw" "$lookup" "$star" --published
"$py" -B scripts/plot_redraft.py
```
