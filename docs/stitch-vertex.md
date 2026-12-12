# What does a vertex need to know about its sewing partners?

## Where the count-matched drawings diverge

We reuse the [count experiment](remaining-counts.md) and apply increasingly specific equivalence tests to each generated pattern and its own reference. All counts below are cumulative. The [full table](../reports/sewn_order_500.csv) intersects every test with the independent geometric correspondence result.

| Arm | Valid | Both counts | Panel multigraph | Sewn order | With flips | Free gaps | All edges |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain | 496 | 225 | 221 | 221 | 213 | 212 | 129 |
| Prefix | 500 | 247 | 242 | 241 | 232 | 230 | 133 |
| Forecast | 500 | 235 | 228 | 227 | 219 | 218 | 132 |
| Shifted | 500 | 156 | 151 | 150 | 146 | 146 | 83 |
| True counts, diagnostic | 500 | 346 | 316 | 313 | 303 | 301 | 183 |

The multigraph includes isolated panels, parallel stitches and self-seams. To compare sewn order, delete all unstitched edges and keep one placeholder on a panel without stitches. Compare the cyclic successor and partner maps up to rotation and panel renaming. First ignore flips, then require them. Reinsert each maximal unstitched run as a single edge for the free-gap test, including runs across the boundary origin. Finally require every original subdivision. A loss at one step describes the first failed test. It does not imply that other aspects agree.

Of the 232 oriented matches in the prefix arm, 138 have complete geometric correspondence. Of the 133 exact matches, 90 have complete correspondence. Even identical connectivity and subdivision allow geometric misalignment. Conversely, four of 142 complete correspondences fail the orientation test. On the 111 unseen designs only 21 match both counts and 12 match orientation. A vertex decoder cannot recover missing stitches.

## From edge relations to vertex coordinates

[PatternGSL, Section 3.2](https://arxiv.org/html/2606.24564v1) represents stitches with explicit references to panel edges. [AutoSew](https://arxiv.org/abs/2602.22052) uses contour geometry to infer sewing connections. Here an image model makes its own connections. We test whether the opposite endpoints of those connections inform the geometry it should draw. [SewFusion, Eq. 7](https://arxiv.org/html/2609.23548v1) exposes a geometry learner to generated topology during training. Our added coordinate heads train on reference action sequences and encounter predicted action sequences at evaluation. This leaves a possible distribution shift.

Freeze the image generator, its prefix head and the [paired operation predictors](pair-readout.md). Every arm receives exactly the same generated actions. We replay the frozen drawing and verify it against the saved prefix drawing before generating any alternatives. Each vertex receives its own 96-dimensional state, two panel-relative coordinates, and two messages, one per incident boundary edge. The input has 156 entries.

* The 11 local entries per edge are the scaled chord vector, unit direction, chord length, four curve probabilities, a stitch indicator and the flip bit. The chord is divided by 120 mm. The shared features include the image and action context.
* In the paired arm, 11 further entries give the partner's first nine geometric entries and the coordinates of the corresponding endpoint. For a flipped stitch the start corresponds to the opposite end. Unstitched edges receive zeros. Chords keep their original panel orientation.
* The measured and program arms also receive five probabilities and two predicted log gather factors from their respective frozen operation predictors. The probabilities cover equality and both directions of ease and gather. We exchange the two directional roles and their factors on the opposite side. No reference declaration is supplied at evaluation.
* Local and paired controls zero the excluded channels. All four heads have the same dimensions and 21,410 trainable parameters. Only the last two consume separately trained operation predictors. Their supervised predictor budgets match. The shared inference driver computes both for all arms to save their outputs for subsequent experiments.

The residual network has hidden widths 96 and 64 with SiLU activations and a zero-initialized output layer. The target is the inverse hyperbolic sine of the centered vertex divided by 120 mm. Optimize smooth L1 with transition 0.1, seed 1212, AdamW at 0.003, cosine decay to 0.0003, weight decay 0.01 and gradient norm limit 1. Use the original batch order over 10,000 training images for 18 epochs, each with 734,308 vertices. Curve parameters, placement, stitch endpoints and flips stay fixed. The output is a new initial drawing. No movement budget or post-generation projection applies to this training step.

## Independent checks

All 500 drawings stay in the denominator. Rejections receive zero correspondence, IoU, F1 and pass credit. Cut failures count valid drawings with at least one T1 failure. We apply two measurements to every valid drawing.

1. Transfer the independent reference declarations to the original prefix drawing. Keep those edge addresses throughout. Count violations above 3 mm, newly passing checks and newly failing checks.
2. Match panels and edges again for each new drawing. Report panel IoU, stitch F1, matched checks, violations and complete correspondence. The clean count requires complete correspondence, no violations and no cut failure. The stable count tests identical per-stitch correspondence, including unmatched entries. Neither is a substitute for downstream T2 and verification.

All paired estimates use 10,000 resamples of designs. They are exploratory. Failed generations can reduce raw violation counts, so the valid count and positive pass credit must accompany them. A change in the set of matched seams can also reduce apparent error. Only the fixed-address pass count compares the same reference operations directly.

## Reproduction

Use the Bash environment and sealed private paths in [the count study](remaining-counts.md#reproduction). The existing paired operation heads are in `$r/fit`. Use a new directory under the home tree for `v`. The pilot trains the new heads on 128 training examples for two epochs and evaluates the first eight outputs of the full frozen prefix model. Run the first eight again with the full head before the remaining designs.

```bash
set -e
v="$dest/vertex"
blind="$dest/decode/full/blind"
for flag in --first ""; do
  "${py[@]}" scripts/audit_sewn_order.py "$PAIR" "$REF" "$d/plain_pred" "$dest/decode/full" "$dest/score/full" "$v/order" $flag
done
train=("${base[@]}" "$r/fit")
for part in pilot full; do
  flags=()
  if [[ "$part" == pilot ]]; then flags=(--small); fi
  "${py[@]}" scripts/train_stitch_vertex.py "${train[@]}" "$v/fit/$part" "${flags[@]}"
  for flag in --first ""; do
    if [[ "$part" == pilot && -z "$flag" ]]; then break; fi
    "${py[@]}" scripts/predict_stitch_vertex.py "${train[@]}" "$d/plain_pred" "$blind" "$v/fit/$part" "$v/pred/$part" $flag
    "${py[@]}" scripts/score_stitch_vertex.py "$PAIR" "$REF" "$blind" "$dest/score/full" "$v/pred/$part" "$v/score/$part" $flag
  done
done
```

The programs keep the generated action paths, operation predictions, vertex coordinates and per-design reference transfers in the private study folders. Only aggregate counts and paired statistics are published.

## First eight full-model drawings

The [implementation check](../reports/stitch_vertex_8.csv) contains 138 original matched operations. The prefix, local, paired, measured and program arms leave 96, 101, 91, 92 and 92 fixed-address violations. Relative to the prefix, the program arm repairs 21 and introduces 17. After rematching it has 88 violations on 135 matched operations. Only four of its eight designs retain the entire prefix correspondence. The two scores therefore answer different questions.

## What changed on the development set?

All five arms generated 500 parseable drawings. The [raw summary](../reports/stitch_vertex_500.csv) separates the two measurements. The first three error columns use the original 8,602 matched declarations. Gains and losses are counted relative to the prefix drawing. The final column uses a fresh assignment.

| Arm | Fixed violations | Repaired | Introduced | Complete | Cut failures | IoU | F1 | Rematched violations / matched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prefix | 6,261 | 0 | 0 | 142 | 93 | 0.6944 | 0.6811 | 6,261 / 8,602 |
| Local | 6,117 | 799 | 655 | 150 | 78 | 0.6991 | 0.6844 | 6,189 / 8,672 |
| Paired | 5,640 | 1,414 | 793 | 153 | 80 | 0.6994 | 0.6905 | 5,772 / 8,748 |
| Measured | 5,568 | 1,460 | 767 | 152 | 88 | 0.6999 | 0.6844 | 5,621 / 8,663 |
| Program | 5,553 | 1,477 | 769 | 154 | 83 | 0.6998 | 0.6896 | 5,653 / 8,735 |

The clearest isolated change is access to the opposite geometry. With [paired resampling](../reports/stitch_vertex_paired_500.csv), the paired decoder reduces fixed-address violations by 0.954 per design relative to local geometry (95% interval 0.780 to 1.132). The corresponding differences in IoU, F1 and complete correspondence have intervals containing zero.

Relative to the prefix, program conditioning gains 15 complete drawings and loses three, a gain of 2.4 percentage points (0.8 to 4.2). Its IoU rises by 0.0054 and F1 by 0.0084. Relative to the paired decoder, it removes 0.174 additional fixed-address violations per design (0.002 to 0.350). This small exploratory effect depends on the comparison. Relative to measured supervision the reduction is only 0.030 (−0.118 to 0.180). After independent rematching the program arm has 32 more violations and 72 more matched references than measured supervision. We cannot attribute a reliable advantage to the source of operation labels.

Among the 111 unseen designs, the prefix has four complete drawings and each new decoder has five. All five arms have zero clean drawings across the entire development cohort. The next comparison must test whether improvements survive explicit projection and rematching.

## Crossed projection protocol

We keep prefix, paired, measured and program drawings. Each goes through the [same bounded projection](pair-readout.md) under equality for all stitches, measured predictions or program predictions. The predictions use the same frozen states and addresses across all four drawings. For this comparison only directed gathers retain their predicted factors. Both learned policies request equality for ordinary and ease operations. Independent scoring uses the original reference operation and direction, including the ease range. The per-curve L1 displacement limit is 10 mm relative to the particular initial drawing. A vertex prediction is part of the generator, so this limit does not constrain differences between initial drawings.

Read the two error columns together. The drawing-specific count (`over`) uses the addresses matched before projecting that drawing. The shared count (`shared_over`) always uses the original prefix mapping. The latter gives all valid arms the same 8,602 checks, including when the new drawing changes geometric correspondence. A comparison of `over` within one drawing isolates projection policy. Its denominator can change across drawings. The shared count is a diagnostic because a moved boundary can have a different preferred correspondence.

An output must have complete initial correspondence, pass every matched reference relation and have a clean cut to qualify for verification. We check the qualifying outputs for T2 and independently rematch them. All matched declarations must still pass at the same reference addresses. This first pass gives the verified count over all 500 inputs. The second pass computes post-projection IoU, F1 and T2 for the rest and checks every previously computed verification result. Identical solution records within a drawing reuse their checks. One design remains one observation, regardless of how many projections coincide.

Run from the same shell after generating and scoring the raw drawings. The optional `--follow` switch on the first grading pass checks each closed record as the solver proceeds and requires a match to the final digest list before publishing a table.

```bash
proj=("$PAIR" "$REF" "$v/pred/full" "$v/score/full" "$v/solve" "$v/grade")
for flag in --first ""; do
  "${py[@]}" scripts/solve_stitch_vertex.py "$v/pred/full" "$v/solve" $flag
  "${py[@]}" scripts/grade_stitch_vertex.py "${proj[@]}" $flag
  "${py[@]}" scripts/grade_stitch_vertex.py "${proj[@]}" $flag --full
done
```

The [first eight full rematches](../reports/stitch_vertex_projected_8.csv) check the distinction between eligible and verified designs. With the program drawing and program projection one eligible design passes initial checks and T2, but none verifies after rematching. With measured geometry, one design verifies under each policy and none of these verified cases has an exact graph. This subset tests the pipeline only.

## Verified outcomes on all 500 designs

All 6,000 solver calls returned a result. A retained initial drawing also counts as a successful return. The [verification table](../reports/stitch_vertex_gate_500.csv) counts a design only after the independent checks above. Each cell gives verified designs followed by how many of them also have the exact reference topology.

| Drawing | Equality | Measured rules | Program rules |
|---|---:|---:|---:|
| Prefix | 44 / 25 | 55 / 36 | 58 / 39 |
| Paired | 55 / 32 | 68 / 44 | 75 / 51 |
| Measured | 56 / 30 | 69 / 43 | 74 / 48 |
| Program | 54 / 30 | 65 / 41 | 72 / 48 |

Two interventions matter. First, holding program projection fixed, moving from prefix to paired geometry gains 18 verified designs and loses one. Second, holding paired geometry fixed, moving from equality to program projection gains 20 and loses none. The [design-paired differences](../reports/stitch_vertex_gate_paired_500.csv) are +3.4 percentage points (95% interval +1.8 to +5.2) and +4.0 (+2.4 to +5.8), respectively. Within the paired drawing, the initial 8,748 matched checks give 1,912 violations under equality and 1,718 under program projection. These are development estimates after comparisons across multiple arms.

The smaller source comparison is uncertain. On the same paired drawings, program projection gains nine verified designs over measured projection and loses two (two-sided sign p = 0.0654). Comparing fully program-conditioned drawing and projection with fully measured drawing and projection yields ten gains and seven losses. Using the program outputs inside the vertex head as well as in the solver does not improve the verified total over using paired geometry with program projection.

Of the 111 unseen designs, prefix geometry yields zero verified designs under every policy. Paired, measured and program geometry yield one, two and one respectively under every policy. None of these verified designs has exact topology. The overall increase therefore cannot establish improved verification on new structures.

## How many reference structures account for the gains?

The [grouped sensitivity check](../reports/stitch_vertex_topology_500.csv) uses the 325 exact reference topologies on the 500 designs and repeats the calculation after merging adjacent free edges, leaving 267 groups. For each paired comparison, sum the verification differences within each group and then randomize the sign of each group sum. The two-sided probability is exact under this symmetry assumption. The groupings and contrasts are exploratory.

* With paired geometry fixed, the 20 gains from program projection over equality occur in only four exact topologies. Nine come from one topology. Both groupings give p = 0.125. Nineteen of the 20 also have exact structure, yet these gains still come from only four groups.
* With program projection fixed, replacing prefix geometry with paired geometry produces positive net gains in 12 exact groups and a net loss in one. Removing the largest positive group leaves a gain of 14 designs. The two-sided probabilities are 0.00220 for exact groups and 0.00391 for merged groups. Requiring exact verified graphs as well gives 13 gains and one loss across designs, with grouped probabilities 0.0195 and 0.0313.
* Comparing program geometry and rules with measured geometry and rules gives four positive and three negative exact groups. Removing the largest positive group reduces the net difference to zero.

These results support testing paired geometry further. The distinct claim that program-derived relations improve verification across diverse structures remains open. A geometry comparison against the prefix also includes the extra coordinate head. The local control isolates the partner inputs in the raw study only. A matched local-versus-paired projection is needed to attribute the downstream gain to those inputs.

```bash
for part in first all; do
  flag=""
  if [[ "$part" == first ]]; then flag=--first; fi
  "${py[@]}" scripts/audit_vertex_topology.py "$PAIR" "$REF" "$v/score/full" "$v/grade/gate" "$v/topology/$part" $flag
done
```

## Same-width vertex control after projection

We added this comparison after seeing the four-arm study. The [local drawing](../reports/stitch_vertex_local_500.csv) was frozen in the initial vertex experiment. We keep the original three projection policies, their saved predictions and the 10 mm limit. Within each policy only the extra partner features in the vertex head change. Both heads use the same architecture, training images, labels, seed and training order. The frozen action representation can already encode pairing context in either arm.

| Policy | Verified local | Verified paired | Newly verified | Lost | Exact and verified, local → paired | Shared violations, local → paired |
|---|---:|---:|---:|---:|---:|---:|
| Equality | 41 | 55 | 14 | 0 | 25 → 32 | 2,223 → 1,852 |
| Measured | 53 | 68 | 15 | 0 | 37 → 44 | 2,010 → 1,704 |
| Program | 56 | 75 | 19 | 0 | 40 → 51 | 2,011 → 1,666 |

Under program projection the [paired increase](../reports/stitch_vertex_local_paired_500.csv) is 3.8 percentage points (95% design bootstrap interval 2.2 to 5.6). The [topology sensitivity analysis](../reports/stitch_vertex_local_topology_500.csv) finds gains in 15 exact groups or 12 groups after collapsing free runs. Removing the largest group leaves 16 additional verified designs in either grouping. The exact-topology requirement reduces the gain to 11 designs across eight exact groups. Under equality alone the 14 gains span 12 exact groups. These exploratory results isolate an effect of supplying the partner geometry under three policies. They do not identify a unique benefit of program supervision.

Tradeoffs remain. Under program projection, drawings with a cut failure rise from 71 to 77 (19 new failures and 13 recoveries). Among unseen designs, verification rises only from zero to one. Although common-address violations there fall from 628 to 523, complete correspondence remains five for each initial drawing arm. Neither produces a verified exact graph on this subset.

```bash
local_args=("$v/pred/full" "$v/local")
scores=("$PAIR" "$REF" "$v/score/full" "$v/grade/gate")
for flag in --first ""; do
  "${py[@]}" scripts/compare_local_vertex.py "${local_args[@]}" $flag
  "${py[@]}" scripts/compare_local_vertex.py "${local_args[@]}" $flag --score "${scores[@]}"
  rematch=("$PAIR" "$REF" "$v/pred/full" "$v/score/full" "$v/local" "$v/local_rematch")
  "${py[@]}" scripts/rematch_local_vertex.py "${rematch[@]}" $flag
  "${py[@]}" scripts/rematch_local_vertex.py "${rematch[@]}" $flag --partner "$v/grade/full"
done
```

## Fidelity after every projection

The [four-arm rematch](../reports/stitch_vertex_projected_500.csv) and [local control](../reports/stitch_vertex_fidelity_500.csv) cover all 7,500 drawing and policy combinations. All verification flags agree with the earlier pass. T2 here follows the development checker. It can credit designs with incomplete correspondence. The stricter column additionally requires complete initial correspondence. Verification also requires independent coverage, cut checks and stable rematching.

| Geometry and policy | T2 | T2 with complete initial match | Verified | Complete after rematch | IoU | F1 | Chamfer, mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local, program | 93 | 58 | 56 | 151 | 0.6980 | 0.6883 | 19.264 |
| Paired, equality | 101 | 57 | 55 | 154 | 0.6956 | 0.6877 | 19.310 |
| Paired, measured | 112 | 70 | 68 | 153 | 0.6980 | 0.6882 | 19.196 |
| Paired, program | 120 | 78 | 75 | 154 | 0.6975 | 0.6891 | 19.221 |

With program projection fixed, [paired minus local geometry](../reports/stitch_vertex_fidelity_paired_500.csv) increases T2 by 5.4 percentage points (95% design bootstrap interval 3.4 to 7.6). The stricter increase is 4.0 points (2.2 to 6.0). Differences in IoU (−0.00048, interval −0.00131 to +0.00037), F1 (+0.00075, −0.00732 to +0.00865) and Chamfer (−0.044 mm, −0.155 to +0.056) are small on average. These intervals do not establish equivalence. With the paired drawing held fixed, [program versus equality projection](../reports/stitch_vertex_projected_paired_500.csv) increases T2 by 3.8 points and IoU by 0.00187. Compared with measured projection, the T2 difference is +1.6 points and the IoU difference is −0.00052.

For paired geometry with program projection, 484 originally matched stitches become unmatched and 290 change reference partners. They are counted over the entire cohort, including designs that never verified. On unseen designs only five pass T2 and one verifies. The priority is now to address structural coverage and cut failures while retaining the same-width and measured controls. All numbers are on the development split. No official 2,000-input comparison is reported here.

[Cut fallback results](cut-panels.md) show how many failed panels can be replaced while retaining passing predicted seams and a common displacement bound.

The [sewn-order generation study](port-stream.md) tests whether removing unstitched actions during causal generation improves structural coverage.
