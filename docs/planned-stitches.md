# Predicting stitches with a visible panel plan

On 388 development images, learned instructions improved [whole-garment verification](#independent-outcomes-on-predicted-plans) over equalizing all seams, but a [training lookup](#stronger-blind-controls) verified more garments. Neither decoder recovered any of the [34 unfamiliar panel graphs](#can-the-model-generate-an-unfamiliar-panel-graph) with the original serial planner. An exploratory [aligned slot model](#can-optional-slots-prevent-shifts-in-panel-order) recovered two with program actions and global assignment, neither with exact topology. These comparisons use the development split throughout.

We ask whether an image decoder can use a predicted plan for the remaining panels when it decides which edges to pair. The [prior count experiment](panel-counts.md) applied a hard decoding mask to an existing generator. We train two new decoders with the plan in their input and compare them under the same mask. Only the two new arms match in architecture, optimizer, initialization and batch order. A historical comparison therefore measures the combined change in model and training.

## Information available to each model

We reuse projected image features and the archived image-only plan predictor. Each panel has a triple of opening, closing and unsewn edge counts. During training the plan comes from training actions. At evaluation it comes from the image. No reference panel names, counts, seam pairs, geometry or declarations are input to the blind methods. We use development ranks 113–500 and keep the 2,000 test designs untouched. The 76 unseen cases use the support flag in [the role study](role-amount.md). It tests absence of the full cyclic topology with stitch flip ignored, including all free edges. An unseen design can have a familiar panel graph. This flag cannot establish novelty outside a component library.

At each step a 96-unit LSTM receives the image embedding, previous action, prefix state and 13 count features. These describe the current and next triple, the sum over later panels, the number of later panels and the remaining triple on the current panel. Every count has a log(1+x) value and a zero indicator. Both decoders predict edge actions, including stitch pointers. The program arm additionally predicts one of equality, ease on either side or gathering on either side, and the corresponding log amount from paired hidden states. It adds 0.4 times classification cross entropy and smooth L1 regression (beta 0.05, masked at equality, averaged over all stitches) to the action loss. We use seed 1212, AdamW and a cosine schedule from 0.003 to 0.0003. After a 128-design pilot, each arm trained for 18 epochs on 10,000 images with 843,748 actions and 301,662 seams per epoch.

## Structure on the original greedy plan

| Decoder | Panel graph | Oriented sewing order | Collapsed free runs | Full cyclic topology |
| --- | ---: | ---: | ---: | ---: |
| Historical mask | 189 | 175 | 169 | 117 |
| Geometry | 212 | 203 | 202 | 125 |
| Program | 210 | 201 | 199 | 125 |

All counts use 388 designs. Panel graph includes loops and multiplicities on sewn panels. Including isolated panels gives identical totals here. Oriented order keeps seam partners, cyclic order and flip while dropping free edges. Collapsing replaces each consecutive run of free edges by one edge. Full topology also checks the number of edges in each run. None of these tests evaluates coordinates.

Geometry gained 25 panel graphs and lost two against the historical mask (+5.93 percentage points, paired bootstrap 95% interval +3.35 to +8.51). Program gained one and lost three against geometry (−0.52 points, −1.55 to +0.52). Both trained models recovered 125 full topologies, with four wins each on different images. We see no clear graph advantage from auxiliary supervision.

## What blocks the unseen cases?

On the 76 unseen designs the geometry decoder recovered 12 panel graphs with greedy plans. Five also occurred somewhere in the [earlier four searches](contour-domains.md), seven were new to this comparison and one prior hit was lost. The program decoder recovered 11. All 12 geometry hits preserved the collapsed cyclic structure. Nine had too few free edges, two too many and one matched exactly. For all 388 designs, 202 geometry predictions matched the collapsed structure. Of these, 126 matched the total number of edges and 125 matched the multiset of panel sizes. All 125 also matched full topology. This motivates checking shape and stitch correspondence before treating unequal subdivisions as a design failure.

Width-eight plan search uses the highest mean log probability including the stop token. One design yielded no completed plan and stays in the denominator. On unseen graphs, geometry and program each selected six hits, while each candidate pool contained 16. Only one full topology was present per pool. The beam need not contain the greedy path. Each “any” entry is a separate reference-assisted maximum over candidates. Extra and missing panels use separate minima, with zero on an empty pool and a separate validity count. Candidate coverage cannot be deployed as selection performance.

[Structure totals](../reports/planned_stitch_structure.csv) · [Paired differences](../reports/planned_stitch_structure_pairs.csv) · [Subdivision and overlap](../reports/planned_stitch_subdivision.csv)

## Locked geometric evaluation

We draw the greedy actions of each trained arm with the same frozen Plain model and free vector closure head. Rule channels are disabled for this drawing. The two arms share a drawing exactly when their action streams agree. We record raw output, all-equal projection, an inference from measured raw lengths and projection with predicted instructions. The program model also reads the geometry arm's history to isolate changing the rule at fixed geometry. Its own replay must agree with its original causal predictions. The measured control encodes the current mismatch and may leave errors untouched. We additionally transfer reference instructions to matched edges and use equality elsewhere as a privileged diagnostic. Each projection uses the same 10 mm motion budget.

The primary development comparison is program with predicted rules against geometry with equality. We also compare both with equality and exchange rules within each drawing. The evaluator records independent rematching, overlap, pairing F1, failure counts, seam errors fixed and introduced, T2 and a stricter verification requiring stable correspondence. A joint pass also needs correct rule recovery within 3 mm and execution of the emitted instructions. A solver satisfying its own instructions alone does not establish correct recovery.

## Reproduction

On the research server use the [count archive](panel-counts.md) for `D`, `Q`, `PAIR` and `REF`, the [vector run](panel-vectors.md#reproduction) for the five-entry `args`, `Rcv` and `H`, the [role run](role-amount.md#replay) for `Z`, and the [previous beams](contour-domains.md) for `C/beams`. Set `PY` to the environment Python. Keep every output under a fresh home directory. Only aggregate tables are published.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
N="$HOME/sim_outputs/planned_stitches"
base=("${args[@]:0:4}")
b=("${base[@]}" "$Q/full/counts" "$Q/full/decode/blind")
run_plan() { nice -n 19 "$PY" -B "scripts/$1.py" "${@:2}"; }
for mode in --first ""; do
    run_plan train_planned_stitches "${base[@]}" "$N/fit" $mode
    run_plan beam_panel_plans "${b[@]}" "$D/full" "$D/out" "$N/plans" $mode
done
for stage in small full; do
    opts=()
    flags=(--first "")
    if [[ $stage == small ]]; then opts=(--small); flags=(--first); fi
    for mode in "${flags[@]}"; do
        run_plan decode_planned_stitches "${b[@]}" "$N/fit" "$N/plans" "$N/$stage" "${opts[@]}" $mode
        run_plan grade_planned_stitches "$PAIR" "$REF" "$Z/graded" "$N/plans" "$N/$stage" "$N/$stage/structure" $mode
        run_plan draw_planned_stitches "${args[@]}" "$Rcv/full/fit" "$H/full" "$N/fit" "$N/$stage" "$N/$stage/drawn" $mode
        run_plan evaluate_planned_stitches "$PAIR" "$REF" "$N/$stage" "$N/$stage/structure" "$N/$stage/drawn" "$N/$stage/verified" $mode
    done
done
for mode in --first ""; do
    run_plan diagnose_planned_contours "$PAIR" "$REF" "$C/beams" "$N/full" "$N/full/structure" "$N/full/subdivision" $mode
done
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{planned_stitches,decode_planned_stitches,planned_stitch_tables}.py
```

## Can the model generate an unfamiliar panel graph?

The [training inventory](../scripts/partition_planned_support.py) groups structures without stitch flip. It contains 1,814 distinct panel multigraphs with multiplicity, self-seams and isolated panels. Preserving cyclic order at sewn edges gives 1,926 structures. Marking gaps between adjacent sewn edges gives 1,986. Including each subdivision of each gap gives 3,267. We assign each target to the first level absent from training. This is an exploratory breakdown of the original split.

| First unseen level | Designs | Both counts correct | Geometry incidence | Program incidence | Geometry full topology |
| --- | ---: | ---: | ---: | ---: | ---: |
| Panel graph | 34 | 0 | 0 | 0 | 0 |
| Sewing order | 4 | 2 | 2 | 2 | 0 |
| Free-edge positions | 1 | 0 | 0 | 0 | 0 |
| Free-edge subdivision | 37 | 15 | 10 | 9 | 1 |

In the [blind results](../reports/planned_stitch_support.csv), both counts means the panel and stitch totals agree on the same design. For the 34 novel panel graphs, the greedy plan got eight panel counts and one stitch count right, with no overlap. Even selecting any width-eight candidate using a reference gave only three simultaneous count matches. A single design offered a correct degree multiset and both trained decoders could match its incidence, but neither recovered its sewing order. Better matching on the unmodified greedy plan cannot change the zero for this group.

### What if the plan were supplied?

We [substituted the reference counts](../scripts/reveal_panel_budgets.py) in target panel order after freezing predictions. The input gives each panel's numbers of openings, closures and free edges. It supplies no partner indices or instructions, but is highly informative. For a negative control we used the preceding image in ranks 113–500, wrapping at the first rank. The plan and weights remain identical. The blinded and privileged arms must regenerate identical actions whenever their plans coincide.

| Reference quota intervention | Graph on all 388 | Full topology on all 388 | Graph on 34 new graphs | Full topology on 34 |
| --- | ---: | ---: | ---: | ---: |
| Geometry, correct image | 325 | 296 | 11 | 8 |
| Geometry, shifted image | 129 | 64 | 2 | 1 |
| Program, correct image | 304 | 274 | 9 | 6 |
| Program, shifted image | 118 | 40 | 2 | 1 |

For new graphs, geometry with the correct image gained ten incidence matches and lost one against shifted images at the same supplied quotas. Program gained seven and lost none. [Counts](../reports/planned_budget_reveal.csv) and [paired changes](../reports/planned_budget_reveal_pairs.csv) show that images contribute information even with identical quotas. The supplied plans also expose a residual assignment problem. The results measure sensitivity to privileged structure and cannot be used as image-only scores.

### Replacing the pointers

We [erased the original pointers and opening attributes](../scripts/reassign_planned_edges.py) and retained opening, closing and free-edge positions. The [frozen global assignment](joint-assignment.md) encodes the entire position sequence in both directions and solves for partners jointly. We completed the blind archive before scoring reference-quota histories. The [comparison](../reports/planned_edge_reassignment.csv) reports both assignment heads and their paired changes from the respective causal streams.

| Position source | Geometry incidence | Program incidence | Geometry incidence on new graphs | Program incidence on new graphs |
| --- | ---: | ---: | ---: | ---: |
| Predicted plan, causal | 212 | 210 | 0 | 0 |
| Predicted plan, global joint | 216 | 216 | 0 | 0 |
| Reference plan, causal | 325 | 304 | 11 | 9 |
| Reference plan, global joint | 363 | 352 | 22 | 21 |

With supplied quotas, global matching gained eleven and twelve new panel graphs for the two decoders, respectively, without losing any. Under predicted quotas it still could not reach a single novel panel graph. This distinction matters for the next test. We need to change the predicted plan upstream and retain a comparison with both assignment methods. No reference-guided stream contributes to the blind projection results.

### Reproduce the support and assignment checks

Use the preceding reproduction variables, plus `J/full/net` from the [assignment run](joint-assignment.md).

```bash
for mode in --first ""; do
    run_plan partition_planned_support "${args[1]}" "$PAIR" "$REF" "$N/full/structure" "$N/support" $mode
done
for mode in --first ""; do
    run_plan reveal_panel_budgets "${base[@]}" "$N/fit" "$PAIR" "$REF" "$N/full" "$N/full/structure" "$N/support" "$N/reveal" $mode
done
for mode in --first ""; do
    run_plan reassign_planned_edges blind "${base[@]}" "$J/full/net" "$N/full" "$N/reassign" $mode
done
for mode in --first ""; do
    run_plan reassign_planned_edges grade "${base[@]}" "$J/full/net" "$PAIR" "$REF" "$N/reassign" "$N/reveal" "$N/reassigned_scores" $mode
done
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{partition_planned_support,planned_support_tables}.py
```

## Predicting all panel quotas in parallel

The serial model chooses triples in sequence. We tested whether predicting all triples together would avoid propagation of early errors. A [new predictor](../scripts/train_parallel_quotas.py) predicts the number of panels from the same frozen image descriptor. A bidirectional LSTM uses the projected image and indices measured from both ends of the panel sequence. It sees the true panel count at training and the predicted count at inference. It never sees previous quota predictions. We minimize count cross entropy plus three times mean field cross entropy, following the original 18 epochs and batch order. This compares two trained planners with different architectures and objectives.

For each panel and each difference between opening and closing counts, we [retain the highest scoring triple](../scripts/balance_panel_quotas.py) with at least three edges. A dynamic program maximizes summed log probabilities over the number of live seams. Each transition adds the retained difference, states range from zero to 128, and the path starts and ends at zero. We reject empty sewing or more than 320 actions after this optimization. The algorithm is exact before those final filters. Exhaustive enumeration on small two-panel cases verifies this claim. All solutions are decoded with the original frozen action models. The global reassignment is unchanged.

| Plan | Valid | Correct panel count on valid plans | Both counts | Degree multiset | Geometry then joint incidence | Geometry then joint full topology |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Serial | 388 | 279 | 224 | 216 | 216 | 127 |
| Independent field maxima | 245 | 220 | 196 | 191 | 187 | 104 |
| Parallel, balanced | 388 | 303 | 227 | 218 | 206 | 112 |
| Balanced with serial panel count | 388 | 279 | 222 | 213 | 206 | 113 |

[All 388 images and their paired changes](../reports/parallel_quota_coverage.csv) include 143 invalid independent plans. Balancing fixed validity and improved panel counts over serial, but the resulting geometry-plus-joint model lost 24 incidence matches and gained only 14. On the 34 new panel graphs, balanced plans got 13 panel counts, three stitch counts, one simultaneous count match and zero degree multisets correct. We stopped before drawing these alternatives. Any assignment preserving per-panel degrees must fail the graph test on every one of these 34 selected plans.

```bash
for mode in --first ""; do
    run_plan train_parallel_quotas "${base[@]}" "$N/parallel" $mode
done
params=("${base[@]}" "$N/parallel" "$N/fit" "$J/full/net" "$N/full")
run_plan decode_parallel_quotas "${params[@]}" "$N/parallel_pilot" --small --first
for mode in --first ""; do
    run_plan decode_parallel_quotas "${params[@]}" "$N/parallel_draw" $mode
    run_plan grade_parallel_quotas "$PAIR" "$REF" "$N/parallel_draw" "$N/reassigned_scores" "$N/parallel_grade" $mode
done
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{parallel_quotas,balance_panel_quotas,planned_support_tables}.py
```

## Independent outcomes on predicted plans

![Paired changes in T2, complete T2, verification and instruction execution](../paper/planned_stitches.svg)

All 388 inputs yielded drawings and graded projections on both arms. We recorded zero generation, relation or solver rejections on these plans. This does not imply a valid cut or a complete match. The raw geometry and program drawings already had 81 and 84 cut failures. The [per-policy table](../reports/planned_stitch_outcomes.csv) counts any diagram with such a failure once.

| Actions | Projection | T2 | T2 with complete match | Verified | Full rule | Joint | IoU | Stitch F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Geometry | Raw | 0 | 0 | 0 | — | — | .7205 | .6995 |
| Geometry | Measured | 0 | 0 | 0 | 0 | 0 | .7205 | .6995 |
| Geometry | Equality | 68 | 51 | 50 | 27 | 24 | .7160 | .6977 |
| Geometry | Predicted | 76 | 62 | 58 | 62 | 51 | .7177 | .7005 |
| Geometry | Reference | 99 | 79 | 78 | 142 | 78 | .7180 | .7002 |
| Program | Raw | 0 | 0 | 0 | — | — | .7190 | .6935 |
| Program | Measured | 0 | 0 | 0 | 0 | 0 | .7190 | .6935 |
| Program | Equality | 72 | 53 | 51 | 27 | 24 | .7145 | .6937 |
| Program | Predicted | 78 | 64 | 59 | 62 | 53 | .7164 | .6960 |
| Program | Reference | 102 | 80 | 78 | 140 | 78 | .7167 | .6956 |

Reference uses transferred declarations where available. Full rule requires complete matching and the right type, donor and amount within 3 mm measured on the target receiver. Joint requires verification, full rule and satisfaction of every emitted request on the final geometry. A raw drawing makes no such requests. The measured control satisfied its own requests on every design while leaving coordinates unchanged. T2 requires at least one independent match, full stitch evaluation and no T2 failure. It permits warnings. Verification also requires a complete initial match, valid cuts, directed residuals within 3 mm and a stable, passing rematch. The complete-match columns use the same all-input denominator.

### Cross-model comparison and uncertainty

Program with predicted rules versus geometry with equality gained 17 T2 passes and lost seven. The estimated change was +2.58 percentage points, with a 95% paired percentile interval of +0.26 to +5.15 and two-sided exact discordance p = .064. These procedures need not agree near a threshold. Verification improved by nine designs (+2.32 points, interval 0.00 to +4.90, p = .093). Joint improved by 29 (+7.47 points, interval +4.90 to +10.31). Equality cannot encode a gather, so joint is a representation-sensitive diagnostic. The [paired contrasts](../reports/planned_stitch_outcomes_pairs.csv) use 10,000 design resamples with seed 1212. No multiplicity adjustment or independent test claim is implied. The mean IoU change was +.000313 (−.003418 to +.003892) and the stitch F1 change was −.001739 (−.013409 to +.009644). These estimates do not establish equivalence.

Both methods had complete initial correspondence on 135 inputs. Within that subset the T2 comparison gained 17 and lost four. Neither method had complete correspondence on 241 inputs, where it gained zero and lost three. The other 12 cases contributed no T2 passes. This split depends on generated output. It helps explain the all-image comparison but cannot replace it.

### Holding the action stream fixed

The [four-way contingency table](../reports/planned_stitch_attribution.csv) encodes each outcome using four bits. From left to right they indicate geometry with equality, geometry with predicted rules, program with equality and program with predicted rules. For example, n0101 counts designs passing with both predicted policies and failing with both equality policies. Every row sums to its stated number of designs. Within each action stream the two rule policies share the same solver and the same starting drawing.

On the 233 identical action streams program with prediction gained 14 verified designs and lost five against geometry with equality. On the 155 different streams it gained two and lost two. Running the program head on the geometry arm's history already verified 58 designs. Switching to the program arm's history gained two and lost one. The observed advantage is concentrated in rule execution on shared drawings. There is little evidence that auxiliary supervision improves generated topology here.

Program with prediction fixed 3,024 previously failing matched seams and harmed 62 previously passing seams, leaving 1,373 directed failures out of 6,554 initial matches. Equality on that same drawing fixed 3,013 and harmed 63. Reference intervention fixed 3,261 and harmed none. On the 76 unseen designs neither main policy verified any garment. Even transferring reference declarations on the program drawing verified none. On the 238 designs with at least one reference gather other than 1.1, neither main policy passed T2. The program arm matched all stitches on 50 of these inputs. Reference intervention verified nine.

```bash
for mode in --first ""; do
    run_plan attribute_planned_outcomes "$N/full/verified" "$N/attribution" $mode
    run_plan control_planned_rules "${args[1]}" "$N/full" "$N/full/drawn" "$N/control_draw" $mode
    run_plan check_planned_controls "$PAIR" "$REF" "$N/full/structure" "$N/full/drawn" "$N/control_draw" "$N/control_scores" $mode
    run_plan join_planned_rules "$N/full/verified" "$N/control_scores" "$N/support" "$N/comparisons" $mode
    run_plan exchange_planned_errors "$PAIR" "$REF" "$N/full/drawn" "$N/full/verified" "$N/exchanges" $mode
done
"$PY" -B scripts/plot_planned_stitches.py
```

## Which incorrect requests prevent verification?

The [exchange experiment](../scripts/exchange_planned_errors.py) restricts reference interventions to the program arm's 140 drawings with complete initial correspondence. We partition the instructions before solving. On a wrong type or donor we replace the entire operation with the declaration, including its value. Separately, on a correct type and donor, we replace only the gather ratio or ease limit. In both cases every other command remains predicted. Neither correction can be performed using only the image.

| Intervention | Full rule on 140 | Verified on 140 | Joint on 140 | Verified on 50 with a nonmodal gather |
| --- | ---: | ---: | ---: | ---: |
| Prediction | 62 | 59 | 53 | 0 |
| Replace operations at wrong roles | 80 | 67 | 60 | 1 |
| Supply values at correct roles | 106 | 67 | 65 | 6 |
| Supply every declaration | 140 | 78 | 78 | 9 |

For the 140 drawings, the program got the type and side right at 2,151 of 2,289 matched stitches and recovered 1,973 numerical requests within tolerance including equality. Fixing the 138 wrong roles still left 178 errors at otherwise correctly identified addresses. Of the 50 drawings requiring a nonmodal gather, supplying values made 33 complete rule lists correct but verified only six designs. Even supplying every declaration left 41 without verification on this geometry and solver. [The subgroup table](../reports/planned_rule_exchange.csv) reports both the original input count and the complete subset. Its outcome counts and fidelity means refer only to the complete subset.

### Sensitivity to numerical precision

We [quantized only correctly addressed nonmodal gathers](../scripts/probe_planned_precision.py) on the same 50 complete drawings. An eligible request has the correct gather donor and a target multiplier differing from 1.1 by more than 0.000001. There were 185 such requests across 42 drawings. Eight drawings had none and remain in the denominator. The diagnostic inserts the reference multiplier or rounds it to the nearest point on a grid starting at 1.1, with ties rounded upward. All other requests remain predicted, including incorrect roles and ease limits.

| Information supplied | All rules correct | Verified | Joint | Same verified cases retained from continuous |
| --- | ---: | ---: | ---: | ---: |
| None | 0 | 0 | 0 | 0 |
| Continuous eligible values | 26 | 6 | 6 | 6 |
| Step 0.01 | 26 | 6 | 6 | 6 |
| Step 0.05 | 14 | 3 | 3 | 3 |
| Step 0.10 | 7 | 1 | 1 | 1 |
| Step 0.20 | 4 | 1 | 1 | 1 |

The [precision table](../reports/planned_rule_precision.csv) confirms that the six recovered designs also pass with all declarations. On all six, replacing only eligible nonmodal values reproduces the operation list of the broader value intervention exactly. The 0.05 grid retained three of six on each criterion, below the four-case development screen. We retain continuous amounts for this branch. These small privileged comparisons measure sensitivity of fixed solutions, with no evidence that the image model can identify a correct 0.01 interval.

```bash
for mode in --first ""; do
    run_plan probe_planned_precision "$PAIR" "$REF" "$N/full/drawn" "$N/full/verified" "$N/exchanges" "$N/precision" $mode
done
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{planned_precision,planned_outcome_tables,control_planned_rules}.py
```

## Stronger blind controls

The [training lookup](action-lookup.md) votes using the canonical action sequence when available and falls back to the local seam neighborhood otherwise. It has access to the training declarations, emits equality or a directed gather, and treats ease as equality. The fixed-ratio control keeps the program model's type, donor and ease bound, replacing only gather ratios by 1.1. The [control generator](../scripts/control_planned_rules.py) has no access to the validation references. We match all controls by drawing hash, independently verify the projected coordinates and check equality of the original correspondence before joining the tables.

| Actions | Rule | T2 | Verified | Full rule | Joint | IoU | F1 | Nonmodal gathers recovered |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Geometry | Lookup | 82 | 66 | 40 | 37 | .7173 | .6941 | 27 |
| Geometry | Fixed 1.1 | 78 | 58 | 62 | 51 | .7167 | .6988 | 27 |
| Geometry | Predicted | 76 | 58 | 62 | 51 | .7177 | .7005 | 117 |
| Program | Lookup | 86 | 67 | 40 | 37 | .7154 | .6916 | 27 |
| Program | Fixed 1.1 | 80 | 59 | 62 | 53 | .7152 | .6948 | 27 |
| Program | Predicted | 78 | 59 | 62 | 53 | .7164 | .6960 | 111 |

[Totals](../reports/planned_rule_controls.csv) use 388 designs. The last column counts correctly addressed, directed requests within tolerance among all 1,930 reference gathers other than 1.1. On program drawings only 690 of these had a match, and only 593 had the right role and donor under the learned and fixed policies. The learned values recovered 84 additional requests in aggregate. The count improved on 34 images and fell on nine, averaging +0.216 requests per image (paired 95% interval +0.108 to +0.335). A fixed 1.1 can be within the 3 mm tolerance on short seams.

[Paired differences](../reports/planned_rule_controls_pairs.csv) show no change in **which** program designs verified or achieved joint success between fixed and predicted amounts. The two T2 differences both favored fixed amounts. Against lookup on the geometry arm, program prediction gained three verified designs and lost ten, yet gained 18 joint passes and lost two. The same distinction holds on the program drawings alone. Lookup verified 67 to prediction's 59 but attained 37 joint passes to prediction's 53. Interpreting joint requires care because the lookup cannot name ease. A pattern can satisfy an ease interval by applying equality without representing the interval.

### A fixed-drawing disagreement audit

We restored both solutions on every program drawing where exactly one of prediction or lookup verified. [All ten cases](../reports/planned_rule_discordance.csv) had complete initial correspondence. Lookup alone passed nine. Five of these differed solely in the choice between ease and equality. Of 22 directed violations in the nine learned solutions, 20 occurred on predicted ease operations. Fourteen violations occurred on reference ease, seven on reference equality and one on a gather. Fifteen had a predicted type or side error. A failure at an ease address need not have been caused by that operation, since neighboring edges share vertices. The remaining case passed only with learned rules.

### Choosing a target inside the allowed ease interval

As in the [earlier ease study](selective-ease.md), an instruction and its numerical execution are separate. For a donor length D, receiver length R and ease cap c, the interval is R ≤ D ≤ (1 + c)R. The [endpoint intervention](../scripts/target_ease_endpoint.py) uses a cap of zero for the internal optimization only. This retains the ease operator and its solver target precision. It leaves gathers, equality requests, starting coordinates, solver budget and every recorded model declaration unchanged. The native execution check still tests the original predicted interval. No reference enters optimization.

The [independent check](../scripts/check_ease_endpoint.py) reuses the 388 frozen drawings. On the initially matched reference ease addresses it records how often D − R exceeds 1 mm in the declared direction. It also measures the absolute error between the signed excess in the drawing and the signed excess measured on the target. These sums use the initial correspondence even if a post-solve match changes. A reference upper limit does not prescribe a particular positive excess. The signed measurement tests whether the target shape's ease was preserved.

```bash
for mode in --first ""; do
    run_plan audit_planned_discordance "$N/full/drawn" "$N/control_draw" "$N/full/verified" "$N/control_scores" "$N/comparisons" "$N/discordant" $mode
    run_plan target_ease_endpoint "$N/full/drawn" "$N/endpoint" $mode
    run_plan check_ease_endpoint "$PAIR" "$REF" "$N/full/drawn" "$N/control_draw" "$N/full/verified" "$N/comparisons" "$N/endpoint" "$N/endpoint_scores" $mode
done
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_ease_endpoint_tables.py
```

[Endpoint measurements](../reports/planned_ease_endpoint.csv) and [paired changes](../reports/planned_ease_endpoint_pairs.csv) cover all 388 drawings. All solves completed. Moving to the endpoint raised T2 passes from 78 to 84 and verifications from 59 to 65 (seven gains, one loss on each measure). The number of designs with every declaration correct stayed at 62. Execution of every emitted instruction fell from 109 to 107, and joint success fell from 53 to 52 (zero gains, one loss). The intervention failed the requirement to improve both verification and joint success.

Of 462 matched reference ease seams, 294 retained more than 1 mm of signed surplus after the original projection. Only 102 did so after the endpoint intervention. Mean absolute error in signed surplus relative to the design rose from 17.40 to 19.32 mm, versus 18.29 mm for lookup. This measurement includes correspondence and geometry errors and is descriptive. We retain the original projection.

### Recombining local panel counts

We keep the parallel network, predicted panel count and field scores fixed. The [local decoder](../scripts/quota_transitions.py) maximizes the sum of field log probabilities subject to the original balance constraints and membership of each triple in the training vocabulary. The interface variant further requires the triple to have occurred at that incoming live count. Neither requires the whole sequence to have appeared. We test both dynamic programs against exhaustive enumeration and apply the same final length and empty-plan checks.

[All 388 images](../reports/quota_transitions.csv) had valid plans under both variants. With global matching on geometry actions, local improved incidence from 206 to 208 (three gains and one loss), and interface to 212 (seven gains and one loss). Serial still recovered 216. Exact topology counts were 112 for parallel, 116 for local, 117 for interface and 127 for serial. On the 34 new graphs, no target plan appeared as a whole in training, but all 34 were locally supported and 30 satisfied the additional interface condition in their original order. Only 12 original parallel predictions on these images used exclusively observed triples. Enforcing support recovered no correct degree multisets on the 34. We stop these alternatives before drawing.

```bash
for mode in --first ""; do
    run_plan decode_quota_transitions "${base[@]}" "$N/parallel" "$N/fit" "$J/full/net" "$N/parallel_draw" "$N/transitions" $mode
    run_plan grade_quota_transitions "${args[1]}" "$PAIR" "$REF" "$N/transitions" "$N/reassigned_scores" "$N/reveal" "$N/parallel_grade" "$N/transition_scores" $mode
done
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{quota_transitions,quota_transition_tables}.py
```

### Can optional slots prevent shifts in panel order?

Inserting one panel changes the index of every panel after it. Inspired by [GarmentWeaver's selection of active branches](https://arxiv.org/html/2608.30550v1#S3), we test a narrower question about alignment. Here [training](../scripts/train_aligned_quotas.py) builds a vocabulary of optional panel counts. It does not export a GarmentCode program. The ordinal model assigns each training panel to its index in that design. The aligned model uses its training identity in a sorted vocabulary. Each slot can be absent or output an opening, closing and free count triple previously observed for it. No template, name, reference counts or pairings are given at inference. Slot order and vocabulary are learned from training. This bounds the number and type of panels even though their contours and partners are decoded separately.

Both networks use the same projected image, hidden widths 384 and 192, LayerNorm, SiLU, dropout 0.12 after the first hidden layer and an output layer partitioned by slot. The loss sums slot cross entropies for each design, including absent slots. We use the parallel planner's seed, training rows, batch order, AdamW and 18-epoch schedule. The aligned vocabulary has 75 slots and 866 options including skips (795,554 total parameters). The ordinal vocabulary has 37 slots and 2,423 options (1,096,055 parameters). Alignment changes both the support and parameter count.

We [decode](../scripts/decode_aligned_quotas.py) independent maxima and the most likely path with live count kept between zero and 128 and zero at both ends. Slot log normalizers cancel since all paths visit every slot. We drop skips, retain the original length and nonempty filters, then use the frozen anonymous decoders and both pairing procedures. During [grading](../scripts/grade_aligned_quotas.py), a greedy subsequence test checks whether each reference triple could be emitted from successively later slots. Taking the earliest available slot always leaves the longest possible suffix. This diagnostic ignores the actual slot identity at evaluation and does not supply a path to either decoder.

```bash
for mode in --first ""; do
    run_plan train_aligned_quotas "${base[@]}" "$PAIR" "$N/slots" $mode
done
for mode in --first ""; do
    run_plan decode_aligned_quotas "${base[@]}" "$N/slots" "$N/fit" "$J/full/net" "$N/transitions" "$N/slot_draw" $mode
    run_plan grade_aligned_quotas "$PAIR" "$REF" "$N/slots" "$N/slot_draw" "$N/reassigned_scores" "$N/reveal" "$N/transition_scores" "$N/slot_scores" $mode
done
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{aligned_quotas,aligned_quota_tables}.py
```

[Plan and assignment outcomes](../reports/aligned_quotas.csv) count all 388 development inputs. The incidence and exact columns use the geometry arm with global assignment. Validity refers to count feasibility before decoding. The raw models selected plans with the right number of panels on 295 and 308 inputs respectively, including invalid plans.

| Model | Valid | Both counts | Degrees | Incidence | Exact | New graph degrees / 34 | New graph incidence / 34 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Serial | 388 | 224 | 216 | 216 | 127 | 0 | 0 |
| Ordinal raw | 227 | 189 | 185 | 183 | 105 | 0 | 0 |
| Ordinal balanced | 388 | 223 | 212 | 207 | 118 | 0 | 0 |
| Aligned raw | 278 | 212 | 208 | 205 | 116 | 0 | 0 |
| Aligned balanced | 388 | 238 | 231 | 226 | 126 | 2 | 0 |

Ordered quota support covered 385 targets for ordinal slots and all 388 for aligned slots. Exact plan predictions numbered 121 and 132 after balancing. On the 34 new graphs, support was 31 and 34 and actual recovery was zero and one. Aligned improved incidence over ordinal by 37 gains and 18 losses. Compared with serial it gained 36 and lost 26, but gained 30 and lost 31 on exact topology. Our advance decision required both at least 216 incidence hits overall and at least one on the 34 new graphs for geometry with global assignment. This condition failed. We keep other combinations exploratory and do not advance this comparison to drawing or make a claim about sewability.

### Independent check of the two exploratory graph matches

With aligned slots, causal pointers on geometry actions recovered one unfamiliar graph. Program actions recovered none with causal pointers and two with global assignment, out of 228 incidence matches overall. The same global assignment sees only the image and the locations of openings, closures and free edges. It receives no rule values. A difference between arms here does not show that executing rules improved assignment.

A [second parser](../scripts/check_slot_incidence.py) reconstructs partner addresses directly from live ranks. It counts parallel edges as integer weights, retains loops and isolated vertices and tests training membership against all 10,000 examples after filtering by degrees. It then represents each sewn edge by a node with a directed successor on the panel, and connects both endpoints through a seam node. Orientation colors the seam node. The following free run colors the edge node by presence or exact count. Directed graph isomorphism tests cyclic order without the original canonical string comparison.

The [independent check](../reports/slot_incidence.csv) agreed on the novelty partition and all four combinations on the 34 unfamiliar graphs. One program-plus-global match kept cyclic order, orientation and the locations of free runs but had too few free edges. The other had the correct total number of edges yet failed cyclic sewing order. Neither recovered exact topology. Novelty here measures absence from training under graph isomorphism. It does not measure absence from the component library.

```bash
for mode in --first ""; do
    run_plan check_slot_incidence "${args[1]}" "$PAIR" "$REF" "$N/slot_draw" "$N/slot_scores" "$N/slot_check" $mode
done
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{slot_incidence,aligned_quota_tables}.py
```

### Joint boundary and partner decisions

The [paired follow-up](boundary-bundles.md) lets the choice of seam partners affect which boundaries are selected. Its comparison uses the same projected features as the aligned model.
