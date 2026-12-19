# Learning executable seam relations for free-form sewing patterns

*Working manuscript, 19 December 2026. The results below use development images and exploratory external views. The reserved 2,000-design paired experiment is pending.*

## Development findings

A paired edge identifies a sewing partner. It leaves open how much fabric to distribute along that partner. We test whether making this decision explicit improves a pattern generated from a single image. Our representation attaches an executable instruction to each predicted stitch. Both operands refer to generated edges. A solver adjusts shared panel vertices, and an independent checker measures the result using the construction program of the target design.

Three findings from 500 development images guide the joint generation study.

1. **Execution helps at a fixed starting point.** On the [same independently closed drawings](../docs/common-start.md), projecting the predicted instructions verifies 83 designs, versus 63 with equal-length projection. All methods use the same 10 mm per-vertex budget. A training lookup also verifies 83. This comparison supports using relations, while leaving their source open.
2. **Learned amounts improve local fit.** When the instruction also affects [initial closure](../docs/structural-closure.md), predicting the ratio instead of always using 1.1 on the same donors improves 53 designs and worsens four on the count of correct nonmodal gather passes. Mean panel IoU increases by .007449. One additional design passes full verification. These counts use a different starting geometry from the first experiment.
3. **The remaining limitation is joint recovery.** A solver can meet the wrong request. On 24 [diagnostic cases](../docs/ratio-set-coverage.md), each of the predicted and reference programs is individually feasible, yet no drawing satisfies both within budget. Moreover, only one of 111 targets with an unseen contour graph is recovered exactly and verified. The relation solver keeps the generated graph fixed.

![Paired effects on 500 development designs and recovery of unseen target graphs](structural_results.svg)

Verification here requires complete correspondence and stable rematching alongside seam and cutting checks. It is more restrictive than the planned T2 endpoint. Neither endpoint establishes successful physical assembly. The 500 development images have informed model and evaluator design. The reserved comparison remains necessary.

## Research question

A garment designer can change a sleeve outline while keeping a cuff fixed. For a plain join the sleeve and cuff must agree in length. For a gathered join the sleeve can deliberately be longer, and both the side to gather and the amount matter. A seam pairing identifies which edges meet. How much more information must a generator supply for the two pattern pieces to remain compatible?

We study whether a generator can keep the freedom to draw individual panel contours while stating relations that a solver can enforce across panels. A procedural pattern supplies both geometry and construction decisions during training. At inference, the system must draw its own panels and name its own stitch endpoints from the design image. We test the resulting design against independent reference declarations and measure how much its contour and connectivity change.

## Relation to existing sewing models

[Lin et al., Refashion](https://arxiv.org/html/2510.11941v1) encode flat and 2:1 gathered joins in a modular garment editor. A gather can force a change on the opposite edge of a panel, and their editor propagates or rejects incompatible edits. This precedent separates two questions. How can a system enforce a specified join across panels? Can an image-conditioned generator also infer the join, its direction and its amount for edges it draws itself? We study the latter question on free contours, with a measured-label model and a training lookup to isolate what the learned instruction contributes.

[Suzuki et al., §6](https://arxiv.org/html/2612.24894v1#S6) generate pattern pieces from a garment image and a part caption. They report manual alignment during sewing even after adjusting panel heights. Curved seam lengths can still disagree. This motivates checking the actual paired curves and retaining measurements at each stage of construction. We additionally distinguish a plain join from a permitted or required difference in length.

[PatternGSL](https://arxiv.org/html/2606.24564v1) represents panels, parametrized curves and stitch correspondences, and evaluates simulator readiness before and after deterministic validation. [SewFusion](https://arxiv.org/html/2609.23548v1) separates generation of discrete topology from estimation of continuous panel geometry. We study a further distinction within each generated stitch. Even with its endpoints and edge lengths fixed, the observed lengths need not identify the amount of fabric the designer intended to gather. We therefore compare matching the target structure, satisfying the predicted instructions and satisfying independently specified requests separately.

A seam correspondence, a prescribed amount of fullness and a generated edge length are distinct quantities. [Learning-based Seam Correspondence Reconstruction in Sewing Patterns](https://arxiv.org/html/2607.21213v1) starts from existing panels and handles complex correspondences, including branching and many-to-one joins. Our image generator must produce both panels and stitch addresses. We currently model one edge per side of each stitch. A correspondence establishes where a join occurs, but leaves open whether, for instance, the longer edge should be shortened or gathered.

[EASE](https://arxiv.org/html/2606.29419v1) specifies material allowance relative to the body with local scale fields and regularizes length, straightness and curvature along corresponding boundaries. Here seam ease bounds a directed length discrepancy between two cut edges. A gather declares an intended ratio. Neither parameter specifies how much room a garment provides around a body. The question we test is whether predicting the construction decision from an image improves the drawing when all methods can adjust vertices by the same amount.

## Method

### A program indexed by the generated stitches

For an ordered stitch list $S$, each $s_i=(a_i,b_i,f_i)$ references two generated edges by panel and local edge index. The flag $f_i$ specifies how their orientations align in sewing. A second list $R$ has one entry per stitch. An equality entry is symmetric. An ease or gather entry stores a type, a binary flag selecting the first argument from $a_i,b_i$, and a scalar parameter. This bit describes which side carries the excess material. It is independent of the sewing orientation flag. The compiler expands the entry into a constraint on the two referenced edges. This representation avoids predicting the same addresses twice. It requires the stitch and relation lists to stay in the same order.

For ordered seam lengths $L_a,L_b$ in millimetres, ease bound $e$ and gather ratio $r$, the directed residuals are

$$
d_{\mathrm{plain}}=|L_a-L_b|,\quad
d_{\mathrm{ease}}=\max(0,L_a/(1+e)-L_b,L_b-L_a),\quad
d_{\mathrm{gather}}=|L_a/r-L_b|.
$$

We report the fraction of matched seams exceeding 3 mm. A separate legacy T2 check may swap sides on reversed joins or issue an ease warning. We preserve that endpoint and report directed residuals separately. The present implementation covers seam relations. General vertex, dart and mirror constraints remain outside this representation.

### Solver and supervision

We collect declared relations by unordered edge pair and recover argument order from the declaration. Every supervised stitch must have exactly one relation. Construction declarations without a corresponding stitch do not provide labels for this experiment. The model sees an image and a common instruction. Training targets omit measured arc lengths. The geometry model stops after emitting panels and stitches. The program model appends its relations.

Our preprocessing converts a nonunit projected length ratio below 1.10 to an ease bound. The [upstream implementation](https://github.com/maria-korosteleva/GarmentCode/blob/d449629979028123a5c4dc9e732a2ec19b7fce31/pygarment/garmentcode/interface.py#L104-L114) computes projected lengths from coefficients. The [connector](https://github.com/maria-korosteleva/GarmentCode/blob/d449629979028123a5c4dc9e732a2ec19b7fce31/pygarment/garmentcode/connector.py#L30-L48) uses projected fractions and compares interface totals. Interpreting the excess as a permission at each stitch is our supervision convention. Of 1,089 ease labels in 500 development references, [1,000 trace directly to coefficient pairs](../docs/ease-semantics-results.md). For those stitches we also report sensitivity to requiring the encoded amount within 3 mm. This stricter condition rejects 15 additional stitches even on the encoded reference drawings.

The local solver linearizes changes in length at endpoints of violated joins. It freezes incident circular arc endpoints, budgets at most 10 mm of $L_1$ displacement per movable vertex, and tests the proposed step and successive halvings against nonlinear lengths. A step must improve the excess residual objective and preserve joins already within tolerance under the supplied program. This safeguard cannot protect against an erroneous program. All evaluation arms use an independent reference map fixed before repair.

### Image generation with a shared vertex solver

The later anonymous-panel experiments separate the source of geometry supervision from the choice of sewing rules at inference. A frozen image-conditioned generator proposes a sequence of panel boundaries, seam openings and closing partners. A residual action head uses the generated prefix. We retain the same action sequence for each coordinate head. Each vertex receives local edge information and features of the two opposite stitch endpoints where available. All heads see the same features, including zeroed relation slots. The position control minimizes a smooth L1 coordinate loss. Two more heads add a penalty on directed length errors above 3 mm, using either measured training geometry or construction declarations. The [interval variant](../docs/reachable-vertex.md#training-objective) discounts errors that independent edge scaling could correct. The direct variant penalizes the full excess. Both use reference action histories for training and generated histories at inference.

A separate predictor reads pairs of generated edge states. The restricted policy executes predicted gathers and requests equality elsewhere, including predictions classified as ease. The reference check retains the original directed ease declarations. The solution uses one shared displacement per vertex. For a sewn chord $c$ with arc length $L$ and length change $δ$, endpoint motions satisfy $u_b-u_a=(δ/L)c$. Positive scaling preserves the curve shape. Unsewn straight edges can rotate. A linear program trades residual slack against displacement under a 10 mm L1 budget, with conservative constraints on curve interiors. Equality targets 2.99 mm and predicted gathers target zero residual. We try the full step and up to three halvings, rejecting new cutting failures and violations of previously passing predicted joins. The independent check can still expose regressions.

This architecture uses a generator and separately trained readouts. It tests executable relations on generated geometry. A comparison between readouts on a frozen generator does not establish the effect of jointly training an image model to emit a complete program. The earlier sequence model and its local solver are a separate experiment.

## Evaluation design

The planned primary comparison is post-solve joint generation versus raw geometry generation on 2,000 paired images, using a two-sided exact McNemar test on T2 passes. We additionally evaluate equal-length projection, the unsolved joint output, and the same geometry with matched reference relations. Reference substitutions are privileged diagnostics. Missing predictions, malformed programs and numerical failures remain in the denominator. We report panel IoU, contour Chamfer distance, stitch F1, structural agreement, and newly broken and repaired seams. Missing geometry contributes zero to IoU and F1. Chamfer distance is conditional on measurable contours and must include a denominator.

The 4B and 8B paired development configurations each use 10,000 training and 500 validation designs. Both arms receive identical prompts and images in the same order. The program targets have 7.42% more tokens, so equal optimizer steps do not establish equal compute. The proposal specifies an 8B backbone and a 4B ablation. The independent image reservation excludes earlier development cohorts, including 1,878 designs screened for a particular sleeve construction. This restriction changes the style distribution. Neither out-of-library coverage nor body generalization follows from this sample.

### Can an exact copy of a training-format target pass evaluation?

We [submitted the 500 development targets](../docs/paired-validation.md) to the same evaluator as exact program responses. All 14,266 reference stitches matched. The raw drawings achieved perfect contour IoU and stitch F1, yet only 282 passed T2. Projecting every pair to equal length reduced this to 174. Of 2,228 newly failing seams, 2,220 were gathers. Executing the target instructions repaired 508 seams without breaking another under the initial map. This raised T2 to 448, of which 384 also passed the cut checks and 379 retained perfect stitch F1 after rematching. Substitution of independently transferred declarations gave identical results.

The uniform 3 mm solver tolerance left 19 independently failing ease seams inside that tolerance. In an exploratory extra step, we targeted 1 mm for directed ease while keeping cumulative motion within the original budget. This raised the corresponding three counts to 462, 394 and 389. Mean IoU declined from .997189 to .997137. We keep the original solver for the paired image comparison. This target replay measures the effect of executing known relations. It cannot establish that a model learns them.

### Do the instructions themselves survive?

A geometrically valid realization of an ease seam may have equal edge lengths. A declaration also has to say which side can grow and by how much. Our [instruction audit](../docs/rule-recovery.md) compares type, donor and allowance at an independent receiver length. On exact validation geometry, a simple length heuristic recovers 12,971 of 14,266 instructions within 3 mm, yet only 172 of 500 entire programs. These measurements motivate including a geometry-based estimate of intent alongside equality.

On free vector drafts we fix the same initial correspondence across methods. Only 1,104 of 2,592 target gathers have a matching address. Separate recognizes 892 of those, gets 874 donors right and requests the right amount within tolerance on 252. The layout lookup reaches 138. On each method's own correspondence, both recover all instructions and pass geometric verification on 54 of 500 designs. Among Separate's 111 verified designs, all 57 that fail full instruction recovery are missing ease declarations. The vector head collapses ease into equality. We distinguish this representation limit from the ability of the joint 8B decoder to express all three relation types.

We [cross the two closure policies with both projection rules](../docs/closure-cross.md#whole-designs-and-the-final-rule-set) to isolate the last step. Replacing equality with predicted instructions at projection increases verified designs from 92 to 110 at the equality start and from 87 to 111 at the predicted start. T2 changes in opposite directions (242 to 179 and 150 to 179). Reference instructions raise verification to 120 and 137 respectively, with no gains on the 111 unseen topologies. On fixed seam matches, using predictions at both stages repairs 135 nonmodal gathers but introduces 139 errors on plain or ease seams relative to equality. Among addresses that retain both ordered reference edges at both starts, 110 of these repairs and 101 of these errors remain.

We [represent a seam by the endpoints of its allowed signed material range](../docs/interval-program.md) and compare three matched fits on the same solved geometry. With the endpoint loss held fixed, replacing length-derived labels with program supervision increases joint instruction and geometry recovery from 49 to 84 of 500 designs. Plain seams account for 526 of 535 additional correct instructions. Adding the endpoint loss to program-supervised classification leaves the joint success set unchanged and reduces correct instructions by 20. A lookup that attaches allowances to the earlier predictor reaches 85. We also [match the training label counts](../docs/interval-program.md#does-the-training-histogram-explain-the-source-difference) while assigning individual labels by measured lengths. The strongest of three length controls reaches 60 joint successes. With the strongest control reselected per bootstrap draw of whole target graphs, the program advantage is 4.8 percentage points (95% interval 2.3 to 7.7). Errors on plain seams account for most of the difference. We find no gain from the additional endpoint loss and no clear advantage for predicting nonmodal gather amounts.

With [each reader projected from the same equality closure](../docs/interval-program.md#what-changes-after-executing-the-instructions), the categorical and endpoint fits verify 109 designs each and reach 85 and 84 joint successes respectively. The endpoint fit with length-derived training labels verifies 104 and reaches 49 joint successes. Compared with projecting equality from this start, the program-supervised endpoint fit gains 17 verifications while losing 70 T2 passes on net. Preserving instructions, satisfying matched seams and passing all generated seam checks remain distinct outcomes.

We also tested whether different stitch partners could recover the [111 unseen targets](../docs/edge-capacity.md). Eleven generations failed. Even an arbitrary assignment of sewn target panels would leave 39 drawings short of panels and 22 more short of edge slots. With the original geometric mapping, each closure admitted seven additional complete pairings. All seven exceeded the 10 mm limit under our linear model even with reference links and instructions. Choosing whole image candidates by agreement on seam neighborhoods raised oriented topology matches from seven to eleven, yet verified designs stayed at four and pairing F1 fell from .489 to .462. This identifies a limitation of changing connections on fixed, singly occupied edges. Allowing new boundary subdivisions would change the test.

The [closure motion audit](../docs/closure-cross.md) shows that the 10 mm final projection limit says little about the earlier change in geometry. For 289 of 485 generated designs, even allowing independent rigid placement of panels, the two closure policies produce shapes differing by over 10 mm in maximum corresponding vertex displacement. Only one of the 25 verification gains lies in this group, along with all six losses. After observing this split we tried reverting to equality for large changes. This raised verification from 111 to 116 while eliminating all 142 correct nonmodal gather hits on the 986 fixed matches. We retain the original policies and report local instruction recovery alongside whole-design outcomes.

![Whole-design T2 and verification compared with nonmodal gather recovery](closure_tradeoff.svg)

### What changes when ease is represented explicitly?

On the same free vector drawings we [added directed ease caps](../docs/ease-completion.md) to non-gather predictions using training action sequences. Keeping Separate's geometry fixed, this increased joint success from 54 to 86 designs. Re-solving preserved exactly those 86 successes. T2 fell from 179 to 178 on an incomplete design with two unmatched stitches checked as equality. The intervention improves instruction recovery without evidence of improved geometric verification.

With identical lookup machinery and geometry-derived training labels, joint success reached 60. Procedural supervision contributed 498 more correct instructions, 478 of them through fewer false changes to plain seams. We subsequently varied the minimum inferred ease from 0% to 10%. The best measured comparator on these development images reached 69 joint successes at 4%. Relative to this comparator, procedural supervision gained 20 designs and lost three. Dropping any single target contour graph and reselecting the threshold retained a difference of at least 13 designs. The narrower advantage on ease hits alone was concentrated in one graph. The lookup also reaches 86 joint successes on Backoff drawings, limiting attribution to the learned gather predictor.

![Sensitivity to geometric thresholds for training labels on 500 frozen development drawings](ease_sweep.svg)

### Which edits can the instructions authorize?

We [shortened each side of each stitch](../docs/alteration-decisions.md) independently on the 111 verified Separate drawings, freezing the opposite panel. Moving one endpoint produced 1,250 edits. A follow-up allowing both endpoints to move recovered 1,000 more. Of 479 feasible edits, the original authorized 362 with no false approvals. Program predictions authorized 463 but also approved 34 invalid changes. A geometric label heuristic with a 4% minimum authorized 455 with 13 false approvals. All 34 program errors persisted after DXF readback and at both mesh resolutions.

We then evaluated training declarations at the proposed lengths. Retaining original approvals and requiring at least five observations with 90% support for additional approvals recovered the same 436 feasible edits under procedural and geometric supervision. The procedural vote made no observed errors. All seven errors from the geometric vote shared one canonical action stream. Increasing the support minimum to 20 removed this difference and reduced both counts to 428. All 74 additional feasible approvals at the five-observation setting used action streams observed in training. This conditional development experiment provides evidence for edit utility on familiar structures. It leaves the advantage of procedural supervision on new structures unresolved.

We [simulated 53 original patterns and 135 edits](../docs/alteration-decisions.md#paired-dynamics) under the same CPU XPBD configuration. All 34 incorrect approvals reached a maximum node gap of at most 3 mm on the edited seam by the final frame, as did 96 of 101 feasible edits. However, 46 of the 53 original garments and 120 edits fell completely below the mannequin. Every closed edit showed at least one of complete fall, body penetration or nonlocal intersection. A temporary vertical support probe on four edits prevented falling during support, but all four fell after release. In this setup, final seam proximity concealed violations of the 2D requirement. We cannot infer successful drape from these simulations.

### Can rule readout use a different graph?

We [excluded each generated contour graph](../docs/neighborhood-transfer.md) from the rule reader's training pool, merging adjacent free edges when testing equivalence. The image generator retained its original training exposure. With procedural labels, neighboring panel context raised individual hits from 7,231 to 7,286 over the ordered local comparator. Both produced the same 36 fully correct drawings on 500 development images. Including equivalent graphs raised the neighborhood reader to 70. For the 54 valid outputs whose collapsed contour graph was unseen in training, none had complete correspondence at the original edge resolution.

Weighting the remaining examples by the predicted pre-closure length ratio gave 7,342 correct instructions and 34 fully correct drawings. Substituting exact reference lengths at matched addresses in a privileged diagnostic gave 7,847 and 42. This exposes two distinct limitations. Length estimates can distort the choice between otherwise plausible declarations. A correct local decision also leaves other seams and missing correspondences unresolved.

[Connectivity tests](../docs/connected-panels.md) localize this failure. Of those 54 outputs, 45 already had the wrong number of seams. Only three matched the reference multigraph of sewn panels. Separately, 111 reference designs had an exact contour graph absent from training. Using the target to choose connected pieces and reassemble them across up to four seams per component recovered 53 graphs from the full training library. Restricting sources to the 32 retrieved for each image reduced this to 19. All 19 admitted a single replacement with ordered ports, but only one appeared among the first 64 distinct blind replacements ranked by source similarity. These bounds concern structural availability before geometric prediction.

Screening the same connected replacements by image-predicted panel seam masks increased exact coverage of the unseen targets from five to eleven when combined with the baseline paths. The top eight still covered five designs and the selected path matched only two. Selecting the eight exact Mask additions with reference information yielded one verified drawing. The other seven had panel assignments inconsistent with the generated sewing graph. On all 500 images, the original connected proposals raised mean IoU from .7012 to .7190 under the native selector solely by filling 15 rejections. None of these 15 drawings had complete correspondence.

### Constraining generated references in the 8B pilot

We [replayed eight validation images](../docs/stitch-prefix-pilot.md) with the original 8B adapters after 16 updates on 128 training examples. A prefix recognizer restricts the next token using the panels and unused edge addresses already generated. It has no access to the target shape or seam count. The number of parseable drawings rose from two to eight for geometry and from two to five for the joint model. Two joint responses reached the token limit inside a vertex list. Another exhausted its edges after four of ten proposed stitches.

Of 242 reference stitches, constrained geometry matched two and the constrained joint output matched one. Each arm passed T2 once, with no complete correspondences. The joint model gave all 82 generated stitches in the five complete responses an equal-length instruction. Executing these predictions therefore yielded the same result as equal-length projection. This pilot shows why we track reference coverage and instruction types alongside syntax and T2. The effect of joint training at the planned scale remains open.

### Holding the generated drawing fixed

We [continued the program adapter](../docs/generated-continuation.md) on each geometry adapter output with the same image and the original vertices and stitches fixed. This additional two-adapter condition diagnoses instruction recovery. It receives no reference at inference and costs a second image pass. All eight short-pilot continuations completed and requested equality on all 126 stitches. Neither of the two matched addresses was a gather or ease join. Five of six checker T2 passes on the raw geometry had no matched reference stitch. Only one passed the paired endpoint.

As a positive control we replayed all 500 target drawings. The embedded declarations yielded 377 verified designs against 156 with equality, including 68 versus 16 on 111 topologies absent from training. Here both conditions started from the correct panels and pairings. These figures isolate execution on target geometry. The main experiment must also generate the correct operands and decide which instruction applies.

## Development study of correspondence ambiguity

### Does the instruction list lose synchronization with the stitch list?

We [held the Program drawings fixed](../docs/paired-policy-disagreement.md) and tested whether an instruction had been written at the wrong position. Each instruction retained its type, relative donor bit and scalar. We constructed a bipartite graph between emitted codes and generated stitch positions, with unit weight where a reassigned code would satisfy the independently matched declaration. A maximum weight assignment gives the exact number of requests recoverable by permutation under this fixed correspondence. The assignment uses reference answers and serves only as a diagnostic.

![Instruction recovery by initial pairing on 500 Program outputs](paired8_request_order.svg)

Among 126 drawings with complete pairing, the assignment recovered 1,585 instructions out of 1,854, up from 1,582. The same 67 designs recovered every instruction. The other 59 require changing the emitted content or the drawing and its correspondence. On incomplete drawings the assignment gained 161 requests, yet those changes leave missing joins untouched. Allowing a separate choice between the emitted and training-table instructions at each original stitch raises the full-design ceiling to 71.

### Can a second request guard the projection?

We gave each stitch one nonnegative slack shared by the emitted and lookup operations. The local projection minimizes the sum of worst excesses and the original motion penalty, with a 10 mm L1 limit per vertex. We reject steps that break an initially satisfied operation from either reader. The emitted program remains the design's stated intent.

Across 7,632 matched joins this [shared projection](../docs/paired-policy-disagreement.md#projection-outcomes) introduced 65 new failures against 140 for the original projection. It also repaired 246 failures against 332. The reduction in harm came entirely from incomplete drawings. Verification gained one design and lost one, staying at 76 of 500. Satisfaction of the complete emitted program fell from 156 to 134 designs. We retained the original projection.

### Can equally good panel assignments change the ranking?

On the 500 paired 8B development images, executing Program yielded 108 T2 passes and a training-only procedure lookup on Geometry yielded 109. Reversing only the reference panel order in the assignment matrix gave 104 and 102. Both evaluations used the same drawings, stitch operands, solved coordinates and within-panel edge matcher. The contour assignment cost differed from the minimum by at most $10^{-8}$ mm.

Across [20 common orderings](../reports/paired8_assignment_orders.csv), Program gained 27–31 passes over raw Geometry and 5–10 over equality. Against the lookup, the difference ranged from −2 to +3. The ordering of those two methods is sensitive to correspondence. These repeated scores on the same designs measure evaluator sensitivity. We retain the original evaluation order for the reserved comparison.

### What changes when only panel order changes?

We replayed 453 archived image-only outputs from the geometry model. One prediction could not be decoded and one lacked a frozen reference. Both receive zero stitch F1 and fail T2. The remaining 451 designs contain 11,418 generated stitches and 11,662 reference stitches.

The baseline assigns panels by minimum total centroid-aligned contour Chamfer distance, then assigns edges within each matched pair by minimum total edge Chamfer distance. Repeated shapes can admit several panel assignments at the same cost. To assess sensitivity, we reversed reference panel iteration order while preserving every coordinate, stitch, name and edge index. A second control uses placement translation distances to break ties with a bounded perturbation and deterministic panel name ordering. Neither control reads the seam labels to select an assignment. We checked that total contour cost differed from the optimum by at most $10^{-8}$ mm.

| Correspondence rule | Matched stitches | Macro stitch F1 | Change in F1 with 95% interval | T2 passes / 453 |
|---|---:|---:|---:|---:|
| Original order | 8,291 | 0.7625 | Reference | 100 |
| Reversed reference order | 7,790 | 0.7221 | −0.0404 [−0.0511, −0.0306] | 99 |
| Placement tie break | 8,414 | 0.7720 | +0.0095 [+0.0049, +0.0149] | 101 |

Intervals are percentile intervals from 10,000 paired bootstrap samples of designs with seed 1212. They describe sensitivity within this development cohort. The order reversal changed matched stitch counts on 133 designs and changed T2 on one. The placement control changed matched counts on 51 designs and T2 on one. These changes measure a property of the evaluator. They do not demonstrate a generator improvement. We retain the original rule for the registered comparison.

### How much ambiguity can a panel tie explain?

For each predicted stitch we forced assignments for both incident panels together and solved the remaining linear assignment. Dummy assignments represent unmatched pieces when the two pattern sizes differ. We retain a candidate only when its total cost is within the tolerance above. The within-panel edge matcher stays fixed. This tests all supported correspondences for each individual stitch. Different stitches may require mutually incompatible assignments.

Of the 11,418 generated stitches, 7,494 matched a declared seam in every admissible panel assignment, 1,252 could gain or lose a match, and 2,672 never matched. Among the original 3,127 unmatched stitches, 455 had a matching alternative. We cannot assume a single consistent assignment recovers all 455. The remaining discrepancies may arise from contour errors, edge segmentation, within-panel correspondence or incorrect connectivity.

### A coordinate-independent structural check

We represent panels, vertices, boundary edges and seam pairs as distinct graph node types. Directed arcs preserve endpoint order. A panel node owns its boundary edges, and each seam node links its paired edges and carries its orientation flag. An isomorphism permits renaming panels and shifting the starting index of a closed loop. It does not certify geometry, material, semantic roles or fit.

| Among 451 gradable designs | Same oriented incidence graph | Different oriented incidence graph |
|---|---:|---:|
| All stitches correspond under geometric matching | 126 | 51 |
| Incomplete geometric matching | 50 | 224 |

Of the 51 geometrically complete cases with different graphs, 50 differed in the multiset of per-panel boundary edge counts and one differed in orientation. Boundary subdivision alone can change this graph. Conversely, geometrically inaccurate panels can retain correct connectivity. We therefore report the two checks separately. Only 54 of 453 original inputs simultaneously passed T2, achieved complete geometric stitch matching and preserved the oriented incidence graph.

### Serialization sensitivity

A strict decoder accepted 304 raw outputs. Recomputing only the two existing integer count fields from the panel and stitch arrays admitted another 81. We verified the decoded panels and stitches against the original tolerant parser. Of 385 accepted outputs, 384 had a reference. T2 passes with rejection counted as failure rose from 96 to 98 of 453. The primary comparison retains strict decoding.

## Reproduction

Run `python scripts/summarize_generated_structure.py reports` in the repository. The script checks ordered ranks and paired denominators in the three per-design count tables. Private source images, predictions and reference designs stay on the research server. The development archive is distinct from the reserved main study.

## Two-design downstream diagnostic

We selected pilot rank 1 for a gather edit and rank 4 for a change from T2 failure to warning after solving predicted relations. We exported and simulated each of the raw, equalized and predicted variants, plus one edit of rank 1. DXF export and simulation consumed the same pattern independently. All seven exports passed the line comparisons and external DXF audit with deviations below 0.007 mm. Increasing the first predicted gather ratio by 5% reduced the requested residual from 10.50 to 6.75 mm. The edit exceeded the 3 mm tolerance and lacked independent confirmation of the same directed gather.

We added the two reference patterns on the procedural body and replayed both the reference and raw patterns on a mean body. Mesh connectivity, rest geometry and initial positions were checked across bodies. None of the 13 CPU XPBD runs reached the static criterion within 240 frames. All had self-intersections at the last frame. In every reference run the entire garment ended below zero on the vertical axis. On rank 4 the reference started with zero intersecting triangle pairs on both bodies, rising to 42 and 84 by frame index 40. The predicted variant on the procedural body ended with a mean seam gap of 0.19 mm and 463 intersecting pairs. Under these assembly conditions a small gap cannot establish successful draping. The two selected examples do not estimate population performance.

The server-side sequence is `trace_generated_assembly.py`, `control_generated_assembly.py`, then `summarize_generated_assembly.py` in `scripts/`. See `reports/generated_assembly_pilot.csv` for the scalar measurements. Frame 0 follows the first integration step. The final intersection count uses the final state at native precision. The edit row carries its parent T2 status.

### Separating closure, contact and support

A triangle pair can touch along an intended seam. We therefore also counted intersecting pairs after excluding triangles sharing any vertex in the virtually stitched mesh. This conservative exclusion can hide nearby crossings. On rank 4 the reference first had two remaining pairs within a panel at frame 9, before gravity began at frame 40. The default and weightless runs agreed pointwise for the first 40 frames. During those frames 21 had at least one remaining pair. With gravity off and sewing compliance set to $10^8$, no such pair appeared in 121 frames, but the seams remained open by 156 mm on average.

The source pattern identified a strapless design with attachment labels unavailable in the generated representation. As a diagnostic we selected the free edges whose mean initial height exceeded the midpoint of each garment's vertical range. For each of the 50 selected vertices we recorded the height at frame 39 and prevented subsequent downward displacement below that level. This intervention uses knowledge of the garment class. It cannot establish performance under automatic placement.

With continuous support, the reference ended at frame 239 with zero nonadjacent intersecting pairs and a mean seam gap of 1.878 mm. Releasing the same support at frame 120 led to a fall, 139 such pairs and a smaller gap of 0.095 mm. Under continuous support the raw, equalized and predicted variants ended with 62, 75 and 73 pairs respectively. All three showed nonadjacent intersections in every one of the last 30 frames. In this example the predicted repair improved the two-dimensional T2 status from failure to warning without improving this three-dimensional outcome.

## Structural coverage relative to training

[PatternGSL, §§3.2–3.4](https://arxiv.org/html/2606.24564v1) indexes the source and destination panel and edge of each stitch, checks references and can merge short collinear edges. We retain explicit addresses and examine what construction information should accompany them when a length difference is intentional. [GarmentImage](https://arxiv.org/abs/2505.02592) investigates generalization across topologies through a raster representation. We ask whether a generator recovers the particular structure requested by a held-out design and whether that structure satisfies independent seam declarations. Producing a graph absent from training is insufficient evidence for recovering the intended design.

### Three nested comparisons

We index only the geometry arm's training targets for each experiment. First, a simple undirected panel graph retains isolated panels and one link per pair of distinct panels that share stitches. It ignores self-seams and repeated links. Second, we retain oriented panel boundaries, sewn edge pairs and stitch flips, collapsing each consecutive run of unsewn edges into one segment. Third, the exact incidence test retains every such segment. In this section “exact” describes the oriented combinatorial structure. It does not require identical coordinates or curve types.

We compute exact isomorphism on simple panel graphs. For the other two tests, a boundary edge has a directed successor and at most one stitched partner. Within each connected component, a chosen root determines a unique traversal by visiting the successor before the partner. We record the transition table including flips, minimize it over roots of a least-frequent invariant colour, then sort the component tables. Any isomorphism preserves the candidate root set and its tables. Conversely, equal tables give a bijection preserving both transitions. Reused seam endpoints in generations fail both ordered tests. Across all 451 independently gradable archive cases the exact comparison agreed with the separate directed graph isomorphism check.

### Archived geometry generator

The archived 4B geometry generator used 9,420 training records from 6,700 designs. These contained 538 simple panel graphs, 1,655 structures after merging unsewn runs, and 2,604 exact structures. Each input belongs to one row below according to the first level at which its target is absent from training. We retain the rejected output and the input lacking an independent grading reference. Structural recovery can be measured from the original target for the latter, but it receives zero for T2 and the joint endpoint. Joint success requires exact structure, full independent seam correspondence and T2 success.

| Target support in training | Inputs | Panel graph recovered | Merged-run structure recovered | Exact structure recovered | T2 passes | Joint successes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Panel graph absent | 15 | 1 | 0 | 0 | 0 | 0 |
| Panel graph seen, merged-run structure absent | 28 | 8 | 2 | 0 | 0 | 0 |
| Only exact structure absent | 49 | 28 | 14 | 3 | 3 | 0 |
| Exact structure seen | 361 | 283 | 255 | 173 | 97 | 54 |

Of the 15 designs with unseen panel connectivity, 14 elicited a generated panel graph outside the training inventory, but only one recovered the target connectivity. For the 92 designs lacking an exact training match, only three recovered the exact structure. None met all three criteria. With the correspondence fixed, just one of these three also has a complete seam match. This caps the joint endpoint at 1/92 for any coordinate-only adjustment of these generations, compared to 125/361 for seen structures. Comparing predicted and equal-length repairs on the same geometry therefore cannot establish a gain in structural coverage.

The sole eligible unseen example (rank 308) had 29 equal-length and two ease declarations. One equal-length seam missed its target by 3.65 mm. Both the all-equal rule and the privileged declarations repaired it under the same 10 mm per-vertex movement budget. The former used the full budget and reduced panel IoU from 0.89586 to 0.87953. The latter moved at most 0.659 mm and yielded IoU 0.89586. This selected case illustrates a possible cost of imposing unnecessary equalities. It provides no evidence that a learned predictor recovers the correct rules.

The 92 inputs had median panel and stitch counts of 14 and 40, compared with 6 and 24 for the other 361. As an exploratory sensitivity analysis we compared strata with identical target panel and stitch counts that contained both groups. These 29 strata cover 43 of 92 unseen and 122 of 361 seen designs. Weighting both groups by the unseen design frequencies within this overlap, exact recovery was 2.3% versus 28.7%, while T2 was 4.7% versus 6.1%. Adding camera view left 27 unseen designs and reversed the T2 contrast. Further matching total boundary edge count left just five per group. These comparisons do not isolate a causal effect of novelty.

### Paired image study

The 10,000 paired training designs comprise 868 panel graphs, 2,276 merged-run structures and 3,533 exact structures. Of 500 validation designs, 14 lack a training match in panel connectivity, 49 first differ in merged-run structure, 48 first differ in exact structure and 389 have a complete structural match. The groups were assigned before paired model decoding. All are drawn from the same procedural source. They measure recombination relative to this training set and do not establish coverage outside the component library.

Run `python scripts/summarize_stitch_novelty.py reports` to reproduce the count comparisons. The server-side index is built by `scripts/audit_stitch_novelty.py`. After both arms have been independently graded, `scripts/score_stitch_support.py` stratifies their existing scores, checks the denominator and verifies that successful solver calls preserve the stitch list and boundary indexing.

## Development ablation of generation order

In the original program arm the decoder emits coordinates and stitch addresses before the relation list. The auxiliary loss can change the learned weights. During a single left-to-right decode, however, a newly emitted relation cannot change an earlier coordinate token. [SewFusion, §3](https://arxiv.org/pdf/2609.23548) already conditions panel geometry on discrete topology, including stitch tags. Our additional question concerns directed construction rules. Do they improve later decisions when made available before drawing the contours?

### Compiling boundary decisions into constraints

The decoder first supplies panel names. It then emits two arrays in one of two orders. The shape array holds vertices, curve parameters and placement. The link array has one row per panel and one slot per boundary edge. A zero leaves the edge free. A negative integer opens a seam. Its magnitude is $1 + 2b + f$, where $b$ indicates that this first encounter corresponds to the second argument in the original ordered stitch and $f$ is the flip bit. A positive integer closes the corresponding open seam, counting from the most recent and removing it from the pending list. This permits non-nested pairings and same-panel darts. In the program arm each opener additionally carries its directed rule. The compiler knows the two edge addresses and the rule as soon as the second edge is encountered. No coordinate or measured length is required. Missing partners, reused slots, malformed rules and incompatible shape counts cause rejection.

We cross links-first and shapes-first decoding with and without rules. All four use a shared instruction, the same image and panel name convention, and paired optimization settings. Both orders contain the same fields. The principal diagnostic is the difference between the rule effects under the two orders. We also compare the raw and solved outputs of each program model. A change between orders alone could reflect the benefit of seeing stitch topology earlier. The experiment remains separate from the reserved main comparison.

| Split | Designs | Original geometry tokens | New geometry tokens | Original program tokens | New program tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 10,000 | 17,545,377 | 12,414,669 | 18,847,916 | 13,984,855 |
| Validation | 500 | 825,849 | 585,524 | 887,611 | 659,935 |

All 10,500 targets round-tripped exactly in both arms and both orders. The order swap preserved token counts separately on every design. Program targets used 25.8% fewer training tokens than the original program serialization and 12.65% more than the new geometry-only targets. These counts exclude the common prompt. They do not measure runtime or model performance.

### How predictive are earlier rule labels?

We fit a count model without images using the 10,000 training designs. Given the reference panel names and the exact prior sequence of boundary actions, it predicts the next action, including end-of-panel decisions. A second predictor additionally reads the types and argument sides of previous openers. It never sees the current rule, future slots, continuous factors or coordinates. The baseline assigns one pseudocount uniformly across valid pointer indices and the six remaining symbols. Where the training prefix has multiple rule histories and the queried history is present, the second predictor uses its counts with four pseudocounts distributed according to the baseline. Otherwise both predictors coincide.

On the 500 validation designs, the additional history changed 178 of 40,124 decisions, correcting 129 and spoiling 49. The design-averaged accuracy gain was 0.243 percentage points (95% design bootstrap interval 0.161 to 0.327, 10,000 resamples, seed 1212). The average reduction in log loss was 0.0195 bits per decision. Among 111 structurally unseen designs only 3,574 of 12,906 decisions had an exact training prefix. The accuracy gain there was 0.089 percentage points. This diagnostic uses correct earlier decisions. It provides limited evidence of predictive information and does not measure image-conditioned generation, error propagation or successful sewing. No adapter comparison for this ablation has completed.

### How many fixed generations can local optimization recover?

We replayed the archived 453 image outputs with the reference declarations for matched stitches. For this diagnostic we held the correspondence fixed and tested directed errors at 3 mm. Arc endpoints and interior Bézier controls stayed fixed. Each movable vertex had an independent 10 mm L1 displacement limit. We relaxed shared vertices across edges to obtain an optimistic interval for each length. For straight edges we used the extrema of chord length. For Bézier edges the evaluator's positive weighted sum of speeds is convex in the endpoints. A supporting plane and the chord give lower bounds, and checking pairs of displacement vertices gives an upper bound. We certified failure only if the smallest possible directed error in the product of the two intervals exceeded 3.000001 mm. Passing this test does not establish feasibility.

Of 8,291 matched stitches, 1,496 exceeded tolerance before repair and 714 afterwards. The bound ruled out 454 of the remaining violations. One missing reference and one rejection counted as failures. Of 453 designs, 177 had complete correspondence, 121 also passed the directed check and at most 128 could do so under these restrictions. Requiring exact structure additionally reduced the three counts to 126, 86 and 91. Legacy T2 with complete correspondence also passed 121 designs but disagreed on four individual decisions. The upper bounds apply only to the directed metric on these fixed generations with the specified degrees of freedom. Changing the initial geometry, pairing or representation changes the question.

### Calibration with verbatim validation answers

How would a generator score if it reproduced the target exactly? We decoded the 500 validation answers from the full paired study, retaining all cases. Independent matching recovered all 14,266 stitched declarations with the same types, parameters and directed roles. The target constructor separately counted 142 equality relations on unstitched edges in 34 designs. None shared an edge with a stitch. The following results use reference answers directly and measure no image prediction ability.

| Validation designs | Count | T2 before | T2 after | Directed before | Directed after |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 500 | 282 | 448 | 289 | 462 |
| No flagged stitch | 419 | 282 | 406 | 289 | 419 |
| At least one flagged stitch | 81 | 0 | 42 | 0 | 43 |

The two checks passed together on 281 answers before the declared solve and 446 afterwards. Legacy T2 checks relative ease and can swap seam sides. The directed criterion uses the declared sides with a uniform 3 mm tolerance. Repeating the directed check on archived harvest geometry and its original parameters found 664 violations. Rounding only the parameters left the total unchanged. Decoding the full target introduced 10 violations and cleared 22 relative to the archive, leaving 652. Thus serialization accounts for few of the observed violations.

The harvest had previously tagged 300 stitches as uncertain or as having an unexplained program mismatch. These include 132 of the 135 residual violations after solving and all 104 certified impossible cases at stitch level. These tags partly depend on length discrepancies in the source. We use them as a sensitivity analysis. They cannot independently establish label quality. We keep the full denominator and the original primary comparison. Reproducing reference geometry and satisfying the declared relation can reward different coordinates, so we report fidelity alongside constraint satisfaction. The count tables can be reconciled with `python scripts/summarize_program_targets.py`.

### Secondary outcomes for the crossed validation experiment

For each design we record whether the initial generation parses, reproduces the exact cyclic structure, has complete reference correspondence and avoids a certified violation. The last three conditions together give an optimistic upper bound for directed success under the fixed solver budget. We replay the unrounded geometry and verify that its serialized output agrees with the saved solver trace. A successful directed repair requires exact structure, complete correspondence and every matched reference residual at most 3 mm. The same reference operations grade all interventions. Rejections and failed solves receive zero success for the affected method. For each outcome the interaction is the paired program-minus-geometry difference with links first minus the same difference with shapes first. We report gains and losses within each order. The deployment contrast compares predicted rules with equal-length repair. The raw contrast isolates changes before the solver. The eight-image pilot checks execution only.

### Are irreparable generated seams inherited from the reference?

For each matched stitch in the separate archived 453-image cohort, we traced the frozen correspondence to the reference edge addresses, respecting the declared direction. We assigned the pre-existing harvest flags first, then checked whether the unflagged reference itself met the directed tolerance. These attributes were unavailable to the generator and solver.

| Matched reference | Stitches | Initial violations | After declared solve | Certified impossible |
| --- | ---: | ---: | ---: | ---: |
| Flagged | 95 | 88 | 71 | 56 |
| Unflagged, above 3 mm | 205 | 164 | 34 | 4 |
| Unflagged, at most 3 mm | 7,991 | 1,244 | 609 | 394 |

Of the 454 certified violations, 394 mapped to unflagged reference seams within tolerance. This leaves a substantial discrepancy even after accounting for the condition of the target. Incorrect correspondence remains a possible explanation. As a narrower diagnostic, 91 outputs had exact structure, complete matching and only unflagged reference stitches within tolerance. Of these, 66 passed after the declared solve. At least one stitch was certified impossible in 23 of the remaining 25 designs. Changing the optimizer alone could recover at most two more designs in this subset. The subset depends on the output and cannot serve as the denominator for a generator comparison. Run `python scripts/summarize_reach_sources.py` to reproduce these counts.

### Does predicting a rule help forecast the other edge?

We tested a conditional task to separate the difficulty of identifying a relation from that of executing it. [SewFusion](https://arxiv.org/abs/2609.23548) examines the mismatch between training and generated topology contexts. [Casey et al.](https://arxiv.org/abs/2504.13178) study solver feedback for constraint prediction in CAD. Here we measure the effects of predicted context and independently test whether satisfying a relation preserves the intended length.

The probe receives the reference panel order and names, edge counts, stitch addresses and flip, plus the curve type and length of the earlier edge. It predicts a scalar length for the later panel without seeing its shape or an image. The data contain 257,390 cross-panel stitches in 10,000 training designs. Both ratio estimators skip three training anchors of zero length. The validation cohort contains 12,022 cross-panel stitches in 500 designs, including 11 zero-length targets. Within-panel stitches are outside this diagnostic. A joint hit requires both absolute target length error and directed reference residual at most 3 mm. This probe has no coordinate budget and measures neither panel closure nor full-pattern success.

We retrieve up to 31 examples nearest in anchor length among matches on all discrete inputs. On a miss we back off first to the names and local edge indices and then to names only. The direct predictor scales the anchor by the median observed length ratio. The rule predictor takes the most common directed relation class and its median parameter. For ease it initially picks the midpoint of the permitted interval in ratio space. A second version projects the direct estimate onto the nearest admissible length. For a long edge of length $L$ and ease bound $e$, the partner may lie anywhere in $[L/(1+e),L]$. When conditioning on a supplied class absent from the neighborhood we retain the direct estimate.

| Information and estimator | Length hits | Directed passes | Joint hits |
| --- | ---: | ---: | ---: |
| Direct ratio | 8,935 | 8,903 | 8,640 |
| Predicted rule, midpoint for ease | 8,261 | 9,198 | 8,223 |
| Predicted rule, nearest projection | 8,625 | 9,186 | 8,591 |
| Reference class and side, estimated parameter, projection | 9,208 | 9,885 | 9,178 |
| Full reference rule, projection | 11,218 | 12,022 | 11,218 |

Relative to the direct predictor, the mean paired change in joint hit rate across designs was −0.32 percentage points for the predicted projection (95% bootstrap interval −0.85 to 0.20). With reference class and direction the change was +4.26 points. With the full declaration it reached +18.62 points. These last two interventions use privileged information. For the 1,089 ease stitches, executing the full rule at the midpoint produced 445 joint hits, compared with 928 for projection. The exploratory choice of projection followed the initial midpoint experiment.

### Reusing a multiplier across panels

Can a completed seam supply the missing parameter? A prior panel pair becomes eligible only when both panels precede the one being predicted and its measured length ratio is at least 1.10. We associate a donor and recipient by their panel names and edge indices. We keep links observed at least eight times with at least 80% directional agreement. Geometry supervision requires the donor multiplier to reproduce the recipient length within 3 mm and the recipient long-to-short ratio to reach 1.10. Program supervision requires equal declared gather factors. The estimate uses the median of the oriented donor ratios, falling back to the direct predictor when no link fires.

| Source of previously completed lengths | Geometry supervision | Program supervision |
| --- | ---: | ---: |
| Reference partner lengths | 9,328 | 9,291 |
| Each method's own partner predictions | 8,603 | 8,594 |

The direct predictor achieved 8,640 joint hits. The program method corrected 664 and lost 13 relative to direct with reference history. With its own history it corrected 29 and lost 75. The design-averaged difference between program and geometry supervision with predicted history was −0.052 percentage points (95% paired interval −0.127 to 0.025). All methods still received true anchor lengths and topology. These results argue against unconditional reuse in the present estimator. They leave open whether image-conditioned generation can identify the initial multiplier. Tables in `reports/mate_forecast_500.csv` and `reports/mate_transfer_500.csv` include 10,000 design bootstrap replicates summarized by percentile intervals, seed 1212. The contrasts are exploratory.

### Do image features help recover the parameter?

We crossed two input conditions (pooled image descriptors or zeros) with two types of supervision on the same 10,000 training and 500 validation designs. The five geometry classes bin the measured ratio by direction and magnitude, with a 1 mm equality tolerance and a 1.10 large-ratio threshold. The program classes use the declared type and side. Both networks also predict a signed log length ratio and a scalar parameter conditional on class. We used identical architectures, initializations, shuffled design batches and 2,512 updates per fit. We retained the final model from each of three seeds. Images contribute 12 by 12 cells of grayscale darkness, contrast and gradient orientation counts. As in the preceding probe, every method receives correct structural context and the reference length of the first edge. The model does not generate the panel in this experiment.

| After projection, pooled over stitches and seeds | Length within 3 mm | Directed pass | Joint hit |
| --- | ---: | ---: | ---: |
| Geometry bins, zero input | 72.60% | 72.42% | 70.17% |
| Program, zero input | 71.04% | 75.48% | 70.73% |
| Geometry bins, image | 76.37% | 76.00% | 73.56% |
| Program, image | 74.41% | 79.60% | 74.08% |

The program model improved directed validity at a cost in length fidelity. For paired comparisons we give each design equal weight, averaging seeds within design. Against the projected image geometry control, the average joint improvement was 0.71 percentage points (95% design bootstrap interval 0.20 to 1.26). The change on the 111 structurally unseen designs was 0.66 points (−0.28 to 1.61). The estimated change was positive for equal seams (+1.11 points), with inconclusive differences for ease (−0.32) and gather (−0.91). Within the visual program model, projection alone improved the joint rate by 0.14 points (−0.16 to 0.42). The measurements do not isolate a reliable benefit of projection itself.

Aligned images improved the visual program model by 5.79 points over the same model with validation images shifted cyclically by one design, and by 3.18 points over the separately trained zero-input program model. While 87.94% of true gathers were identified with the correct direction, just 25.50% had both correct direction and absolute factor error at most 0.05. Replacing only parameters of correctly classified and oriented relations with their reference values improved the joint rate by 11.75 points. Replacing the remaining relation types and directions added 4.99 points. These diagnostic substitutions use information unavailable to the predictor. See [the reproduction protocol](../docs/visual-mate-study.md) and the [paired effects](../reports/visual_mate_contrasts_500.csv).

### Applying the relation heads to generated patterns

We reused the original camera views and free outlines and stitch pairings produced by the archived 4B image generator. The relation heads were trained separately. At inference they read generated structure and the first edge, with or without image features. The projection can move each endpoint by at most 10 mm in L1 distance. Correspondences for grading were frozen on the original output. One rejected prediction and one missing reference contribute zero passes, IoU and F1. Chamfer averages over the remaining 451. Reference declarations on matched seams are a privileged diagnostic.

| Treatment | T2 / 453 | Complete + T2 | Complete + directed | Exact topology + complete + directed | Panel IoU | Stitch F1 | Chamfer (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 100 | 75 | 72 | 51 | .7753 | .7625 | 15.308 |
| Equal lengths | 127 | 86 | 83 | 55 | .7721 | .7580 | 15.468 |
| Geometry, zero image | 101 | 77 | 75 | 52 | .7737 | .7579 | 15.346 |
| Program, zero image | 135 | 101 | 99 | 72 | .7742 | .7619 | 15.328 |
| Geometry, image | 104 | 77 | 76 | 53 | .7742 | .7538 | 15.324 |
| Program, image | 138 | 103 | 100 | 71 | .7740 | .7566 | 15.334 |
| Reference declarations | 151 | 121 | 121 | 86 | .7750 | .7528 | 15.287 |

Complete requires a one-to-one match covering both stitch inventories. The directed test checks each independently transferred relation at 3 mm, including the prescribed side. The exact test additionally requires the reference cyclic topology. Shape metrics recompute panel matching after motion, so stitch F1 can change with fixed connectivity.

With image features, program supervision gained 35 T2 passes and lost one against geometry supervision (+7.51 percentage points, paired 95% bootstrap interval 5.08 to 9.93). The complete directed comparison gained 24 and lost none (+5.30 points, 3.31 to 7.51). Compared with equality, the latter gained 20 and lost three (+3.75 points, 1.77 to 5.74). Relative to the unmodified output, mean panel IoU decreased by 0.00137 (interval −0.00207 to −0.00072). Relative to the image geometry control, changes in IoU (−0.00027) and stitch F1 (+0.00287) were small with intervals spanning zero. These intervals do not establish equivalence.

Only one additional design passed the complete directed test when adding images to the program head. Only 177 of 453 designs had complete correspondence, including seven of the 92 with reference topology unseen in the original generator training inventory. In that subset the image program head passed three and the image geometry head passed two. The [archive results](../reports/visual_archive_summary_453.csv) and [paired effects](../reports/visual_archive_contrasts_453.csv) support a difference between supervision schemes on fixed generations. They leave joint generation and coverage outside a component library unresolved. This development study does not use the reserved 2,000 inputs.

### Do recurring gather roles recover the intended amount?

Once the generator has drawn both sides, it is tempting to reuse a measured ratio across related seams. We learned pairs of recurrent roles from 10,000 training designs and applied them to the predicted gathers of the image program model. We kept every generated edge, stitch, predicted class and direction fixed before projection. We estimated a shared factor by minimizing the sum of absolute receiving-length residuals in each group. The [protocol](../docs/visual-mate-study.md) also specifies controls that exclude the target seam.

Among 1,031 matched reference gathers, the predictor recovered the class and orientation of 799. Its original amount was within 0.05 of the declaration on 255 of these. Using the target's own lengths achieved 206 hits. Sharing by geometry links achieved 203 and sharing by program links achieved 212. Averaged equally over the 192 designs with eligible gathers, program sharing reduced accuracy by 5.10 percentage points compared with the original prediction (95% paired design interval −9.88 to −0.52). The estimated difference between program and geometry sharing was 0.13 points (−1.37 to 1.49).

The [seam breakdown](../reports/bound_amount_attribution_453.csv) explains why aggregate violations are misleading here. Program sharing reduced total violations from 1,241 to 1,229, yet violations on correctly oriented gathers increased from 584 to 598. False gather predictions on equal and ease seams accounted for 11 fewer violations. Seams labeled as non-gathers by both sides accounted for another 15 fewer, even though their own instructions did not change. A joint solve can move endpoints shared with other edges. All seven variants passed the complete directed check on 100 of 453 inputs. These observations argue against replacing the predicted factor with the shared estimate after generation. They leave open whether sharing a parameter before drawing the affected edges would help.

## Generating an incidence graph before drawing the panels

We trained an auxiliary image model to predict panel presence, boundary occupancy and pairing scores. The input is a single pooled image descriptor. The vocabulary contains 75 names, 866 named binary masks and 2,318 pairs of named edge indices with flip. For each name, the sum of its selected mask indicators equals the presence indicator. For each address, the number of selected incident stitches equals the occupancy bit of the chosen mask. These linear constraints permit combinations absent from training. They do not create new local addresses. Under the original naming, the complete inventories of 496 of 500 validation targets, including 107 of 111 with unseen cyclic structure, were expressible.

This question differs from predicting correspondences on supplied contours, as in [AutoSew](https://arxiv.org/abs/2602.22052), and from recovering stitches after extracting implicit panels, as in [Cao et al.](https://arxiv.org/abs/2601.17740). We use the same local scores for three graph decoders. The first maximizes the score over entire training graphs. The second independently chooses a mask or absence at each name and then matches active addresses. The third jointly chooses all binary variables. The [experimental protocol](../docs/image-incidence-study.md) specifies the score and solver.

| Decoder | Panel graph / 500 | Merged runs / 500 | Exact / 500 | Exact on unseen / 111 |
| --- | ---: | ---: | ---: | ---: |
| Retrieve a training graph | 307 | 276 | 182 | 0 |
| Select masks, then match | 238 | 164 | 123 | 3 |
| Joint selection | 258 | 190 | 135 | 3 |
| Joint with learned equalities, exploratory | 264 | 194 | 139 | 3 |

The [sequential decoder](../reports/image_incidence_summary_500.csv) left 749 requested slots without partners across 218 designs. Joint selection filled every request and gained 15 exact matches while losing three (2.40 percentage points, paired 95% interval 0.80 to 4.00). All net gains were on seen structures. Against whole-graph retrieval the joint decoder lost 9.40 points (−12.40 to −6.60). On the unseen subset it produced 86 novel structures and recovered only three correct ones. Local feasibility and output novelty give weak evidence of recovering a requested design.

After inspecting errors, we [tied decisions](../reports/tied_incidence_summary_500.csv) that were always simultaneously present or absent across the 10,000 training designs. This imposed 928 equalities and excluded 110 previous predictions, none of which was an exact match. Reoptimizing recovered four seen structures and no further unseen structures. The equality restriction excluded two additional unseen targets under their given names. We retained the original joint graph for the drawing experiment.

### Executing relations on the generated incidence graphs

For each predicted boundary, local kernel regression estimates vertices and curve controls using visual similarity and agreement of neighboring stitch addresses. The two frozen visual ensembles then predict relations on the same generated geometry. Both use the earlier generated edge and image, and fall back to equality on within-panel seams. We recompute shape and pairing metrics after projection while grading seam constraints with the original correspondence. All 500 predictions parsed. Three had no independent match and remained in the denominator.

| Treatment | T2 | Complete + T2 | Complete + directed | Exact + complete + directed | IoU | Stitch F1 | T1 failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw | 47 | 38 | 33 | 25 | .6815 | .6749 | 24 |
| Equal | 64 | 48 | 46 | 30 | .6801 | .6733 | 72 |
| Visual geometry | 59 | 47 | 43 | 31 | .6817 | .6703 | 52 |
| Visual program | 82 | 65 | 60 | 46 | .6816 | .6760 | 55 |
| Matched declarations | 84 | 72 | 72 | 55 | .6819 | .6676 | 44 |

Compared with the geometry head, the program head gained 23 T2 passes and lost none (+4.60 percentage points, paired design interval 2.80 to 6.60). For complete directed success it gained 18 and lost one (+3.40 points, 1.80 to 5.20). Compared with equal-length repair, the latter difference was +2.80 points (1.20 to 4.60). Program versus geometry improved stitch F1 by .00576 (.00154 to .01004), while the panel IoU difference was −.00004 (−.00025 to .00015). The program head fixed 813 original violations and introduced 41. Equality fixed more (941) and introduced more (141). Fewer violations in aggregate did not guarantee more complete garments passed.

The [full comparison](../reports/incidence_rules_summary_500.csv) and [paired effects](../reports/incidence_rules_contrasts_500.csv) isolate relation supervision after geometry generation. Of 130 complete correspondences, at most 80 could satisfy the independent directed check under the endpoint restrictions. Among 111 unseen targets only four had complete correspondence. Each contained at least one certified violation beyond this budget. All five treatments failed on all 111 for complete directed success. Any improvement on this subset requires changing an earlier output or the solver's degrees of freedom. The effect of training one model to generate both the graph and the geometry remains open.

### Protecting cut geometry while solving a predicted program

The default line search introduced T1 failures on 31 previously passing designs. We explored two additional policies, each using the same initial endpoint step and the same 10 mm L1 limit. The first reduces the step globally until the predicted seam checks and cut checks both allow it. The second uses independent scales for components of coupled endpoints, reducing steps on affected panels if the assembled outline introduces a new cut failure. The policies never see reference declarations.

| Step acceptance | T1 failures | Newly failing designs | Fixed seams | Newly failing seams | Remaining violations | T1 + complete directed passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 55 | 31 | 813 | 41 | 2,701 | 60 |
| Global cut check | 24 | 0 | 756 | 40 | 2,757 | 60 |
| Local cut check | 23 | 0 | 1,107 | 48 | 2,414 | 60 |

The local policy reduced the average number of independent violations by 0.574 per design relative to the original (95% paired interval 0.418 to 0.744 fewer). The count decreased for 103 designs and increased for 20. Seven more previously passing seams failed. Mean IoU changed by −.00011 and stitch F1 by −.00069. The paired intervals for both included zero. Every policy passed exactly the same 60 designs on the combined endpoint. The [outcomes](../reports/cut_guard_summary_500.csv) and [differences](../reports/cut_guard_contrasts_500.csv) support local cut protection on this development sample. They provide no evidence of additional complete successes.

## Attaching programs to archived image generations

We applied a second-stage relation predictor to 453 previously analyzed image generations, preserving the original geometry for projection. Matching was fixed before the solver ran. Of 11,418 generated seams in evaluable inputs, 8,291 had a matching reference declaration. Unmatched seams use the evaluation protocol's equality fallback. Only 177 designs had complete correspondence. We report the protocol T2 result, a stricter result requiring complete correspondence, and a further check that enforces the declared direction. One missing reference and one rejected generation remain in every denominator. The predictor rejected 59 additional outputs. Failures score zero for success, IoU and F1.

| Method | T2 | Complete and T2 | Also directed | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|
| Original | 100 | 75 | 72 | .7753 | .7625 |
| Equality | 127 | 86 | 83 | .7721 | .7580 |
| Predicted | 137 | 105 | 101 | .6835 | .6983 |
| Matched declarations, privileged | 151 | 121 | 119 | .7750 | .7528 |

Relative to equality, prediction gained 21 T2 passes and lost 11. The difference was 2.21 percentage points (95% paired bootstrap interval −0.22 to 4.64). The stricter complete endpoint gained 20 and lost one. Across all inputs the predictor reduced IoU by .0886. Among the 392 designs evaluated successfully by all arms the IoU difference was +.0028. This conditional result excludes the predictor's failures. Replacing only the ratios of correctly directed predicted gathers with their matched declarations increased T2 from 137 to 141. Better ratios alone cannot restore a missing seam or an invalid program. These [archived outcomes](../reports/bridge_summary_453.csv) and [contrasts](../reports/bridge_contrasts_453.csv) concern a fixed geometry generator on development data. The primary paired study requires fresh inputs and comparable training budgets.

## Coupling coordinate estimation across panels

For 111 development designs whose cyclic sewing structure was unseen in training, we supplied the true panel inventory, edge counts, pairing and flips. Even with these inputs, 1,003 of 4,716 named seams were outside a conservative endpoint motion bound on the initial drawings. Of these, 949 passed on the reference geometry. We therefore let the seam program influence the initial drawing by jointly fitting panel interpolation weights. Every method subsequently had the same 10 mm endpoint allowance. The new drawing stage adds a separate motion budget. See the [protocol](../docs/image-incidence-study.md) for the input restrictions and paired replay.

| Relation source | Independent final violations | Joint draft violations | Joint final violations | All named seams pass | Also passes cut checks |
|---|---:|---:|---:|---:|---:|
| Equality | 2,362 | 1,496 | 1,316 | 9 | 9 |
| Geometry supervision | 2,421 | 1,587 | 1,389 | 2 | 2 |
| Program supervision | 2,427 | 1,532 | 1,369 | 10 | 10 |
| Reference declarations, privileged | 2,351 | 1,158 | 839 | 19 | 18 |

For program supervision, joint drawing reduced final violations on 108 designs and tied on three. Within the joint budget, program supervision gained eight complete passes over geometry supervision and one over equality, with no losses on either comparison. Equality produced 53 fewer violations in aggregate. Program supervision incurred an average of 0.48 additional violations per design relative to equality (95% paired interval −0.30 to 1.30). Thus the [results](../reports/coupled_summary_111.csv) and [paired comparisons](../reports/coupled_contrasts_111.csv) support further investigation of joint drawing. They leave the benefit of learned declarations over a simple equality rule uncertain. Supplied connectivity removes a central source of generation errors.

We independently rematched all 888 solved drawings. With program supervision, coupling increased mean IoU from .6586 to .6657 and reduced mean Chamfer from 25.18 to 24.73 mm. Relative to coupled equality, the program improved IoU by .0102 (95% paired interval .0046 to .0161) but reduced stitch F1 by .0355 (−.0623 to −.0092). All input pairs and flips were fixed. Changes in F1 therefore measure sensitivity of geometric correspondence to the new outlines. The [shape scores](../reports/coupled_shapes_111.csv) and [paired estimates](../reports/coupled_shape_contrasts_111.csv) show why both evaluations are needed.

## Coupling drawings when the image model predicts connectivity

We next removed the supplied panel and stitch graph. The image decoder and two relation heads stayed fixed. Among 500 validation designs, 130 had complete correspondence on the common draft, three had none, and 8,907 stitches had a matched declaration. We held these assignments fixed through the drawing and endpoint steps. All 1,500 coupled drawings decoded and ran to completion.

| Drawing | Supervision | T2 | Complete directed | Failed cut checks | Matched violations |
|---|---|---:|---:|---:|---:|
| Independent | Equality | 64 | 46 | 72 | 2,673 |
| Independent | Geometry | 59 | 43 | 52 | 2,714 |
| Independent | Program | 82 | 60 | 55 | 2,701 |
| Coupled | Equality | 107 | 63 | 57 | 1,300 |
| Coupled | Geometry | 87 | 54 | 40 | 1,387 |
| Coupled | Program | 117 | 74 | 40 | 1,242 |

At the same coupled drawing budget, program supervision gained 30 T2 passes and lost none relative to geometry supervision. Relative to equality, it gained 24 and lost 14, a difference of 2.0 percentage points (95% paired bootstrap interval −0.4 to 4.4). The complete directed difference was 2.2 points (0.2 to 4.2). All complete directed passes also passed the cut checks. Of 111 unseen structures, only four had full initial correspondence. Coupled equality and coupled program supervision both passed two. The [frozen results](../reports/coupled_image_summary_500.csv) and [contrasts](../reports/coupled_image_contrasts_500.csv) describe performance under the original assignment. Assessing whether the new shapes preserve that assignment requires rematching the final drawings.

### Why archived programs were rejected

In the separate archived study, 46 of the 59 rejected responses inherited repeated use of an edge in the input stitch list. Among the remaining 13, twelve had the wrong number of relations and an address discrepancy, and one failed JSON parsing. The [address audit](../reports/bridge_addresses_453.csv) and [collision breakdown](../reports/bridge_connectivity_453.csv) distinguish pair identity from edge reuse. A shared rejection rule for all arms retained the 453 inputs and left every T2 count unchanged. With this additional check the predicted-minus-equality IoU difference narrowed from −.0886 to −.0155 and F1 from −.0596 to −.0077. This [sensitivity analysis](../reports/bridge_gate_453.csv) and its [paired intervals](../reports/bridge_gate_contrasts_453.csv) isolate an evaluation asymmetry. The original archived scores remain unchanged.

### Does the improvement survive a new correspondence?

We reconstructed and rematched 3,000 solved outputs across the six conditions. All 340 complete directed successes across conditions kept their original ordered reference edge pairs, passed the newly transferred declarations and passed the cut checks. For coupled program supervision, all 74 successes survived. Other outputs did change correspondence. Across all 500 program-conditioned joint drawings, 7,800 of the original 8,907 matched seams retained their reference, 650 lost a match and 457 switched reference or orientation. Another 640 acquired a match. Counting matches alone would hide most of these changes.

| Coupled method | Stable complete passes | IoU | Stitch F1 | Chamfer (mm) |
|---|---:|---:|---:|---:|
| Equality | 63 | .6751 | .6694 | 22.10 |
| Geometry supervision | 54 | .6845 | .6708 | 21.45 |
| Program supervision | 74 | .6845 | .6706 | 21.47 |

Relative to coupled equality, program supervision gained .00936 IoU (95% paired interval .00696 to .01183) and .00120 stitch F1 (−.00854 to .01076). Relative to geometry supervision, the intervals for both included zero. The [rematched scores](../reports/coupled_image_shapes_500.csv) and [paired contrasts](../reports/coupled_image_shape_contrasts_500.csv) support the complete-pass comparison for the sampled development population. The two stable successes on unseen structures provide little evidence of generalization.

### Where the image model loses structure

We examined whether a repeated edge in an archived stitch list could stand for a longer edge joined to several shorter ones. [Cao et al., Section 3.3](https://arxiv.org/pdf/2601.17740) use fractional subdivision to turn multi-edge matches into pairwise seams. We tested a restricted combinatorial condition. Split each endpoint into as many consecutive segments as there are incident stitches, retaining all links, flips and free edges. Only three of 46 archived cases could match the reference seam count and multiset of panel edge counts. Across their 24 possible local orders, none matched the reference cyclic structure. This [bound](../reports/bridge_subdivision_46.csv) leaves open methods that also revise links or panel segmentation.

In the separate image study, the training vocabulary contained every required local factor under its original name for 107 of 111 unseen designs. The decoder recovered only three complete cyclic structures. Supplying the correct panel names raised this to four. Supplying the edge counts as well raised it to nine. Supplying the complete set of active boundary positions raised it to 13. One unsolved design remained in the denominator. The [interventions](../reports/image_inventory_500.csv) isolate a substantial remaining partner-selection problem.

We therefore estimated candidate pair probabilities conditional on the active boundary positions of the two panels. We combined counts from training with the original image probability, giving it the weight of eight observations. Keeping the image-predicted positions fixed, reranking recovered 154 of 500 structures compared with 135 previously (25 gains and six losses). All changes in exact recovery occurred on seen structures. Among unseen designs the number of correct named pairs decreased from 2,869 to 2,843. With correct positions supplied, the same reranking increased exact recovery from 200 to 394 overall and from 13 to 54 on unseen structures. These [paired counts](../reports/conditional_pairs_500.csv) motivate testing joint selection of boundary positions and partner links. Exact structure recovery alone cannot establish the quality of the final sewn design.

### How often does better partner selection survive drawing?

On 500 development images, reranking partners with the boundary positions held fixed increased T2 passes from 117 to 128 in the coupled program arm. Eighteen designs gained a pass and seven lost one. Requiring complete directed agreement, stable correspondence after drawing and a valid cut reduced the counts to 74 and 81 respectively, with seven gains and no losses. The paired difference was 1.4 percentage points (95% bootstrap interval 0.4 to 2.6). Mean stitch F1 rose from .671 to .700 while mean panel IoU changed by .00015. On 111 unseen structures, both methods retained two stable passes and cutting failures increased from 12 to 18. Each method established its own initial correspondences. The [paired comparison](../reports/reranking_outcomes_500.csv) uses designs as the sampling unit. We report the [initial](../reports/reranked_summary_500.csv) and [rematched](../reports/reranked_shapes_500.csv) checks separately.

Jointly selecting the boundary masks and conditional partners recovered 165 structures, with one failed search in the denominator. Against fixed-mask reranking, this gives 16 gains and five losses (2.2 percentage points, paired 95% interval 0.4 to 4.0). Mean named-pair F1 declined from .669 to .667. Of the 111 unseen structures, only 52 retained every required named factor after candidate filtering. Exact recovery rose from three to four. This [coverage audit](../reports/joint_boundary_summary_500.csv) limits the inference we can draw from the [aggregate gains](../reports/joint_boundary_contrasts_500.csv).

### Editing a generated gather

The original coupled program arm produced 18 stable passes with a predicted gather. We increased the first proposed ratio by 5%. All 18 edits based on the prediction and 13 based on measured arc lengths met the target. All 54 [DXF exports](../reports/image_gather_edit_18.csv) including the unchanged inputs passed readback. Every selected reference ratio was 1.1. Using that training mode also passed all 18 after editing.

We therefore added an exploratory [audit of all 500 designs](../reports/image_edit_targets_500.csv). Of 326 proposals, 165 lacked a match and 20 had the wrong type or direction. Of the 141 correct targets, eight already met the edited tolerance. Local success required meeting the independent edited target without introducing another matched seam failure or cutting defect. Prediction, measurement and the training mode achieved 51, 43 and 39 successes respectively. Among the 93 targets away from the mode, counts were 12, 11 and two. The small difference between prediction and measurement in this subgroup leaves the value of learned ratio variation uncertain.

We also simulated the first and last selected designs and their matched references. DXF readback and simulation were separate paths from the same pattern. All four versions of the first garment fell off the procedural body, including the reference, despite mean final seam gaps below .14 mm. For the second garment, maximum gaps ranged from 21.5 to 37.0 mm. None of the [eight runs](../reports/image_edit_assembly_2.csv) converged in 240 frames. These controls require us to resolve placement and contact failures before attributing downstream outcomes to the learned geometry.

### Can a larger search pool resolve the remaining structural errors?

Each supported reference gives a complete assignment whose conditional score can be evaluated without running a larger search. For 149 designs the full vocabulary supported the named assignment but the candidate filter excluded it. In 147 cases the reference scored strictly below the stored feasible solution, one scored higher and one search failed. Among the 55 unseen designs in this group, 54 scored lower and one failed. With unchanged scores, adding candidates preserves the current feasible solution. An exact maximizer therefore cannot select any of those lower-scoring assignments. The [bound](../reports/boundary_objective_500.csv) concerns named assignments. Of 165 cyclic matches, 41 used a different named assignment, so an equivalent cyclic structure could still win.

### Which joins benefit from a predicted rule?

On the same conditional graph and with identical drawing and projection budgets, the [program and equality arms](../reports/joint_drawing_results_500.csv) each passed T2 on 138 of 500 development inputs. Their successes differed on 50 designs, split evenly. The stricter endpoint required a complete directed pass, the same seam identities after rematching, and a valid cut. The program passed 86 designs and equality passed 78. Eighteen designs gained a pass and ten lost one. The difference was 1.6 percentage points (paired 95% interval −0.4 to 3.8). Mean IoU increased by .00845 (.00585 to .01113). Against the geometry-supervised head, which attained 65 strict passes, the program gained 24 passes and lost three (4.2 percentage points, 2.2 to 6.2). All estimates use paired development images, including the failed search. On the 111 unseen structures, both program and equality achieved only three strict passes. The [paired intervals](../reports/joint_drawing_contrasts_500.csv) are exploratory.

In the 18 strict wins for the program, all 36 matched seams that failed only under equality were reference gathers whose type and direction were predicted correctly. All ten strict losses contained reference ease. Of the 16 seams that failed only in these program outputs, ten were ease seams with the correct predicted type and direction. These [discordances](../reports/joint_disagreements_500.csv) suggest different failure modes. Equality can erase a required gather. An uncertain ease bound can admit an excess length that fails the reference even when the side is correct. We therefore test whether tightening predicted ease to equality helps while retaining the predicted gathers. Equality belongs to both possible directed ease intervals. It can still remove useful fullness, so we separately measure the error in the signed difference of the two arc lengths against the matched reference.

### Joint image prediction and the scope of the generation claim

[Wang et al.](https://arxiv.org/abs/2607.21213) recover connections from supplied panels. [Cao et al.](https://arxiv.org/abs/2601.17740) generate implicit panel fields and infer stitching from extracted boundaries. Our development experiment asks whether training a shared image encoder to anticipate the type, direction and amount of construction intent also changes the topology it selects. Both arms predict the presence of each panel name, a categorical boundary mask conditional on presence, and link probabilities. Each proposed link indexes an embedding that combines with the shared image features to predict its intent. The two arms use the same initialization, model size, training order and update count. One receives labels computed from arc lengths. The other receives program declarations. Both use the existing named local vocabulary and interpolate initial contours from training data. This limits what the experiment can establish about free-form generation.

Of 500 images, the program-supervised model recovered 130 exact cyclic structures against 125 for geometry supervision (19 gains and 14 losses). After partner reranking both recovered 149, with 12 gains and 12 losses. Each recovered three of 111 unseen structures after reranking. The [structure counts](../reports/joint_intent_structure_500.csv) and [paired differences](../reports/joint_intent_structure_contrasts_500.csv) provide little evidence for a gain in structure recovery from program supervision.

### Short free-form decoding runs

With 16 updates on 128 training designs, the [4B pilot](../reports/stitch_counts_4b_8.csv) passed T2 on none of eight validation images in either arm. Three geometry and five program outputs stopped inside the first panel's vertex list after 752 to 838 complete coordinate pairs. The largest training panel had 31 vertices. The [8B pilot](../reports/stitch_counts_8b_8.csv) passed one image in the geometry arm and two in the program arm. Each passing image had a single matched seam. Recomputing only the redundant panel and stitch counts from complete generated lists raised the geometry counts to one and two respectively, with no program gains. Neither model produced a complete match in either arm. These brief runs test the generation pipeline and give no estimate of performance after full training.

### Ease feasibility versus realized fullness

We tested interval tightening on the same 500 development images. Holding the proposals fixed, we replaced each predicted ease by equality during drawing and projection. We could reuse the program solution if there was no predicted ease and the equality solution if there was no predicted gather. The 123 mixed cases required a new solution. Tightening increased T2 passes from 138 to 153 and stable complete passes from 86 to 98. None of the previous passes was lost. On 111 unseen structures the stable count remained three. The stable increase was 2.4 percentage points (paired 95% interval 1.2 to 3.8).

Measured fullness told a different story. We evaluated 666 frozen reference ease matches on 188 designs valid in all three arms. For each seam we computed the absolute error in the signed difference of the two arc lengths relative to the corresponding reference edges. Averaging first within designs, the error rose from 9.701 to 13.519 mm, a paired increase of 3.818 mm (3.211 to 4.425). Mean panel IoU changed by only −.00028. The [arm totals](../reports/tightened_ease_500.csv) and [paired differences](../reports/tightened_ease_contrasts_500.csv) show that a global contour score can miss this local loss of fullness. We keep the original interval model as a control. These comparisons were chosen after inspecting development failures.

### Generating anonymous panel boundaries

We remove the named panel and seam vocabulary by traversing each contour once. Each edge is free, opens a seam or closes one pending seam. An opener records orientation, ordered side and an optional rule. A closure addresses a live pointer by recency and removes it. An anonymous index identifies each panel. The model predicts geometry and curve parameters on the resulting edge sequence. This formulation permits new contour sizes and partner assignments within the event and pointer budgets. It retains the original ordering conventions of the training files.

The [paired training protocol](../docs/anonymous-pattern-study.md) verifies both supervision sources against the same sequence of images, actions and coordinates. For 10,000 training designs, 843,748 actions recovered 301,662 directed stitches with up to 43 simultaneously open pointers. An early [128-design pilot](../reports/anonymous_decode_pilot_32.csv) produced no complete sequence on 32 validation images in either arm. Even after illegal actions were masked, both models exhausted the 320-step budget on all inputs. The grammar rules out reusing an endpoint but cannot ensure that a weak model will close its pending seams.

### Full training removes most syntax failures, with limited structural recovery

After 18 epochs on 10,000 designs, the [geometry-supervised and program-supervised models](../reports/anonymous_decode_500.csv) yielded 483 and 480 parseable predictions on the 500 validation images with unmasked greedy decoding. Restricting actions to legal transitions increased these counts to 493 and 498. The remaining seven and two designs exhausted the event budget. Exact cyclic recovery stayed at 132 and 131 with either decoding policy. Thus the additional parseable predictions did not recover additional exact targets.

The program model generated 104 designs whose topology was absent from the training set. On the 111 inputs with unseen reference topology, the same model produced 56 novel graphs. It recovered the panel count on 28 inputs, simple panel adjacency on 14 and cyclic order with consecutive free edges collapsed on eight. Neither model recovered any of the 111 exact unseen graphs. We report [coverage and recovery](../reports/anonymous_structure_500.csv) separately with [paired differences](../reports/anonymous_structure_contrasts_500.csv).

We asked whether the [first eight beam entries](../reports/anonymous_beam_500.csv) contained the target. Among 500 images, at least one completed entry matched on 226 geometry and 232 program inputs. Selecting by cumulative log probability recovered 130 and 124, while selecting by average log probability recovered 135 and 130. The gap leaves room for improving candidate selection on familiar structures. Only three and four of the 111 unseen references appeared anywhere in the respective final beams. Ranking these particular candidates cannot resolve the coverage problem. The [candidate comparisons](../reports/anonymous_beam_contrasts_500.csv) include unfinished searches as failures.

### Reserving a margin at projection

For the original conditional graph study, we retained the predicted ease and the coupled drawing. We adjusted only the upper bound used in the final local projection. Given a receiving edge of drawn length B and an upper bound e, the internal bound is max(0, (1+e)B/(B+3) − 1), with lengths in mm. If the receiving edge stays fixed and this bound is positive, a 3 mm numerical tolerance permits exactly the excess specified by the original upper bound. We check the moved geometry against the independent declarations.

On the same 500 development inputs this [projection variant](../reports/ease_margin_500.csv) increased T2 passes from 138 to 144 and stable passes from 86 to 89, with no losses on either endpoint. The paired stable difference was 0.6 percentage points (95% interval 0 to 1.4). The mean per-design error in signed excess changed from 9.701 to 9.660 mm on the 188 designs with matched ease, with a [paired change](../reports/ease_margin_contrasts_500.csv) of −0.041 mm (−0.131 to 0.046). The stable count on unseen structures stayed at three. In contrast to eliminating all predicted ease, the margin retained similar measured fullness in this sample. Its generality remains open.

### Where the anonymous plans diverge

We compared the first deviation from each ordered reference stream with the length of its longest prefix found in any training record. Among 111 novel topologies, only three consisted entirely of previously observed connected components. At the scale of one panel, 104 designs used only previously observed boundary rings. This weaker test retains free edges, self-pair offsets, stitch orientation and repeated neighbour identity, while leaving the destination edge on a different panel unspecified. These [support counts](../reports/anonymous_prefix_500.csv) motivate testing how local decisions compose across panels.

The first deviation preceded the first unsupported action in 107 geometry-supervised and 108 program-supervised cases. Different serializations can describe the same structure. For example, on all 500 inputs the program model matched 88 complete action streams and 131 cyclic structures. Under the reference history it missed [1,011 of 12,906 actions](../reports/anonymous_prefix_events_500.csv) on unseen structures, rising to 2,431 after a cyclic shift of the input images. Even with aligned images and a correct history, 60 of the 111 decisions at the first unsupported transition were wrong. This intervention measures sensitivity to image evidence with the previous decisions supplied.

### Can local action retrieval recover new structures?

We froze both networks and compared [three decoding conditions](../reports/anonymous_vote_500.csv). Each current panel can draw next-action votes from 32 nearby training images, with agreement on the local prefix and the live-seam count. We also retained the original greedy path and shifted only the retrieval query to the preceding image. The [protocol](../docs/anonymous-pattern-study.md) specifies the mixture and legal mask.

Aligned votes changed at least one decision for 107 geometry and 117 program designs. Geometry gained six exact structures and lost five. Program supervision gained nine and lost six. The [paired intervals](../reports/anonymous_vote_contrasts_500.csv) for both net changes include zero. All gains occurred on seen structures. On unseen structures both models remained at 0/111, and the program model's matches after merging consecutive free edges fell from eight to six. In this setting, retrieving local actions did not recover a single correct novel combination.

### Parallel prediction of panel boundaries

We replaced the serial edge-history input with parallel panel queries indexed by position and predicted count. Edge embeddings score potential partners symmetrically. Free edges have diagonal scores. Subtracting the two free-edge scores from the sum of reciprocal partner scores gives each candidate stitch its weight. Maximum-weight matching permits self-panel seams and prevents an edge from entering multiple seams. The [training protocol](../docs/parallel-panel-study.md) separately tests pure geometry and pairing, measured relation supervision and program supervision. Drawing uses soft partner predictions. Relation and flip heads are queried at the selected endpoints before projection.

In a [32-image interface pilot](../reports/slots_scores_pilot_32.csv) after 24 updates per network, 28, 31 and 30 drawings parsed in the three arms, respectively. No design matched all required seams. The plain arm had one raw T2 pass. Inspection of that design showed four predicted stitches, twelve reference stitches and one transferred match. It also failed the cut check. Therefore a pass on the evaluated seam conditions can coexist with a severe coverage error. We retain the original T2 endpoint and report complete correspondence, directed residuals and stability after rematching alongside it.

[Giving the true panel lengths](../reports/slots_layouts_pilot_32.csv) did not recover a complete cyclic graph in the pilot. Even at the supplied reference partners, neither learned head identified an ease or gather type among the [260 non-equality seams](../reports/slots_relations_pilot_32.csv). The pilot demonstrates an evaluation failure mode and provides no evidence of improved manufacturability.

### What counts as a passing garment?

We held the final vertices fixed and replayed the same seam checks with the delivered relations and with independently transferred intent. In the [parallel pilot](../reports/t2_sources_summary_pilot_32.csv), 25 program outputs and five plain raw outputs passed when checked against their delivered relations. Requiring even one matched reference declaration reduced these counts to zero and one. Neither arm achieved full correspondence. The [program-use audit](../reports/program_use_slots_pilot_32.csv) showed why this comparison is misleading. Every predicted relation was equality. All 30 accepted program drawings ended at the same coordinates as an equality-only projection. The apparent advantage on the delivered checks therefore provides no evidence for learned non-equality rules.

### Which repairs did the program change?

We next reused a separate 500-image development study with a named panel inventory. Both projections started with identical generated drawings and seam addresses. Each allowed 10 mm of vertex displacement in the L1 norm. The learned program requested non-equality on 429 designs and changed the final coordinates relative to equality on 385. Among 3,417 such predicted seams, 1,583 had a reference match and 1,310 matched the type and side. The remaining 1,834 had no matching declaration. These [counts](../reports/program_use_conditioned_summary_500.csv) do not establish amount accuracy.

Stable cut success rose from 49 to 61 of 500, with 17 gains and five losses. The paired difference was 2.4 percentage points with a 95% bootstrap interval of 0.6 to 4.2. All net gains came from seen topologies. Both arms remained at zero among 111 unseen topologies. Mean panel IoU increased by 0.001607 and the interval for stitch F1 crossed zero. The [paired analysis](../reports/program_use_conditioned_paired_500.csv) compares two repair rules on the same drawings and is separate from training a joint generator.

The design-level improvement coexisted with a small net loss at the seam level. Across 9,242 matched seams, 349 passed only with predicted rules and 356 only with equality. Looking at the [unsolved drawing](../reports/conditioned_switches_500.csv) separates 224 additional repairs from 125 initially passing seams protected by the program. In the other direction, the program missed 330 equality repairs and damaged 26 initially passing seams. In 261 of those 330 missed repairs, both solvers and the independent declaration agreed that the seam should be equal. An unchanged local rule can still yield different outcomes when other rules alter the shared optimization.

### Exchanging panels between two projection candidates

The [panel exchange procedure](../docs/intent-source-replay.md) starts with the program solution and uses an equality-only solution as a second candidate for each panel. It evaluates each predicted seam under the possible combinations of its two panel choices. Changing one side can require a change of the other. We follow these implications from each unsatisfied predicted equality and reject conflicting combinations. We require a strict decrease of the predicted failure set, preserve the displacement bound from the original drawing and reject any new cut issue on a replaced panel. Reference information enters only after selection. This procedure costs a second projection and a discrete search.

On the conditioned generator, 112 panels changed in 46 designs. The [fixed correspondence audit](../reports/panel_exchange_summary_500.csv) found 79 additional reference repairs, including 67 that the equality projection had achieved and the program solution had missed. No new reference failure appeared on the fixed matches. Stable cut passes rose from 61 to 63. The [paired interval](../reports/panel_exchange_paired_500.csv) for this increase spans zero to one percentage point.

We repeated the algorithm on a separately trained joint generator with the same development images. Its [independent drawing and projection results](../reports/joint_intent_summary_500.csv) show 47 stable passes for equality and 64 for the predicted program on the program model's own starting drawings. There were [17 gains and no losses](../reports/joint_intent_contrasts_500.csv), a difference of 3.4 percentage points with a 95% interval of 2.0 to 5.2. [Program predictions](../reports/program_use_joint_500.csv) requested non-equality in 429 designs. Only three of 111 unseen designs had complete initial correspondence and one passed the stable check with either projection. With the larger coupled drawing budget, equality and predicted rules gave 119 and 118 T2 passes and 70 and 80 stable passes, respectively. The two endpoints can rank the methods differently.

Panel exchange changed 64 panels across 37 joint-model drawings and [repaired 39 additional matched seams](../reports/joint_exchange_summary_500.csv), with no new violations on the fixed matches. The [stable count remained 64](../reports/joint_exchange_paired_500.csv). The [median time](../reports/joint_exchange_timing_500.csv) for both projections and exchange was 30.65 ms, with a 95th percentile of 84.39 ms, excluding image inference and independent assessment. The improvement in local seam satisfaction repeated across the two generators. The gain in complete garments did not. Both models use named panel inventories. These tests do not demonstrate generalization to unrestricted topology.

### Topology limits of the anonymous generator

On [500 development images](../reports/layout_control_summary_500.csv), a serial model recovered 131 exact graphs and a parallel edge matcher recovered 75. Neither recovered any of the 111 structures absent from training. Giving the parallel model the panel count left this number unchanged. Giving it every panel's edge count in reference order raised it to 14. With these addresses fixed, partner F1 averaged 0.761, falling to 0.420 when we shifted the images by one position. These interventions supply privileged information and bypass geometric correspondence.

We trained a separate image model to predict the ordered edge counts autoregressively and kept the three drawing and matching heads frozen. It recovered [141 ordered vectors](../reports/layout_greedy_500.csv), all represented in training. The program model gained 14 exact graphs and lost four. The plain model recovered 95 graphs overall compared with 85 for the program model. Neither recovered an unseen graph. Improving familiar layouts did not establish broader design coverage.

We then retained eight length sequences at each of the eight most likely counts. For the 111 unseen graphs, this [64-candidate diagnostic](../reports/layout_beam_500.csv) included the target panel count on 105 images, the unordered edge counts on 27 and the ordered vector on 21. Only ten of 88 ordered vectors absent from training appeared in the lists. The highest scoring retained candidate recovered none of those ten. Both proposal coverage and selection therefore limit this model. List coverage uses the target for retrospective inspection and cannot be scored as single-output generation.

### Do executable relations help on serial free-form drawings?

We used independent reference transfer to grade the same initial geometry under several relation choices. On 500 development inputs the masked serial program generator produced 498 valid drawings with 147 complete correspondences. [Equality projection](../reports/anonymous_solver_summary_500.csv) gave 30 independent T2 passes and 18 stable directed passes. Program predictions gave 36 and 24, respectively. For stability there were [seven gains and one loss](../reports/anonymous_solver_contrasts_500.csv), all among structures observed in training. The paired difference was 1.2 percentage points with a 95% bootstrap interval from 0.2 to 2.4. Only eight pairs differed. An exploratory two-sided exact test on these discordant pairs gives p = 0.0703. The separate model trained with measured-length auxiliary labels reached 39 independent T2 passes and 25 stable directed passes with equality alone. Changing the generator therefore changes the comparison. These results concern the 500 development images and do not replace the proposal's reserved experiment.

### When fragments form the right graph

A fragment ends at a panel boundary and exposes an ordered list of unfinished seam references. A second fragment that expects the same number of live references can close them by relative index. We test this operation as a retrieval-based diagnostic of compositional structure. [GarmentGPT](https://proceedings.iclr.cc/paper_files/paper/2026/hash/34b70ece5f8d273fd670a17e2248d034-Abstract-Conference.html) uses discrete latent codes for boundary curves. Here the fragments carry explicit stitch actions. The continuous drawing and executable seam relations are predicted after selecting the action sequence.

Of 111 structures absent from training, [63 could be assembled](../reports/fragment_support_500.csv) from a training prefix and suffix in source order. Restricting the search to the 256 nearest image embeddings left 34. Shifting the images left five. With a budget of 64 candidates, ranking fragment pairs by the two donor ranks retained one correct unseen graph. Recomputing the panel counts and edge-count likelihoods for each proposed join [retained three](../reports/fragment_screen_paired_500.csv). The frozen decoder chose one. Across all 500 images, intact retrieval recovered 136 graphs and the screened mixture recovered 141, with 11 gains and six losses. The mixture had lower list coverage overall (303 versus 344) and used extra computation for screening.

The [one selected unseen match](../docs/anonymous-fragments.md) had the correct cyclic graph but geometric transfer matched only 18 of 20 seams. Both predicted gathers were unmatched. Every matched seam had the correct predicted equality type. Yet the common backtracking scale dropped from one under equality to one half under predicted rules. The number of matched residuals above 3 mm increased from one to twelve. Backtracking independently over eight blocks reduced this to four. Missing correspondences still prevented a complete pass. The case illustrates how the solver can couple matched and unmatched constraints even when their type predictions agree on the evaluated subset.

### How much error can geometry correction remove?

A local correction can fail even if the relation is known. We kept the original image-generated topology and its reference assignments fixed, relaxed shared vertices independently and bounded the length attainable by each edge under the 10 mm displacement budget. Of 147 completely matched drawings, 84 contained at least one stitch whose residual necessarily exceeded 3 mm. The other 63 still face shared-vertex and cutting constraints. In a separate [backtracking comparison](../reports/serial_guard_summary_500.csv) with predicted relations, independent component scales left 3,767 matched violations compared with 4,324 under a global scale. Both yielded 24 stable passes on the 500 inputs.

We tested whether the generator can anticipate this limit. A [small vertex head](../docs/vertex-reachability.md) reads each incident edge and its partner. All four variants begin at the same program-supervised generator. We compare fitting vertices alone, directly penalizing declared seam error and penalizing a lower bound on the error left after correction. The last loss uses either declared relations or relations inferred from training lengths.

Direct supervision left the fewest individually blocked stitches, 923 of 8,375 matched stitches across all valid drawings. The declared and measured budget losses left 982 and 980, respectively. They admitted exactly the same 70 designs under the necessary whole-pattern test. Large drawing offsets prompted an exploratory repeat with a second 10 mm limit on generation and fixed panel centroids. Both losses again admitted the same designs, now 67. Under either movement condition, every completely matched drawing with a training-unseen graph remained blocked. These results give no evidence of an advantage for program declarations in this auxiliary loss on the fixed assignments. They leave open the effect of executing predicted relations on new drawings.

### Coupling the two sides of a seam through a finished length

We let a predicted curve change length while keeping its direction and normalized shape. If an edge of length $L$ changes by $h$, its endpoints must move by displacements whose difference is $h/L$ times the original chord. Each panel vertex has one displacement shared by its incident edges. The sum of the new chords therefore remains zero. We express both material lengths relative to the same finished seam length. For gathering, the long side contributes its material length divided by the predicted gathering ratio. For ease, it contributes an interval. This makes the tolerance constraints linear in the length changes. We [bound movement over each curve](../docs/shared-lengths.md) by 10 mm in L1 and check the resulting contours for new cutting errors.

On the same 500 development images, a verified success requires complete initial correspondence, all directed reference errors within 3 mm, preservation of the same assignments when rematched, no T1 failure and independent T2 success. Two generations reached the sequence limit. They remain in the denominator. We [independently rechecked every potential success](../reports/shared_lengths_verified_500.csv).

| Operation source on the frozen program generator | Verified designs | Also exact graph | Verified with non-equal reference operations |
|---|---:|---:|---:|
| Uniform equality | 33 | 21 | 7 |
| Predicted from measured-length supervision | 17 | 13 | 6 |
| Predicted from program supervision | 43 | 28 | 17 |
| Reference on matched stitches, diagnostic | 48 | 33 | 22 |

Against uniform equality, program prediction gained eleven designs and lost one. The difference was 2.0 percentage points (paired bootstrap 95% interval 0.8 to 3.4). All twelve discordant designs had at least one non-equal reference operation. Both methods verified the same 26 all-equality designs. No verified successes occurred on the 111 unseen graphs. These comparisons were developed on the same validation cohort and are exploratory.

The [minimum-radius calculation](../reports/shared_lengths_radius_500.csv) separates three barriers to correcting the 147 completely matched drawings. At a 10 mm radius, 83 survived a relaxed endpoint test, 75 survived independent fixed-direction curve checks, and just 52 admitted a simultaneous closed solution with reference declarations before checking cuts. The soft decoder met the directed criterion on 50 with these declarations. This small gap suggests limited room to improve the fixed-direction family by tuning its objective alone.

A separate [plain serial control](../reports/serial_plain_summary_500.csv) learned geometry and pairing without a relation loss. With the earlier endpoint solver, it achieved 28 stable directed passes under equality and 30 with the frozen program predictor. The generator trained with declarations reached 24 under its own predicted relations. A benefit from changing relations on fixed geometry therefore does not establish that joint training improves generation.

The [full rematch audit](../reports/shared_lengths_summary_500.csv) on the same 500 inputs recorded 65 independent T2 passes with predicted declarations, 56 with equality and 31 with measured supervision. Of the 65, 22 lacked complete matching. The [paired difference](../reports/shared_lengths_contrasts_500.csv) against equality was 1.8 percentage points for T2 (95% bootstrap interval 0.6 to 3.2) and 2.0 points for verified passes (0.8 to 3.4). Contour IoU increased by 0.00232 (0.00113 to 0.00350). The pairing F1 difference was 0.00104 (−0.00461 to 0.00649). Holding predicted operations fixed and replacing the endpoint solver raised verified passes from 24 to 43 at an IoU cost of 0.00185.

The [matched generator comparison](../reports/paired_lengths_contrasts_500.csv) changes the interpretation. With the same shared-length solver, plain generation followed by equality and joint generation followed by predicted operations each verified 43 designs. Twelve were gained and twelve lost (difference interval −2.0 to 2.0 percentage points). Applying the separately trained operation predictor to plain drawings verified 49 designs, gaining ten and losing four against equality (−0.2 to 2.6 points). This last condition requires a second trained network. The benefit on fixed drawings alone gives insufficient evidence for joint generation.

The [comparison after rematching](../reports/paired_lengths_full_contrasts_500.csv) shows why the denominator matters. Joint prediction passed T2 on 65 designs versus 77 for plain generation plus equality. Requiring complete matching reduced these counts to 43 and 44. The paired intervals for contour IoU and pairing F1 differences both included zero. The same 111 unseen structures yielded no verified pass in either condition.

### When the predicted operation is uncertain

An ease allowance defines an interval of acceptable lengths. For nonnegative allowance $e$ and raw lengths $a,b$, the residual $\max(0,a/(1+e)-b,b-a)$ is bounded above by $|a-b|$. The same bound holds with the edges reversed. For a gather, $|a/r-b|$ can be large even when $a=b$. Thus an equality solution can protect against errors in the direction or amount of ease. It can destroy a gather.

We froze the plain image generator and trained a [shared network on ordered pairs of its edge states](../docs/pair-readout.md). A first projection used predicted operations. The [14 designs where verification disagreed with equality](../reports/pair_readout_switches_500.csv) motivated a second projection that conservatively treats predicted ease as equality while retaining the predicted gathers. We use this second solution only if all its tightened constraints meet 3 mm and the cut checks pass. Selection uses the predicted pattern alone. We keep the predicted operation codes for evaluation. The fallback and the additional projection share the 10 mm budget from the same initial drawing.

| Frozen geometry and pair predictor | Equality | Predicted | Always tighten ease | Conditional tightening |
|---|---:|---:|---:|---:|
| Plain, program labels | 43 | 43 | 52 | 53 |
| Plain, measured labels | 43 | 27 | 48 | 48 |
| Joint, program labels | 33 | 43 | 42 | 43 |
| Joint, measured labels | 33 | 17 | 33 | 33 |

These are [verified successes among 500 development images](../reports/nested_ease_verified_summary_500.csv). The joint rows use the same program-trained drawings and their corresponding or crossed predictions. On the plain drawings with program labels, the conditional strategy added ten successes and lost none against equality. The number of previously passing seams made invalid increased from 60 to 82 while the total number of violating seams fell from 2,250 to 2,098. Always tightening was within one design of conditional tightening. The [paired comparisons](../reports/nested_ease_verified_contrasts_500.csv) are exploratory because the same inputs motivated and evaluated this strategy. Neither model verified any unseen structure.

### Is the correct graph enough?

To isolate geometric prediction, we gave each frozen image model the complete reference action stream, including seam addresses, flip bits and endpoint order. Each network still predicted all curve types, coordinates and placements. Only after decoding did we use reference declarations to find the minimum displacement necessary to meet every directed seam test, with unstitched straight boundaries free to rotate. These [conditional drawings](../reports/given_graph_radius_500.csv) do not count as image-only generations.

| Drawing | All operations pass initially, out of 500 | Feasible at 10 mm, out of 500 | Feasible at 10 mm, out of 111 unseen |
|---|---:|---:|---:|
| Reference | 289 | 471 | 104 |
| Joint generator given graph | 0 | 83 | 2 |
| Plain generator given graph | 0 | 92 | 1 |

The [same-address audit](../reports/given_graph_barriers_500.csv) separates local length conflicts from competition for shared vertices. On the 111 unseen designs, at least one seam already failed an isolated length-interval test in 106 joint and 107 plain drawings. Three additional drawings in each arm survived this relaxation but failed the joint feasibility test. For the joint generator, 947 of 1,020 individually blocked seams had passed on the source drawing before any correction. Among these 947, 529 were equality constraints, 91 were ease allowances and 327 were gathers. Changing topology prediction alone would leave a substantial geometric bottleneck. These feasibility counts apply to the specified curve family and precede cut acceptance. Unseen graphs here come from the same drafting system and do not establish coverage outside its component library.

### Paired controls and measurement sensitivity

With the plain generator, [conditional tightening with program supervision](../reports/nested_ease_full_summary_500.csv) yielded 86 T2 passes and 53 complete T2 passes. The respective equality counts were 77 and 44. The [paired IoU difference](../reports/nested_ease_full_contrasts_500.csv) was +0.00301 (0.00181 to 0.00426), while the stitch F1 difference was −0.00277 (−0.00871 to 0.00298). Under identical conditional tightening, [program versus measured supervision](../reports/nested_ease_cross_500.csv) gained six verified designs and lost one (difference +1.0 percentage point, interval 0.0 to 2.2). Always tightening achieved the same two T2 counts as conditional tightening and introduced fewer individual seam violations, 66 versus 82.

We also [replayed two implementations](../reports/fixed_rematch_precision_500.csv) of the fixed-direction solver on the joint model. Fourteen of 498 valid outputs had differing F1 scores. Every such pair had different panel assignments despite a maximum absolute difference below $10^{-9}$ mm in coordinates, controls and radii. No T2 or verified outcomes changed. This sensitivity limits the interpretation of small F1 differences.

### Generating geometry with a shared finished seam length

We let the solver vary one common length per stitch as it closes each panel. Predicted gathers preserve their specified ratio. We assigned equality to ordinary and ease seams in both supervised arms after observing failures with the wider ease interval. The [decoder](../docs/intrinsic-seam-lengths.md) starts from lengths measured on the preliminary image-generated drawing or predicted by an additional head. All arms use the same generated seam addresses. Independent reference operations remain fixed during scoring.

| Initialization | Relation training target | Verified / 500 | Also exact graph | Also within 10 mm at vertices |
|---|---|---:|---:|---:|
| Drawing | Equality only | 73 | 41 | 40 |
| Drawing | Measured geometry | 82 | 51 | 49 |
| Drawing | Program declarations | 89 | 58 | 49 |
| Length head | Equality only | 75 | 42 | 29 |
| Length head | Measured geometry | 83 | 51 | 36 |
| Length head | Program declarations | 90 | 58 | 34 |

The last two columns are separate subsets of the [verified designs](../reports/metric_factorial_verified_summary_500.csv). Four generation failures remain in every denominator. With the learned initialization, program supervision gained 18 verified designs and lost three against equality. Against measured supervision, it gained nine and lost two (two-sided [exact paired test](../reports/metric_factorial_checks_500.csv), p = 0.0654, Holm-adjusted p = 0.445 across nine contrasts). Both initializations changed [the same eleven outcomes](../reports/metric_factorial_overlap_500.csv). We cannot attribute the advantage over equality specifically to program labels. Each arm verified three of the 111 unseen designs, with zero also recovering the exact graph.

The program arm with the length head [moved vertices](../reports/metric_factorial_decode_500.csv) by more than 10 mm on 441 of 496 valid drawings. Its [median maximum vertex displacement](../reports/metric_factorial_movement_500.csv) among verified designs was 13.04 mm, compared with 9.15 mm when initialized from the drawing. Vertex displacement measures changes to the preliminary drawing and cannot establish fidelity to the target. These exploratory comparisons reuse the development set. A bounded comparison must enforce the same motion limits along complete curves.

### Which topologies benefit from explicit gathers?

We applied the same conservative ease policy to both label sources in the [bounded solver](../docs/pair-readout.md). All three arms start from exactly the same 496 valid image-generated drawings. They preserve the preliminary panel structure and constrain displacement along the complete curves to 10 mm in L1. The [development results](../reports/bounded_gather_full_summary_500.csv) retain four generation failures.

| Operation source | T2 | T2 with full initial correspondence | Verified | Verified and exact graph | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Equality | 81 | 44 | 43 | 23 | 0.6703 | 0.6613 |
| Measured geometry | 92 | 56 | 54 | 34 | 0.6733 | 0.6641 |
| Program | 97 | 60 | 58 | 38 | 0.6729 | 0.6635 |

Compared with equality, the program arm gained 15 verified designs and lost none. On these 15 designs, [replay of the equality solutions](../reports/bounded_gather_events_500.csv) isolated 30 violations, all on independently declared gathers. All 15 recovered the reference graph exactly. The [paired IoU difference](../reports/bounded_gather_full_contrasts_500.csv) was +0.00256 (95% design bootstrap interval 0.00134 to 0.00378). For stitch F1 the difference was +0.00214 (−0.00404 to 0.00808).

The gains were [concentrated in two of 325 reference topologies](../reports/bounded_gather_clusters_500.csv), accounting for nine and six designs. Both occurred in training. A sensitivity analysis that flips the signed effect jointly within a topology gives p = 0.5, compared with 0.000061 for independent design flips. On the 111 unseen designs, five had complete initial correspondence and none passed verification. The results support a mechanism for correcting gathers on two familiar structures. Transfer to new structures remains open.

Against measured supervision, program supervision gained six and lost two (p = 0.289 by the design-level exact test). Of 200 designs where [only predicted ratios differed](../reports/bounded_gather_mechanism_500.csv), five improved and two regressed. The other gain occurred among 140 designs with disagreement on gather location. These comparisons provide little evidence that program supervision itself is necessary for the observed improvements.

### Which part of the gather prediction matters?

All 15 program gains over equality used a reference ratio of 1.10. We repeated the projection with each head's predicted gather positions and directions, assigning every gather the most frequent training declaration, 1.10. This [post hoc control](../docs/pair-readout.md#does-a-predicted-gather-need-its-own-ratio) verified 60 designs for the program head and 59 for the measured head. Learning individual ratios gave 58 and 54. The original whole-design gain over equality therefore provides no evidence that varying the ratio was necessary.

The distinction matters at the level of individual seams. On [760 matched gathers with other reference ratios](../reports/modal_gather_seams_500.csv), learned program ratios brought 65 seams into tolerance and pushed 23 out relative to the constant. Of these 760 gathers, 670 still failed. On 112 gathers at 1.10, learned ratios lost 13 and gained none. Verifying an entire design requires all its seams and the correspondence checks to pass.

Of the 670 nonmodal gathers left outside tolerance, [241 fail an optimistic individual length bound](../reports/modal_gather_barriers_500.csv) under the current deformation restrictions. Of the remaining failures, the program head missed 111 gathers, reversed seven and got the location and direction right for 311. A correct directed address leaves both magnitude errors and geometric coupling unresolved.

### Can more accurate boundary subdivision unlock the solver?

We kept the generated panel and stitch structure fixed while predicting the number of consecutive free edges. At the same budget of eight alternatives, conditioning on preceding counts increased [exact graph recall](../reports/joint_run_pool_500.csv) from 156 to 187 of 500 designs. Rank-one accuracy changed from 129 to 130. None of the eight reachable failures on unseen structures were recovered. Selecting by training frequency yielded 131 exact graphs and [60 verified designs](../reports/joint_run_seam_summary_500.csv) with learned program ratios.

A privileged selector could replace 58 incorrect originals with exact graphs. Under the most favorable graph correspondence and reference declarations, [only 31 of these 58](../reports/joint_run_alignment_summary_500.csv) admitted a simultaneous solution within our 10 mm deformation family. Twenty-five failed even when each seam could choose lengths independently. The next generator comparison should test whether the initial geometry admits the intended lengths before attributing failures to the relation predictor.

### Amount prediction and simultaneous feasibility

We separate identifying a stitch from choosing its construction parameters. For example, [Learning Sewing Patterns via Latent Flow Matching of Implicit Fields](https://arxiv.org/html/2601.17740v1) learns pairwise stitch compatibility and subdivides edges to flatten many-to-many assignments in Section 3.3. Our diagnostic keeps the generated pairing intact and intervenes on the directed gather magnitude.

With privileged reference magnitudes replacing only correctly directed predicted gathers, [verified designs](../reports/substitute_amount_summary_500.csv) increased from 58 to 64 on the program head and from 54 to 63 on the measured head. All gains were on seen structures. For the 311 nonmodal violations discussed above, the program intervention fixed 176. Four additional gathers regressed. The remaining 139 violations were spread across 59 drawings.

Preserving all satisfied predicted and matched reference operations, [124 of these violations](../reports/substitute_amount_conflicts_500.csv) could be brought within tolerance individually. The [maximum total across simultaneous solutions](../reports/substitute_amount_maximum_500.csv) was 102, with witnesses for 100 that introduced no new cutting defects. The bounds condition on the chosen correspondence, substituted amounts and deformation family. They demonstrate how testing seams in isolation overestimates what can be repaired on a closed drawing.

### Predicting amounts for a bounded drawing

We fit a [distribution over 129 log-spaced ratios](../docs/gather-distribution.md) using the donor and receiver features. Two decoders use identical distributions. One takes the median. The other chooses the ratio with the largest predicted probability of satisfying the 3 mm tolerance assuming an unchanged receiver and exact projection. Among 690 correctly directed matched gathers, the second rule increased the number within this estimated tolerance from 215 to 227. After joint projection, the order reversed, with 189 passing for the median and 181 for the tolerance rule.

Across all 872 matched reference gathers, the median [recovered 47 and lost 23](../reports/gather_distribution_seams_500.csv) relative to the original program predictor. The change in [verified designs](../reports/gather_distribution_contrasts_500.csv) was just two gains and no losses (58 to 60 out of 500). Rematched stitch F1 fell by 0.00327 (95% design bootstrap interval −0.00649 to −0.00023). Neither decoder verified a design on the unseen structures. We find no clear whole-design advantage from this additional prediction head.

### Protecting predicted passes during simultaneous projection

We optimized the number of satisfied predicted relations while [preserving previous passes](../docs/protected-projection.md) within the original 10 mm motion budget. On 500 development inputs, including four failed generations, this reduced violations under independent declarations from 1,856 to 1,454 among 8,187 initially matched seams for the median decoder. The same 60 designs passed whole-design verification before and after optimization.

With [the same optimization applied to equality](../reports/protected_baselines_contrasts_500.csv), the learned rules yielded 172 fewer violations on gathers and 97 more on ordinary seams. Of the latter net increase, [91 occurred where the model predicted gathering](../reports/protected_roles_500.csv) for an equal or ease seam. Compared with equality, mean panel IoU increased by 0.00249 and stitch F1 changed by −0.00062. All 17 additional verified designs belonged to two reference topologies. Neither approach verified any of the 111 designs whose topology was absent from training. The benefit therefore remains concentrated in familiar structures.

### Withholding uncertain gather declarations

A [confidence-based decoder](../docs/gather-gate.md) kept an initial gather only if the probability of the predicted direction times the conditional probability of meeting the 3 mm tolerance exceeded the probability of all other classes combined. We used the initial predicted receiver length to estimate tolerance coverage. With the same joint solver this yielded [43 fewer violations](../reports/gather_gate_seams_500.csv) than enforcing every median prediction. Ordinary seam failures fell by 83 and nonmodal gather failures rose by 40. Of 690 correctly directed gather proposals, the decoder removed 372. The same 60 designs verified, and [mean panel IoU fell by 0.00185](../reports/gather_gate_contrasts_500.csv). A pooled violation count can thus favor suppressing intended gathers. We report ordinary and gather outcomes separately and retain the unconditional median comparison.

### Supervision on generated edge states

To isolate the effect of training on annotated sequences, we designed a [paired replay experiment](../docs/training-contexts.md). For a training stitch, we substitute generated edge states in reference order only when cyclic vertex matching and sampled-curve matching identify the same two endpoints, orientation and flip. We preserve every original supervision target and training step. The frozen generator has seen the training images, so the replay distribution can underrepresent errors on new designs.

In the [128-input training audit](../reports/training_contexts_128.csv), 116 generated action streams differed from the reference. Of 1,200 candidate correspondences on these streams, 953 agreed, 195 lacked a second match and 52 disagreed on the destination. The latter 52 agreed on role and amount after accounting for direction. Agreement covered 830 of 2,689 equal stitches and 86 of 764 gathers on changed streams. This difference in supervision coverage may limit what the intervention can correct.

### Transfer from curves to discretized seams

The same 3 mm tolerance can yield different decisions after rounding or sampling. In the [boundary audit](../docs/boundary-transfer.md), 37 of the 60 verified median designs retained every original length pass on the metric DXF sew lines and both simulation boundaries. Only ten of the 23 affected designs exceeded the limit by more than 0.01 mm. Independent quadrature left all curve decisions unchanged. The result depends on distance to the threshold and the chosen discretization.

Of the 17 verified designs with a predicted gather, increasing its factor by 5% met the edited target in 16 drawings and 15 across formats. Starting from the measured ratio achieved the same counts. All targeted reference factors were 1.10. Neither of the two reference assembly controls converged in 240 frames. These checks leave the benefit for editing and physical assembly unresolved.

### Can measured ratios recover declared gathers?

For the [training-label comparison](../docs/measured-distribution.md), we distinguish ordinary operations from gathers in either direction. Among 301,662 training stitches, applying the 1.10 ratio rule after a 1 mm equality check disagreed with 6,087 declarations. Even choosing a common ratio threshold on these labels left 5,393 disagreements. This is a restricted result for a single threshold and a fixed measured direction. It leaves open what a model can infer from the rest of the drawing.

We compare inference on the same generated drawings after training both the role and ratio heads on either measured or declared labels. The distribution heads each took 5,366 updates and used every selected label once per epoch. The number of selected labels and some batch boundaries differed.

### Matched supervision and discretization results

On the [same 500 development images](../docs/measured-distribution.md), equality, measured supervision and program supervision verified 43, 59 and 60 designs respectively. Relative to measured supervision, program supervision added one verification, with no losses. The mean difference in independent violations was −0.020 per input (95% paired design bootstrap interval −0.064 to +0.024). Of 760 matched gathers away from the modal factor, 663 violated the reference under measured supervision and 660 under program supervision. None of the 111 training-unseen designs verified. The comparison with equality alone would overstate the evidence for the benefit of declared training labels.

[Training with generated states](../docs/training-contexts.md) reduced false gathers from 187 to 178 and increased correct directed predictions from 690 to 692. It left the set of verified designs unchanged. Only 11.76% of the gathers on changed training sequences were eligible for replacement after both correspondence checks.

[Format-specific length compensation](../docs/boundary-transfer.md) increased the number of verified median designs retaining every original pass across formats from 37 to 60. A fixed margin retained 57. We confirmed the scaled result by writing and reading back all 60 designs and triangulating each at both resolutions. Across the full cohort, 245 of the 247 corrected addresses were ordinary seams. One new gather violation appeared. These results address numerical transfer to production representations. Evidence for successful physical assembly is still missing.

### Separating gather location and magnitude

In the [crossed comparison](../docs/measured-distribution.md), changing only the amount predictor left the same designs verified with either role head. Using declared role targets added one verification with either amount head. On the 760 matched nonmodal gathers, program amounts reduced violations by two under the program role head and increased them by four under the measured role head. The ten net recoveries across all stitches for two program heads versus two measured heads comprised 34 topology groups with gains and 29 with losses (exploratory grouped sign p = 0.411). These data do not establish an advantage for program supervision over geometry-derived supervision.

### How much could better gather declarations recover?

With the [same generated pairs and movement budget](../docs/measured-distribution.md), supplying the independent ratio at correctly directed gathers reduced matched violations from 1,454 to 1,209. Correcting gather categories and directions at all matched stitches as well reduced this to 1,024. Verified designs increased from 60 to 64 and 66 respectively. These are privileged diagnostics using the scoring declarations. They cannot serve as inference results.

After the wider substitution, 355 of 500 designs lacked complete correspondence despite having a valid drawing. Another four failed generation and 75 failed an independent length check with complete correspondence. All 66 remaining designs verified. The results separate two open problems. Better ratio estimates can recover local passes. Whole-design validation also requires generated pairs that can be aligned with the intended construction.

### Can reassignment alone recover the missing correspondences?

In the [structural audit](../docs/remaining-counts.md), 264 of the 355 incomplete drawings had a different number of stitches from their references. Another 11 had incompatible panel multigraphs despite equal stitch counts. Among the remaining 80 cases, 78 admitted a map preserving cyclic order and stitch flips, including 41 that required merging consecutive free edges for comparison. Under the original displacement budget, 21 of these 78 admitted a joint solution meeting the reference length tolerances. This analysis uses reference topology and declarations. It motivates intervening before the stitch sequence is complete.

### How much can global counts guide the generator?

We added a [remaining-count signal](../docs/remaining-counts.md) to the next-event predictor. In a matched control the head saw counts accumulated so far. Predicting both totals from the image produced 146 complete correspondences on 500 inputs, compared with 142 for the control. The paired difference was 0.8 percentage points (95% bootstrap interval −1.6 to 3.2). Mean stitch F1 fell from 0.681 to 0.650. Giving the same predictor the correct totals raised complete correspondence to 184, but only six of 111 designs with unseen reference topology were complete. The decoder can use accurate global counts, yet even with privileged access it often misses the intended construction.

### Does the opposite panel help place a vertex?

We fixed the image generator's own prefix actions. Of 247 designs matching both reference counts, 232 preserve the ordered sequence of sewn ports and flips up to cyclic alignment. Only 138 of these 232 have complete geometric correspondence. We trained a [vertex decoder](../docs/stitch-vertex.md) with a message from each incident edge. Supplying the corresponding endpoints and edge geometry across each stitch reduced violations from 6,117 to 5,640 on the same 8,602 matched declarations. Predicted operations reduced the count further to 5,553 under program supervision and 5,568 under measured supervision. The difference between the two sources was inconclusive. No initial drawing passed all matched lengths, complete correspondence and cut checks together.

### Separating geometry and declared operation effects

We crossed four initial drawings with three [bounded projection policies](../docs/stitch-vertex.md#verified-outcomes-on-all-500-designs). On paired geometry, equality verified 55 designs, measured operations 68 and program operations 75 out of 500. Although program projection gained 20 over equality without a loss, all 20 gains came from four reference topologies. A paired sign randomization grouping designs by exact topology gave p = 0.125. On the 111 unseen designs each policy verified only one.

Under program projection the paired drawing verified 75 designs versus 58 for the original prefix. The gain was distributed across more reference structures, with positive net differences in 12 exact groups and a negative difference in one. This comparison includes both a new coordinate head and access to the opposite endpoint. Applying program conditioning to both drawing and projection verified 72 designs versus 69 for measured conditioning at both stages. These data leave open whether learning from construction declarations confers an advantage beyond supervision derived from training geometry.

To isolate the partner features we added a [same-width control](../docs/stitch-vertex.md#same-width-vertex-control-after-projection) using the previously frozen local decoder. Under program projection, supplying the opposite geometry increased verification from 56 to 75, gaining 19 designs across 15 reference topologies and losing none. Eleven additional designs also matched the exact reference structure. The effect extended to equality projection, which gained 14 verified designs. The program-projected drawings also showed more cut failures (77 versus 71) and only one additional verified design on unseen topologies. The comparison is exploratory and uses one training seed.

After [rematching all 7,500 projections](../docs/stitch-vertex.md#fidelity-after-every-projection), the matched local and paired decoders with program projection passed T2 on 93 and 120 designs. Requiring complete initial correspondence reduced these counts to 58 and 78. Their mean panel IoU values were 0.6980 and 0.6975, and stitch F1 values were 0.6883 and 0.6891. The small average changes coexist with substantial local reassignment. For paired geometry with program projection, 484 formerly matched stitches lost their reference and another 290 changed partners. Only five of the 111 unseen designs passed T2 under this combination.

We tested whether the second geometry head could [rescue cut failures](../docs/cut-panels.md) after program projection. Replacing whole drawings recovered 19 cut checks, but all 19 exceeded the original paired drawing's 10 mm vertex budget. Minimal panel substitutions preserving passing predicted seams recovered six cut checks and repaired eight independent seam violations. All six again exceeded the budget. Enforcing a common motion certificate admitted no replacement. Verification remained at 75 of 500 throughout.

We next [factored the action sequence](../docs/port-stream.md) into ordered sewing events and the number of unstitched edges before each event. Using a common gap decoder, predicting the shorter sequence increased exact topology matches from 131 to 142 of 500 designs. The original dense model without gap replacement matched 137. Among 111 unseen structures, the factored model recovered one new subdivision of a familiar graph. It recovered no exact design whose collapsed graph was absent from training. These comparisons concern connectivity before coordinate decoding.

An [image retrieval control](../docs/frozen-vision.md#full-development-retrieval) identified a limitation of training-example reuse. After stripping unstitched edges, the training bank contained an equivalent directed sewing graph for only 49 of 111 unseen validation structures. Stronger frozen visual features increased correct first choices for exact structure across all 500 queries from 104 to 135. For the unseen subset, oriented sewing matches within eight candidates rose from 11 to 18, while the first choice matched four times compared with five for the original features.

We then [generated free contours and partners](../docs/frozen-vision.md#free-generation-with-projected-images) with the two image representations under matched label arrays and training orders. Substituting projected vision features for cell statistics raised exact topology matches from 132 to 156 with measured supervision and from 131 to 154 with program supervision. All gains in exact matches came from structures represented in training. Only one of the 62 designs with a new directed sewing graph recovered its order with the projected program model. This drawing still missed the exact subdivision.

We also tested [the reach of a bounded geometric correction](../docs/reachable-vertex.md) on factored plans with correct collapsed structure. Allowing reference-based assignment across all admissible component correspondences still left 96 of 236 drawings with individually infeasible seam intervals and 20 with additional shared-vertex conflicts. This motivated an auxiliary vertex loss that penalizes the part of a training seam discrepancy lying beyond the reach of a relaxed solver.

On [the same factored drawings](../docs/port-stream.md#development-outcomes), program projection verified 82 designs compared with 62 for equality and 75 for measured supervision. Relative to measured supervision, nine designs gained verification and two lost it. The two-sided exact paired test on these 11 discordances gives p = 0.0654 before adjustment for multiple comparisons. At fixed program projection, changing the action model from refilled to factored raised verification from 80 to 82 and lowered T2 from 131 to 122. Of 17 newly exact graphs, nine failed geometric correspondence and six retained a directed residual above tolerance. Only two verified. These development results favor additional tests of the relation policy on fixed drawings and show limited transfer from exact graph prediction to garment-level verification.

### Does the drawing loss anticipate what the solver can fix?

With generated stitches and predicted operations held fixed, we trained a position control and three [coordinate alternatives](../docs/reachable-vertex.md#development-outcomes-with-identical-predicted-rules). Across the same 500 development images, 75 designs verified under the position control, 83 under the measured interval loss, 81 under the program interval loss and 87 under the direct program loss. Direct training gained 15 verifications and lost three against position training, a gain of 2.4 percentage points (paired 95% bootstrap interval 0.8 to 4.0). T2 gained 7.2 points, but two thirds of that net increase came from incomplete correspondences. Mean IoU changed by −0.00069 and stitch F1 by +0.00274. Neither interval excluded zero.

What carried the improvement? On 8,748 fixed reference addresses the [replayed projections](../reports/direct_transitions_500.csv) removed a net 398 equality errors, 31 ease errors and only three gather errors. Gathers accounted for 778 of 1,286 remaining violations. Among 137 designs that maintained identical complete correspondence under both drawings and both projections, verification rose from 74 to 84. This selected subset helps rule out reassignment as the only explanation. On the 111 unseen structures the direct policy verified just two designs and neither had the exact target graph. These results support a benefit from training coordinates against length residuals. They leave open how much program labels contribute beyond supervision derived from the training curves.

### When the predicted gather conflicts with the design

Using the direct head's own independent matches, we found 986 reference gathers on 235 designs. Equal, measured and program projection left 933, 799 and 767 violations, respectively. Of the 767 program errors, 587 satisfied the delivered rule. We [intersected the reference and predicted tolerance bands](../docs/reachable-vertex.md#can-a-predicted-rule-and-the-intended-gather-both-hold) with each pair's isolated length bounds. The reference itself was infeasible for 218. A further 33 could not accommodate the prediction. In 367 cases each rule separately admitted lengths but their intersection was empty. Of these conflicts 242 had the correct donor and incompatible amounts. The remaining 149 errors admit a common pair of lengths in the relaxation, which ignores interactions with other seams. Increasing the accuracy of the solver at a fixed movement budget cannot reconcile disjoint requirements.

### Where does program supervision help?

We [crossed two sources of direct residual supervision with three projection policies](../docs/reachable-vertex.md#crossed-development-results-for-direct-losses). Measured and program training verified 70 and 67 designs under equality, 82 and 79 under measured projection, and 89 and 87 under program projection. At fixed program-trained coordinates, program projection gained ten verifications and lost two against measured projection. At fixed program projection, switching coordinate supervision from measured to program gained one and lost three. The detectable differences concentrate in the execution policy. We observed little advantage from using program labels to train the coordinate head.

Comparing both program components together to both measured components yielded a net gain of five verifications out of 500 (paired 95% interval −0.4 to 2.6 percentage points). The difference in T2 was eight designs (−0.6 to 3.8 points). These exploratory results do not establish general superiority over supervision inferred from training contours.

### Image features and downstream success

In a separate [paired serial study](../docs/frozen-vision.md#do-the-structural-gains-survive-independent-sewing-checks), replacing cell descriptors with fixed-width projections of frozen visual tokens increased complete correspondence from 147 to 176 program-supervised drawings. Mean IoU rose by 0.0327 and stitch F1 by 0.0297. The same local endpoint solver verified 24 and 30 designs, respectively. The paired verification difference of 1.2 percentage points had a 95% interval from −0.6 to 3.2. Of the 154 projected drawings with the exact target graph only 13 verified. This comparison uses an auxiliary relation loss during serial generation and the earlier endpoint solver. It isolates the image representation within that pipeline.

### What does the model need to predict about gathers?

On identical final coordinates the [native check](../docs/reachable-vertex.md#independent-scoring-on-the-same-vertices) accepted 246 program-direct outputs. Replacing the delivered rules with independently transferred rules reduced that count to 158. Requiring at least one matched stitch gave 156, requiring complete coverage gave 90, and 87 passed the remaining checks. Compared with raw position training without projection, the combined system reduced mean IoU by 0.00257 (95% interval 0.00134 to 0.00382 in magnitude).

We kept the predicted gather locations and donor sides and [fixed their amounts at the training mode of 1.10](../docs/reachable-vertex.md#is-a-variable-magnitude-necessary). This control verified 88 designs, one more than the learned amounts. It left 66 more seam errors. Twenty of the 21 new verifications for the learned program over equality used only the modal reference amount. Among 53 fully matched designs with a nonmodal gather, just one verified. In a privileged analysis 18 admitted joint solutions under all reference rules. Four remained feasible when requiring predicted and reference rules simultaneously. Substituting reference amounts solely on correctly directed predicted gathers raised this number to 13.

[Shifting image inputs while preserving the generated path](../docs/reachable-vertex.md#does-the-image-inform-the-amount-on-a-fixed-action-path) reduced correctly selected donors from 772 to 514 for the cell model and from 779 to 536 for the projected model on 986 matched gathers. On the 658 nonmodal gathers with a correct donor in the original cell prediction, only 118 cell predictions and 86 projected predictions specified a receiver length within 3 mm of the reference request at the same donor length. Current evidence supports recognizing where to gather more strongly than recovering how much to gather.

The [pure geometry control](../docs/frozen-vision.md#pure-geometry-control-under-the-local-solver) clarifies how much the comparison depends on the baseline. In this projected serial experiment the program system gained 41 T2 passes over raw geometry. With equality projection on the plain drawings, this changed to 11 gains and 16 losses. Both systems produced 30 stable, cuttable outputs. We therefore include a position-only geometry head with equal projection as a separate control under the shared-vertex solver.

### Shared vertices with the projected visual input

The [projected transfer](../docs/reachable-vertex.md#projected-feature-transfer-on-500-development-images) preserves the 500 development designs and counts two action-limit failures. With position supervision and equal projection, 64 designs verified. Direct program supervision with program projection verified 99. All 64 previous passes were retained. This comparison changes two factors and incurs a decrease in mean stitch F1 of 0.00983 (95% design bootstrap interval for the difference −0.01879 to −0.00106). Mean IoU changed by +0.00069 (−0.00091 to +0.00229). Direct measured supervision with program projection verified 98.

At fixed program-direct coordinates, equality, measured projection and program projection verified 79, 90 and 99 designs, respectively. The 20 new passes against equality all had exclusively modal reference gathers. The [fixed 1.10 alternative](../docs/reachable-vertex.md#projected-model-with-a-fixed-gather-amount) retained 102 passes with program roles and 101 with measured roles. With program roles, predicting continuous amounts improved mean IoU by 0.00243 and reduced matched seam errors from 1,385 to 1,306. It gained no verifications and lost three against the constant. Neither amount policy verified any of the 57 fully matched designs with other reference ratios. Thus gains in the number of correct seams can coexist with no gain in complete garments. On the 111 unseen structures the learned program verified four designs, none with the exact graph.

The projected and cell comparisons share the same validation set. A confirmatory test must preserve the simple constant-ratio and equality controls alongside the comparison to raw generation. Evidence of generalization to styles outside the component library and of successful downstream assembly remains open.

### Two limits on nonmodal gathers

We [tested joint feasibility](../docs/reachable-vertex.md#which-nonmodal-designs-are-geometrically-attainable) on the projected program-direct model's 57 fully matched designs containing at least one nonmodal gather. Even with reference instructions, 35 designs failed an isolated length bound and one more failed joint closure. Of the 21 designs admitting a solution, only one could simultaneously satisfy every predicted instruction. Replacing predicted ratios with reference ratios wherever the donor and receiver were already correct increased the joint count to 14. The intervention uses privileged reference labels and leaves drawing geometry and role selection unchanged. Improving ratio estimation alone cannot address the initial 36 geometric failures.

### Do images resolve the intended fullness?

For each candidate gather we predict a log receiver length and log gather ratio from the four generated endpoint states. Their sum predicts log donor length. In the shared arm we pass both directional predictions to the incident corners, weighted by the frozen probabilities of the two gather directions. In the independent arm the vertex network sees only its original geometric and connectivity features. Both readouts receive the same supervision and update schedule. This intervention changes access to predicted type probabilities as well as to amounts. It estimates the effect of the complete message.

To distinguish missing visual evidence from incorrect stitch addresses, we [conditioned on the correct anonymous boundary and stitch sequence](../docs/receiver.md#correct-topology-and-shifted-images). Both directions were predicted before the evaluator selected the true donor side. Of 2,463 nonmodal gathers across 303 designs, the shared arm specified 465 receiver lengths within 3 mm of the declared request at a common reference donor length. A cyclic image shift reduced the count to 381. Requiring correct type and side as well gave 341 and 186 respectively, a difference of 6.29 percentage points (95% design bootstrap interval 3.91 to 8.71). With the correct images, the shared and independent arms differed by only 0.57 points on this joint criterion (−0.04 to 1.21). The image contributes useful evidence under correct topology. Accurate continuous control remains difficult even in this privileged setting.

On the [500 freely generated designs](../docs/receiver.md#free-generation-on-the-same-500-images), the shared message raised the number of complete initial correspondences from 167 to 173. Whole-design verification changed from 102 to 100 with two gains and four losses (−0.4 percentage points, 95% interval −1.4 to 0.6). Within the 55 jointly matched designs containing a nonmodal gather, reference feasibility rose from 21 to 25, but adding each model's own predicted relations left only one and two feasible designs respectively. Neither model verified any complete design containing a nonmodal gather.

On independent coordinates, constant 1.10 and learned amounts verified exactly the same 102 designs. Learning the amount reduced matched errors from 1,385 to 1,317 and improved mean IoU from 0.71786 to 0.72022. Stitch F1 fell from 0.70886 to 0.70593. The gains against equality in this experiment can be explained by predicting where and on which side to gather. The evidence does not establish an additional verification benefit from predicting the continuous amount or sharing it with the coordinate decoder.

### How much can better amount estimates change?

We fixed the generated contours and roles and [learned a distribution of inverse gather ratio](../docs/inverse-gather.md). For donor length D and inverse ratio u the requested receiver length is Du. At the generated length, maximizing probability mass in a 6 mm interval gives the decision with the highest predicted probability of agreement within 3 mm. We compared this decision to the median of the same distribution.

Among 711 matched nonmodal gathers with correctly predicted donor, the interval decision achieved 161 hits and the median 158. The difference was 0.42 percentage points (95% design bootstrap interval −5.48 to 6.08), against a model-predicted advantage of 6.82 points. Mean absolute discrepancy increased by 3.71 mm (2.02 to 5.41). Median reduced matched errors from 1,317 under independent regression to 1,288. Both decisions verified exactly the same 102 designs as independent regression and constant 1.10.

### Separating correspondence, geometry and instruction errors

We applied three [privileged interventions](../docs/inverse-gather.md#reference-interventions-on-the-generated-drawing) to the same independent drawings. Supplying the declared amount on matches with the correct gather direction increased verification from 102 to 109. Supplying all matched gather roles and amounts raised the count to 114, and adding the declared ease intervals raised it to 115. No previously verified design was lost at any step. Among 57 completely matched designs containing a nonmodal gather the counts were 0, 7, 12 and 12. These outcomes depend on reference information unavailable to the generator.

Of the 500 inputs, 217 had incorrect generated stitch counts and two paths were rejected. Nine more had incompatible stitched-panel multigraphs. Another 105 admitted an isomorphism of the stitched-panel multigraph but lacked complete correspondence under independent geometric assignment. Of 167 completely matched drawings, 124 admitted the reference constraints in our motion family. Of those, five retained a directed violation under soft projection, three failed cutting and one failed rematching. Among the 111 unseen structures, 91 had incorrect stitch counts. Even complete reference instructions on matched edges left verification unchanged at four. Only the generator can provide missing stitches under this fixed-connectivity intervention.

### Candidate recall and verification

We [searched eight action paths per image](../docs/prefix-beam.md) with the frozen image decoder. Selecting by mean log probability per action recovered 178 exact graphs on 500 development designs, compared with 166 for greedy decoding (paired difference +2.4 percentage points, 95% bootstrap interval 0.4 to 4.4). Stitch F1 increased by 0.0202 (0.0102 to 0.0303). Whole-design verification with predicted ratios rose from 102 to 105 (difference +0.6 points, −0.4 to 1.6). Selecting by cumulative score verified 106 but reduced mean IoU by 0.0077. Across the three selections, predicted ratios changed the binary verification outcome relative to fixed 1.10 on just one design, under cumulative selection.

Reference inspection found an exact candidate for 265 of 389 designs with a graph seen in training and five of 111 with an unseen graph. Among 62 designs with an unseen oriented sewing order, only three candidate sets contained that order even when we ignored free edges. Diversifying the search by counts increased distinct panel and stitch count combinations on unseen designs from 382 to 602, summed within inputs. The union of both searches still covered only five exact unseen graphs. All three single choices verified four unseen designs each, with no overlap between verification and exact topology within any choice. These exploratory results identify a limit of reranking under this generator. They leave coverage beyond the drafting library untested.

### Which sewing decisions limit structural recovery?

We [tested whether any reassignment](../docs/panel-counts.md) of the generated sewn endpoints could recover the reference topology. With mean selection, 183 of 500 designs matched the multiset of cyclic binary occupancy patterns, compared with 178 exact graphs. Thus at most five additional exact graphs could be recovered by changing only partners and flips. Even across eight candidates, just six of the 62 designs with a new sewing order had the required multiset of panel degrees.

An auxiliary autoregressive model predicted the number of openings, closures and free edges per panel from the image. Restricting the frozen greedy decoder to these quantities improved joint panel and stitch counts from 279 to 296 of 500. Correct oriented orders dropped from 263 to 237 (paired difference −5.2 percentage points, 95% bootstrap interval −8.0 to −2.4). Even privileged per-panel counts recovered none of the 62 new orders. These results concern structural generation before projection.

Providing the true positions of free edges, openings, closures and panel boundaries recovered nine of the 62 new orders. Supplying opening attributes in addition recovered seven further designs. Supplying closure addresses instead recovered 13 further designs. Neither single addition recovered the remaining 33. These reference interventions affect subsequent predictions and measure conditional recoverability. Their scores are excluded from the blind generation results.

### Separating assignment from position generation

We [erased closure addresses and opening attributes](../docs/joint-assignment.md) and learned a one-to-one assignment between openings and later closures. A bidirectional model predicted endpoint order and orientation from either the opening context alone or the candidate pair. On true edge classes, both models recovered 466 of 500 oriented orders. The causal decoder recovered 371. On the 62 new orders, the pair-conditioned model recovered 46 with aligned images and 36 when given the previous image. This diagnostic discloses position classes for the entire design.

On the generator's mean-selected positions, the original decoder recovered 271 oriented orders, the separate model 274 and the pair-conditioned model 270. All recovered just one new order. We next trained matched causal generators emitting either full actions or only position classes. Applying the same pair-conditioned assignment to both, generating classes alone reduced exact recovery from 182 to 165 (difference −3.4 percentage points, 95% paired bootstrap interval −5.8 to −1.0). Correct positions provide strong evidence for assignment. Generating them remains an obstacle on novel structures.

We redrew the greedy generator's own positions with the frozen coordinate and instruction heads. Both reassignments increased T2 passes from 158 to 160 and reduced whole-design verification from 102 to 101. The single lost design changed one flip and retained every partner. After redrawing, only 25 of its 34 seams matched. T2 still passed.

### When identical topologies require different instructions

We [grouped designs with identical serialized topology](../docs/assignment-intent.md), including every closure address, flip and endpoint order bit. We further required identical relation types and argument sides on every seam. A topology-only amount predictor with access to these roles must choose a common inverse ratio for the same opening within each group. For a donor of length D and declared ratio r, the inverse ratios that request a receiver length within 3 mm form the closed interval centered on 1/r with radius 3/D. The maximum overlap of these intervals gives the largest number of simultaneous successes attainable by a constant prediction.

Among the 2,379 development gathers whose reference geometry satisfies that tolerance, 220 had a repeated key. At least 72 of those 220 must miss even with the best constant per key. The analogous training bound was 7,670 of 16,338 repeated observations. These empirical bounds concern discrete topology and roles. They leave open the value of continuous geometry or image evidence.

Within 21 repeated groups of identical topology and roles, we permuted image-derived predictions across designs while keeping all seams of each design together. The model received true boundary actions and the evaluator selected the correct donor direction. On 228 gathers, the independent head hit the 3 mm threshold 90 times, compared with an expected 78.364 after exchange (two-sided permutation p = 0.0091). Mean absolute error fell from 25.119 to 16.671 mm (p = 0.0002). A post hoc split outside the 1.10 training mode gave 30 hits on 164 gathers against an expectation of 19.5. Image evidence helps resolve some of the ambiguity, but most nonmodal requests remain outside tolerance even with the correct structure and direction.

### Supervision by differences within a sewing program

We compared absolute inverse-ratio supervision with an auxiliary loss on differences between images with identical actions, relation roles and stitch positions. A shuffled control applied the same loss to a random cycle of the eligible observations. The three models used identical initialization and 18 epochs on 10,000 training designs. Only 17,865 of 55,096 training gathers had a matching partner.

Under known actions and donor direction, the matched and shuffled models each hit 29 of 164 repeated nonmodal requests. On generated drawings, 711 matched nonmodal gathers had the correct predicted type and donor. After projection the matched model satisfied 107 of these joins, the shuffled model 105 and the absolute model 100. The matched-minus-shuffled difference was +0.28 percentage points (95% paired design bootstrap interval −1.40 to +1.99). Of 130 correct requests by the matched model, 91 survived projection. All three models and the fixed 1.10 control verified exactly the same 102 of 500 development designs. The experiment provides no clear evidence that supervising within-program differences improves whole-pattern verification. [Protocol and paired data](../docs/gather-contrast.md).

### When satisfying a predicted gather prevents verification

On 57 completely matched development drawings with a nonmodal gather, 21 admitted all reference constraints within our 10 mm motion family. Requiring the already satisfied predictions of the independent readout to remain within 3 mm reduced this set to three. Requiring at least one additional prediction to pass reduced it to one. The same counts occurred for within-program training. These are optimistic feasibility bounds for two specific acceptance rules. They omit cutting, rematching and the optimizer's stricter objectives.

All 18 losses under hit preservation had at least one predicted rule incompatible with the reference at the same stitch. In 14 of the 21 designs a correctly directed gather already satisfied by the projection specified an incompatible amount. Retaining only the achieved equality predictions left 17 feasible designs, while retaining only the achieved gathers left five. An acceptance test based on predicted rules can thus eliminate independently valid alternatives even if a reference solution lies within reach. [Feasibility witnesses and scoring protocol](../docs/seam-trade.md).

In a blind projection with the within-program readout, maximizing the number of additionally satisfied predictions while preserving prior hits reduced reference violations from 1,301 to 1,176 on 8,947 initial matches. The paired decrease was 0.250 violations per development input (95% bootstrap interval 0.186 to 0.324). No design changed T2 or verification. The largest increase in excess at a single matched seam was 30.874 mm. We retain the original projection and report the alternative as a diagnostic.

### Predicting and propagating uncertainty in gather amounts

We tested whether the model can identify an instruction that would prevent a reference-correct solution. On the generated donor and receiver length intervals, each candidate ratio defines a feasible subinterval of donor lengths. We computed the predicted mass that could satisfy its own relation but could not coexist with the proposed point instruction, normalized by the individually feasible mass. A separate closed-panel program determined compatibility using the reference after sealing all predictions.

Of 711 matched nonmodal gathers with the correct donor, 482 satisfied the independent head's own instruction after projection. The reference alone was attainable for 385. On these, 231 predictions were incompatible with the requested amount. Conditional risk achieved .760 AUROC against .720 for donor length and .742 for uniform feasible mass. The paired difference from uniform was .018 (95% design bootstrap interval −.020 to .056). When we fixed the number of released predictions within each design, conditional risk detected 224 conflicts across all types and directions, compared with 219 for uniform. Both left 15 of the 21 previously reference-feasible complete nonmodal designs geometrically attainable. This diagnostic allows reference access only to the evaluator.

We also compared the point median, its half-weight variant, expected absolute residual and expected regret relative to the minimum attainable at each donor length. For receiver B, donor D, inverse ratio U and lower median m, regret is E∣DU − B∣ − D E∣U − m∣. The affine subtraction removes the cost of irreducible spread at the best receiver, preserving a convex piecewise-linear objective. Expected loss shortened 1,112 of 2,408 proposed donors, compared with 639 for regret. Regret reduced overall matched violations from 1,288 to 1,262 relative to median, but nonmodal successes fell from 123 to 111 of 711. Halving the point weight reduced violations to 1,249. All four methods verified the same 102 of 500 designs. [Detailed derivation, blind controls and length audit](../docs/gather-risk.md).

A post hoc length audit used the original correspondence for 711 matched nonmodal gathers with correct direction. Before projection, mean signed donor error was −35.357 mm, versus −1.320 mm on the receiver. Median projection reduced donor MAE by 2.802 mm but increased receiver MAE by 2.626 mm. Centering reduced donor MAE by 1.430 mm relative to expected loss (95% paired design bootstrap interval 0.815 to 2.099 mm). Its difference from median was inconclusive. These results concern generated matches. Further work must distinguish size errors from correspondence errors.

### Can dimension supervision improve the generated panels?

We replayed the frozen model under the reference action sequence to separate address errors from endpoint errors. Across 150 correctly directed nonmodal gathers in 37 designs with identical structural actions and stable edge addresses, mean donor error was −24.855 mm. The chord accounted for −24.838 mm. With the free action sequence the same inputs reproduced the identical coordinates on this subset.

We trained two matched vertex decoders on the same 10,000 designs. An extra loss on the two chord lengths reduced donor MAE by 6.469 mm on the original 711 directed matches (95% design bootstrap interval 4.078 to 8.841). On fresh matching it gained five verified garments and lost five, with T2 dropping from 158 to 153 of 500. Supervising the difference between the two chords reduced donor MAE by 4.529 mm, with 99 verifications. On the original addresses this second decoder repaired 30 nonmodal violations and introduced 13 after projection, yet added 155 violations overall. Splicing its gather endpoints onto the old panels before projection broke 550 neighboring joins and repaired 265.

We therefore project proposed edge vector changes onto the closure constraint of each panel. Protected edges are translated rigidly. Free straight edges absorb the closure residual in equal shares. On a loop without a free straight edge, subtracting the mean proposed change from each gather edge is the least-squares feasible projection. Integration with zero mean displacement recovers the vertex positions. This intervention uses a second vertex decoder and is exploratory.

This construction preserved every pre-solve reference pass flag on 7,906 originally matched seams outside predicted gathers. On rematching it reduced projected violations from 1,317 / 8,947 to 1,300 / 8,953 under the same predicted instructions. T2 rose by one, yet the same 102 of 500 designs verified. Among 333 changed designs, 229 had a maximum raw vertex displacement above 10 mm relative to the original decoder, before applying the common 10 mm solver. The result therefore cannot establish a better repair under a single motion budget.

On transported drawings, 23 of 58 completely matched designs with nonmodal gathers admitted the reference constraints within budget. Only two also admitted the generated constraints. Replacing just the ratios on correctly directed gathers increased that diagnostic count to 14. For both joint witnesses the blind solver passed all its own instructions and still failed the reference. These results separate the problems of reaching a feasible drawing, specifying an accurate request and selecting among admissible solutions. [Derivation, experiments and limitations](../docs/gather-span.md).

### Do repeated gathers share a recoverable amount?

We label a pair of gathers within one training design positive when their inverse ratios agree within 10⁻⁶. The learned pair score uses a symmetric distance between endpoint embeddings. A joint head averages inverse ratios with these weights, a matched control predicts each amount individually, and a third model permutes the weights within each garment. All three receive the same auxiliary pair supervision. This target describes numerical agreement. Two equal values need not come from the same parameter in the drafting program.

On 2,093 pairs with both gathers correctly identified and matched, the score achieves .990 AUROC. On 72 designs containing both agreement and disagreement, mean within-design AUROC is .998. Yet the joint head reduces matched violations by only 11 compared with individual prediction (mean difference −.022 per design, 95% interval −.068 to .026), and all three models verify the same 102 of 500 garments. This separates recognizing a repeated amount from estimating its value.

For a donor length D and true inverse ratio u, the raw request passes when its predicted inverse ratio lies in [u − 3/D, u + 3/D]. Any nonnegative normalized weighting of fixed scalar proposals lies between their minimum and maximum. Among 603 correctly directed nonmodal gathers with a confirmed peer of the same amount, 255 have no intersection between the acceptance interval and the range of the peer head's unpooled values for that group. Even an oracle choosing weights separately for each of those seams cannot recover the request from that group. A separate trial on the two previously feasible transported designs attempted three different blind solutions inside the original predicted bands. Neither design verified under any trial. [Details and reproducible controls](../docs/gather-peers.md).

### Pooling features before decoding amounts

With the affinity model frozen, we trained matched decoders that concatenate a local endpoint representation with its own features, a permuted context or a learned weighted context. Each decoder can predict outside the old scalar range. Among 353 nonmodal matches outside the earlier same-value hull, 17, 15 and eight respectively met the request tolerance before projection. Across all 711, learned aggregation reduced mean absolute request error by 0.680 mm compared with self context, but gained just one net hit and lost 18 net reference passes after projection. Exchanging complete predictions only among identical generated structures and directed roles increased the learned head's mean error from 19.419 to 25.565 mm on 217 matches. The observed 37 hits were close to the permutation expectation of 38.767.

The learned and shuffled heads verified the same 103 garments, one more than self context. The additional design has four gathers with two repeated amounts. The sampled permutation preserved the two high-affinity pairs. In a post hoc intervention on this design, the learned head verified under all eight pair-preserving permutations and none of the 16 pair-breaking permutations. The shuffled head verified under every permutation and also with exchange disabled. This distinguishes dependence on a learned association in one fitted model from the broader question of whether the association is needed for success. [Methods, controls and results](../docs/peer-features.md).

### Does the amount head need a direct image input?

We [intervened on a second input](../docs/image-amount.md) to the gather head, holding its directed endpoints, generated actions and roles fixed. The three variants used repeated endpoints, image cell statistics or the same projected features available to the generator. Across 711 correctly directed nonmodal matches the mean absolute request errors were 18.666, 16.001 and 18.155 mm. The respective counts within 3 mm were 132, 118 and 132. Swapping only the second branch within groups of identical actions and roles increased mean absolute error for both direct visual inputs on 217 matches. The hit counts were close to their permutation expectations. All three variants verified the same 102 designs as the prior independent model. Thus direct access to the render helped average precision without resolving whole-design failures.

Among 398 failures of the independent model, 333 lacked complete initial correspondence. We therefore measured whether the generator could use shorter sequences to place sewn and free edges. Of 62 designs with new oriented orders, nine had a training match for the complete ordered sequence after removing partner addresses and opening attributes. In 61 designs each individual panel's sequence occurred in training. Literal edge sequences recover the remaining case. This measures representability in source order. It leaves visual prediction, sewing assignment and generalization outside the component library open.

### Can whole panels predict new sewing structures?

We [trained two decoders](../docs/panel-sequence.md) with the same 487,227 parameters and update schedule. One emits free edges, openings and closures individually. The other also emits complete panel words and uses literal spelling for a random fifth of training panels. Both rely on the same frozen global assignment. With width-eight search and mean log probability per expanded action, the mixed decoder gained 23 exact graphs and lost 20 relative to the edge decoder, reaching 160 versus 157 on 500 development inputs. Each selected one exact graph among 111 unseen graphs and none of 62 previously unseen oriented orders.

Of 3,885 complete mixed paths, 1,898 repeated another path after expansion. Enforcing one encoding per panel nearly doubled the number of distinct candidates but left exact coverage at 207 designs. Disabling literal generation raised coverage to 278, of which 165 were selected correctly. Only two designs with a new oriented order had a correct candidate under this restriction. In the mixed beam, 54 of 62 new orders missed even the multiset of sewn counts per panel and another five had no completed path. A prior check showing that 61 could be expressed using known panels substantially overestimated what the model could predict.

### Does the generator use panel identity?

In a [matched training study](../docs/part-auxiliary.md), we supervised panel identity and the number of sewn endpoints at each panel start. With true previous actions, the model predicted 574 of 743 ambiguous later identities correctly. Random exchange of images among identical prefixes gave an expectation of 416.6. Nevertheless, autonomous decoding with auxiliary supervision recovered 164 exact graphs versus 183 without it. With identical downstream models and independently predicted amounts, the corresponding whole-design verification counts were 100 and 106. The auxiliary heads can extract visual evidence without translating that evidence into more accurate sewing graphs.

The original action model passed whole-design verification on six untreated drawings, 84 after enforcing equality and 106 with predicted gather roles. Holding the ratio at 1.10 verified exactly the same 106 as learning the ratio. All 22 gains over equality came from 35 designs whose gathers used only 1.10. Of 303 designs requiring another ratio, 62 had complete initial correspondence and none verified. The learned policy also reduced mean panel IoU from 0.70662 to 0.70410 relative to the unsolved output. These development results support separating the effect of projection from that of the predicted instructions.

Replacing the program-trained role classifier with one trained on measured curves, holding coordinates and 1.10 fixed, changed the count from 106 to 105. The same 22 designs with only 1.10 gathers passed both policies. The one additional design had no reference gathers and passed under equality. Neither arm removes the program-based training loss for coordinates. We cannot isolate a substantial whole-design benefit from the source of role supervision here.

### How much can perfect declarations repair?

We [replayed the same Plain drawings](../docs/plain-limits.md) with progressively more information from the evaluator. Of the 500 images, 15 were rejected and 308 lacked complete initial correspondence. Giving correct ratios only to correctly directed gathers increased whole-design verification from 106 to 116. Correcting all matched gathers reached 122 and restoring ease reached 123. None of the three interventions produced a new verified design on the 111 unseen graphs.

Of 62 completely matched designs requiring a nonmodal gather, 36 had at least one individually unreachable seam even under a relaxed chord bound. Another five failed once fixed directions and shared vertices were enforced. Of the remaining 21, only one admitted both the model's requests and the reference constraints. Replacing amounts on correctly predicted donors raised this to 15. Reference-only geometric feasibility and the compatibility of predicted instructions are distinct bottlenecks.

The unseen graphs gave 800 completed action paths under width-eight search. A reference selector could find a matching panel multigraph for 27 of 111 designs, complete correspondence for eight and verified outputs for five. The blind choice verified three. Among 93 with a nonmodal gather, even reference selection could not find a verified output using predicted instructions. The candidate list leaves little room for improved ranking alone.

### The effect of supplying the correct sewing actions

On the 111 unseen graphs, [supplying every anonymous action](../docs/plain-limits.md#what-if-every-anonymous-structural-action-were-correct) while still predicting all coordinates and relations increased complete matches from 3 to 27, verified outputs from 3 to 7 and mean panel IoU from 0.555 to 0.706. Fixing the supplied panel identities during evaluation raised pre-projection complete matches from 27 to 100. The median additional outline cost among the 73 recovered designs was 0.192 mm per reassigned panel. This sensitivity makes a geometry-only assignment an imperfect proxy for structural correctness.

Geometric feasibility remained a separate obstacle. At known panel and edge indices, 104 reference drawings could satisfy the declared operations within 10 mm. Only 18 drawings generated from the same actions could do so. On 93 designs with a nonmodal gather, six generated drawings admitted the reference constraints and none admitted both those constraints and the model's predictions. These interventions use information unavailable to an image-only model.

### Coordinate supervision on a fixed action stream

We [varied the aggregation of seam losses](../docs/design-pooling.md) while holding predicted partners, instructions and the projection budget fixed. On 500 development images, direct residual supervision raised verification from 82 to 106 relative to coordinate training alone, at a mean IoU cost of 0.00135. With a relaxed 10 mm allowance in training, averaging over seams yielded 98 verified designs. Taking the maximum penalty per design yielded 81 (two gains and 19 losses, −3.4 percentage points, paired 95% bootstrap interval −5.2 to −1.8).

With supplied actions and known addresses on 111 unseen graphs, the maximum objective reduced the mean largest raw residual from 117.7 to 89.9 mm but increased the number of seams above 3 mm from 3,487 to 3,651 out of 4,716. The result illustrates the cost of optimizing one extreme residual when an entire set of relations must hold. Across all six coordinate variants, no image-only drawing passed whole-design verification on the 303 inputs with a nonmodal gather.

### Separating instruction and geometry failures

On the 93 unseen graphs with nonmodal gathers, [restoring the original outlines](../docs/incident-rules.md) made the reference system feasible on 86 designs. Adding the predicted instructions removed all 86 solutions at the design level. Replacing only the amounts of correctly directed gathers recovered 21 designs. Replacing only missing, spurious or reversed gather instructions recovered five. The remaining 60 required both substitutions. These are privileged compatibility tests under the fixed movement model.

On 500 image-only inputs, a shared readout of adjacent stitches verified 103 designs versus 101 with endpoint features alone (four gains and two losses, +0.4 percentage points, paired 95% interval −0.4 to +1.4). Permuting the neighborhood graph within designs reduced the count to 84. The archived independent model verified 106. We found no reliable gain over the local model in this single-seed study.

### Training through a shared-vertex placement step

We [trained two coordinate decoders](../docs/closed-lengths.md) from the same initialization with identical image features and stitch addresses. One predicts independent side lengths. The other projects each pair onto the ray specified by the predicted direction and ratio. Both use three differentiable vertex updates with a cumulative 10 mm L1 limit per vertex. They share a separate 10 mm downstream projection. The linked targets met every predicted relation, but 6,326 of 13,078 realized seam pairs exceeded the 3 mm tolerance before downstream projection.

With predicted instructions in the solver, the linked decoder left 1,373 reference violations on 9,061 matched seams versus 1,501 on 9,088 for independent lengths. It verified 98 of 500 designs versus 101 (three gains, six losses, paired 95% interval for the difference −1.8 to +0.6 percentage points). On the same linked drawings, predicted instructions gained 23 verifications over an equal-length solver without losses. All gains occurred among the 35 designs where every declared gather ratio rounded to 1.10. Neither policy verified any of the 303 designs with a nonmodal gather. We therefore separate evidence for downstream instruction execution from the unresolved question of continuous ratio generation.

### Closing panels after projecting edge lengths

We [predicted directed edge vectors](../docs/panel-vectors.md) and imposed the predicted gather ratio or equality before enforcing zero vector sum on each panel. With the same downstream solver, this increased verification from 84 to 110 of 500 image inputs (27 gains, one loss, paired 95% interval +3.2 to +7.4 percentage points). Applying the constraint only at inference also verified 110 designs. Relative to the historical vertex baseline, the trained vector model gained five and lost one, while IoU decreased by 0.00206. Its generation step moved at least one vertex more than 20 mm from frozen predictions in 421 of 485 valid designs.

No method in this comparison verified any of the 303 designs containing a nonmodal gather. On a diagnostic subset of 93 such designs with supplied topology and true gather roles, using a common 1.10 ratio yielded seven drawings with a reference solution within 10 mm. Supplying the actual ratios on the same initial vectors raised this count to 79, of which 52 returned solutions passed cut checks. This intervention uses privileged information. It identifies a limitation of the fixed-ratio policy without establishing that one image determines the intended ratio.

### Conditioning gather amounts on image regions

We [compared shared and directed spatial queries](../docs/spatial-ratio.md) on frozen generated edge vectors. Among 752 matched nonmodal gathers with correct donor directions, a shared query met the 3 mm request tolerance 146 times and a directed query 134 times. They verified 110 and 106 of 500 designs respectively. Shifting only the directed query's image branch increased mean request error by 5.68 mm but left the set of verified designs unchanged. Supplying the correct topology and roles still left 608 of 961 nonmodal requests outside the union of four candidate amounts at the frozen donor lengths.

A fallback to 1.10 when every predicted request agreed with that value within tolerance verified 112 designs with the shared query. We designed this rule after examining development failures. The two gains over the prior model had unchanged correspondence but lacked exact topology. IoU decreased by 0.00159 and exact verifications stayed at 77. This exploratory result leaves the primary hypothesis unresolved.

### Shared gather parameters

The [grouping study](../docs/gather-groups.md) distinguishes equal ratios from common edit responses. Across 165 parameter interventions on 74 designs, 152 affected at least one original gather's arc-length ratio. Given program lineage and one responding seam's updated reading, proportional transfer reproduced the material ratios within a frozen 3 mm request budget for 542 of 547 seed choices. Exact replay held for every seed in only 112 of the 152 edits. This diagnostic depends on recorded lineage and known seam addresses.

On 500 autonomous development generations, learned pooling verified 112 designs against 110 for independent estimation. A size-preserving permutation verified the same 112. Both gains occurred where permutation left memberships unchanged. Among 193 designs where the permutation changed groups, no verification changed. These data do not establish an end-to-end benefit from predicting shared memberships.

### Correcting the numerical request at a generated address

The [frozen-address study](../docs/matched-ratios.md) supplies privileged reference ratios only for matched gathers with the correct predicted donor. Independent verification rose from 110 to 129 of 500 when substituting ratios during projection, and to 142 when also substituting before panel closure. The latter comparison gained 32 designs without losses. Initial correspondence was unchanged on every gain, while overall stitch F1 fell from 0.71219 to 0.70646. All 32 gains occurred on graphs present in training.

Of the 93 unseen graphs requiring a nonmodal gather, ten were rejected and 83 lacked complete correspondence. Correcting both roles and ratios reduced violations on fixed matched seams from 251 to two without verifying any of those designs. Treating paired subdivisions as equivalent in addition to collapsing free edge runs increased graph matches from two to three. Neither relaxation is used in the main evaluation.

### Which address changes survive geometric evaluation?

We compared [two reversible pointer rankings and an action-family loss](../docs/live-address.md) using the same frozen image features and downstream prediction heads. Relative to the original 183 exact graphs on 500 images, the alternatives produced 173, 166 and 167. Independent verification with predicted relations before closure and at projection changed from 110 to 109, 108 and 109. Under equality projection on the unconstrained vector drawings, the corresponding counts were 63, 63, 63 and 66.

The population split limits this result. On 303 designs with at least one gather ratio different from 1.10, only the family-loss variant verified a design. For that single post-selected success, replacing predicted ratios with 1.10 or equality produced two errors under the same six matched addresses. The successful predicted program met all six requirements. None of the four models verified any of the 93 unseen nonmodal designs.

### When should the model decide to gather?

In a [matched image experiment](../docs/opening-bits.md), a gather bit replaced the endpoint order convention at the first occurrence of a seam. Exact graph matches fell from 183 to 167 out of 500. On the same generated paths and closed drawings, substituting this bit for the later classifier at projection gained one verified design and lost one. Substitution at both closure and projection gave 113 verified designs compared with 110 for the later classifier, a paired difference of 0.6 percentage points with a 95% bootstrap interval from −0.2 to 1.6. Neither policy verified a design among the 93 unseen graphs with nonmodal gathers. These exploratory results leave the advantage of early type prediction unresolved.

### Predicting the drafting rule when its second edge appears

We trained a direction-equivariant relation head on the hidden states immediately after the two participating edges. Its classification and amount losses either stop at the head or also supervise the image-to-action decoder. Both variants use the same frozen geometry network. In the [paired development study](../docs/completed-pairs.md), allowing the relation loss to update the decoder changed exact graph matches from 183 to 177 and complete initial correspondences from 180 to 169 out of 500. Full programs verified 69 designs with stopped gradients and 80 with joint training.

![Native T2 and progressively stricter independent checks on 500 images](completed_pairs.svg)

Compared with unsolved geometry-only generation, the joint program improved native T2 from 0 to 163 passes, while mean panel IoU decreased from 0.7065 to 0.6857 and stitch F1 from 0.7115 to 0.6934. The comparison combines projection, supervision and a change in which seam declarations the checker sees. Holding the Joint drafts fixed, full execution gained 30 native passes and lost six relative to using 1.10 on the same predicted gathers with ease approximated by equality. Under independent rules the comparison reversed, with one gain and nine losses. Requiring stable complete matches, cut safety and directed compliance yielded 66, 86 and 80 verifications for equality, the fixed factor and the full program. All three verified zero of 303 designs containing a nonmodal gather.

On the 169 Joint drafts with complete initial correspondence, replacing the program with the reference operations under the same displacement bound verified 100 designs. This rescued 20 failures, including 10 nonmodal designs. The other 69 cases remained unverified. No initial Joint draft matched every stitch among the 93 unseen nonmodal examples. The experiment supports a gain over equality on common drafts, but does not establish the benefit of learning continuous amounts over a fixed-factor rule. It also exposes a selection problem when the generated declaration doubles as the evaluation criterion. These observations are from one development run, separate from the proposed primary test.

### The cost of guarding uncertain ease

We interpolated between the equality approximation for ease and the full directed solution while keeping the predicted declarations fixed. A per-panel bound on worst-case length mismatch changed 50 Joint drawings and recovered seven verified designs relative to full execution, losing one. The resulting 86 verified designs exactly matched the equality approximation. Among 392 matched joins with correct ease type and direction, 222 had more than 3 mm of positive excess and passed the directed reference check under full execution. Only 12 did under either the approximation or the bounded solver. This [development diagnostic](../docs/completed-pairs.md#how-much-directed-ease-can-a-conservative-solver-retain) shows why a higher pass count alone gives little evidence for preserving intentional ease.

### Selectivity and missing candidate structures

Across 500 development images, retaining only ease predictions with a directional class score of at least 0.90 raised Joint verification from 86 to 89 relative to suppressing all ease. All three gains were on seen graphs and none recovered the exact topology (paired two-sided p = 0.25). A subsequent rule that reverted four designs when a non-target seam newly exceeded tolerance reduced new reference errors from 28 to seven and preserved these gains. Independent T2 still fell from 126 to 123. This mixed result does not establish superiority over the simpler baseline.

On 93 unseen designs with nonmodal gathers, [the candidate audit](../docs/selective-ease.md) found at least one path with the correct stitch count for only 35 designs across both eight-candidate lists. Nine paths on five designs achieved complete geometric correspondence. For each of those nine, even the minimum displacement required by the transferred declarations exceeded the 10 mm budget of the current direction-preserving seam model. These failures involve both discrete coverage and the starting geometry.

### Exposure to generated connectivity

We replaced training contexts only for panels that align unambiguously across all longest monotone matches and preserve their incident partner addresses and flips. This [generated-context experiment](../docs/generated-context.md) replaced 13,782 of 109,440 training panels after warm-up. Late verification changed from 110 to 109 of 500. The intervention cannot supervise a new unmatched panel.

Increasing the image contribution specifically to stitch-opening odds recovered eight additional oriented first choices on 93 unseen nonmodal designs. All eight orders occurred in training and were already available among the original candidates. Across 500 images exact first choices fell from 183 to 154. Two guided outputs had complete geometric correspondence. Neither passed verification. On these two designs, all 16 independent residual violations satisfied the predicted rules. Replacing gather identities and ratios together before closure and projection eliminated all 16 violations, while either substitution alone left both designs failing. This privileged diagnostic isolates rule failures where correspondences exist. It leaves the lack of coverage on unseen sewing orders unresolved.

### Joint prediction of donor and amount

We [compared two scoring rules](../docs/signed-feed.md) on a common signed representation of fabric removal. Coupling direction and magnitude in the cumulative loss reduced the number of violations relative to the original predictor from 1,039 to 986 on 8,983 fixed matches. Garment verification stayed at 110 of 500. Scoring direction and conditional amount separately yielded 978 violations and 111 passes. Both program-supervised variants verified the same one of 303 nonmodal designs. Of the 62 previously complete nonmodal drawings, 44 had correct donor assignments under separate scoring. Only one of those 44 met all gather tolerances. These results leave both ratio accuracy and geometric feasibility as possible limitations.

### Correct amounts before panel closure

Among 43 previously complete nonmodal development designs with correct Separate roles and residual gather failures, [substituting the required ratios](../docs/signed-feed.md#which-predicted-amounts-can-the-solver-rescue) restored verification on 21 at the final solve and 34 when also applied before panel closure. Quantization to the nearest available fraction preserved every verification decision. In 25 cases early substitution moved at least one initial vertex by more than the later solver budget. These are reference-assisted interventions. The amount predicted from the actual image hit the 3 mm request tolerance on 143 of 756 correctly directed nonmodal gathers, compared with 83 after averaging distributions from eight substituted training images on the same paths.

### Combining panel sequences

We [joined image-retrieved panel fragments](../docs/panel-splices.md) with matching ordered flips on the pending seams. Forcing unseen serializations reduced exact first choices to three of 500. The eight highest scoring recombinations contained five exact graphs absent from both existing lists, including one on a novel oriented sewing order. Out of 50 designs with an exact graph among all 64 proposals, selecting the highest scoring exact candidate with reference access produced 28 complete correspondences and 17 verifications. No exact candidate selected this way on the 93 unseen nonmodal designs achieved complete correspondence. We keep the original generator and distinguish graph coverage from geometry-conditioned matching.

### Proposal coverage and autonomous generation

[Image-weighted panel fragments](../docs/fragment-votes.md) increased exact graph coverage among 64 proposals from 50 to 59 of 500 development designs. Holding the original scorer fixed, the same 111 garments passed verification before and after expanding the search. All 15 empty searches produced drawings, yet none obtained complete correspondence. A single retrieved training sequence drawn from the query image recovered all 15 outputs as well. On 54 unseen sewing orders with nonmodal gathering, no tested selection policy attained complete correspondence. We retain the original search for the relation study.

### Equality from the start of closure

With the same generated actions and initial panel vectors, [Separate and Equal](../docs/geometry-controls.md) verified 111 and 92 of 500 development designs. Separate gained 25 and lost six. Both verified the same four of 111 designs with unseen topology. Mean panel IoU increased by .0127, with little change in stitch F1. The original T2 endpoint favored Equal by 63 designs. An exploratory replay found 68 Separate and three Equal designs that passed all matched checks but failed an equality default on an unmatched seam. Among 176 designs with complete correspondence in both arms, T2 favored Separate by 18. This conditional analysis leaves the original T2 result unchanged. All 111 verified Separate designs retained their seam tolerance in metric DXF and both rest meshes. The equal-budget comparison of program and measured supervision yielded five gains and one loss in verification, insufficient to establish a supervision advantage.

### Panel availability and selection

A [panel-level recombination study](../docs/panel-paths.md) tested the 500 development images. With the original beam, only nine of 111 unseen reference graphs could be reconstructed even with arbitrary reassignment of the generated sewn positions. Combining panels from image-conditioned candidate lists increased exact graph coverage from 283 to 315 of 500 with the original lists retained. The top choice remained exact for the same 183 images. An exploratory alternative used image regression to choose oriented sewing order and the original decoder to choose among its serializations. On unseen graphs this increased oriented agreement from eight to 17 of 111. Fourteen of those 17 lacked complete correspondence under independent geometry matching. Across all 500 designs mean panel IoU rose from .7170 to .7257, while verification had three gains and three losses. We report proposal coverage separately from autonomous recovery.

### Cross-panel context and correspondence sensitivity

In a [matched-width ablation](../docs/panel-context.md) on 500 development inputs, broadcasting the opposite panel summaries decreased verification from 112 to 107 designs. Adding predicted signed transfer yielded 108. Masking the transfer channels at inference reduced mean IoU by .0033 but changed no verification decisions. We found little evidence that the drawing head's access to this context improves whole-garment consistency.

For 183 inputs with exact generated graphs, holding edge assignment deterministic and varying equally optimal panel maps gave 61–79 complete, direction-preserving passes with Separate and 41–58 with Equal. This diagnostic uses the original addresses after solving. Only two of these inputs have unseen graphs. A separate check without matching found that 211 of 500 native reference drawings violate at least one declared relation by more than 3 mm. Even among the 289 remaining designs, Separate improved verification (85 vs. 69) while reducing T2 passes (124 vs. 149). We retain the full denominator.

### Separating source disagreement from amount prediction

We [traced 14,266 reference stitches](../docs/declaration-trace.md) to their source specifications. Applying the harvested declarations at the original addresses produced 664 errors above 3 mm, compared with 652 after serialization. Geometry conversion introduced ten violations and cleared 22. Among 183 generated drawings with complete initial correspondence, none of the 281 offending matched seams violated the tolerance on the reference itself. In 43 of the 71 affected designs, the predicted ratio alone would violate tolerance at the final donor length on every offending seam.

We tested an interval decision rule that maximizes the common conditional probability mass covered by the seam tolerance under a shared latent rank. It verified 107 of 500 designs, compared with 106 under independent intervals and 111 using the conditional median. The fixed-address analysis traced the four losses under shared intervals to changes in donor length that pushed initially feasible predictions just outside 3 mm. Errors for nonmodal amounts increased even before closure. We retain the median.

### Visual evidence under fixed and generated sewing instructions

A [multiscale image experiment](../docs/fold-bands.md) added directional intensity differences to the gather amount predictor. On 164 nonmodal gathers with supplied actions and roles, the model met the 3 mm tolerance 41 times. Exchanging only the higher-resolution derivatives within groups of identical programs reduced the expectation to 24.7. The association also survived a test that grouped designs by generated actions and predicted roles. Among 219 eligible nonmodal gathers, aligned predictions hit 46 against an exchange expectation of 33.2.

Dependence on local image detail did not yield a consistent advantage over matched training with only coarse inputs. Holding the original generated correspondences fixed, multiscale training gained 62 solved hits and lost 57 relative to coarse training on 760 correctly directed nonmodal gathers. Both verified 112 of 500 whole designs, with two gains and two losses between them. On 111 unseen graphs, each verified four. These conditions separate sensitivity to the image from end-to-end recovery.

### Panel substitution under an explicit interface

We recombined contiguous groups of panels from predictions for the same image, preserving all exterior seams and their order of attachment. On 111 development designs with unseen contour graphs, matching the entire pending seam state increased the number of lists containing the correct graph from eight to twelve. None of the four additional successes appeared in the first eight positions under the decoder score. Relaxing the interface to the seam ends touched by the edit increased the number of designs with attainable panel and seam counts to 81. The proposal limit reduced that number to 67. Neither variant changed first-choice exact recovery (2/111). The [paired results and reachability analysis](../docs/panel-interfaces.md) distinguish the effect of list truncation from selection failure and from the limits of a single substitution.

### How far can one panel substitution go?

At equal proposal counts, [prioritizing missing panel and seam count pairs](../docs/panel-quota.md) recovered all 14 previously pruned count matches on unseen structures. Only one of those additional designs had a candidate with the correct multiset of panel degrees. None matched the cyclic seam positions. We then used references to bound single-edit coverage. Allowing every original candidate as a host and removing the proposal cap gave the right counts on 99 of 111 unseen designs, the right seam positions on 35 and the complete graph on 17. This limit concerns one block substitution in the present candidate pool.

### Local changes in fabric allocation

![Two adjacent sections with the same total lengths but different local allocation](local_allocation.svg)

*The first three panels use an illustrative join. The fourth shows local agreement on the selected development runs. The uniform control retains both requested material totals before solving.*

A seam can transition from plain sewing to gathering along a smooth boundary. Matching mesh vertex counts, as in the [sampling stage of the implicit-field implementation](https://github.com/Cao-Cong0/Learning-Sewing-Patterns-via-Latent-Flow-Matching-of-Implicit-Fields/blob/cf5804937361de55e9ba95213d7224ac0d6550bf/Pattern_extraction/utils/patterns.py#L960-L1000), leaves the required local arc-length ratios unspecified. To test when the distinction matters, we [derive an interval of feasible ratios](../docs/paired-runs.md) for each pair of sewn edges, allowing each reference arc to shrink by up to half or lengthen freely. Even in this relaxation, 128 of 919 consecutive runs have no common ratio within 3 mm tolerance. Each combines plain sewing and gathering. Each original section passes individually.

Using the [same closed drawing](../docs/common-start.md) for all interventions, we match both segments of 117 of the 128 runs before solving. We count missing runs as failures. Separate achieves both directed tolerances on 109 runs. Replacing local requests by a uniform ratio while preserving each side's target material leaves zero successes. Both runs pass on 51 of the 64 affected designs under Separate. This subset deliberately concentrates on nonuniform requirements. It measures whether a generated program can realize them. The comparison does not show that program-derived supervision is necessary. Measured, trained on geometric labels, passes 113 runs. On the seven affected designs with unseen contour graphs, Separate passes both runs on two, with no complete directed successes on the entire drawings.

### From local requests to whole-design verification

To isolate the effect of the seam operation from rule-dependent panel closure, we hold the original image decoder, independently closed vertices, 8,974 matched addresses and the 10 mm movement limit fixed. The [common-start experiment](../docs/common-start.md) keeps all 500 development designs, including 15 rejected generations. Post solves for equality and verifies 63 designs. Separate verifies 83 and increases T2 from 103 to 126. Its verification gain is 4.0 percentage points (95% paired bootstrap interval 2.4 to 5.8). Mean IoU rises by .00176. Stitch F1 changes by −.00211 (−.00838 to .00410).

Preserving the target material sums while distributing it uniformly reduces verification from 83 to 62. Local requests gain 21 designs without a loss against this uniform control. An exploratory [partition by reference feasibility](../reports/run_effect_partition.csv) finds all 21 gains in the 64 designs containing at least one incompatible run. All 21 have correct contour graphs. In the remaining 436, Post verifies 63, Separate and its uniform control each verify 62. Even the reference-assisted diagnostic verifies none of the 111 unseen graphs in this experiment. Earlier controls allowed the rule to change the closure itself and must be reported separately. We need an independent test of the localized effect before making a general claim.

### How much does the generated layout already tell us?

We [looked up declarations](../docs/action-lookup.md) from 10,000 training examples using the model's generated action stream. Unrecognized layouts fall back to local cyclic stitch masks and adjacency. These controls share the image-conditioned generator and solver. The lookup has no separate access to the image or coordinates. It verifies 83 of 500 development designs, with one gain and one loss relative to Separate. A local-only table verifies 85. All three tables recover every one of Separate's 21 additional passes over equality. These gains span only three reference contour graphs. Each of the 128 incompatible reference runs uses a ratio of 1.1.

Separate still leaves 142 fewer errors on the same 8,974 matched joins than the fallback table (mean change −0.284 per input, paired 95% interval −0.450 to −0.110). Among 2,463 reference gathers outside the 1.1 mode, only 971 are matched. Separate assigns the correct donor and passes the final length check on 125, compared with 38 for the table. Neither verifies a single design among the 303 containing these ratios. This development result supports local allocation and identifies a conditional advantage in individual joins. It cannot establish that learned image-based rule inference improves whole-design verification over structural lookup.

### Prediction at fixed generated donor addresses

We [froze the generated layout and every predicted donor](../docs/generated-amount-exchange.md). Substituting median ratios from training at the same donor addresses reduced correct directed passes on nonmodal gathers from 125 to 65. Both methods verified the same 83 of 500 designs. We also exchanged complete predicted ratio vectors within identical generated layouts and donor maps. Only 78 designs had a compatible alternative with a different vector. Aligned predictions reduced absolute request error, but their 125 final directed passes were close to the exchange expectation of 121.3 (exploratory permutation p = .177). Providing reference ratios at correct donors during scoring raised verification to 89.

Only 62 of 303 designs requiring a nonmodal gather had complete initial matching. For these drawings we minimized the maximum vertex motion under all reference length constraints. In the current deformation family, 41 already fail the independent chord bound at 10 mm, one more fails with direction and support restrictions, and eight more fail when vertices must agree across edges. The remaining 12 admit a solution to the linear inequalities. The median required radius is 20.895 mm. These figures quantify a limitation of the generated starting geometry. They give no guarantee of successful cutting or rematching.

### Downstream failure analysis

For the [first additional pass from each of three generated layouts](../docs/gain-assembly.md), Separate and a 5% increase in the first predicted gather retained every independent length tolerance through DXF readback. At 25 mm meshing, two of three layouts acquired errors on other joins. All twelve 240-frame cotton XPBD runs, including the three reference controls, finished without convergence. Nonadjacent intersections appeared by frame 40. The selected two-dimensional gains do not establish successful draping.

#### Distinguishing placement, support and seam error

All three selected designs had trouser legs. Before gravity, a temporary [inseam guide](../docs/leg-routing-results.md) steered the inner joins between the legs. At frame 40, six of six reference hems encircled the intended leg with both endpoint gaps at most 3 mm, up from zero. At frame 239 all three guided references had fallen. The initial guide detector rejected all variants of one generated design. These failures remain in the original comparison.

The two standalone trousers had rest waist perimeters of 843 and 844 mm. A closed loop enclosing the procedural torso within its cylindrical band needs at least 1,025 mm. Even allowing 3 mm per seam bridge, the [minimum total extensions](../docs/waist-results.md) were 20.9% and 18.6%. We compared this mannequin to a mean avatar with and without continuous vertical support of the waist. Both trousers fell on both bodies without support. Only the second supported mean-body reference reached the static criterion, retained both legs and ended with no excessive gaps, nonadjacent cloth intersections or inside vertices. It had zero cloth–body triangle intersections at the final frame but 28 at frame 40. Its final 95th percentile absolute edge strain was 13.7%.

For this same design, selecting the inner seam from the hem loop allowed us to simulate the three previously rejected drawings. With each upper vertex supported at its own starting height, five sewn point pairs per drawing were over 3 mm apart. All five touched the fixture. Giving the copies of each sewn vertex a [common support height](../docs/shared-waist.md) removed all such violations without changing the 2D drawing. All three still intersected themselves and the body. No final vertex was inside the body in either condition. Even on the same mesh, final gaps depend on the assembly fixture. These selected trials give no evidence for a draping advantage from the generated instructions.

![Maximum sewn point gap and triangle intersections under individual and shared waist support](hem_transfer.svg)

### Joint feasibility of generated and reference instructions

We [varied the allocation of material](../docs/preclosure-allocation.md) between the two sides before closing the outline, keeping the image-generated action sequence, vectors, donor identity and requested ratio fixed. A least squares update penalizing motion through closure reduced average final vertex RMS movement by 0.211 mm (paired 95% interval 0.155 to 0.281). All four allocations verified the same 111 of 500 designs. These arms allow additional motion before the bounded projection. In the 62 complete nonmodal drawings on fixed initial correspondences, preserving the receiving edge target allowed all 62 predicted programs to be realized within 10 mm. Independent reference constraints were feasible in 27, but only three admitted both sets of constraints on a single drawing. Thus 24 drawings admit each set individually yet fail their conjunction in this deformation family.

![Feasible predicted and reference constraints](allocation_capacity.svg)

### Preserving tolerances during discretization

On the common-start outputs, [directing additional paired boundary samples](../docs/seam-sampling.md) to seams at risk of exceeding the predicted tolerance reduced new independent errors from 151 to 68 relative to a chord-loss control with the same number of boundary segments. Among 83 previously verified patterns, 80 retained their reference tolerances and a valid mesh versus 67 under the control. A post-hoc equality-only policy also retained 80 and matched the number of new errors on every input, indicating that the benefit here can be recovered from ordinary equal-length tests on the solved geometry. We have not verified a dynamic benefit.

### Can alternative ratios remove the conflict?

Every one of the 24 jointly infeasible Receiver cases has a [locally incompatible pair of requests](../docs/ratio-set-coverage.md). In 21 cases the model identified the correct donor on each conflicting pair but requested an incompatible amount. In three it missed a gather. Removing only the conflicting predictions while retaining all reference requests restores joint feasibility in 23 cases.

On the same generated outlines, we rank up to four further programs using either independent gather distributions or a learned model of which gathers share a ratio. With the original median retained first, five choices cover a jointly feasible solution on eight and nine of the 62 complete nonmodal designs respectively. Independent verification covers 112 and 114 of 500 designs with hindsight, compared with 111 for the median. Always applying the first linked alternative where available verifies 113 designs but increases the fixed-address reference violation count from 999 to 1,024. The opportunity for selection is small and the current rule sacrifices seam accuracy.

### Selection using the model's own seam checks

We [switch to the first linked alternative](../docs/ratio-selection.md) only when it introduces no new violation of its own instructions at any stitch address. This rule switches 263 designs, preserving the two additional verified designs. It repairs 51 independent seam errors and introduces 55. Average panel IoU decreases by .001207 (paired 95% interval −.001788 to −.000666). The rule therefore fails our joint development criterion. Both gains occur on previously seen contour graphs.

### What a training table recovers before closure

We also give [structural lookups](../docs/structural-closure.md) the same opportunity to set target lengths before panel closure. Backoff recovers 24 of the 25 additional verified designs that Separate gains over equality. Separate verifies 111 of 500, versus 108 for Backoff and 113 for a local lookup. Separate reduces errors on 8,983 fixed reference matches from Backoff's 1,149 to 978. It raises mean panel IoU by .005904 (paired 95% interval .004137 to .007789). Holding Separate's donor predictions fixed, its continuous ratios yield 142 correct directed passes on 986 matched nonmodal gathers, versus 17 with a constant ratio of 1.1. That intervention adds one verified garment. The local and full-design comparisons support different conclusions.

### Was the generated structure new?

Of 111 development targets with unseen contour graphs, 11 generations failed, 61 used a familiar graph, and 39 produced an unseen graph. [Comparing the two graphs directly](../docs/structural-closure.md#did-the-generator-recover-new-structures), only two reproduce the target and one also verifies under Separate. After merging consecutive free edges, 63 target graphs remain unseen. One is recovered and none is both recovered and verified. These failures arise even though the relation head reduces local errors on partially matched unseen outputs. The inventory tests training support. We have yet to demonstrate generalization outside the drafting component library.

### Transfer to external front views

On [seven external template families](../docs/external-fronts.md), the continuous representation reconstructs all 112 supplied 2D patterns, including 16 sleeveless jackets whose three-panel decomposition lies outside the default GarmentCode shirt branch. Neither original nor background-filtered images yield a single correct panel count among the eight proposals per design. Separate matches 24 of 1,536 reference joins in each condition. Cyclically shifting its predictions within each family matches 29 and 23 respectively. Penalizing surplus panels changes the original mean IoU from .545 to .165. The system satisfies its own seam instructions while failing to recover the requested structures. This development test has no independent labels for drafting intent.

### Where external transfer fails

An external pattern can be expressible yet scored incorrectly. With the source drawings supplied, both paired text grammars admit all 112 serialized external patterns. The program strings use placeholder equalities because reference instructions are unavailable. Decoding preserves all 1,536 stitch addresses. The geometric matcher nevertheless recovers only 1,440, and reversing panel enumeration changes the count on 64 garments. We [enumerate minimum-cost panel assignments](../docs/external-fronts.md#when-correspondence-changes-a-score) with the original edge matcher. Depending on tie resolution, 32 to 112 source reconstructions have perfect stitch F1. On the frozen small image model, even the most favorable assignment recovers only 27 stitches instead of 24, with zero complete garments. On 16 sleeveless jackets the assignment is unique and the model misses all 64 joins. The representation check does not measure image generation by the 8B adapters.

[Tracing every retained search branch](../docs/external-search.md) and allowing any panel order and cyclic start, we find a compatible two-panel prefix for 105 of 112 internal designs and none of 112 external designs. All external targets admit legal action sequences. Even in the original training order, compatible two-panel starts exist for 64 external designs. Permuting panels within each training example increases inventory coverage to 96. In a matched retraining experiment we alternate between native order and an order beginning with a joined panel pair. On original external renders, survival through the first panel's edge actions rises from 32 to 96 cases. Requiring the first separator reduces this comparison to 16 versus 18. Neither decoder retains a compatible second panel. Internal exact candidate coverage decreases from 60 to 52 designs. We therefore retain the native control. These tests localize a failure before continuous geometry and rule projection. They leave open whether different visual conditioning or a different factorization of panel and seam proposals would resolve it.

### Conditional and blind first-panel boundaries

A [reference-selected restart](../docs/panel-boundaries.md) retains the predicted edge actions and forces one panel separator. With contact training this exposes a correct two-panel prefix on 46 of 112 original external renders, versus zero when the same restarts choose the next action freely. The reference identifies eligible starts. In a separate blind test, eight high-scoring starts per image produce some compatible two-panel prefix on 19 designs, only three of which include a correct connection between the panels. No correct prefix reaches the eight highest scores. Conditioning on the first boundary exposes a search limitation, while the blind test shows a remaining shortage of correctly connected proposals.

### Do explicit contact proposals improve the complete design?

We [predict connected panel pairs](../docs/contact-proposals.md) with their shared edge addresses. The top eight predictions recover 532 of 1,271 distinct design–contact occurrences internally. All nonidentity cyclic shifts produce between 37 and 87. The external result is different. All 111 shifts recover exactly as many as correct pairing, 16 of 768. We find no evidence that this top-eight score transfers across the external image distribution.

When eight contact proposals initialize separate continuations, the model finishes at least one plan for 111 of 112 internal designs. Global search finishes 105, but selects the correct unsigned graph on 38 designs versus 22 with contact initialization, or 30 after contact-based reranking. Neither pool contains an exact match for the 18 targets with unseen unsigned graphs.

On identical global-search drawings, switching equality projection to predicted rules repairs 77 directed reference errors and introduces 26, leaving 278 of 1,810 matches above 3 mm. Independent garment verification increases from 18 to 23 of 112. Applying the two policies during closure as well increases verification from 21 to 26. Repeating both comparisons on nearest-neighbor and image-initialized plans adds no new beneficiaries beyond the original five. All five have familiar graph structures. This evidence separates a local effect of rule execution from the open question of generalization.

A [training-table control](../docs/beam-lookups.md) recovers exactly the same five gains on the global-search drawings, even when restricted to local edge neighborhoods. The learned method repairs 49 errors relative to the full-string lookup with local fallback and introduces 32. Both verify zero of 15 fully matched designs containing a gather ratio other than 1.1. Transferring reference declarations at matched seams raises this count to three. In 14 of the 17 fully matched failures under this intervention, the minimum joint displacement exceeds the 10 mm budget under our direction and closure constraints. These observations limit the claim to a local reduction in errors on development drawings.

In [paired order replays](../docs/order-replays.md), rescoring each plan with up to eight connected panel starts reduces exact unsigned graph recovery from 38 to 29 of 112. On the original choices, learned rules applied during closure verify 26 garments and training lookup verifies 25. After rescoring, they verify 25 and 26 respectively. The learned policy has 14 fewer violations on common seam addresses under either choice. All five additional verified designs over early equality on the original choices also pass with early lookup. The two learned-only successes relative to lookup already pass with equality. The one lookup-only success differs in predicted gather amounts despite agreement on both donors. We use the remaining development ranks to test this role and amount distinction.

### Separating donor prediction from gather amount

On [388 additional contact-order development ranks](../docs/role-amount.md), the preselected combination of learned role and lookup amount verifies 73 garments. The learned and lookup policies verify 75 and 74. The reverse combination verifies 76. We discard the proposed combination. Learned instructions improve verification over early equality by 20 gains and six losses, but aggregate T2 falls from 188 to 126. On 117 inputs where both produce complete correspondence, T2 instead rises from 63 to 77. This conditional analysis depends on the outputs and leaves the all-input result unchanged.

Among 664 nonmodal gathers matched in a common free-closure drawing, the learned reader identifies the donor on 471 and lookup on 254. Both are correct on 217. Applying their amounts to the reference donor gives an error above 3 mm on 183 and 197 respectively. Only two of 238 designs containing a nonmodal gather verify under the learned early policy. Neither is an exact graph recovery.

![Role and amount exchange with paired uncertainty](role_amount.svg)

### Timing of gather instructions and an optional description

We fix the initial learned correspondence on 388 development images. On 480 nonmodal gathers with correct predicted donors, [replacing amounts with reference values](../docs/contact-amount.md) at final projection raises verification from 75 to 87 garments. Conditioning polygon closure on those same values increases it to 92. The latter changes the projection starting point by more than 10 mm for 68 garments. Reference supervision at inference and the additional freedom of closure limit the interpretation of this diagnostic.

With predicted amounts, [an aligned description](../docs/amount-text.md) gives 70 of 480 requested receiver lengths within 3 mm of the reference, compared with 89 for an equally trained image-only reader. The respective verification totals are 75 and 74, with two gains and one loss. Training on displaced text also gives 75. The aligned reader fails our development selection rule. We retain the original image reader and report the 17 rejected generations in all overall denominators.

### When exact sewing graphs still fail

Of 251 drawings with incomplete geometric correspondence, 178 have the wrong seam count and 14 more have incompatible panel multigraphs. A contrastively trained image selector recovers 12 of the 25 incomplete cases with a missed exact candidate but loses 62 exact graphs across the full development cohort while gaining 17. We retain mean event log probability.

For the 112 exact signed graphs we [bound directed errors over every graph isomorphism](../docs/contour-audit.md). The image of a single edge fixes the mapping of its connected component via cyclic successor and seam partner. We minimize and maximize over compatible roots, then assign components bijectively. Only 48 of 2,068 addresses receive different executable rules across valid correspondences. Requiring clean cuts and no residual over 3 mm under any correspondence yields 37, 55 and 56 designs for early equality, learned instructions and lookup respectively. These counts require an exact graph and retain all 388 inputs in the denominator. This separate diagnostic does not replace the geometric check or T2.

![Structural limits of correspondence and projection](contour_audit.svg)

None of the three policies passes that check on the 51 exact graphs with a nonmodal gather. Given all reference declarations, the linear model finds a solution within 10 mm of the initial closure in 4, 17 and 7 cases respectively. The difference between a feasible drawing and a successful blind prediction motivates isolating the requested amount before closure. Each model starts from its own closure. The displacement cap applies to the final projection.

We then restrict the diagnostic to 36 nonmodal designs with invariant declarations. For the 195 correctly directed nonmodal gathers, substituting the reference amounts before closure and projection gives 17 clean passes, up from zero. Rounding the same references to 129 bins in removal fraction changes all 195 ratios and preserves the same 17 passes. Supplying all gather locations, directions and amounts gives 32. Nineteen drawings move by more than 10 mm before the final projection in the amount-only intervention. The diagnostic supports investigating amount and role estimation. It does not demonstrate that the model can infer either from a single image.

### Can one latent choice coordinate gather instructions?

We [fit two four-component models](../docs/garment-modes.md) on the same 10,000 training designs. One marginalizes the component separately for each stitch. The other shares a latent choice across the design. With frozen plans on 388 development inputs, they verify 74 and 75 designs respectively. The original predictor verifies 75. Relative to the original, all 12 net additional T2 passes for the shared model occur on designs with incomplete correspondence under both methods.

![Which designs improve and which gathers can the four solved proposals cover?](garment_modes.svg)

The 36 exact plans with invariant declarations contain 257 nonmodal gathers. With hindsight, selecting one shared component per design can recover 237 donor sides or 74 projected lengths within 3 mm, optimizing the counts separately. Even selecting a different solved outcome per stitch covers only 81 lengths and leaves at least one miss on every design. This diagnostic allows incompatible local choices. A new joint solve could change the lengths.

An extra learned scorer ranking four solves verifies 78 designs. Its four gains over the original occur on designs without gathers and its one loss occurs on a design with a nonmodal gather. The paired 95% interval for the difference spans −0.26 to 2.06 percentage points. We keep the original predictor for the next development comparison.

### Where do directed gather errors arise?

On the 648 nonmodal gathers matched by the original drawing, the median predictor assigns 480 donors correctly. For each such seam, write the projected lengths as D and R, the predicted ratio as p and the reference ratio as t. The final signed error equals D(1/t − 1/p) + (D/p − R). The first term compares the two instructions. The second measures execution of the predicted one. Of 480 correctly directed gathers, 479 meet the prediction and only 86 meet the reference. The corresponding counts on the 195 correctly directed gathers with structurally invariant instructions are 194 and 38. The two subsets overlap.

![Signed errors and coupling diagnostic](amount_quantiles.svg)

We [vary the dependence between five amount choices](../docs/amount-quantiles.md) while keeping donors and each seam's set of quantiles fixed. Choosing one common quantile across stitches can cover 256 projected nonmodal lengths with hindsight. Shuffling the nonmedian quantiles independently at each stitch gives 185. Both offer 279 when a different solved drawing can be chosen at each seam. Their best possible verification counts are 77 and 76 out of 388. A selector based on the initial free drawing verifies 74 in either case, one below the original median. Thus more consistent candidate amounts alone offer limited room for improvement of complete drawings on these inputs.

### Does tolerance supervision improve the selected gather amount?

We [fit matched predictors](../docs/amount-hits.md) using the same generated stitch plans. On 480 correctly directed nonmodal gathers, adding local image features to the distribution predictor yields 98 requests within 3 mm. Repeating endpoint features gives 86 and shifting the local image to another design gives 38. Training to classify which amounts would pass reduces the image predictor's count to 75. The paired difference is −4.79 percentage points (95% bootstrap interval by design −11.65 to 2.16). Both image predictors verify 76 of 388 drawings, exchanging one success for one failure. The historical predictor verifies 75. Each policy verifies only one of 76 designs with unseen graphs.

![Selected amount confidence and held-out masking diagnostics](amount_hits.svg)

The image distribution predictor assigns its decisions a mean success probability of 45.73% on those 480 gathers. Only 20.42% pass. Even with supplied actions and donor sides, it succeeds on 1,047 of 2,053 training gathers and 405 of 1,930 development gathers. Masking image cells during training raises the latter count to 441, yet lowers the count on the 480 generated addresses from 98 to 95. These results identify a generalization gap and leave the benefit of jointly generating free geometry and executable relations open.

### What if the reader measures a rule on the drawing?

We [calibrate the test](../docs/paired-amounts.md) on 500 supplied validation patterns with all 14,266 intended pairs. Inferring type, side and value from lengths verifies 256 designs. Supplying the type and side while measuring only the values verifies 351. Supplying the original numbers verifies 377. The last contrast adds 26 verified designs without losses (+5.2 percentage points, paired 95% bootstrap interval +3.4 to +7.2), with a mean IoU change of −.001396. All gains occur on inputs that already violate at least one directed requirement. Fourteen gains come from 81 designs with uncertain intent or unexplained program discrepancies. The remaining 12 come from the 419 designs without such flags. This is a diagnostic on known drawings. The generator still has to predict the right pairs, directions and numbers.

![Effect of supplying stitch instructions on fixed validation targets](paired_amounts.svg)

Using the most common training cap of 5% on every ease stitch and retaining all other declarations yields 450 T2 passes, two more than the original caps. Yet only 295 designs both verify and recover the full instruction set, compared with 377 for the original caps. This second criterion directly tests whether instructions survive. Separately, on seven designs a small error in the inferred cap compounded with the projection tolerance. Tightening the ease solve under the same movement budget recovered all seven. Applying the same refinement to both readers gives 358 verified designs for measured numbers with supplied roles and 387 for the original declarations.

### How much does a fixed gather ratio explain?

We [replay the same free drawing](../docs/closed-readout.md) on 388 development inputs including 17 rejected generations. Equality verifies 42 designs. Keeping the predicted types and donor sides while reading the ratios from that drawing verifies 45. Using the model's predicted ratios verifies 59. Thirteen of these 14 gains come from the 30 designs with only 1.1 gathers. Assigning 1.1 to every predicted gather verifies 58, all of which also pass with predicted amounts. The latter comparison leaves one additional verified design (paired p = 1). Predicted amounts recover 87 nonmodal gather requests versus 12 with a fixed ratio, out of 1,930 reference requests. They also reduce directed violations from 1,233 to 1,153 across 6,320 matched stitches. A local improvement has little effect on the number of entire drawings that pass.

![Recovery of the predicted request before and after closure, and verification on the original free outlines](closed_readout.svg)

Measuring a draft after it has been closed with the model's instructions creates an important dependency. Direct measurements recover 142 of the model's 1,706 gather requests before this operation and 1,598 afterwards. The same measurements recover only 52 and 85 nonmodal reference requests under the original correspondence. We therefore distinguish recovering the model's choices from recovering the intended garment.

### Can a verified drawing still omit an allowance?

On the 388 development images used for [contact-guided search](../docs/contact-guidance.md), 77 garments from the early learned closure passed independent verification. Of these, 36 failed full instruction recovery, all on ease seams. We kept the generated panels, pairing and gather predictions fixed. A [local reader](../docs/local-ease.md) voted on directed ease using up to four rounds of boundary and stitch adjacency. Votes from procedural declarations recovered 18 of the 36 missing programs and spoiled one previous success. This raised the number that verified, recovered every request within tolerance and satisfied their own instructions from 41 to 58. A full-stream lookup with fallback also reached 58, and a local reader trained on labels inferred from lengths reached 39. Excluding training votes from the same collapsed signed graph as the prediction retained 53.

The same counts were attainable without moving the solved vertices. Reprojection left the set of 77 verified designs unchanged. Of the 76 designs with unseen target topology, only one attained complete initial correspondence. These results identify an information loss in the drawing and a separate limitation in generating the right stitch addresses.

### Feasibility under the model's own instructions

In the [first eight paired 8B development designs](../docs/gather-bands.md), both generators completed six responses. Retaining finished stitches when the decoder ran out of free edge addresses raised parseable drawings to eight in each arm. Even an oracle stopping position could not add a complete correspondence. Only the same single design matched every seam in both arms.

For that design the program identified all ten gathers and their donors but assigned ratio 2.0 throughout, compared with a reference near 1.37. Fixing arc endpoints and world-space Bézier controls, a shared-vertex relaxation bounded the best possible maximum reference error on this drawing from below at 4.06 mm, above the 3 mm tolerance. Within the same 10 mm vertex budget, a coordinate witness satisfied the model's own instructions to 0.377 mm. Its reference error reached 57.602 mm despite unchanged correspondence and stitch F1 of 1. This example demonstrates why checking a generated instruction against its own solution cannot establish recovery of design intent. It gives no estimate of how often this occurs.

![Ratio feasibility for one independently matched design](gather_bands_first.svg)

### Where a numerical request helps

On 388 development images, we held the generated panel plan, stitch pointers and donor predictions fixed. [One reference ratio per design](../docs/design-scalar.md) increased verified designs from 75 to 79 when supplied at both closure and projection. Supplying it at projection alone verified 78. Address-specific reference amounts for correctly directed gathers verified 92, including all 79. These interventions use privileged information. The latter reduced mean stitch F1 by .00365 through changes in geometric matching. Neither improved the single verification among 76 designs with unseen topology.

A [closed-interval test](../docs/gather-bindings.md) showed that 163 of 268 reference designs with gathers require multiple values even before geometric projection. A learned grouping using directed panel incidence and cyclic order admitted a feasible assignment on 266 designs with 1,051 variables, compared with 1,673 variables and 268 designs for directed panel pairs. On generated patterns, median pooling in the learned groups reduced the number of correctly addressed gather requests within tolerance from 172 to 162 out of 570. All 20 lost hits belonged to groups admitting a common value. This separates the capacity to express a requirement from the ability to infer its value.

### Limits of reassigning seams after drawing

We gave the [anonymous image model's frozen drawings](../docs/contour-domains.md) access to all reference stitch declarations for a diagnostic. Even allowing arbitrary panel relabeling and seam replacement, 36 of 76 inputs on unseen topologies had too few generated panels and eight more lacked edge slots. Seven failed to generate. Among the remaining 25, we excluded 15 by requiring a cyclic injection of sewn endpoints and compatible length intervals within the 10 mm endpoint budget. One search remained unresolved and nine found assignments. The first assignment on five of those nine yielded coordinates satisfying the supplied lengths, but none of these five recovered complete independent correspondence after rematching. Other assignments may fare better.

The original beam contained a plan with sufficient capacity for 38 of the 76 inputs. Across four frozen search variants, only six inputs offered any plan with the correct sewn-panel multigraph. This constrains the benefit possible from reranking for this structural criterion. It motivates testing panel and degree proposals before committing to individual pointers. Unseen training topology does not imply a design outside the drafting library.

On the fixed 570 correctly addressed gathers, [decoding shared variables from the predicted distributions](../docs/shared-amounts.md) recovered 141 requests, compared with 172 for the independent medians. A diagnostic substituting true receiver lengths increased this to 164. We did not promote the shared decoder to projection.

### Separating action generation from rule execution

We trained two decoders with the [same architecture and predicted panel budgets](../docs/planned-stitches.md). Each image yields an ordered list of counts of openings, closures and free edges. The decoders generate the edge order and pairings under that list. One also learns the type, donor and amount of each seam instruction. We use the same frozen coordinate predictor and close each contour independently of the instructions. At evaluation we can therefore change the rule on a fixed drawing, regenerate the actions under auxiliary supervision, or do both. The solver and its 10 mm per-vertex motion budget stay fixed. These 388 development prompts have informed other design choices.

![Pass rates and paired differences on the fixed development images](planned_stitches.svg)

The program arm with predicted instructions passed T2 on 78 of 388 designs, compared with 68 for the geometry arm with equal-length projection. It gained 17 and lost seven (two-sided exact paired p = .064). Requiring complete correspondence, valid cutting geometry and stable directed checks after rematching yielded 59 versus 50 verified designs (16 gains and seven losses, p = .093). Mean panel IoU changed by +.000313 and stitch F1 by −.001739. The [paired intervals](../reports/planned_stitch_outcomes_pairs.csv) include zero for both fidelity measures. We have no prespecified equivalence margins for this development analysis.

Three observations limit the claim. First, keeping the geometry arm's actions and using the program model only to read out instructions verified 58 designs, one fewer than full program generation. The two models chose identical actions on 233 inputs. All nine net additional verifications came from this subset. Second, full instruction recovery and execution together with verification increased from 24 to 53. This endpoint rewards the ability to represent nonequality, which the equality policy lacks by construction. Third, on 238 designs requiring any gather other than 1.1, neither main policy passed T2. The remaining 150 inputs account for the entire observed increase.

### Which unseen structures can the model produce?

We compared each validation target to the training inventory, dropping seam flip for support classification. Among 76 unseen cyclic structures, the first novel feature was the panel multigraph in 34 designs, the order of sewn edges in four, free-edge placement in one and subdivision alone in 37. All 12 panel graphs recovered by the geometry arm in this subset were already familiar at the multigraph level. An unseen boundary discretization is weak evidence for a new assembly.

[Wang et al.](https://arxiv.org/abs/2607.21213) infer panel connectivity and fine correspondences on given panel geometry. [SewFusion](https://arxiv.org/abs/2609.23548) models discrete topology and continuous panel geometry separately. We measured how often a predicted budget excludes a target graph before any edge is assigned. On the 34 new graphs the greedy planner never got the panel and stitch counts right simultaneously. With reference counts per panel and the correct image, the geometry decoder recovered 11 of the 34 graphs, compared with two when we replaced only the image. Replacing its pointers by a global assignment raised the former count to 22. On the image-only plan, the same procedure still recovered zero. Predicting all panel counts in parallel and restoring a feasible seam balance recovered no correct degree multiset on these 34 inputs. Thus the ability to solve relations once addressed leaves a substantial upstream problem for free generation.

### Resolution of numerical instructions

We isolated the 50 program drawings with complete initial correspondence among the 238 designs requiring a gather other than 1.1. [Correcting the entire operation at every mistaken type or donor](../docs/planned-stitches.md#which-incorrect-requests-prevent-verification) verified one design. Supplying values at correctly identified roles verified six. Supplying all independent declarations verified nine. These are conditional, reference-assisted diagnostics.

We next supplied only the true ratios at the 185 correctly directed nonmodal gather addresses across these drawings. This recovered the same six verifications. Rounding to a grid starting at 1.1 with step 0.01 retained all six. Steps 0.05 and 0.10 retained three and one respectively. Even with continuous values at these addresses, 26 drawings recovered every instruction within tolerance while only six verified. Numerical accuracy mattered on a subset of otherwise recoverable cases. The remaining failures also implicate the initial geometry and the constrained solver.

### A lookup verifies more garments while recovering fewer instructions

A [training lookup control](../docs/planned-stitches.md#stronger-blind-controls) operating on the geometry arm's drawings passed T2 on 82 designs and verified 66. The program arm with predicted rules passed T2 on 78 and verified 59. Even holding the program drawings fixed, lookup verified 67 designs, gaining nine and losing one against learned rules. The learned approach achieved more joint passes, 53 versus 37. The lookup always maps ease to equality. It can therefore produce geometry inside a valid ease interval without recovering the declaration that defines that interval.

On the program arm's 1,930 reference gathers other than 1.1, only 690 had a matched address and 593 also had the correct predicted type and donor. Using learned values recovered 111 requests within tolerance compared with 27 when we substituted 1.1 on every predicted gather. Both policies verified exactly the same 59 designs and achieved joint success on exactly the same 53. The seam-level improvement did not transfer to whole-garment verification.

We tested this distinction by [changing the solver target](../docs/planned-stitches.md#choosing-a-target-inside-the-allowed-ease-interval) for each predicted ease instruction to the equality endpoint of its interval. With all declarations and starting drawings held fixed, seven additional designs verified and one lost verification. Joint success dropped from 53 to 52. On the same 462 matched reference ease seams, the number retaining more than 1 mm of surplus fell from 294 to 102. Mean absolute error in signed surplus relative to the target increased from 17.40 to 19.32 mm. Satisfying more interval checks can therefore coincide with losing the amount of ease present in the design.

### What changes when panel identities align the training examples?

[GarmentWeaver](https://arxiv.org/html/2608.30550v1#S3) selects structural branches before predicting parameters for a GarmentCode representation. We explored whether aligning optional slots during training could make it easier to generate panel counts while leaving edge shapes and seam partners to the anonymous decoders. [Aligned slots](../docs/planned-stitches.md#can-optional-slots-prevent-shifts-in-panel-order) permit a training panel identity to be absent or to emit one of its observed count triples. Inference receives only the image. The vocabulary restricts support, and the alignment also changes the size of the classifier. On 388 development images with global assignment on geometry actions, incidence rose from 207 with ordinal slots to 226 with aligned slots. The original serial model recovered 216. Exact cyclic topology was recovered on 118, 126 and 127 images respectively.

On 34 unseen panel multigraphs, all target plans could be expressed by the aligned vocabulary. Only one complete target plan and two degree multisets were predicted correctly. The designated geometry comparison recovered zero graphs. In an exploratory combination, program actions with the same global assignment recovered two. [Independent verification](../docs/planned-stitches.md#independent-check-of-the-two-exploratory-graph-matches) located a free-edge subdivision error in one and an incorrect sewing order in the other. The assignments use no predicted rule values. We therefore have no evidence here that executing a relation improves generalization to a new assembly.

### How much information is missing from a complete stitch topology?

Two designs can share every panel name, edge count and ordered stitch and still require different sewing operations. We measure the resulting ambiguity at the level of an entire garment. For this diagnostic the reader receives the **correct** topology. It supplies one deterministic answer per key, with access to all 500 development labels when choosing its table. The reader sees neither the image nor the coordinates. We ask how many whole designs it could recover simultaneously, even with this favorable choice of table.

![Acceptable numerical requests and whole-pattern recovery limits](instruction_capacity.svg)

**Proposition.** Form a graph with designs as vertices. Join two designs if a shared key demands different types or donors, or if the allowed numerical intervals are disjoint. For a key that occurs at most once per design, the maximum number of designs with all requests recovered is the independence number of this graph.

A successful set cannot contain a conflicting pair. Conversely, among independent vertices, all requests for a key agree on the discrete role. Given receiver length $R$ in millimetres, the allowed values for a target $t$ are $t\pm3(t+c)/R$ within the legal range, with $c=0$ for gathering and $c=1$ for ease. These closed intervals intersect pairwise. Their largest lower endpoint therefore belongs to every interval. Taking such a value for each numerical key constructs one table for the set. This argument applies to the instruction recovery metric before solving.

We [certified the maxima](../docs/instruction-capacity.md) with explicit feasible assignments and independently checked upper bounds. With named local addresses and both cyclic occupancy masks, at most 257 of 500 designs could be recovered. Including the complete ordered topology raised the maximum to 441. Even after supplying the true type and donor of every stitch, 44 pairs still conflicted and at least 24 designs had to fail. Supplying the exact gather ratios left three unavoidable failures. Supplying only the ease limits in addition to roles left 21. This motivates testing whether the image or continuous geometry provides useful evidence about gathering beyond the discrete structure. These limits are specific to the observed labels and restricted inputs. They give no ceiling for an image-conditioned generator.

### What changes when the training table reads drafting instructions?

We [trained matched lookup tables](../docs/instruction-capacity.md#training-a-matched-pair-of-tables) on 301,662 seams from 10,000 designs. Both observe named edge addresses and fall back to anonymous occupancy masks. One estimates training labels from measured curve lengths. The other uses the drafting declarations. We first hold all 500 validation drawings and their pairings at their target values. Procedure recovers every instruction on 129 designs versus 73 for Length. Under the same local projector, geometric verification increases from 127 to 155 designs, with 28 gains and no losses. Joint recovery, execution and verification increases from 65 to 108, with 45 gains and two losses.

Equality verifies 156 designs while recovering every instruction on only 67. The supplied reference program verifies 377. Thus the procedural table improves instruction recovery, yet provides no observed advantage in verification over equality on this calibration. These drawings already have the correct panels and stitches. The first eight paired 8B generations have one complete match per arm and no verified design under any table. They do not answer the full generation question.

### Paired image generation on the development split

![Whole-design pass counts and bootstrap intervals](paired8_development.svg)

Across [500 development images](../docs/paired8-results.md), the program model with projection passes paired T2 on 108 designs against 80 for raw geometry. The paired increase is 5.6 percentage points (95% bootstrap interval 3.0 to 8.2). Mean stitch F1 falls from .634 to .610. Adding equality projection to the geometry baseline raises T2 to 102. Looking up training declarations at the generated addresses raises it to 109. The latter and the program model each verify 76 designs, sharing 61 successes. We find no clear advantage over this trained control on whole-design verification.

The interpretation of small coefficient differences affects this comparison. Adding a [fixed-amount check](../docs/ease-semantics-results.md) on matched explicit ruffle pairs retained 69 of the 76 verifications for Program and 73 of the 76 for the lookup on Geometry. The paired difference was −0.8 percentage points (95% interval −2.8 to +1.2). On the same Program drawings the emitted instructions and lookup each retained 69 verifications. Requiring complete rule recovery and self-compliance as well gave 63 versus 58, with five gains and no losses. These are development comparisons under additional conditions.

We then [changed only solver execution](../docs/ease-endpoint-results.md), directing every predicted ease seam to its upper bound from the same raw coordinates. Under the original verification rule we lost five successes with Geometry and lookup, eight with Program and lookup, and five with Program and emitted requests. None of the three gained a success. All 34 failed seam observations on these losses met their own predicted instructions. The independent references identified 15 equalities, ten reversed ease directions and nine wrong amounts. We retain the interval solver.

Could a model learn when to use the full allowance? We [searched over individual stitches](../docs/ease-mask-ceiling-results.md) with the same local solver, starting coordinates and predictions. Across three arms, none of 16,956 mixed assignments verified a design that both uniform settings missed. This also held with the additional amount check and for joint success. On the Program model's emitted instructions even a selector with access to the answers could verify only the same 69 designs under the additional check as the interval solver.

We next asked whether [measuring the unsolved curves](../docs/raw-request-results.md) could supply missing instructions. On the Program drawings, choosing with hindsight between the emitted and lookup instructions at each seam recovered every request on 71 of 500 designs. Including equality everywhere raised this ceiling to 75. Adding measurements at repeated addresses raised it to 78. A menu with ease .05 and gather 1.1 in both directions also reached 78, with two successes unique to each menu. Across 9,999 within-address rotations of length pairs, 362 reached at least 78. This comparison concerns candidate availability. It neither predicts which candidate to select nor establishes a gain in geometric verification.

Only 126 program outputs have complete initial pairing. Even supplying the reference declarations verifies just 88 of these, with 33 still exceeding the directed residual tolerance. Neither model produces a complete pairing on any of the 111 unseen contour graphs. These findings limit the claim to a gain over raw geometry on development data. The proposed 2,000-input test remains reserved.

### Jointly predicting boundary occupancy and stitch partners

![Panel connection recovery and instruction verification before solving](boundary_bundles.svg)

A panel with too few edges can rule out the correct stitching before a partner predictor is called. We let likely connections influence which boundaries are drawn. An image network scores optional boundary masks and groups of links between two panels. Each occupied boundary edge must be used once. This constraint couples the discrete choices before we generate coordinates. It is distinct from the subsequent metric constraints on seam lengths. The local vocabulary came from 10,000 training designs and limits which panels can appear.

In a [separate development experiment](../docs/boundary-bundles.md) on 388 images, enforcing joint decisions recovered the exact cyclic topology on 134 designs, compared with 106 when fixing the mask first. Against a different trained planner, Joint gained 26 and lost 14 exact matches. Two of 34 panel multigraphs absent from training were recovered with exact oriented boundaries. Neither of these two had a complete geometric correspondence under the primary evaluator. Matching a structural description alone cannot establish fidelity or sewability.

The same Joint drawings support a controlled test of instruction reading. The image-conditioned reader recovered every type and donor on 104 designs, versus 89 for a five-role training lookup. Requiring all numerical requests to lie within the 3 mm tolerance reduced these counts to 61 and 62. A lookup that merged ease with equality would have scored only 41. This comparison motivates retaining the full role vocabulary in the control and reporting the difference between correct roles and correctly parameterized instructions.

### How often does better structure translate to verification?

We [replayed the same contour model and instruction reader](../docs/boundary-bundles.md#from-a-recovered-graph-to-a-verified-garment) on each planner's output. Joint improved mean panel IoU by .0147 and stitch F1 by .0418 over Aligned program. Of the 32 designs on which Joint alone recovered the panel graph, seven also gained complete correspondence and one gained verification. Across all 388 images, three designs gained verification and four lost it. Both planners recovered the exact topology and passed verification on 36 designs. None of the 34 designs with new panel multigraphs had complete correspondence.

On the same Joint drawings, replacing equality with predicted instructions raised verified outcomes from 47 to 57 (15 gains and five losses). The T2 difference was smaller at 74 versus 77 (16 gains and 13 losses). Of 136 complete initial correspondences, even reference substitution left 63 above the directed residual tolerance. Eleven of these 63 already had correct predicted instructions within the recovery tolerance. The remaining failures motivate testing whether the declared relationship should also guide the first drawing.

The [five-role comparison](../docs/boundary-bundles.md#can-the-image-reader-beat-a-full-five-role-table) separates correcting a seam from completing a design. Across 7,843 initially matched seams, the image reader repaired 3,662 and broke 71. The anonymous table repaired 3,547 and broke 104. The reader gained one verified design and lost two against the table (57 versus 58). Requiring correct instructions and satisfaction of each method's own requests left 50 successes for the reader and 54 for the table. These results give no whole-design advantage to the neural reader.

### Competing for four proposals

We [enumerated four feasible plans per image](../docs/bundle-graph-search.md) with the same Joint scores. One search excludes each previous plan. A second excludes its entire combination of named panels and pairwise stitch counts. With reference access, the latter covers the correct anonymous panel graph on 291 of 388 images versus 267 for the first search. For exact cyclic boundary topology it gains nine matches and loses 28, reducing coverage from 179 to 160. Forcing a new panel graph leaves fewer chances to vary a boundary within the correct graph.

The image model must still select a plan. The first proposal alone recovered 242 panel graphs and 134 exact topologies. Adding the Program sequence log likelihood to rank the diverse proposals recovered 243 and 137. Both paired intervals include zero. Among the 34 unfamiliar panel graphs the diverse pool contained 11 correct connections, of which this selector recovered three. Broader proposal coverage alone supplies little evidence of improved generation.

The [drawing check](../docs/bundle-graph-search.md#drawing-and-execution-results) reveals a further limit. Even with a reference to choose the best drawing separately for each image, neither pool contains a complete geometric correspondence on any of the 34 new panel graphs. Across the full cohort, selecting by the fraction of initially satisfied predicted instructions reduces verified designs from 49 to 41 in both pools.

Two [independently decoded 8B drafts](../docs/draft-agreement.md) helped select subdivisions in the ordinary pool. Requiring both to support a change gained 13 exact boundaries and lost one, all on familiar cyclic structures. Only three additional designs verified (paired exact p = .25). In the diverse pool, our primary test, dual agreement gained four connections and lost five, with no change in verified designs.

### Sharing an instruction while drawing both edges

We next ask whether a seam instruction can help produce the contours it will constrain. We freeze the image-based planner and [train three drawing networks](../docs/edge-messages.md). At each edge a network aggregates its two boundary neighbors and its predicted sewing partner. At each stitch the two edge features determine a hard role and a scalar. Both ports receive the same scalar. The role at each port indicates whether that side supplies or receives fabric. A second aggregation predicts the panel coordinates and curve parameters. We store each instruction with its operands for subsequent execution.

The three models use a constant equality message, a message supervised by observed training lengths, or one supervised by drafting declarations. Each model draws its own contours for the same predicted graph. This permits us to exchange instructions between models without changing the pair indices. The comparison isolates the source of supervision given a frozen graph predictor. Its results cannot establish that learning the instructions improves topology.

On [388 development images](../docs/edge-messages.md#results-on-the-388-development-images), the declaration-supervised model verified 49 designs after execution, compared with 38 for the constant model with equality and 47 for the constant model with a five-role lookup. Keeping the declaration-supervised drawing fixed, the lookup also verified 49 designs. Two designs gained verification and two lost it. Suppressing the drawing messages at inference reduced verification to 40. A model trained from the start with the same declaration supervision and constant drawing messages verified 47. The inference intervention shows dependence on the messages, while the matched training comparison leaves their advantage over auxiliary supervision uncertain. None of the 34 new graphs achieved complete correspondence with the declaration-supervised model.

### Transferring the reader to a free generator

We [applied both learned instruction heads](../docs/draft-edge-transfer.md) to the same 388 Geometry adapter outputs. The heads read the image and generated stitch addresses. They abstained on ten designs with unknown panel names. Those ten and 19 rejected generations remain in the denominator. With declaration supervision, 47 designs recovered every reference instruction versus 27 for length supervision (22 gains, two losses). Pairing the head with a different image reduced this to 38.

The procedural address table still recovered 51 complete instruction sets. Before checking amounts, the learned reader correctly identified all roles and donor sides on 81 designs versus 71 for the table. Its advantage disappeared under the 3 mm amount test. This comparison isolates training supervision at fixed predicted addresses, with no execution or geometric adjustment.

We therefore [changed only numerical amounts](../docs/draft-edge-transfer.md#which-substitution-changed-the-outcome) on supported Geometry drawings. When the reader and table agree on type and donor side, we take the table's ease cap and any gather ratio at the 1.1 lower bound. We use the table for unsupported names in both the reader control and this variant. Complete instruction recovery reached 54 of 388, up seven against the reader and three against the table (paired p = .25 against the table). Replacing ease caps alone also reached 54. The mixed policy preserved 74 correct nonminimum gathers, compared with 62 after replacing all agreeing amounts. These development results concern numerical instructions before execution.

After projection, [Mixed verified 55 of 388 Geometry outputs](../docs/draft-edge-transfer.md#after-execution), compared with 54 for the table. It gained two designs and lost one (95% paired difference interval −0.52 to +1.29 percentage points). Panel IoU decreased by .000279 and stitch F1 increased by .001159. On the three designs that gained full instruction recovery against the table, the final vertices were identical between policies. All three already verified with the table. The changes in verification came from other designs where both methods had incomplete instructions. On Program drawings the native emission verified 58 designs and Mixed verified 56.

### Editing an allowance that the current drawing need not use

An ease cap can be wrong even when the current two curves pass. We [asked each policy to use the full allowance](../docs/activate-ease.md) on a common projected parent. Of 388 free Geometry outputs, 191 offered an ease target under at least one policy. Only 56 selected addresses matched an independently declared ease. Forty of these already met the reference upper boundary. Of the 16 requiring a change, the reader reached three, the mixed policy four and the training lookup five. Each edit had a fresh 10 mm vertex budget. The test uses the same initial correspondence and cannot establish performance under rematching.

On the nine designs that gained full instruction recovery against either control, 39 applicable outputs passed DXF and mesh checks. Reading back the exported curves and sampling 25 mm rest meshes preserved the initial classification of matched seams at 3 mm, including existing violations. Gains in instruction recovery did not guarantee a usable edit.

On the 16 targets outside tolerance, supplying the reference amount when the model already had the right role and side raised the reached count from four to eight. Supplying the entire target instruction raised it to eleven. This diagnostic separates missing numerical information from limits of execution under the current motion budget.

We traced three selected designs through [CPU assembly](../docs/activate-ease.md#assembly-on-three-selected-examples). Only one supported the Mixed edit. None of the three parents, one edit and three reference controls converged in 240 frames. Two reference garments dropped more than one metre. We cannot infer a drape benefit from the two-dimensional results.

### An editable ratio and its downstream limits

We [intervened on the first predicted gather](../docs/message-edits.md) on 276 of 388 development designs. The other 112 had no predicted gather. Increasing the scalar message by log(1.05) at both ports, without changing its role, produced a median 0.23% increase in the drawn donor-to-receiver length ratio. Only 19 designs reached half the requested log change. The neural drawing alone showed weak quantitative control.

For a separate execution test we start from each projected parent and give both edited and unedited instructions the same additional 10 mm motion budget. Only 134 of the 276 selected stitches retained a corresponding reference gather on the same side. We increase the reference multiplier by 5% independently. On 46 parents the target originally passed and the new request required movement. Executing the edited instruction satisfied 41 of these targets, compared with zero after re-executing the original instruction. These are local outcomes on a selected subset. All seven losses over the wider 134-target comparison occurred where the initial predicted amount was incorrect.

On a design chosen by pre-edit conditions, the change from failure to success survived DXF sew-line measurement and rest-mesh discretization. At a fixed triangulation the edited geometry reduced the final mean target gap in both tests. The effect on nonadjacent triangle intersections reversed. On the parent's triangulation the count changed from 8 to 23. On the edited triangulation it changed from 20 to zero. Comparing only the native meshes would have hidden this sensitivity.

### What can a proportional edit tell us about the saved amount?

Consider a gather whose address and donor remain fixed. Let $t$ be its independently declared ratio, $r$ the ratio supplied by an editing policy, and $s$ the requested factor of change. The output has donor and receiver lengths $D'$ and $R'$. Before taking absolute values, the independent error decomposes as

$$
\frac{D'}{st}-R'
=\frac{r}{t}\left(\frac{D'}{sr}-R'\right)
+\left(\frac{r}{t}-1\right)R'.
$$

The first term measures how closely the output executes the policy. The second is the error from the policy's choice of ratio. Even perfect execution leaves the original relative error in that choice. A small final error can also result from cancellation.

Suppose we measure the parent lengths $D,R$ and choose $r=D/R$ with $D\geq R$. The second term becomes $(R'/R)(D/t-R)$. Under exact execution and unchanged receiver length, the output has precisely the parent's signed reference error, regardless of the requested proportional increase. For example, a parent with $D=120$ mm, $R=100$ mm and $t=1.2$ fails a 5% increase if held fixed. Measuring it and increasing $D$ to 126 mm satisfies the new target exactly. This uses only the chosen address, direction and the two lengths.

This explains why a successful edit on a parent that already passes is weak evidence for retaining the numerical instruction. The [measurement comparison](../docs/edit-readback.md) includes stable targets that already miss their original reference, and tests the measured alternative on the same solver. We still require independent rematching. The identity alone says nothing about a change of address, a clipping of $D/R$ to one, or damage to other seams.

The [independent audit](../docs/edit-readback-results.md) found 51 hits using the stored amount and 48 measuring it on the 134 stable targets. Four gains and one loss gave +2.24 percentage points (paired 95% interval −0.75 to +5.22). Complete geometric successes fell from 14 to 13. The earlier 41 recoveries against repeating the old instructions therefore establish an effect of executing a change, with little evidence for a benefit of storing its numerical value. All four gains against measurement occurred in the ten cases with a correct predicted amount and incorrect initial geometry.

When we also reconstructed the remaining relations with a rounded length rule, the edited target passed on all 46 designs that required movement. Other previously satisfied reference stitches failed 83 times, compared with once when retaining the remaining program. The whole-geometry success count on this subset fell from 14 to five. A target-only score can favor an editor that damages other seams.

Against [two stronger geometry controls](../docs/edit-transfer-results.md), retaining the surrounding program yielded 14 complete geometric successes. Editing only the selected pair yielded seven. Preserving every other measured ratio without rounding yielded twelve. The paired interval against this last control included zero. We observed less collateral harm with the surrounding program, affecting 14 rather than 29 of the 134 designs, but three fewer target hits. These comparisons hold the measured target fixed.

To [trace conversion failures](../docs/edit-transfer-results.md#what-survives-two-conversions), we separately evaluated 551 eligible outputs from the first five policies. No valid DXF or rest mesh changed a target decision. Four meshes on one design failed at a boundary segment. A supplementary polynomial intersection test found line–Bézier crossings that the initial cut check lost when simplifying the flattened outline. None of those four outputs passed the edited target.

### Which failures can additional solver steps repair?

We [bounded attainable seam lengths](../docs/free-seam-bounds.md) on fully matched development outputs using the original geometry, a 10 mm L1 endpoint budget and fixed interior controls. Under independent declarations, 37 of 39 Geometry drawings and 32 of 33 Program drawings that missed a directed constraint after one step contained a provably out-of-range seam under these restrictions. Up to six steps with the same total path allowance recovered two Geometry drawings and no Program drawings on the directed check. The remaining Program miss is unresolved. These counts condition on complete correspondence and do not include other reasons for failing whole-design verification.

Reference geometry sometimes contradicts its own declaration. Among fully matched outputs for which every reference seam passed its declared tolerance, the bound still excluded 27 of 114 Geometry and 26 of 101 Program drawings. Improving the first drawing or the available degrees of freedom matters even with correct instructions. The bound alone cannot identify which instruction should be issued.

### Transfer to unseen external patterns

Both adapters fail to recover complete stitch graphs on [112 external front views](../docs/external-fronts.md#external-8b-results). Of 112 outputs, Geometry rejects 24 and generates too few panels on 80. Program rejects 15 and generates too few on 95. Across 16 sleeveless jackets outside the pinned default upper-body decomposition, all accepted outputs have two panels and two joins. Each target requires three panels and four joins. A solver that preserves connectivity cannot restore the missing panel. This experiment challenges external coverage and provides no test of construction intent because the external patterns lack independent declarations.

![Panel allocation and external topology failure](external_8b.svg)

### Independent checks after iterative projection

On 388 development images, relinearizing the emitted requests up to six times with a fixed total path allowance increased satisfaction of the model's own instructions from 118 to 131. [Independent whole-design verification](../docs/free-seam-bounds.md#does-iteration-help-on-generated-requests) remained at the same 58 designs. Cutting failures rose from 31 to 50. The geometry-only adapter with a trained lookup gained two verified designs under iteration, with cutting failures rising from 25 to 50. The single-step solver remains our baseline.

### Limits of whole-edge seam addresses

In a [privileged count intervention](../docs/jacket-counts.md), we supplied the correct panel and stitch counts to both frozen generators on 16 external sleeveless jackets. Mean panel IoU rose from .404 to .622 for Geometry and from .359 to .609 for Program. Neither recovered all four reference joins on any jacket. Geometry recovered the panel adjacency with multiplicities on all 16. Program did so on five.

The back requires four distinct sewn edges separated by four unsewn spans. A representation that attaches a seam to an entire edge must allocate at least eight edges to this panel. None of the 32 generated drawings had enough edges on one panel, even after allowing arbitrary reassignment. Combining consecutive unsewn edges into one span leaves this obstruction intact. A planar merge and opening operation on 101 training designs produced 191 drawings with the required cyclic arrangement. Learning pair scores on these drawings improved over the same classifier trained on their sources, but did not consistently outperform the generators' own predictions. The experiment concerns one layout and supplies no independent evidence about ease or gathering.

### Where the missing boundary segments belong

We [tested two additional vertices](../docs/curve-span-results.md) on the widest generated panel, preserving the curve exactly. With the cyclic layout supplied from training edits, all 32 drawings can express the requested gap structure. Under the original edge metric, learned placement recovers nine of 64 reference joins for Geometry and five for Program. Uniform placement recovers nine and seven. None of the 64 learned cuts adds a previously uncovered reference endpoint within 10 mm.

![Boundary subdivision, structural recovery and geometric seam agreement](curve_spans.svg)

We next relaxed the number and positions of cuts. Each of a reference join's four endpoints could use any location on its assigned generated contour. With centroid alignment, even the best panel permutation and independent square symmetries allow zero joins at a 20 mm endpoint radius for both models. An independent nearest-neighbor calculation reproduced this result. Giving the diagnostic the reference width and height of every panel raises the counts to four and five joins. These findings concern a single retrospectively selected family with correct counts supplied. They reveal a geometric limitation of these generated drawings and cannot test construction intent, for which this dataset has no independent labels.

### How much can better closure fix?

The [simultaneous decoder](../docs/simultaneous-results.md) uses the same generated unclosed chords, curves, stitch addresses and requests as the two-pass decoder. It linearizes arc-length relations and restricts corrections to preserve closed panel loops. With the Separate readout, it satisfies all 13,078 generated requests on 485 accepted designs within 3 mm before the final projection. The other 15 generations fail before closure. The mean maximum vertex shift from the independent Free closure increases from 30.8 to 37.8 mm. The 10 mm limit applies only to the final projection after closure.

![Predicted instruction compliance and errors on fixed references](simultaneous.svg)

Across 8,983 fixed reference matches, final violations decrease from 978 to 977. Of the remaining 977, 615 have the correct gather side but a different ratio. An isolated two-length bound shows that satisfying the predicted and reference instructions together requires shortening at least one side by more than 10% on 862 pairs, even if lengthening is unrestricted. This bound concerns assigned operations, so an incorrect match can also produce a conflict. The fixed-address diagnostic does not establish whole-design verification after rematching.

### Can an incompatibility bound choose the amount?

We [minimized expected shortening](../docs/shortening-results.md) under the predicted distribution over 129 gather amounts. Keeping every predicted donor and pair fixed, this decision reduces conflicts over 10% from 862 to 845 but increases final errors from 977 to 1,097. Of 163 new violations, 117 concern the 1.10 ratio at the boundary. All 117 already have implied receiver length errors between 3 and 6 mm before closure. Two 3 mm tolerance bands can overlap while the center selected by the decoder lies outside the reference band. We retain the median.

![Tolerance overlap versus actual placement](shortening.svg)

### Supplying the missing instructions

On the 181 complete Prior assignments we [intervened on the generated program](../docs/supplied-results.md). Supplying the correct ratios on correctly directed gathers increases verification from 109 to 144. Giving only gather presence and side, with 1.10 on a missed gather, yields 118. Providing both gives 163. All 3,091 fixed joins then pass, but eight designs lose coverage on rematching and ten fail the cut check. The diagnostic uses reference declarations. Only four unseen targets enter the 181, which limits what this experiment can say about style coverage.

### Do the improvements survive rematching?

In the [matched comparison](../docs/simultaneous-results.md#whole-garment-outcomes-after-rematching), both Separate decoders verify 111 of 500 designs. Joint closure gains two and loses two (95% paired bootstrap interval for the difference −0.8 to +0.8 percentage points). Complete assignments fall from 183 to 178. On the 111 unseen targets both decoders verify the same four designs and only one has the exact target graph.

Within joint closure, Separate improves verification over Equal from 95 to 111 while reducing T2 successes from 245 to 180. Incomplete assignments account for 147 T2 successes for Equal and 67 for Separate. The matched comparison of declaration and measurement supervision yields 110 versus 108 verifications, with a paired interval of −0.4 to +1.2 percentage points. These reused development images provide no clear evidence for a supervision advantage. We retain the two-pass baseline.

![Supplied instructions on complete assignments](supplied.svg)

An [additional rigid motion](../docs/rigid-link-results.md) rotates three adjacent boundary curves as a closed linkage. It removes 27 of 63 cut failures on autonomous joint Separate drawings, preserving every pinned seam decision. Verification rises by only one to 112. On the selected 181 drawings with privileged instructions it removes six of ten cut failures and raises verification to 169. Correspondence and intent still limit the autonomous pipeline.

### Limits of partner selection

With a fixed set of occupied edges, any perfect pairing preserves the stitch count and the multiset of panel degrees. For the [conditional image planner](../docs/conditional-link-results.md), 172 of 500 designs had an incorrect panel or stitch count. Ten more had an incompatible degree multiset. Together these exhaust the 182 multigraph failures, including all 75 failures among 111 previously unseen signed contours. Holding predicted boundaries fixed and shifting only the image scores of link choices preserved multigraph agreement on every design, although oriented order fell from 305 to 254. With privileged reference boundaries the vocabulary alone forced pair counts on 482 designs but edge partners on only 188. These development observations motivate learning the occupied boundary jointly with its connections and evaluating both levels separately.

![What changing partners can recover](conditional-masks.svg)

Under the same drawing pipeline, conditional normalization raised the panel graph count by two and reduced independent verifications from 115 to 113. We next grouped each optional panel's mask probabilities by degree, distinguishing absence from an isolated panel. Adding the negative log probability of the observed degree increased multigraph recovery to 328, compared with 321 when simply doubling the mask loss (19 gains, 12 losses, 95% paired interval −0.8 to +3.6 percentage points). On 111 unseen signed contours the original and marginal models both recovered 37 multigraphs and six exact contours. These are exploratory comparisons on a reused development set with an inventory of training-derived local structures.

The [independent drawing check](../docs/plan-rule-outcomes.md) changes this interpretation. Of the 24 newly correct multigraphs under degree supervision, 15 had exact signed contours, five had complete geometric assignments, three verified and one also recovered and satisfied the full program. In the full paired comparison, verification fell from 115 to 112 and joint success from 60 to 57. Among the 112 verified Degree cases, 55 had at least one incorrect instruction type. The readout in this comparison cannot express ease. These results argue for evaluating correspondence and the content of the transmitted program in addition to incidence.

![Complete versus partial T2 successes](plan-transfer.svg)

With the same Conditional actions and initial vector predictions, Separate versus all-equality verifies 113 versus 94 drawings. It gains 26 and loses seven (paired difference +3.8 percentage points, 95% interval +1.6 to +6.0). T2 decreases by 46, combining 64 fewer successes with incomplete matching and 18 more successes with complete matching. In contrast, holding architecture and learning objective fixed and changing the supervision source from measured to declared yields only two additional verifications (interval −0.4 to +1.2 points). The observed benefit over equality does not isolate a supervision effect. See the [controlled comparison](../docs/plan-rule-outcomes.md#holding-the-generated-plan-fixed).

A [cost audit](../docs/edge-assignment-results.md) rules out exact ties as a general explanation for incomplete correspondences. Of 148 Degree drawings with the right panel multigraph and incomplete matching, 119 require a higher summed panel cost for any complete assignment. The remaining 29 require higher edge cost at a panel optimum. These sums quantify compatibility with the evaluator and do not measure physical sewing error.

All 26 verification gains and seven losses against Equal occurred on designs with identical complete initial reference assignments. The [target-graph sensitivity analysis](../docs/plan-rule-outcomes.md#do-the-gains-depend-on-assignment-or-repeated-designs) also shows concentration. One graph accounts for 11 of the 19 net gains. Resampling the 325 signed target graphs as clusters widens the verification interval to −0.84 to +9.74 percentage points. Equal weighting of graphs gives a difference of +0.55 points. For joint success the graph-cluster interval is +0.42 to +8.88 points. These exploratory measurements support a narrower claim about instruction recovery on recurring structures.

We then [supervised the differences in directional support between similar panels of the same training design](../docs/relative-outline-results.md). With Joint actions and Separate requests fixed, the original, individual and relative objectives led to 184, 188 and 189 complete initial correspondences. Relative recovered six cases and lost five against Individual (+0.2 percentage points, paired 95% interval −1.2 to +1.4). All three yielded zero complete matches among the 34 previously identified novel panel multigraphs. The relative objective met the criterion for further projection checks, with little evidence for an advantage over individual outline supervision.

A [fixed-ratio control on the same Conditional plans](../docs/gather-attribution-results.md) reproduced 24 of the 26 verification gains over equality. All 24 occurred when the target specified only gathers of ratio 1.10 alongside any other seam types. Learning the amount with the donor held fixed increased joint successes from 57 to 59 of 500 (+0.4 percentage points, graph-cluster interval 0 to +1.03). A local training lookup verified 114 designs against 113 for the predictor. The stronger result is local. On 1,172 matched gathers with other ratios, the predicted donor and realized lengths jointly met the reference on 168 stitches with predicted amounts, 26 with the default and 47 with the lookup.

A [permutation audit](../docs/panel-swap-results.md) on the original Joint plan found that only 44 of 103 panel assignment discrepancies were single swaps under the stored incidence witness. Ten also admitted minimum-cost edge correspondence, involved a neighboring pair and favored the wrong permutation under the training signature distance. This limits the case for concentrating additional supervision on isolated neighboring panels.

After [projecting and rematching](../docs/relative-outline-results.md#after-projection), Relative verified 116 designs against 115 for each control. Its joint success count of 59 fell one short of Free. We retain Free. On 103 panel conflicts and 184 complete matches, [64 arclength samples on the curved outline](../docs/contour-proxy-results.md) reproduced 89 conflict flags with ten false alarms. Vertex support distances recovered 70 flags with 18 false alarms. This retrospective agreement informs the choice of training loss only.

### Contour supervision that allows interchangeable panels

We test a [graph-compatible assignment loss](incidence_loss.md) on training sequences. It compares the best geometric panel assignment with the best assignment preserving the training sewing multigraph. A correct exchange of symmetric panels incurs no additional penalty. Both arms retain individual contour and geometric supervision. At inference the method makes no reference assignments. We evaluate the actual output with the original independent matcher. A [precision replay](../docs/curve-precision.md) identified cancellation in a signed-area centroid during the first run. The corrected comparison uses the same double-precision distance calculation for both arms.

At fixed epoch-one weights, the [area-centroid diagnostic](../docs/centroid-results.md) flagged 94 Shape and 91 Graph predictions among 109,440 training panels. Replacing those centers by the sampled perimeter mean changed the direction of the full batch gradient by over 60 degrees on 29 and 24 of 313 batches respectively. The corresponding counts for changes above 90 degrees were ten and sixteen. The frequency of problematic panels alone therefore understates the sensitivity of this loss. These measurements do not compare trained generators.

The [matched training runs](../reports/curve_training.csv) used identical minibatch orders over 18 epochs. For each predicted panel whose area centroid lay more than 0.001 mm outside the boundary box, the guarded loss used the mean of the perimeter samples. This affected 1,379 Shape and 1,353 Graph predictions out of 1,969,920 panel presentations per head. In the original runs, the largest absolute centered coordinate and the largest epoch mean of the diagonal contour distance occurred together at epoch 14 for Shape and epoch 9 for Graph. The maxima of the centered coordinates were 4,434 m and 7,922 m, although they never exceeded 2.62 m with the fallback. The extreme values describe the training coordinate system. They do not measure physical garment size. Because the centering rule also changes the loss itself, only a common independent evaluation can establish an improvement in the resulting patterns.

![Epoch means of the training contour distance with and without the center safeguard](curve_training.svg)

In the [500-image comparison](../docs/curve-assignment-results.md), the assignment term increased complete matches from 187 to 191 relative to contour supervision alone. The gain of eight and loss of four correspond to +0.8 percentage points (paired 95% interval −0.6 to +2.2). Verification gained three and lost three. Both arms verified 117 designs, versus 115 for the original Free model. Graph reduced mean panel IoU from .740994 to .739515 relative to Free and increased cutting failures from 80 to 85. The original Graph objective failed the selection rule. Neither new head verified more designs on previously unseen contours.

The [guarded comparison](../docs/bounded-center-results.md) improved mean panel IoU for Graph by .002388 against its original version, while pairing F1 decreased by .004516 and joint success fell from 61 to 60. Guarded Graph and guarded Shape both verified 118 of 500 designs. They completely matched 187 and 190 respectively. Neither the change of center nor the assignment term met its selection criterion. In a supplementary check of the 2,097 outputs that passed T1 across all five arms, 19 contained transverse line–Bézier intersections missed by the original check. None contributed to verification or joint success.

Even with the reference available to choose one of the five drawings per image, [joint success](../docs/bounded-center-results.md#what-can-selecting-a-drawing-recover) rose only from 60 to 63 of 500 over Free. All five drawings shared the same panel and stitch plan. Stitch count alone ruled out 173 designs. Among the 207 with a complete correspondence in at least one drawing, 106 lacked a single drawing that recovered all instruction kinds. Both errors precede the question of how well the predicted instructions can be executed.

### Correct totals and usable boundaries

We fixed the image logits and [constrained the number of stitches in the Joint decoder](../docs/stitch-total-results.md). Transferring the count from Degree gave 186 exact signed contour graphs, tying Degree itself with nine gains and nine losses. A diagnostic with the reference total recovered 51 additional exact graphs over Joint's 177. None of the 47 count corrections on previously unseen sewing orders recovered an additional exact graph. In 40 of those 47, even arbitrary rewiring would require changes to panel count, degree or subdivision to match the reference.

Exact contour topology and verified geometry were only partially aligned. Among the original 500 image-only Free drawings, 36 of 131 designs with correct degrees but incompatible edge counts per degree passed independent verification. A further three passed with different signed connectivity at matching occupied boundary words. Conversely, only 76 of 177 exact graphs verified. These outcomes support scoring structure, verification and program recovery separately. They do not establish a causal benefit from changing the segmentation of a free boundary.

A [crossed comparison](../docs/free-run-results.md) held the ordered signed stitch list fixed while changing the number of consecutive free edges. Among 49 eligible development designs, 29 changed one or more instructions. Swapping the two predictions on a shared initial drawing left every verification and joint decision unchanged in both directions. Redrawing at fixed instructions lost verification on two designs. Only 14 original drawings had complete matches, so the experiment has little power to detect changes in the full-design endpoint.

### When preserving a permission changes the program but not the shape

Among the 115 verified Joint drawings, all 55 that fell short of joint success had errors confined to ease instructions. With coordinates and original gather decisions fixed, [learning the ease permission](../docs/joint-ease-results.md) from program declarations raised joint success to 91 of 500. The matched architecture trained from measured lengths with the training ease count adjusted reached 64. Of 30 gains and three losses, 22 gains concerned only the avoidance of false ease on ordinary seams. Reselecting the strongest of three length-derived controls per resample gave a 95% interval of +2.14 to +9.13 percentage points across 267 groups formed by merging consecutive free edges. Categorical training reached exactly the same 91 successes as the interval loss.

[Executing the new permissions](../docs/execute-ease-results.md) from the same closed draft preserved those 91 successes and all 115 verification decisions. T2 decreased from 181 to 179. The geometric test can accept equal lengths on a seam that allows ease. A recovered allowance therefore improves information about permissible changes even when it produces no advantage for the current geometry. The practical value of that information for editing still requires an independent test.

![Joint success by training signal and paired changes by seam type](joint_ease.svg)

Each bar in A counts complete designs out of 500. The pale background ends at the 115 verified designs. Panel B groups the changes by the reference types of the recovered or missed instructions. The comparison holds all gather predictions fixed. See the [data and decision rule](../docs/joint-ease-results.md).

### Checking a proposed size change before repair

We [resized one panel at a time](../docs/panel-edit-screen-results.md) on the 115 verified parents. The edit kept each stitch address fixed and changed one dimension by up to 5% within 10 mm per vertex. Of 2,432 changes, 555 preserved the independent reference constraints. The original program approved 513 of those and no invalid changes. Predicting allowances raised the number of correct approvals to 544 but introduced 19 false approvals. Seven chose the wrong side, seven permitted too much ease, and five relaxed an equality. The difference in mean error per parent was −0.42 percentage points (95% interval over 55 signed graphs −1.52 to +0.43). Instruction recovery alone does not establish an advantage for deciding which edits to accept.

In an [exploratory follow-up](../docs/edit-permission-results.md), we integrated the predicted mass over the side and minimum allowance required by each proposed edit. The screen admitted 529 valid changes and no invalid ones on the same parents. All 16 additional approvals over the original screen came from just four of 55 signed reference graphs. Categorical supervision gave identical decisions. This concentration limits our evidence for a transferable improvement.

A [whole-design audit](../docs/design-edit-results.md) required every approval and rejection to agree with the independent reference. Interval passed on 100 of 500 inputs and the matched ease-count control on 96. Among the 30 designs where Interval newly recovered a complete, compliant program on verified geometry, 23 already passed all edit checks with the control, four newly passed and three continued to fail. The four gains were confined to four graphs (two-sided sign test, p = .125). A finite set of edit decisions can leave differences in the underlying instructions undetected.

We checked the [four parents and 16 additional edits](../docs/permission-transfer.md) after DXF export and independent rest meshing. The edits contributed 448 stitch checks in each representation. Maximum reference residuals were 2.990 mm on DXF sewing lines and 2.938 mm on mesh boundaries. These measurements concern lengths at fixed stitch addresses. They do not assess collisions during assembly.

All 20 [CPU trajectories](../docs/permission-transfer.md) reached 240 frames without converging. In two parents and 12 edits the entire cloth ended below the procedural body, despite mean final seam gaps of at most 3 mm. Each edit shared its parent's first observed window of nonlocal intersections, either placement or weightless closure. This selected sample demonstrates a limitation of gap-based assessment. It does not isolate a physical effect of predicting ease.

### Predicting all seam operations before projection

Starting from [common image-generated coordinates](../docs/neutral-joint-results.md) with no inherited gather decisions, Interval verified 80 of 500 patterns, compared with 66 under equality and 73 under the matched ease-count control. The respective paired 95% intervals over 325 reference graphs included zero. Joint success increased from 59 under the matched control to 75 with Interval (+3.2 percentage points, graph interval +0.96 to +6.04). Categorical also verified 80 and reached 76 joint successes. We find no advantage for the additional interval loss.

Only 181 drawings admitted complete initial correspondence. With privileged program declarations, 80 of these still violated a directed reference requirement. In a [minimum-motion analysis](../docs/neutral-radius-results.md), 54 of those 80 had at least one seam whose possible lengths did not intersect the permitted region even when endpoint motions were decoupled across seams. The coupled linear model required more than 10 mm in 79 of the 80. These bounds depend on retaining the predicted curve parameterization. They motivate incorporating the constraints while constructing the panel outlines.

![Geometry and joint verification changes under design and graph resampling](neutral_intervals.svg)

Positive changes favor Interval. The two rows of marks for each contrast use the same paired estimate. The squares keep repeated reference structures together during resampling. The geometric contrast against equality crosses zero under this grouping.

### Does a different stitch correspondence resolve the failures?

Of the 319 initially incomplete assignments, 127 admit a [cyclic correspondence](../docs/neutral-correspondence-results.md) preserving sewn edge order, partners and flips after skipping free edges. Even choosing the most favorable of these maps, Interval satisfies all reference lengths on only 19 of the 127 drawings. On 90, every map has a seam outside the relaxed endpoint bound. The diagnostic uses reference structure and omits independent rematching and T2.

Across all 301 order-compatible graphs, [allocating lengths before closure](../docs/order-allocation-results.md) increased Interval length passes from 100 to 122. Of 24 gains, ten had been excluded by the endpoint bound. Two passes were lost. During early allocation, replacing predicted ease intervals with equality and retaining the original operations at final projection raised the count to 142 with the same 107 joint passes. Joint here requires a single structural correspondence for lengths and instructions as well as cutting and self-compliance. This separates the usefulness of recording an allowance from the effect of using it to choose the initial lengths.

### Allocating fabric during generation

In the [independent allocation comparison](../docs/cone-allocation-results.md), all methods constructed their own coordinates before a common bounded projection. Interval verified 97 designs and recovered 91 complete, compliant programs on these verified drawings. Erase, which used equality for early ease allocation and restored the same predicted instructions for projection, verified 114 with 90 joint successes. Interval lost 18 verifications and gained one (−3.4 percentage points, graph interval −5.78 to −1.15). The gain coincided with a change from incomplete to complete initial assignment. On the 495 equal initial assignments there were 18 losses and no gains. Seventeen losses were also present under the favorable structural correspondence test.

The measured-length supervision control matched for ease prevalence yielded 87 verified and 64 joint successes. Relative to it, Interval improved joint success by 5.4 points (graph interval +2.75 to +8.58), with an uncertain verification change of +2.0 points (−0.37 to +4.84) and .00391 lower stitch F1. Categorical achieved 100 verified and 93 joint successes. Separate reached 115 verified but only 60 joint successes without a second ease reader.

On verified Erase drawings, [replacing type errors and cap values with reference values](../docs/cone-field-results.md) brought joint recovery from 90 to 108. A [decoder](../docs/window-results.md) using the fitted probabilities to maximize local agreement at the estimated receiver length recovered the same 90 joint designs as the original median. Under a 20% increase in the receiver length used to check amounts, it lost four. The privileged substitutions measure room for improvement on fixed coordinates.

![Paired changes in geometric verification and joint program recovery under early allocation](cone_intervals.svg)

In both panels, positive differences favor Interval. Against Separate, the graph-level intervals fall on opposite sides of zero. Recovering the complete program and generating admissible geometry are distinct outcomes.

### How often do novel connections survive the pipeline?

The [full training inventory](../docs/full-incidence-results.md) identifies 42 unseen panel multigraphs among the 500 targets, including eight outside the original 388-image planning study. Of 38 drawings with a predicted multigraph absent from training, six matched the target multigraph. The model missed the panel count on 19 of the 42 novel targets and the stitch count on another 15. Four had the correct signed contour topology. None had complete geometric correspondence. Even choosing among five existing planners with a reference oracle recovers only nine of the 42 multigraphs and no complete geometric assignments. Absence from the training split does not show that a design is beyond the drafting library.

For the four exact novel contours, [replaying the correspondences](../docs/full-incidence-results.md#why-the-four-exact-contours-still-fail) shows that every complete assignment would raise the panel matching cost both before and after projection. Even if we grant a cyclic sewing correspondence, every such map contains an isolated seam outside the relaxed endpoint bound. This holds on each of the Separate, Interval, Erase and Ease count drawings for these four designs under the fixed curve parameterization. It limits what a better assignment alone could recover.

### What structural information is missing?

A [privileged experiment](../docs/profile-conditioning-results.md) supplies the frozen image optimizer with two integers, the panel and stitch counts. This raises correct incidence from 6 to 17 of the 42 novel targets. Giving it the unordered histogram of panel degrees instead raises incidence to 36. This histogram implies both totals, but specifies neither the panel receiving each degree nor any partner. Of the 25 failures after providing counts, 19 are resolved. Correct oriented orders rise from 4 to 11 to 22, and exact signed contours from 4 to 6 to 9. The diagnostic uses reference information and scores only the topology. Whether the image can supply the histogram is an open question.

### Predicting the histogram from the image

The [independent medians](../docs/profile-median-results.md) yielded an odd total degree on 94 of 500 images. We therefore [trained a count predictor](../docs/profile-head-results.md) and included its expected absolute error in discrete planning. This retained feasible incidence and recovered eight novel multigraphs, up from six, with the same four exact signed contours. On all 500 images, supplying predicted degree counts gave 322 correct multigraphs against 324 with only predicted panel and stitch totals (−0.4 percentage points, graph bootstrap interval −2.11 to +1.27).

For fixed local scores and a fixed histogram penalty, we can rule out some recoveries even if each image is allowed its own weight. Minimize local cost subject to the reference histogram. Any correct multigraph must have at least this cost and the same penalty. To win, this optimistic affine function of the weight must be no greater than the cost of each known feasible competitor. Intersecting the relaxed inequalities with the nonnegative half-line [excluded 28 of 42](../docs/profile-obstruction-results.md) novel targets. Fourteen is an upper bound for this particular pair of scores. An overlapping interval alone cannot certify the existence of a correct optimizer.

[Training against competing histograms](../docs/profile-rival-results.md) recovered at most eight novel graphs. [Replacing the predictor with votes from eight training images](../docs/profile-neighbor-results.md) recovered four with raw quadrant features and four with projected features. The reference histogram exposes a large opportunity, but none of these image-only variants met our criterion for generating new drawings.

### Can local changes in curvature remove the 8B obstruction?

We [relaxed the fixed-control bound](../docs/handle-reach-results.md) for both 8B generators. Letting every existing Bézier handle move by 10 mm in L1 still excluded all 69 previously excluded complete outputs from 51 distinct images. Elevating straight and quadratic edges to cubic curves before allowing handle motion left 66 excluded. This relaxation bounds movement everywhere on the curve, pins arcs and ignores coupling across seams. At most three of the 69 outputs could be rescued under this change alone.

### How much do unmatched predictions influence the result?

[Correcting drift during closure](../docs/closure-feedback-results.md) raised compliance with predicted instructions from 476 to 484 of 500 on a separate vector generator. The same 114 designs passed independent verification before and after this intervention. Of the 85 T2 losses against equality, [44 failed only at unmatched seams](../docs/t2-reversal-results.md).

On the [two 8B generators](../docs/t2-8b-results.md), the advantage of executing emitted instructions over raw Geometry survives a sensitivity check that ignores failures confined to unmatched predictions. The difference against the training lookup on the identical Program drawings changes sign from +4 to −5 of 500. Complete correspondence remains rare (126 of 500 for Program). The development results leave the benefit over the lookup unresolved.

### Can drafting labels improve the selection of panel boundaries?

We [split a structural choice into its observed drafting operations](../docs/typed-links-results.md). The classifier and inference rule were identical in three training conditions. A marginal likelihood on structural choices recovered 325 panel multigraphs on 500 images, compared with 308 for direct supervision of the operations and 314 for the same supervision shuffled within a structural choice. On the generated pairs in the directly supervised arm, the image-conditioned choice recovered 8,146 operations within 3 mm, versus 7,931 for the most frequent training vector. This latter check uses matching panel names and edge indices and precedes drawing. These results motivate testing conditional operation prediction on a common drawing with geometric correspondence held fixed.

### Does the same predictor help on a fixed drawing?

On [one common Free drawing per image](../docs/typed-transfer-results.md), the supervised model recovered 8,594 reference requests against 8,452 for the modal training vector. This gain led to three additional joint successes and one loss. Verification alone gained four designs and lost eight. The joint difference was +0.4 percentage points (95% design interval −0.4 to +1.2). The same model gained seven net joint successes over the within-option shuffle. These comparisons separate the presence of image information from evidence for replacing the conditional training lookup.

### Sensitivity to initialization

[Two additional fits](../docs/typed-repeat-results.md) changed the initial interpretation. The difference between operation supervision and marginal training in panel graph recovery was −17, −5 and +1 of 500. Averaging within each design before resampling yielded −1.40 percentage points (95% design interval −3.07 to +0.27). The direction of the structural difference depended on the fit. Correct operation counts on the same generated addresses improved over the modal vector by 215, 225 and 196. This recurring local effect leaves garment-level generalization open. The projection comparison above uses only the first fit.

### Can the image scores select a feasible graph?

On 42 development designs whose panel multigraphs were absent from training, an oracle choosing among nine predictions could recover 11 graphs. [Recombining local alternatives](../docs/local-recombination-results.md) through the second rank raised feasibility to 23. [Blind selection](../docs/second-choice-results.md) recovered seven and missed all 12 added opportunities. Even allowing different nonnegative classifier weights on each image, a [lower-bound test](../docs/choice-separation-results.md) excluded all 12 from optimality. With independent panel and link weights it excluded 10. This isolates a scoring limitation within a fixed menu before drawing. The 42 graphs represent novelty relative to the training sample.

### Reusing a panel's local connectivity

A [joint class](../docs/incident-groups-results.md) containing a panel mask and the multiplicity of seams to each partner retained all 23 feasible novel graphs. Requiring exact neighboring edge indices and flags retained 20. With the first representation, [voting over 32 similar training images](../docs/incident-votes-results.md) increased exact contour topology from 191 to 198 of 500 while panel graph recovery fell from 332 to 330. On novel targets it exchanged one correct graph for another and recovered none of the 12 newly feasible targets. One infeasible case counted as failure. The prespecified threshold for further drawing experiments was missed.

### Conditioning on identical generated sewing plans

We [exchanged intact predicted instructions](../docs/program-exchange-results.md) between images with identical generated panel masks, stitch addresses and ordering, holding each recipient's drawing fixed. The original assignments yielded an average of 76.67 joint successes per 500 designs across three fits, compared with 74.40 under uniform within-group exchange. The one-sided conditional reassignment tail fraction was .0271. The primary total varied under exchange in only six of the 316 groups. Dropping one informative group at a time gave exact tail fractions of .0155 to .0635. These exploratory results suggest a small amount of design-specific information, with sensitivity to the composition of the development set.

### What prediction alone can change

On 181 complete correspondences, the [training dictionary](../docs/program-capacity-results.md) could express the correct type and side for every seam in 174 designs, but the per-vector median amounts allowed only 102 complete request sets. Each had one compatible program. After executing all compatible programs on the original drawings, 82 could achieve joint success, just six more than the first fitted model. Among 100 designs verified with reference operations, 18 lacked compatible numbers. Eight needed different ease limits, nine needed different gather ratios and one needed both.

A [nested set of training quantiles](../docs/amount-resolution-results.md) provided up to 15 amounts per numeric instruction. With type and direction predictions frozen, reference-assisted choice of numbers increased complete instruction recovery from 94 to 114. When the reference could also choose the type vector, recovery rose from 102 to 131. These figures measure numerical representation before execution.
### Choosing amounts on generated drawings

On the [same 500 development drawings](../docs/amount-selection-results.md), an image head trained to predict whether each candidate would meet the 3 mm tolerance recovered 8,619 of 10,138 matched requests, compared with 8,594 for the median. Only 26 of its 96 newly correct requests occurred on drawings where every instruction was attainable. It recovered 91 complete programs and 73 joint successes, versus 94 and 76 for the median. The paired difference in joint success was −0.6 percentage points (95% design bootstrap interval −1.6 to +0.2). Maximizing empirical training hits gave 97 complete programs and 78 joint successes. Maximizing simultaneous hits on shared training examples recovered exactly the same set of 97 programs. With 319 incomplete initial correspondences, numerical selection has limited scope on these drawings.

### Structural coverage under regional image projections

We [changed the visual projection](../docs/quadrant-results.md) while keeping the structural head, training order and exact cover constraints fixed. Projecting all quadrants together recovered 316 of 500 panel multigraphs. Sharing a Gaussian projection across quadrants recovered 325, and sharing training principal directions recovered 313. On 42 target graphs absent from training the counts were six, five and four. A reference-assisted search found 378 correct graphs among the three complete proposals and 437 after allowing recombination of selected and second-ranked local choices. The latter search included each group's top two logits and the final chosen option.

Under the same probability mixture, blind recombination recovered three of the 59 extra opportunities but lost four successes in aggregate on the remaining designs. It recovered 325 graphs compared with 326 for whole-plan selection (paired difference −0.2 percentage points, 95% design interval −1.4 to +1.0). These structural comparisons precede execution of the seam instructions. They establish a limitation of proposal selection on this development split.

### Permitted and realized ease

We [varied the allocation of ease](../docs/construction-anchor-results.md) before closing the generated outlines. We held the predicted instructions for the final projection fixed. With correspondences frozen at the common parent drawing, consuming the full predicted proposal reduced the mean per-design sum of absolute errors in signed seam length differences by 3.86 mm relative to an equal start on predicted ease seams. It also introduced 60 new length violations, each on a directly modified seam with a wrong predicted instruction.

We then limited the initial excess on each seam to the fraction supported by 90% of the model mixture over direction and training limits. A uniform control used the same total targeted excess on each garment. Across 500 development designs, the two choices changed 72 drawings. Local allocation yielded 1,309 versus 1,322 violations on 10,138 matched seams and 116 versus 110 complete length passes. The reduction in summed error was 0.37 mm per design (paired 95% interval 0.15 to 0.61). Zero early ease yielded 119 passes with 3.02 mm more error per design than local allocation. These measurements describe a trade-off between agreement with reference geometry and compliance at fixed correspondences. Only 181 drawings had complete correspondences at the common starting point.

### Independent checks and the limit of schedule selection

![Initial allocation and verification on 500 development images](allocation.svg)

With [independent matching and cutting checks](../docs/typed-construction-results.md), supported and uniform allocation verified 112 and 106 designs. All six gains arose on unchanged correspondences through the directed length check. The paired difference was +1.2 percentage points (95% interval +0.4 to +2.2 by design and +0.38 to +2.25 by signed contour group). Mean panel IoU decreased by .000033. Both policies achieved joint success on precisely the same 92 designs. The training-frequency control verified 115 and achieved the same 92 joint successes. This limits what we can attribute to image-specific predictions.

We also measured a reference-assisted upper bound on selecting one of eight initial drawings per image, holding the final program fixed. At least one drawing had complete initial correspondence on 197 designs, recovered every instruction on 95 and passed the joint criterion on 92. A single fixed schedule already attained the joint bound. On 111 unseen signed contours, all eight choices reached joint success on the same six. This bound applies to the saved candidate set. Improving the missing structure or predicting different instructions requires a new set of candidates.

### Transferring predicted sewing graphs between generators

Among the 303 designs that never attained a complete correspondence, 184 had an incorrect panel multigraph. The other 119 had the correct graph, including 49 with the exact signed contour structure. This separates errors that require a structural change to match the target graph from failures that persist with correct incidence.

Two independently trained 8B generators supplied a correct alternative graph for 13 of the 184. We [redrew their predicted boundary sequences](../docs/redraw-results.md) on all 500 images, retaining the same image features, drawing model and reader for equality and gathering. Rejections counted as failures. With the original Joint planner, 115 designs passed independent verification. Substituting Geometry or Program plans yielded 90 and 88 passes. On the 13 opportunities, at least one redrawn proposal combined correct incidence with verification in four cases, of which two also recovered every instruction. This fell below our threshold of five verified graphs for learning a selector. The reader used in this comparison lacks an ease operation, limiting instruction recovery. We keep the 2,000-design primary comparison separate from this development analysis.

### Do garment-level operations reveal which panels meet?

Among 69 development errors with correct panel count and incorrect simple adjacency, 59 had the correct named panels. In 47 cases [both the target and erroneous adjacency](../docs/partner-inventory-results.md) occurred with these names in training. We used the 25 nearest training images to estimate the probability that a garment contains ease, a 1.1 gather, or a larger gather. We then ranked observed partner configurations for the predicted names by expected agreement with these three flags. No development stitch addresses entered prediction.

The [three-flag rule](../docs/partner-flags-results.md) recovered 17 of the 47 selected errors. Using the next image's flags also recovered 17. Across all 500 designs the rule gained 20 correct adjacencies and lost 63, reducing the count from 340 to 297. The training frequency of ease differed by at least 0.5 between the two competing configurations in only two of 47 cases. Neither gather indicator reached that difference in any case. The global indicators discard which panels carry each operation. These observations limit their use for selecting partners and leave the separate question of executing edge-specific instructions open.

### Why a correct signed contour graph can still fail

Among the 49 exact-structure failures above, 45 already conflicted at the panel matching step on the unclosed drawing. On 18 the signed assignment cost at most 2 mm more in total than the unrestricted assignment. In only 12 were all displaced target contours within 2 mm of their alternatives. All 12 failed a necessary condition for meeting the directed seam requirements under 10 mm endpoint motion, even after permitting structural reassignment. [Supplying the correct perimeter or bounding box dimensions](../docs/contour-dimensions-results.md) restored six or eight of the 45 correspondences, respectively. The dimension test changed sampled outlines using reference information and received no verification credit.

We then required one map to preserve all successors, free boundaries, paired edges and flips for each design. With [early execution](../docs/signed-lengths-results.md), 43 of the 49 satisfied their own predicted requests, while nine met every directed reference length on a signed map. The model recovered every operation family on 28 designs, directions as well on 27, and numerical requests within tolerance on nine. All nine also met the directed lengths on the same map. None passed the independent geometric verification. Conditioning on these failures reveals how structural and geometric checks disagree. The counts cannot estimate population performance.

### Numerical representation and selection

On the 21 designs failing the family check, [searching all training labels](../docs/signed-options-results.md) for the predicted bundles recovered correct types and sides on 20. With just one median log amount per position, no choice covered all numerical requests on any of the 21. Permitting up to 15 quantile candidates per position covered seven. Permitting a whole numerical vector from a single training occurrence per bundle, or its median vector, covered 15. Across the 177 exact structures, the corresponding [ceilings](../docs/signed-amounts-results.md) were 76, 117 and 157. Allowing independent recombination of all observed numbers within each vector added no further design. These choices require target requests and remain upper bounds for this representation.

![Complete requests attainable and selected on nested signed contour subsets](signed_support.svg)

To [select a vector without reference requests](../docs/bundle-neighbors-results.md), we collected up to 25 training examples for the same predicted local bundle, ranked by cosine similarity to the input image in the frozen feature space. The selector compares the original prediction with each neighbor's entire vector. It chooses the vector that would meet every request of the largest number of these neighbors at 3 mm, using each training receiver's length. Ties retain the original prediction when possible. On the 177 exact structures this recovered 70 complete programs, the same count as Typed. On the 21 initial family errors the selector corrected the family on one design and recovered no entire program. On the independent geometric assignments across 500 images, it gained six complete programs and lost five against Typed (95 versus 94). Fixing the predicted type and allowing only numerical changes gave 93. Using the next image to rank neighbors gave 90.

[Replaying candidate availability](../docs/neighbor-support-results.md) separated representation, retrieval and selection errors. Keeping only the original prediction as a fallback alongside all training occurrences retained the upper bound of 157 on the 177 exact structures. The 25 nearest examples per bundle reduced this bound to 102. Using another image's neighborhood gave 99, with 14 designs covered only by aligned retrieval and 11 only by shifted retrieval. On the 21 family failures, aligned retrieval retained just four of the 15 recoverable programs. None was selected. These data limit the benefit of reranking the retrieved candidates without establishing that the information is absent from the input.

### Which recovered programs survived execution?

We [executed the four policies](../docs/bundle-projection-results.md) on the same starting drawings under a common 10 mm L1 vertex budget. Of six newly recovered programs, two became joint successes. Four of the five lost programs had passed the joint test under Typed. Joint success decreased from 76 to 74 of 500, a paired difference of −0.4 percentage points (95% bootstrap interval −1.4 to +0.6 by image and −1.36 to +0.58 by signed contour group). Both methods verified 80 drawings. The number failing cutting increased from 72 to 75 and mean panel IoU fell by .002331. These results show why ranking methods solely by how many complete programs they recover can yield a different decision from checking whether each program works on its own generated drawing.

### How often does a verified drawing execute the wrong instruction?

We [retained all training vectors](../docs/context-results.md) and fit a kernel predictor of whether a candidate would meet every request in its local bundle. Given the generated sewing plan and image, it recovered 95 of 500 programs. Shifting the images by one position with plans unchanged also gave 95. Plan alone recovered 96 and image alone 91. Only 181 drawings had complete initial correspondence. The predictor gained 108 correct requests relative to Typed across all drawings, but just 11 on those 181.

An operation with a range of plausible amounts may score poorly at each specific amount. Keeping the candidate bank and regression weights fixed, we selected operation families and donor sides first and then selected an amount vector within that choice. Of 275 nondefault gathers where full-vector prediction turned an amount error into a family error, this restored the family and side on 206. Just 13 of those 275 also met the requested amount. The per-position frequency control still recovered more whole programs (97 versus 96).

![Operation, donor and amount recovery for 1,149 matched nondefault gathers](context_priority.svg)

Two simpler whole-vector policies qualified for execution. On the same drawings, whole-vector frequency increased verification from 82 to 87 relative to per-position frequency. All 87 also satisfied their own predicted instructions. Only 77 recovered the independent reference program, down from 78. Of five [new verifications](../reports/context_intersections.csv), three recovered the requested program. Four previous joint successes retained verification and self-compliance but lost program recovery. Plan alone gave 80 verifications and 76 joint successes. Both whole-vector policies increased cutting failures from 72 to 75. These development comparisons show why self-compliance and independent recovery must be recorded separately.

### Does a correct plan suffice for a new panel graph?

The [training vocabulary](../docs/local-recombination-results.md) could express the complete signed contours of 40 of 42 designs whose panel graphs were absent from training. We [drew each supplied plan](../docs/exact-witness-results.md) using the frozen image model, Separate instructions and 10 mm projection. These 40 streams were identical to directly compiling the target boundaries and signed pairs in sorted panel order. Two unsupported designs remained failures in the vocabulary result. The Direct condition also drew those two plans. Neither condition supplied coordinates or reference operations.

| Starting information, 42 novel targets | Complete initial match | Verified | Own rules satisfied | Joint success |
|---|---:|---:|---:|---:|
| Autonomous image planner | 0 | 0 | 35 | 0 |
| Target plan and following image | 0 | 0 | 38 | 0 |
| Target plan and aligned image | 5 | 1 | 36 | 1 |
| Same drawing, transferred declarations | 5 | 1 | 2 | 1 |

On the aligned starting geometry 281 matched requests failed the directed check. The learned projection fixed 14 and the declaration control fixed 116, each with no new violations. Neither passed independent verification on any of the other 41 designs. Declarations are transferred through the independent geometric correspondence with equality on unmatched stitches. This comparison does not give the solver the true structural bijection.

We matched each novel design to a distinct design with a familiar panel graph by minimizing the sum of absolute differences in panel and stitch counts. Both counts agreed on just 13 pairs. With the correct plan and aligned image, three familiar controls reached full correspondence and none verified. Although each drawing has the right signed structure, normal geometric assignment can still select different pieces or edges. These observations isolate a failure after structural selection. They do not identify unfamiliarity as its cause.

On those 37 incomplete novel drawings, [searching signed correspondences](../docs/witness-obstructions.md) still excluded at least one directed length under every map in 34 designs. We counted the minimum number of wrong requests and length exclusions jointly. Each component pair incurs its smallest union count over compatible cyclic traversals. Assigning repeated components one to one minimizes the sum. On the 42 novel Direct designs the minimum request count was 581 errors out of 2,194 seams. Adding endpoint exclusions to the union left the minimum unchanged, despite at least 215 such exclusions. Since adding a condition cannot decrease the count on any design, each design admits a request-minimizing map with every exclusion on a wrong request. This does not hold automatically for arbitrary maps. The Separate reader cannot emit ease, required on 23 designs. Four cases reached the enumeration cap in a separate test of panel cost. The signed calculation completed on all 42.

### Do erroneous instructions affect the drawing before projection?

We [replayed closure](../docs/witness-closure.md) with the original predicted edge vectors and curves on the 84 supplied plans. Each new length goal acts before closure, without changing the topology or the 10 mm individual endpoint test. On 42 novel designs, reference instructions reduced minimum endpoint exclusions from 215 to 21 among 2,194 seams. The number of designs escaping all exclusions rose from four to 35. With reference gathers alone, requesting equality elsewhere, the counts were 20 and 36. Shifting all reference instructions by one address on each design gave 445 exclusions and three designs escaping them. On 42 familiar controls, full declarations and gathers alone each reduced exclusions from 204 to 22.

Correct allocation had a cost. Initial cutting failures on novel designs increased from 23 to 25, with three new failures and one recovery. These counts refer to the drawings before final projection. The bound relaxes vertex sharing and curve interiors. This experiment supplies both the plan and the reference instruction for a controlled comparison. It identifies the role of the gather allocation in constructing the contour. It does not demonstrate that an image predictor can infer these instructions or that an unblocked drawing will verify.

We [decomposed the gather intervention](../docs/gather-factors-results.md) by averaging marginal decreases over all six orders of correcting membership, donor on shared gathers, and amount. On the 42 novel plans these removed 93.67, 14.17 and 87.17 exclusions respectively. On the familiar controls amount contributed most (102.33 of 182). Membership includes the correct donor for newly inserted gathers, with a provisional ratio of 1.1. The contributions depend on that convention.

On [autonomous image predictions](../docs/site-choice-results.md), 399 of 770 disputes between two gather readers had no independent counterpart. At the remaining 371 disputes, choosing the predicted relation closest to the unclosed lengths made 171 membership errors. Always choosing the proposed gather made 158. With Typed retained at all agreements, projecting disputed lengths onto the angular bisector reduced exclusions from 466 to 423 but increased initial violations above 3 mm from 1,341 to 1,371. Separate had 407 exclusions. Neither candidate met the screening criterion.

A [crossed control](../docs/separate-dispute-results.md) used Separate on agreements and the bisector on disputes. With dispute goals fixed, changing the shared gather predictions from Typed to Separate removed 86 exclusions and introduced 56. With Separate fixed on agreements, using the bisector on disputes instead of Separate reduced exclusions from 407 to 393. It also raised the number of residuals above 3 mm from 1,251 to 1,329, with four new cut failures and one recovery. The crossed arm failed the cutting criterion. We retain these as construction diagnostics on the development set.

## Following the 8B outputs through delivery and editing

On the same 500 development images, we [read back actual DXF sewing lines and independently triangulated 25 mm rest meshes](../docs/paired8-transfer-results.md). An output had to pass independent verification before conversion. All 76 such outputs from Program with Emitted and all 76 from Geometry with Procedure retained every checked relation in both representations. There were 61 shared and 15 unique successes per arm. On identical Program drafts, Procedure retained 73 and equality retained 59. Across seven policies only one independent verification was lost after conversion. It was a reference equality on Geometry with equality projection. Its unrounded polyline already exceeded 3 mm. Reducing chord tolerance from 0.1 to 0.025 mm recovered that example. The primary comparison retains the original settings.

Increasing the first emitted gather by 5% on the 14 retained Joint parents with a gather preserved all 14 edited targets and their other reference requests on curves, DXF and mesh. Measuring the original multiplier on the drawing retained ten. That comparison conditions on original instruction recovery. We therefore removed that condition, supplied only the first reference gather address and donor on all 19 eligible verified parents, and retested analytic editing. Taking the larger of the measured ratio and 1.10 matched Emitted on all 19 and had a lower mean edited residual (2.016 versus 2.991 mm). The four gains over raw measurement all used the minimum value. These observations provide no evidence for an image-specific multiplier advantage given the intended address and donor.

In a selected 240-frame XPBD trace the original Program parent, its edit, the same draft under Procedure and the source reference all reached the simulator's convergence condition. Their final meshes still had respectively 3, 3, 21 and 13 intersecting nonadjacent triangle pairs. A small mean gap did not preclude a maximum gap over 9 mm in all four runs. This single trace and its affected reference do not establish a drape benefit.

## Can a learned deformation cost preserve the outline?

We estimated a [covariance over centered vertices](contour_covariance.md) for each predicted panel slot and sewn-edge mask. Across [500 development plans](../docs/contour-covariance-results.md), fitting with this prior increased mean panel IoU from .7402 to .7483 and reduced cutting failures from 89 to 57 relative to NoEase. Complete matches passing cutting increased from 173 to 180, but adding independent seam checks reduced the count from 111 to 100. Stitch F1 fell from .7729 to .7696. On 42 unseen panel multigraphs all six constructions yielded zero clean designs.

A [selected replay](../reports/covariance_replay.csv) isolated the fourteen clean losses attributable first to seam length. Extending the iteration cap from four to twenty preserved all 25 residual violations. Increasing the penalty sixteenfold removed all 25 in four iterations with the same starting point, predicted instructions and fixed reference assignments. We selected these failures after scoring, so the replay cannot estimate the change on all images or under fresh matching.

Under [fresh matching on all 500 drawings](../docs/stronger-construction-results.md), the increased penalty yielded 118 clean designs, compared with 111 for NoEase. The difference outside the fourteen selected losses was 104 versus 97. However, the stitch F1 decrease of .003491 exceeded the specified .002 allowance. To locate the change we crossed panel assignments from the two evaluations with the two geometries used for within-panel edge matching. Changing panel assignment cost .004134 on average over the two orders of replacement, while the edge step recovered .000643. These are evaluation diagnostics. All 42 unseen panel multigraphs still failed to produce a clean design.

## Assignment and assembly after constrained construction

A [comparison of changes in relative panel geometry](../docs/panel-identity-results.md) detected 186 of 208 assignment changes, but panel count alone detected 190 at the same alert budget. A [vote from two additional 8B decodes](../docs/panel-vote-results.md) increased clean outcomes to 119. Its stitch F1 of .7735 was below the .7752 of a distance-only control. These exploratory procedures did not meet the selection criteria.

![Construction ceiling and a change in assembled correspondence](contour_menu.svg)

With privileged selection across [seven drawings per image](../docs/contour-menu-results.md), 208 of 500 designs achieved complete assignment on at least one drawing. Only 94 had a drawing that passed the cut and seam checks, recovered the entire reference program within tolerance and met its own requests. The vote achieved these same 94. The other 406 included 184 graph errors and 108 additional designs without a complete assignment. On 42 training-novel panel multigraphs, these two stages excluded 36 and five designs respectively. The one remaining design failed the seam length check.

For the 94, an [audit of actual assigned addresses](../docs/seam-parity-results.md) identified 30 differences limited to free boundary subdivision and three designs with reversal disagreements. Replacing eight predicted flags with archived flags on those three designs changed 56 of 59 sampled constraints along the affected seams while preserving every vertex and triangle. The intervention establishes sensitivity to reversal. It does not establish the accuracy of the archived flags or a difference in drape.

### Provenance of reversal labels

In a [development-only audit](../docs/native-flip-results.md), the archived stitch labels on all 14,266 common seams were reproducible from 3D placement. Reassembling the cached designs with the garment program and matching panel names, normalized edge identities and retained pairs yielded 346 different reversal flags and 142 additional marked seam records. In the 371 designs with all vertex deviations below 0.5 mm, the counts were 135 and 90. The raw specifications were unavailable for direct comparison. The reconstruction supplies a sensitivity check and leaves the original evaluation unchanged. Seven of the eight disagreements used in the preceding mesh intervention disappear under the regenerated convention. A change in correspondence is consequential even when the evidence cannot establish which correspondence was intended.

On the same 500 fixed predictions, [changing only the reference reversal convention](../docs/replay-sewn-inventory-results.md) reduced exact signed contour matches from 177 to 154, with 24 losses and one gain. Including the additional seam records reduced this count to 152 and panel multigraph matches from 316 to 309. On the original 42 training-novel graphs the same six incidence matches survived and none of the 36 misses became matches. This isolates sensitivity to the comparator. Training on a new annotation version remains untested.

### Can local feasibility help select the panels?

We [trained the connection planner](../docs/port-balance-results.md) with an upper bound on constrained negative log likelihood that accounts for equality between the occupied port count and the number of incident seam ends on each panel. The prediction vocabulary, image features, schedule and exact decoder were unchanged. Graph agreement fell from 316 to 312 of 500, with 19 gains and 23 losses. On the 42 novel graphs the two losses came with no gains. This ablation leaves open the effect of richer image or design evidence.

### What does an optional description identify?

A [multimodal development comparison](../docs/caption-topology-results.md) provided a filtered GCD-MM description for 337 of the 500 images and zeros for the rest. We trained another network of the same expanded size on misaligned descriptions. Aligned training recovered 326 panel graphs, versus 298 for misaligned training and 316 for the smaller image-only model. The improvement over image-only was uncertain (+2.0 percentage points, paired 95% interval −1.8 to +5.8). Signed contour agreement rose from 177 to 206. Of these 29 net gains, 27 occurred on familiar contours. A separate decomposition attributed 15 net gains to differences in free-edge subdivision alone. On the 42 training-novel panel graphs the aligned model gained two correct graphs and lost three, missing the adoption criterion. These checks precede coordinate estimation. They cannot demonstrate an improvement in garment verification.

### Does another predicted program improve construction?

We added [a second drawing from the same image](../docs/bundle-consensus-results.md) as a source of gather instructions for the Joint planner. A matching group required identical predicted panel names, boundary sizes and paired edge addresses. The extra source covered 450 of 1,274 geometrically matched gathers. Choosing among three sets of projected lengths reduced optimistic exclusions from 407 to 392. All 30 removals occurred on garments with incomplete initial correspondence under the original policy. After applying the same ease fallback and bounded projection, both methods achieved joint success on the same 90 of 500 images. Verification fell from 115 to 113. The two losses involved three new gather instructions at reference ease seams. Both drawings complied with their own instructions. The independent test failed on those three stitches. We discarded the additional inference step.

### Can local agreement recover a graph missing from both drawings?

We [checked a necessary condition](../docs/local-draft-results.md) for matching the native 8B predictions. A complete one-to-one assignment of the requested seams must preserve the panel graph after isolated panels are removed. Of 374 incomplete Program predictions, 32 were rejected, 179 differed in active panel count, 93 more differed in stitch count and another 11 differed in connectivity or multiplicity. Only 59 incomplete predictions passed this graph test.

We let the Joint image planner use local evidence from the Geometry and Program drafts. We added log(2) to the score of a panel occupancy mask or a signed set of paired edge positions whenever both drafts predicted it. The feasible set and all network weights remained unchanged. This ensemble requires two additional 8B predictions. It recovered 329 of 500 panel graphs, versus 316 for Joint, with 14 gains and one loss (paired difference +2.6 percentage points, 95% interval +1.2 to +4.2). Neither draft contained the correct graph for 11 of those gains. The only loss was on a graph absent from training. The method missed our requirement to preserve recovery on those 42 graphs.

Using only the Program draft as a source of votes yielded 330 correct graphs. Fourteen of its 17 gains likewise occurred when neither original draft contained the correct graph. All 17 gains occurred on familiar graphs. We selected this one-source control for further evaluation after seeing the structural outcomes.

### Do graph gains transfer to the sewn design?

![Independent changes after single-draft guidance](single_draft.svg)

In an [exploratory downstream comparison](../docs/single-draft-results.md) we fixed the Separate geometry and instruction networks across all plans. This reader can request equality or gathering. Of the 17 designs gaining a correct graph under Program guidance, four reached complete correspondence, two verified and none recovered the full reference program. Of 313 designs with correct graphs both times, one gained verification and four lost it. In total, Program guidance verified 114 designs versus 115 without a draft (paired difference −0.2 percentage points, 95% interval −1.2 to +0.8). Geometry guidance verified 115. Joint success fell from 60 to 58 with Program guidance. No method completed a match on the 42 training-novel graphs.

On all 13 new Program graph hits without complete correspondence, the panel assignment minimizing centered Chamfer cost conflicted with the graph. Twelve shared the target sewing order and orientation. Even allowing every order-preserving, flip-preserving correspondence and relaxing shared vertices, seven of those twelve could not meet the reference residuals within the local projector's 10 mm motion budget. The panel correspondence and the attainable seam lengths both constrain the value of an improved topology prediction.

### How much does the drawing input explain?

Of 195 designs with the correct signed contour under Program guidance, [140](../docs/drawing-context-results.md) had the exact anonymous action stream used for training supervision. Only 91 matched completely. Seven of the 13 incomplete graph gains already had the target actions. On these seven, substituting teacher actions would give the frozen drawing network the same input.

We therefore used the coordinates of the Program draft, holding the generated graph, curve parameters and instructions fixed. If both predictions agreed on the named panel and every ordered edge address, partner, flip and operand, we interpolated one quarter of the way towards the centered draft vertices. We restricted this diagnostic to recurring keys to permit a different-image control. Of 1,580 eligible panels in 316 designs, an independent reference confirmed 1,036 local addresses in 226 designs. On this [selected subset](../docs/panel-chord-results.md), the mean centered vertex error fell from 29.15 to 26.13 mm. Matching only the RMS radius gave 27.29 mm and using a different design gave 30.96 mm. The latter control shared identical source vertices for 336 panels. Mean absolute chord length error decreased from 33.59 to 30.27 mm. Curved seam lengths and final garment validity require separate tests.

To reclose predicted rings we applied the change in a two-step length-balancing map between the proposed and original drawing. This propagated movements to 748 additional panels across 203 designs. In 892 panels at least one vertex moved more than 10 mm in L1 during generation. The 10 mm projection limit applies from each method's own generated start.

On [all 500 designs](../docs/panel-chord-execution-results.md), mean panel IoU rose from .7419 to .7443 (paired change +.00245, 95% interval +.00087 to +.00385). Stitch F1 changed from .7686 to .7685. Complete matches rose from 183 to 185, yet verification fell from 114 to 112 (one gain, three losses, paired difference −0.4 percentage points, 95% interval −1.2 to +0.4). Joint success fell from 58 to 57. Shift verified 111 and Scale-only 115. We stopped the mixture under the predeclared development criteria.

All four verification changes involved a change in complete correspondence. In a retrospective check we took the complete initial reference mapping from the verified side of each pair and applied the same directed residual test to both final drawings. Both passed in all four cases. The three lost verifications each had a conflict between the geometric panel assignment and the predicted connectivity. Borrowing a mapping may conceal an incorrect assignment, so these diagnostic passes leave all scores unchanged.

## Can fixed addresses account for the model's successes?

![Complete program recovery and lookup ceilings](peer_bounds.svg)

We [exchanged complete programs](../docs/paired-program-peer-results.md) among 8B predictions with identical panel names, edge counts, stitch addresses and flips. Of 500 development designs, 184 had another member of the same key, and 106 could receive different instructions. We retained singleton predictions and counted the 32 rejected generations as failures. We averaged all 1,204 ordered exchanges within recipient before summing across designs. Original programs recovered 67 complete instruction sets versus 66.17 expected under exchange. Verification was 76 versus 73.03. Restoring operations of differing types, including their parameters, accounted for 2.89 of the 2.97 additional verified designs when averaged over all six orders of restoring type, side and amount. Mean stitch F1 was .6105 for original programs and .6131 under exchange.

We tested a stronger explanation on the 110 repeated-key designs with complete initial matching. An oracle assigns a fixed vector of operations to each discrete layout after seeing all reference requests. The key retains order, flip, curve types, metadata and the nonnumeric panel structure. Two designs conflict if the same address requires different types, different donors or disjoint acceptable amount intervals. The maximum compatible subset gives the ceiling for each level of instruction recovery. Emitted programs exceeded this ceiling for type (92 versus 87) and type with donor (86 versus 84). They fell below it for complete numerical requests (61 versus 74). Among the 69 designs that also passed independent verification, no endpoint exceeded its ceiling. This latter subset depends on the model outcome.

On the original address groups, 41 pairs of designs had incompatible requests but each member individually recovered every type and donor. All 41 had a numerical error at an incompatible address. Reading ratios from the generated curves did not recover both instruction sets on any of these pairs. Thus the development outputs distinguish some discrete requirements beyond a fixed layout lookup. We have no comparable evidence for complete numerical intent. The comparison cannot identify whether the extra information came from the image or other aspects of the generated drawing.

### Numerical intent and geometric execution

![Which amount errors can an exact declaration fix?](amount_obstacles.svg)

On the same 500 development inputs, 96 designs recovered all stitch addresses, types and donor directions under the independent assignment. Of these, 29 missed at least one numerical request. [Supplying the exact declarations](../docs/program-number-results.md) led to ten joint successes among these 29. On 14, even independent edge-length ranges under the fixed-control 10 mm endpoint budget excluded a declared seam. Of the 34 excluded seams, 31 were gathers. All 34 satisfied the tolerance on the encoded reference geometry.

A training-frequency predictor raised complete instruction recovery from 67 to 71 designs. Filtering the training observations by geometric attainability gave 70, tied with a control using length ranges from other predictions where available. In a follow-up chosen after inspecting instruction scores, executing the frequency predictor reduced independent verification from 76 to 72 and joint success from 64 to 62. Keeping the original projection and changing only the reported requests would have given 66 joint successes. This comparison holds the geometric outcome fixed.

The four new complete predictions and the two lost joint successes all satisfied their own predicted rules and retained their correspondences. Four designs violated nine reference seams. On eight of these seams the signed projection residual and the discrepancy due to the predicted amount were each within 3 mm but summed to more than 3 mm in magnitude. The other two designs failed the separate T2 ease check. This selected group illustrates how instruction and execution errors can accumulate. It does not estimate their frequency on unseen inputs.

### Initial lengths and permitted edits

A [common refinement](../docs/generated-ease-results.md) tightened the internal ease target to 0.99 mm while retaining the original acceptance tests and cumulative movement allowance. It restored joint success for three of the four newly correct Prior sets. Across 500 inputs, joint successes changed from 62 to 65 with Prior and stayed at 64 with Emitted. The same step raised Geometry with the training lookup from 63 to 65 and Program with that lookup from 58 to 60. The solver change also helped both lookup controls.

![Independent length agreement and decisions on proposed edits](program_permission.svg)

We next [masked the length ratio](../docs/program-edge-balance-results.md) of each generated pair while retaining its geometric mean. A log-ratio regression conditioned on the emitted instructions recovered 67 complete length sets. Removing the instruction inputs gave 54, and rotating instructions across other drawings with the same local addresses gave 55. Among 7,632 matched stitches, conditioning added 249 equality hits and 26 gather hits but lost 26 ease hits. Mean absolute edge error increased from 25.911 to 26.117 mm relative to the regression without instructions. These measurements precede panel closure.

Using the predicted factors directly yielded 76 complete length sets, of which 67 also recovered every request. Retaining the predicted ease permissions while drawing equal lengths at those stitches raised the first count to 86 and left the second unchanged. This distinction follows from the one-sided nature of ease. Equality falls within every admissible ease range.

We tested the [consequence for editing](../docs/program-ease-edit-results.md) on the 59 independently verified Program parents obtained by equality projection. The same 888 attempts were scored by each policy, including 28 axes with zero vertex span. Preserving predicted ease permissions instead of suppressing them avoided 35 missed opportunities but introduced 11 false approvals. The mean error across parents decreased by 3.92 percentage points (95% paired bootstrap interval by named graph, −8.33 to −0.65). The predictor failed the prespecified criterion of no increase in false approvals. The training lookup reached the same mean error of 2.01% and produced nine false approvals. This conditional experiment supports a distinction between the lengths of a drawing and the changes its construction permits. It gives no advantage over the training lookup.

![Complete design counts through closure and reference reassignment](balance_closure.svg)

The [closed-panel experiment](../docs/program-balance-closure-results.md) realized the independent targets on shared vertices, preserving each curve up to similarity. On the original assignments no design changed complete length status. At stitch level, however, closing Direct lost 181 hits and gained 20. Of the losses, 162 were correctly specified equalities. Recomputing assignments on those same curves cost a further 197 hits net. Direct finished with 6,343 passing stitches against 6,333 on the original drawings.

Direct increased complete length recovery with T2 and cutting checks from 58 to 77 of 500, but raised cutting failures over the full cohort from 11 to 64. Mean panel IoU fell from .67392 to .65952 and stitch F1 from .61730 to .60644. The construction allowed 40 mm of vertex motion and exceeded 10 mm in 307 cases. Both Direct and the learned regression failed the continuation criteria. We therefore excluded unconditional redraws from the final projection experiment.

We next [tested a selection rule](../docs/program-closure-fallback-results.md) on the same development drawings. It replaces an original only if the candidate passes cutting and every emitted instruction and the original does not already pass both. Direct then replaced 153 drawings and gained 24 clean designs without losing any, reaching 82 of 500. Cutting failures fell to ten and mean panel IoU and stitch F1 decreased by .00270 and .00244. Of the replacements, 84 exceeded 10 mm. The rule preserves joint successes by construction. It still lost two T2 passes. These results use the same emitted instructions for selection in every arm, so they leave the contribution of the instruction source unresolved.

![Drawing sources under source-specific and shared selection](strict_sources.svg)

We [held the drawing formula fixed](../docs/strict-direct-results.md) and varied the declarations used for drawing and acceptance. When each source made both decisions, the predicted program achieved 82 clean successes, the training lookup 77, equality 67 and the rotated predictions 68. Equality nevertheless passed T2 on 139 designs against 130 for the predicted program. Using the predicted program for all acceptance decisions raised equality to 77 clean successes and rotation to 76. The lookup fell to 74.

Under source-specific selection the predicted program gained six and lost one clean design against the lookup. A paired bootstrap of the 325 reference contour topologies gave a difference of 1.00 percentage point (descriptive 95% interval −0.20 to +2.48). The corresponding difference against rotated predictions was 2.80 points (+1.22 to +4.63). These development data give clearer evidence of a contribution from design-specific information than of a reliable advantage over a training lookup. Retaining the emitted permissions while drawing equal lengths at the predicted ease seams increased clean success to 85 with the same 68 joint successes. The maximum permitted ease need not be the correct target for the drawing.

## Independent generators with the same construction rule

![Paired effects of instruction prediction in the two autonomous generators](paired_drawing.svg)

The [matched comparison](../docs/paired-strict-results.md) applied the same direct formula and acceptance test to both 8B adapters' own predictions. Geometry received program supervision through a training lookup. Program used its emitted declarations. All 500 image inputs remained in the denominator. At 40 mm the program yielded 129 fixed-assignment T2 passes against 117, and 82 clean drawings against 78. The paired differences were 2.4 percentage points (95% topology bootstrap interval −0.19 to +5.05) and 0.8 points (−1.46 to +3.04). At 10 mm both yielded 78 clean drawings. Neither cap met the fidelity criterion. Drawing equality at ease stitches while retaining their permissions reversed the 40 mm ranking to 85 against 90.

Requiring a complete initial assignment gave 85 T2 passes per arm at 40 mm. On the same 113 designs with complete initial assignments in both, Program achieved 74 clean drawings against 68. On all 500, requiring exact signed contour topology as well as clean success left 58 per arm. Among 111 unseen signed contours and 42 novel panel multigraphs neither primary method achieved any complete match. A solver acting on emitted addresses cannot recover a missing panel.

All clean outputs in eight downstream conditions retained the directed checks through DXF and rest meshing. We traced the first three distinct topologies among 15 designs that both models improved. On the first, every generated and reference drawing fell below the mannequin despite small final seam gaps. On the second, both models' maximum seam gaps and 95th percentile strains increased after selection. On the third, both decreased. This diagnostic gives no consistent evidence of improved drape.

## Do compatible training pairs improve the completed garment?

![Coverage, selection and construction under regional training](interface_transfer.svg)

In an [exploratory regional training study](../docs/interface-results.md) we combined upper and lower visual features only when the corresponding training garments shared the same directed crossing stitches. Each part supplied its own masks and internal seam bundles. A control replayed intact donors at the same training budget. The named planner recovered 15, 12 and seven additional panel multigraphs in three fits on the same 500 development designs. Averaging the contrasts within design gave +2.27 percentage points (95% interval +0.26 to +4.33 under resampling of 325 reference topology groups). On 42 novel multigraphs the respective changes were +3, −2 and zero.

Only the initial fit underwent continuous drawing. It gained 30 correct graphs and lost 15 versus replay. Of the 30 gains, six achieved complete geometric correspondence and three passed verification. None also recovered and satisfied the full reference program. Across all designs the models produced 116 versus 113 verified drawings (difference +0.6 points, cluster interval −0.65 to +1.95) and 60 versus 61 joint successes. Neither achieved complete correspondence on a novel graph.

For 23 of the 24 incomplete gains, every panel permutation preserving the multigraph cost more in total outline Chamfer distance than the independent optimum. Eleven of those 23 already had the correct signed contour structure, including free edges. These cases separate selection of a compatible topology from drawing shapes that identify the intended partners.

## Sensitivity of correspondence and verification

![Equivalent reference drawings and archived development generations](sampling_audit.svg)

We tested whether a learned relationship between the shapes of two joined panels resolved the assignment conflicts. We fit a Gaussian to paired boundary coordinates grouped by shared stitch structure. The control discarded the cross-panel covariance blocks while retaining both marginal models, the training groups and the displacement limits. On the regional generator's 500 drawings, the coupled model gained four complete matches and lost four against the control. All eight still failed T2 when completely matched. Both methods verified the same 119 drawings and recovered and satisfied all instructions on the same 60 verified drawings. Neither completely matched any of the 42 novel graphs.

Correspondence itself can change under a harmless re-encoding. When comparing reference drawings with themselves, moving the first edge forward by one place on one side reduced complete matches from 500 to 392. Canonicalizing the sampling origin independently on each side restored all 500. We therefore replayed the [8B comparison](../docs/paired-contour-results.md) with both perturbations, keeping all predicted shapes, instructions and projections fixed. The canonical start changed the panel assignment on 132 Program drawings but changed only one T2 outcome. Neither perturbation changed any verification decision. Program retained a 28–29 design T2 lead over raw Geometry, while Program and Geometry with the training lookup each verified 76 designs, with 61 in common. These perturbations support the direction of the raw contrast. The verification data give no evidence of an advantage over the lookup.

## Separating proposal selection from the source of supervision

![Paired verification and training label source](redraft.svg)

We used both 8B drawings for each of the same 500 development inputs. Each candidate had its own panel geometry, stitches and bounded projection. A drawing passed the selector if it passed structural and cutting checks and satisfied every predicted operation within 3 mm. We preferred an accepted drawing, keeping Geometry on ties. Using the program adapter's own instructions on its drawing and a training lookup on Geometry yielded 81 verified designs. The training lookup on both drawings verified exactly the same 81. When both passed the selector, preferring the smaller peak correction raised these totals to 87 and 86. This [exploratory two-proposal study](../docs/redraft-results.md) requires two trained adapters and two generations. Neither comparison establishes a verification advantage from using the model's emitted instructions.

The source of labels for the lookup had a larger effect. Keeping the same training designs, voting procedure, address features and smaller-correction decision, we replaced labels measured from training curves with declarations recorded during drafting. Verification rose from 73 to 86 (13 gains, zero losses, +2.6 percentage points, 95% paired contour-group interval +0.69 to +5.15). Joint success rose from 51 to 68. When we held the chosen drawing and stitches fixed according to either policy, the same twelve additional designs verified in both comparisons. The remaining gain required changing the drawing. The benefit was concentrated on familiar cases. Eleven of the 13 gains had no gathers and two used only the common ratio 1.1. Among the 303 references with any other gather ratio, each lookup verified just one design and neither achieved joint success.

### Why additional geometric freedom did not improve verification

![Geometric feasibility and diagnostic recovery of requests](chord_reach.svg)

For 251 of the 303 designs with a gather ratio other than 1.1, neither generated drawing had a complete initial correspondence. We examined the remaining 52 with an [endpoint similarity solver](../docs/chord-reach-results.md) that carries each curve with its chord and solves for shared vertices. Given reference instructions and a choice of either drawing, the union of verified designs rose from 19 to 23 at a 10 mm vertex budget and to 38 at 20 mm. Both the choice and the instructions require privileged information.

When we used the model's own instructions and added the new solver as a fallback after two local steps at 20 mm, the number of Program drawings meeting the model's own requests and cutting checks rose from 67 to 102 among the 303. Just one verified under independent grading in each condition. Across all 500 designs, verification remained at 76 and joint success at 64. We kept the original solver.

We then isolated instruction errors on the 37 complete Program drawings using the same construction without fallback. At 20 mm, replacing incorrect types and directions with reference values yielded nine verifications. Replacing only the amounts on correctly typed requests gave 17. Restoring all instructions gave 26. The larger effect of numerical substitution was specific to emitted programs. For the lookup, type correction received the largest average gain across intervention orders. These diagnostics distinguish an opportunity for learning gather ratios on matched drawings from the more prevalent failure to generate all the required stitches.

### Image evidence for gather ratios and missing contacts

We fitted a separate ridge regression at each supported directed gather address. Given the generated receiver length, each candidate multiplier induces a vector of binary hits on the training declarations. Regression on frozen projected image features estimates how well each candidate would meet the 3 mm threshold. On the same 500 Program outputs with the original projection, the selected amounts recovered 68 of 675 matched nonmodal gathers. The original emission recovered 45, training frequency 60 and the regression with rotated training images 50. Intervals for each paired difference included zero. In the 37 nonmodal designs with complete correspondence, the image regression lost one hit in aggregate. Verification across all designs changed from 76 to 77. Joint success gained one design and lost another with the same signed contour structure, remaining at 64. Even selecting the best of the four numbers independently for each stitch with access to the reference would recover just three complete programs among the 303 nonmodal designs.

![Correspondence failures and structural interventions](gather_radius.svg)

We [examined the structures](../docs/gather-generation-results.md) of the 251 nonmodal designs with no complete correspondence in either 8B drawing. A complete match induces an isomorphism on panels participating in stitches, with loops and parallel edges retained. Neither proposal met this necessary condition on 220 designs, including seven double rejections. On 198 of the 220, the best proposal already differed in the number of incident panels or stitches. The smaller image planner produced a compatible graph for 85 of the 220. Across eight drawing schedules it reached complete correspondence on 23, but none verified.

In a reference-assisted search, a single stitch edit could recover signed cyclic sewing order on five of the 220. Replacing up to two panels with arbitrary reconnections while preserving at least half the stitches could recover 56. Requiring all surrounding edge positions to survive reduced that count to 28. Requiring the contact positions to remain occupied reduced it to five. These structural bounds motivate learning to predict new contacts on retained panels during local replacement. They leave the geometry and the choice of replacement unresolved.

### Reconnecting predicted panels

![Local panel replacement and retrospective screening](contact_swap.svg)

We [generated local replacements](../docs/contact-swap-results.md) on the 500 development images. A second image model predicted named panel slots, placements, outlines and stitch bundles. We replaced up to two Program panels and retained at least half the stitches in both the original and proposed drawings. The original instructions remained on every unchanged stitch. A lookup learned from program declarations supplied the new requests. We used the same image logits to score legal edits with contact sites on retained panels fixed or free to change. These experiments rely on a shared naming convention. Neither selection nor projection received the reference graph.

Allowing new contacts increased the number of correct incident graphs from 185 to 223, compared with 188 for fixed sites and 204 when scoring proposals with another image's logits. Of the 44 gains over the original, 37 already appeared on the second model's drawing. Seven required combining two proposals with incorrect connections. Only 15 of the 44 reached complete correspondence and three verified. Across all attempts, mean stitch F1 rose from .6105 to .6292 and complete matches increased from 126 to 141. T2 passes fell from 108 to 92. Independent verification dropped from 76 to 66, with three gains and thirteen losses. Twelve losses passed correspondence but failed T2. On 262 of 296 changed drawings at least one predicted request lay outside the original solver's 10 mm reach. In 203 cases a retained stitch already caused an exclusion.

On the same proposed drawings, preserving the emitted requests on retained stitches yielded 66 verifications and 59 joint successes, versus 63 and 55 using the declaration lookup everywhere. Cutting failures increased from 45 to 52. These estimates include unchanged inputs. After observing the failures we skipped edits preserving the incident graph. This returned 78 verifications and 67 joint successes. Simply requiring the stitch count to change reproduced every T2, verification and joint decision. All three additional verifications relative to the host had the right graph available from the second model and none involved a nonmodal gather. The retrospective comparison motivates testing geometry conditioned on the retained seam before replacing a panel. It supplies no independent evidence for adopting the filter.

### Does conditioning on actual boundary lengths prevent losses?

![Holding the panel assignment fixed during contour construction](contact_contours.svg)

We [redrew incoming panels](../docs/contact-contour-results.md) for the 500 development images without changing any replacement choice or stitch. For each interface, scale the incoming chord by the length ratio required by its generated partner and the predicted relation. Fit a closed contour by regularized least squares and carry each curve with its chord. We allowed 25 mm L1 movement per incoming vertex before the usual 10 mm projection. Keeping the initial reference correspondence for diagnostic comparison, errors over 3 mm among 982 matched interface stitches fell from 564 to 480. Among 284 internal stitches they rose from 116 to 143. Adding targets for both sides of each internal stitch reduced the internal count to 74 with 482 interface errors.

When we matched the drawings afresh, verification rose from 66 without redrawing to 68 with interface conditions and 71 with both. The last three gains came from one contour group. The unedited host verified 76. Under identical mixed projection, requesting equality, predicting from measured training lengths and predicting from program declarations gave exactly the same verification and Joint decisions for each construction schedule. For the combined construction with declarations, swapping only the final lookup from measured labels to program labels increased verification from 58 to 68 and Joint from 45 to 59. Eight of the ten verification gains came from unchanged designs. Cutting failures rose from 39 to 43. This evidence supports distinguishing the value of supervision during execution from its effect on replacement geometry. The result does not show that predicting the relations during construction improves whole-garment verification.

### Distinguishing order, precision and contact recovery

![Within-address ranking, absolute precision and structural headroom](gather_order.svg)

We [paired independent images](../docs/gather-order-results.md) with the same local directed gather address in both the prediction and the reference, requiring distinct designs and disjoint 3 mm acceptance intervals. This selection requires a correct match, kind and direction. On 34 pairs a per-address log regression on frozen visual features ordered 25 correctly. Rotating training images within each address yielded 14. Yet the log model hit the accepted interval on only three of the 68 individual requests. Permitting a reference selector to choose among eight estimates at each stitch, including the length ratio from the generated curves, recovered only three complete programs among 303 designs with nonmodal gathers. This was unchanged from the four earlier policies.

The original Program output recovered 675 of 2,463 nonmodal reference pairs. On 808 more, both endpoints were present but stitched elsewhere under the independent assignment. For each design, let an evaluator choose between the two autonomous 8B proposals. On the 303 inputs this gives 52 complete correspondences. Letting the evaluator also change partners yields 67. Allowing any contact sites on existing curves gives 81 at fixed stitch count and 126 at unrestricted count. These are reference-assisted structural ceilings with fixed geometric correspondence. They ignore flips, sewing dimensions and cutting failures.

Among the fifteen additional inputs with all required positions occupied, thirteen achieved full correspondence including all stitch flips simply by matching like-named panels and then using the original edge assignment. Literal edge indices recovered only three. In each of the twenty recovered drawings from either model, the panel assignments differed by disjoint exchanges of two panels. Only one was a numerical tie in total shape cost. Across the 52 inputs with an original complete match, using names instead retained 51. We keep the independent shape metric and interpret the fifteen as an upper bound subject to assignment ambiguity. Among the 42 novel panel graphs only one could recover all required stitches on either drawing with arbitrary contacts and stitch count under the original geometric assignment.


### Separating panel degree from boundary subdivision

![Graph recovery from image proposals and under separate reference interventions](crossing_factors.svg)

We [tested a conditional product of endpoint distributions](../docs/factor-crossings-results.md) at the interface between upper and lower garment parts. We preserved the number, direction, flip and pairing permutation of each group of stitches while allowing new combinations of endpoints. The frozen image model could choose among 373 additional local options. The three decoders retained the same 328 correct panel graphs on 500 images, including six of 42 unseen graphs. A reference selector found 13 of the 42 among four proposals in every condition. The earlier two-part exchange inventory understated the flexibility of the original decoder, which can compose local decisions from many donors.

We then supplied the true set of named panels and reoptimized the remaining decisions. This recovered 13 of the 42 unseen graphs. Also supplying the number of occupied edges on each panel recovered 41 graphs but only 11 exact signed contours. Revealing both the total and occupied edge counts gave 40 graphs and 24 exact contours. Revealing each occupied position raised exact recovery to 27. These interventions use target information. Even given the correct panel set, the local image scores put the correct occupied count first at every panel on only four of the 42 designs. Incidence recovery and the placement of seam endpoints remain distinct problems.


### Does predicting degree first help without the reference?

We replaced the flat panel classifier with a [conditional distribution over complete masks](../docs/panel-hierarchy-results.md). The model predicts presence, sewn degree, total edge count and occupied positions, with a shared exact-cover solver selecting full masks and partners. A second fit reversed the count order. A third randomized the assignment of masks to leaves within each slot. We kept the same image features, parameter dimensions, training orders and paired exchanges. All four predictors produced 500 valid discrete plans.

Degree-first recovered nine of 42 unseen panel graphs, compared with six for Flat, two for size-first and seven for the randomized tree. On all 500 designs it gained 17 and lost 25 graph matches relative to Flat, a change of −1.6 percentage points with a 95% paired contour-cluster interval from −4.18 to +0.83. Swapping panel and link scores between Degree and Flat showed that two of the three new matches on unseen graphs required both replacements. The same interaction accounted for 13 losses across the full set. We found no reliable improvement in image-only incidence prediction. This result limits what can be inferred from the large gain under supplied panel degrees.

![Incidence changes under conditional panel prediction and score exchange](panel_hierarchy.svg)


## When the instruction protects an already passing drawing

![Joint threshold sensitivity for generated Program instructions](paired_fidelity.svg)

On the [same 500 images](../docs/paired-fidelity-results.md), 25 of the 37 T2 gains over raw Geometry retained or improved both mean panel IoU and stitch F1. Eighteen also verified. The 37 gains contributed +0.0092 to the mean F1 difference, whereas the 383 shared failures contributed −0.0284. Over all common minima for IoU and F1, Emitted led raw Geometry in passing count across 94.5% of the threshold square. Against Geometry with the training lookup it led across only 17.6% and trailed across 70.8%. Uniform area is a sensitivity measure. It gives no estimate of users' preferences.

On identical Program drawings, Emitted gained 22 T2 passes and lost ten against equalization. In 16 gains the raw pattern already passed and Emitted left every vertex unchanged. In six it actively repaired a failed drawing. Four active repairs and 15 unchanged drawings verified. The distinction matters when judging shape. Among the 22 gains, 15 lost raster IoU relative to equalization. Fourteen losses persisted under polygon integration with frozen panel assignments, with mean IoU change −0.00272 in that subset. Ten occurred on drawings where Emitted made zero movement. The equal-length projection increased their shape overlap but broke the seam check. A smaller displacement bound cannot improve an unchanged result.


## Which instructions need to be executed?

![Effect of omitting or executing non-equality constraints](exempt_seams.svg)

On each Program drawing we [removed all predicted non-equalities](../docs/exempt-seams-results.md) from the solver while retaining every seam in the independent check. This preserved all 16 stationary T2 gains over equalization. Full execution raised verification from 71 to 76 of 500 images. It gained five designs and lost none (+1.0 percentage point, paired percentile interval +0.2 to +2.0). With five discordant pairs, a two-sided exact test gives 0.0625. Only two gains recovered all reference instructions. Four verification gains were obtained by adding ease alone and one by adding gathers alone. Full execution reduced mean panel IoU by 0.00170 relative to the equality mask.

### Conditional execution of gathers

![New seam failures by initial correspondence and selection policy](selective_gathers.svg)

Executing gathers in addition to equalities and ease increased newly failing matched seams from 17 to 140. We [tested a design-level rule](../docs/selective-gathers-results.md) that executes gathers only when their addresses and donors agree with the training lookup. It retained all 76 verified designs and reduced newly failing seams to 26. Further requiring that the full solution satisfy every emitted request within 3 mm reduced the count to 20. Most of this reduction came from drawings with incomplete initial correspondence, which cannot verify. Skipping all gathers verified 75 designs.

The combined rule passed T2 on 111 images against 109 for Geometry with the training lookup. The paired difference was +0.4 percentage points (−2.0 to +2.8). Both verified 76 designs, with 15 unique to each. Mean panel IoU and stitch F1 remained lower on Program. These development results show how selective execution can limit damage. They leave the central comparison between joint generation and lookup unresolved.


## When the stitch graph is incomplete

![Obstacles to repairing an incomplete graph](stitch_reach.svg)

Among 342 accepted but incompletely matched Program drawings, only 111 had distinct matches for all reference seam endpoints. We [supplied reference connections and declarations](../docs/paired-stitch-reach-results.md) on this fixed geometric map. With each vertex free to move 10 mm in L1, fixed Bézier controls and pinned arc endpoints, a single-seam length bound excluded 100 of the 111. Eleven admitted a common coordinate solution and ten passed independent verification after rematching. Geometry had seven such recoveries among 333 incompletely matched drawings. These are privileged diagnostic successes. None of the 23 Program or 19 Geometry cases that needed only a different pairing of the same occupied endpoints passed the length bounds.

### A change in the stitches can raise T2 without a new verified design

![Filtering absent addresses in both generated streams](supported_links.svg)

We [filtered links using training support](../docs/stitch-source-results.md), keeping original panels and retained requests. An emitted stitch was retained when its two named addresses and flip occurred together on a training pattern. This control assumes consistent panel names. The policy was selected on development results and then applied symmetrically to both generators.

Program Emitted gained seven T2 passes, from 108 to 115 of 500. All seven remained incomplete. Four passed when we deleted links while holding the original solved coordinates fixed. Every previous failure in those four came from the equality fallback on deleted unmatched joins. The other three required both deletion and a new solution. Verification increased from 76 to 78. Both newly verified designs already passed T2 before filtering, and both recovered and satisfied the full reference program after filtering. Initial matched joins fell by 15 while mean stitch F1 increased by .0113 after rematching.

Filtered Geometry with the procedure lookup verified 77 designs. Program gained 15 and lost 14 against it (+0.2 percentage points, paired 95% interval −2.0 to +2.2). Neither method achieved complete matching on any of the 111 unseen target contours. The different sets of gains motivate reporting verification and coverage alongside the registered T2 endpoint.


### Cut lengths before partner selection

![Selecting a graph and distinguishing two partners](edge_budgets.svg)

We [predicted lengths on proposed panel boundaries](../docs/length-before-links-results.md) before constructing their outlines. On 19,260 occupied edges whose named masks agreed with the target, an image readout reduced mean absolute error from 59.5 mm with a training geometric mean to 47.1 mm. Across all 500 designs, rescoring four proposals by directed compatibility recovered seven correct multigraphs and lost seven. Both the original and revised choices matched 316 targets. The proposals contained a match on 375 designs.

On those 375 designs the lowest-cost correct and incorrect graphs differed in panel or stitch count in 371 cases. Only ten comparisons changed a link between two panels that both retained their occupancy masks. A test on fixed edges therefore addresses a small part of this selection problem.

In a separate diagnostic we supplied two possible pairings between the same four edges. We scored each design by the fraction favoring the reference minus the fraction favoring the swap. For trials involving an ease or gather request on 123 designs, predicting the request from one endpoint gave 0.672 with program labels, 0.696 with measured labels and 0.588 under equality. Across all 413 eligible designs these scores were 0.499, 0.508 and 0.499. This controlled result supports distinguishing unequal joins from plain seams under fixed alternatives. It gives no evidence of a benefit specific to program supervision for choosing the stitch graph.


### Joint agreement of panel and stitch roles

![Selection under local role agreement](boundary_roles.svg)

In the [role experiment](../docs/boundary-role-results.md), we refined each occupied edge on a panel into five alternatives. A plain edge must meet another plain edge. The donor of an ease or gather must meet a receiver of the same type. A selected bundle specifies a role at each of its endpoints, with the order of the operands independent of sewing flip. For each nonplain role we equate usage by panels and by bundles at each potential edge. Ordinary coverage then enforces agreement for plain edges. We retain the original geometry and connection options and learn joint role vectors locally. Amounts come from conditional training medians.

All three new predictors had 3.10 million parameters. Enforcing the role equations removed endpoint conflicts on 208 of 500 development images with program supervision. Only four of 56 structural changes were necessary for feasibility. Graph agreement moved from 299 to 300, below the 319 of a capacity-matched structural predictor trained without role targets. Thus the losses relative to the latter already appeared with the extra labels before enforcing role agreement.

We next fixed all 500 structures from the predictor trained without role targets and inferred compatible roles on those same structures. Program labels recovered the full set of named requests on 72 images, compared with 49 using labels inferred from training lengths (24 gains and one loss). The most frequent training request vector and a shift of the role features each recovered 65. Assignment failures remained in the denominator. Neither learned reader recovered any complete named program on the 42 novel graphs. This diagnostic uses target addresses for scoring and does not check geometric correspondence.


### Execution on common generated outlines

![Execution of alternative programs on common generated outlines](role_execution.svg)

We [executed the delayed predictions](../docs/role-drawing-results.md) on continuous drawings from the same image-generated structures. Each of the 500 designs had one common initial geometry, and every solver used the same 10 mm vertex displacement limit. We matched the initial drawing to the target by geometry and reassessed correspondence after projection. Joint success requires independent verification, recovery of every reference request and satisfaction of the emitted program. Rejected assignments remain in the denominator.

Program achieved 79 joint successes against 49 for Measured, with 30 gains and no losses (+6.0 percentage points, 95% paired interval +4.0 to +8.2 by design and +3.02 to +9.55 by contour group). Independent verification improved from 69 to 84. The training mode on program labels already achieved 75 joint successes. The four additional successes of Program over Mode correspond to +0.8 points with a grouped interval of 0 to +1.78. Separate verified 87 designs and achieved 51 joint successes. These different rankings show the sensitivity of the result to the requirement that an emitted program recover the intended operation.

Compared with Separate, mean IoU fell by .006345 when the five Program rejections were scored as zero. The post hoc difference on 495 common outputs was +.000023. Of 24 named advantages over Measured, only 12 became joint gains. Another 18 gains occurred where neither reader passed by name. Initial geometric correspondence was complete on 181 designs and on none of the 42 training-novel multigraphs. The experiment supports a difference between supervision sources on these generated drawings. The broader claim about design freedom remains open.

### Can complete graph supervision improve transfer?

A [first-obstruction audit](../docs/port-exchange-results.md) on the common drawings found 21 panel-count errors among the 42 unfamiliar graphs. A further 14 missed the stitch count, three missed the degree sequence and four needed a costlier panel assignment to match all stitches. Across 181 multigraph errors, the training menu could express 176 named targets. In only 36 cases could a single coupled exchange restore the multigraph while retaining some other difference and using only available options. This diagnostic uses reference access.

![Effect of changing the graph training objective](graph_normalization.svg)

We therefore compared [two auxiliary losses](../docs/graph-normalization-results.md) on the original Joint architecture. Both pool fine logits by panel presence and link multiplicity. Local normalizes per group. Cache normalizes over 2,357 complete named training graphs. Decoding still allows new combinations. The two losses recovered 319 and 322 graphs respectively against 316 for Joint. Cache gained 18 exact signed contours over Joint, of which 17 net gains were on familiar contours. In a post hoc partition, its graph hits fell from 31 to 22 on the 69 designs combining a familiar graph with a new signed contour. The 42 designs with new graphs changed from six hits to seven. Neither auxiliary loss met the screening threshold. These are discrete structure outcomes on development images, before drawing or executing any instructions.

### What changes when text is withheld?

![Paired description effects on graph recovery](description_effects.svg)

A [fixed-weight intervention](../docs/description-effects-results.md) removed the optional description from the same image and text predictor. The 337 described inputs gained 42 multigraph matches and lost 17 when descriptions were restored. This is +7.42 percentage points with a grouped interval of +3.14 to +12.07. The other 163 inputs were unchanged. Among 43 described cases with familiar graphs but unseen signed contours, the difference narrowed to five gains and four losses. A rotated description measures disruption from a conflicting input, which can be much larger than the gain from a correct one.

We also combined the two fitted models by averaging the image and caption predictor scores. When restricted to options in the two predicted plans, port constraints split the changes into components whose decisions must agree. Each component can take the higher scoring parent subject to global action limits. This recovered 336 graphs, as did optimizing over all training options at the same scores. The larger menu gained four graphs and lost four. Three gains were impossible with the restricted options under any scoring rule, as verified by exhaustive exchange on those inputs. Both decoders recovered only four of the 42 unseen graphs, compared with six for the original image predictor. We found no net graph advantage from the additional options. All three interventions are development diagnostics on structure before geometry or relation execution.


### What do correct regional counts determine?

![Prediction and reference interventions on development cases](design_cues.svg)

We [counted panels and three types of stitches in each of eight regions](../docs/design-cues-results.md). Among 18 described designs with previously unseen graphs missed by all five predictions, 57 correct regional values occurred in none of the five outputs. A linear predictor of these counts from image and description features could nominate one change per design. It made two correct nominations, 12 incorrect ones and four abstentions. Neither correct change on its own led the image optimizer to the target graph.

We next constrained the same optimizer using reference answers. On the 42 images with graphs absent from training, the image predictor recovered six graphs. Supplying all eight regional panel counts raised this to ten. Providing the 24 stitch counts instead gave 32. Using all 32 counts gave 34 correct graphs but only nine exact signed contours. The two types of information differ in dimension. These results describe privileged interventions before drawing and executing seam instructions. They do not measure a gain in blind generation.

Across all 500 images, 20 graphs remained incorrect even with every reference count supplied. In 18 of these cases the model could assemble the named reference plan and assigned a strictly better score to the incorrect plan. Accurate regional totals can coexist with incorrect partners. They also say little about which panel should supply excess length or how much to add.


### When does correct instruction recovery suffice?

![Independent reference feasibility and instruction agreement on common drawings](role_capacity.svg)

We [crossed the recovered instructions with a geometric feasibility test](../docs/role-capacity-results.md) on the 181 drawings that matched every target stitch before projection. We minimized the largest vertex displacement under all transferred reference declarations. The linear program holds sewn chord directions and curve shape ratios fixed. Free straight edges can turn. We reconstructed each solution to check the actual length residuals. This analysis uses target declarations only after freezing the predicted drawings.

Seventy-five of the 181 drawings required more than 10 mm, including 16 of the 98 with every instruction correct. Of the 106 remaining drawings, 24 missed at least one instruction. All 82 remaining cases admitted a common solution to both sets of instructions. The original projection met the predicted requests on all 82. Two failed cutting and one lost correspondence on three stitches, leaving 79 joint successes. At these addresses the fixed projection family has little room to improve without changing either the drawing or the instructions.

Of the 79 joint successes, 50 had the exact signed cyclic contour and 29 had a matching panel multigraph with different contour structure. In the second group, 28 retained sewn boundary order and flips. The gains over the measured-label control split evenly across these two groups, 15 in each. The gains over the training mode were two in each. No design with a training-unseen panel multigraph reached the complete correspondence required for this analysis.


### What survives a larger movement budget?

With a 30 mm L1 limit from the same raw drawing, Direct Program increased joint successes from 79 to 89 and verifications from 84 to 100 out of 500. It lost .002113 in mean IoU. A [staged construction](../docs/role-capacity-results.md#the-paired-comparison) with the same total limit reserved 10 mm for a final projection. It recovered exactly the same designs on both endpoints. The comparison provides no evidence for splitting the movement. At 30 mm, the training mode also verified 100 drawings, with six paired gains and six losses relative to Program. It recovered 83 joint successes. The learned reader's advantage on joint success did not carry over to independent verification against this lookup.

The ten additional joint successes offer a test of what is lost when the curves leave the solver. Only three retained every independent and predicted requirement on both DXF sewing lines and 25 mm rest meshes. All newly violated reference requirements were equalities near the tolerance boundary on the original curves. In a [conditional follow-up](../docs/role-capacity-results.md#protecting-equality-seams-across-representations) with at most 1 mm additional correction within the same 30 mm total, a fixed margin retained seven designs and an estimate of each format's length change retained eight. F1 decreased under the latter on the 16 selected inputs. In the [paired example](../docs/role-capacity-results.md#one-digital-assembly-including-the-target), even the reference fell away from the body. The digital assembly did not establish improved three-dimensional fit.


### Why a small stitch gap cannot certify assembly

[GarmentCodeData](https://arxiv.org/html/2405.17609v1) constructs a connected box mesh by merging corresponding seam vertices before simulation and retaining the rest lengths from the panels. Its [simulator](https://github.com/maria-korosteleva/GarmentCode/blob/main/pygarment/meshgen/garment.py#L243-L270) also provides a waist attachment, enabled for 400 frames in the [mid-bending configuration](https://github.com/maria-korosteleva/GarmentCode/blob/main/assets/Sim_props/mid_bending.yaml#L37-L52). Our XPBD diagnostic uses separated panels and distance constraints. We vary the support duration and delay the projection of multi-panel junctions to isolate their numerical effects. These settings do not reproduce the dataset simulation.

We repeated the [same skirt](../docs/skirt-closure-results.md) on a capsule and the default mesh avatar. The reference and all three generated variants fell on both bodies without support and after release at the end of the gravity ramp. Continuous support kept all eight waists in place. Every peak seam gap then occurred at one of two junctions between the waistband and skirt. After projecting the vertex copies at each junction to their centre of mass after contact, the largest final gap over the entire garment fell from 5.80–10.77 mm to 0.03–0.89 mm. All eight runs still contained nonadjacent intersecting triangles, and the number meeting the static criterion fell from five to three. The eight conditions share one design. These observations illustrate how a numerical sewing operation can obscure an assembly failure.

![Peak seam gaps and cloth intersections before and after delayed closure](skirt_support.svg)


### Retaining requests through conversion

We tested [conversion margins](../docs/cumulative-margin-results.md) on the same 500 generated drawings. On the 484 outside the previous selected pilot, 79 Program outputs passed the joint analytic check. Only 47 also passed on both the exported DXF sewing lines and triangulated rest boundaries. A fixed 2.90 mm target retained 74. Estimating the length change of each edge for each format retained 80. Both corrections were limited to 1 mm additional vertex movement and a cumulative 30 mm bound from the initial drawing including curve support. We selected the changes from the generated instructions alone. We then reassessed the drawings against independent declarations and measured the converted edges.

Scaled gained 33 retained joint passes without loss (+6.82 percentage points, 95% paired interval +3.35 to +11.20 over 317 contour groups). Thirty-two gains recovered conversion failures, and one recovered three lost matches during geometric reassessment. No T2 outcome changed. Mean IoU moved from .728242 to .728237 and stitch F1 from .754700 to .755078. These development inputs had informed earlier studies.

![Conversion outcomes and shared reader controls](cumulative_margin.svg)

The same intervention improved the training-mode control from 46 to 76 retained joint passes. The learned reader's four additional successes over corrected Mode have a grouped lower bound of zero. Under independent verification after conversion, it retained 91 against Mode's 92. Neither reached a single independent success on the 42 training-unseen graphs. This evidence supports the utility of accounting for conversion while solving, with the separate problem of recovering the required stitch addresses still open.


### Disentangling correspondence and declared lengths

We [supplied the exact signed sewing plan](../docs/witness-dimensions-results.md) on the 42 training-unseen graphs and 42 imperfectly size-matched familiar controls. The planner normally has to infer these decisions. Under this intervention the geometry decoder still chose coordinates and curves. Five novel designs matched every reference stitch after independent reassignment. Supplying the true declarations before closure reduced violations at the given addresses from 557 to 102 of 2,194 seams, yet only four designs now matched completely. Providing each true panel perimeter while retaining its predicted normalized shape produced seven complete matches. The reverse substitution gave six. Thirty cases failed on the original and both single substitutions. Independent rescaling raised the number of violated seams to 1,384.

We examined the 37 incomplete original matches by minimizing the number of whole reference outlines substituted into the generated drawing. We used the dual of the panel assignment problem and required correct incident sewn-edge indices within the intended panel pairs. Thirteen designs recovered their matches under a minimum solution replacing at most two panels. Allowing the computed minimum for each design recovered 22. Choosing the same number by largest predicted seam excess recovered none. The substitutions require target data. They identify a limitation of local correction based on seam error alone.

An [independent rematch](../docs/witness-dimensions-results.md#why-an-optimal-intended-assignment-may-still-lose) of those minimum substitutions found that all 15 remaining failures exchanged targets with indistinguishable centered outlines. Requiring a small preference over geometrically distinct alternatives during substitution left 12 failures of the same kind. This ambiguity appears after incorporating target geometry. On 36 of the initial 37 misses, the intended panel mapping itself had strictly higher cost than the best geometric assignment.

![Exact plan diagnostics and reference residuals](witness_dimensions.svg)

### Checking the source of the reference requirements

The [reference audit](../docs/harvest-roundtrip-results.md) reconstructed all 500 frozen geometry and constraint strings from harvested records. Of 14,266 joins, 664 failed the 3 mm test before serialization and 652 after decoding. The two sets share 642 failures. Ratio rounding alone changed no pass decisions. Of the 118 harvest errors above 30 mm, every one carried a flag for uncertain intent or an unexplained program mismatch. An exact copy of a reference thus need not satisfy every declared requirement. We retain the original labels and report fidelity and directed agreement separately.

Among the 484 designs outside the selected pilot, 403 had neither of these two flags. On this subset conversion-aware correction gained 32 retained joint successes and lost none relative to Direct. The corrected Program and training Mode readers achieved 78 and 75 retained joint successes, respectively, while retaining 89 and 91 independent successes. On the 250 inputs whose decoded references satisfied both cutting and directed requirements, conversion correction gained 21 retained joint successes without loss. These overlapping strata use reference information only for analysis. They differ in difficulty and were defined after examining the aggregate results.

### When a better seam count reflects assignment

Even when the stitch addresses and predicted instructions are fixed, the independent evaluator can transfer different reference requirements to different drawings. To measure this dependence we [crossed each pair of final geometries with both of their initial reference assignments](../docs/fixed-stitch-cross-results.md). We counted independently matched stitches meeting the 3 mm tolerance. The two changes, replacing geometry and replacing correspondence, were averaged over both orders. Only the uncrossed outputs enter model selection.

On 500 development designs Graph had 8,936 passing matched stitches and Shape 8,879. Of the difference of 57, geometry contributed one and correspondence 56. The paired 95% bootstrap intervals per design were [−.007, .011] and [−.061, .289], respectively. The three newly verified designs all gained complete correspondence. Three others lost verification, two after losing complete correspondence and one with an unchanged complete match and a new cutting failure. Graph and Shape each verified 117 designs. The results leave little evidence that incidence supervision by itself improves length execution on the same stitches.

Two related distinctions in CAD are useful here. [ConCAD](https://arxiv.org/html/2609.34494v1) separates supervision on program structure from geometry after execution. [CADEngBench](https://arxiv.org/html/2608.09296v1) asks whether a named edit controls the intended feature and whether the mating entities are correct. In sewing patterns we need to retain which design requirement is being checked even when a changed outline makes another reference panel the closest match.
