# Learning executable seam relations for free-form sewing patterns

*Development manuscript · 23 December 2026 · The reserved paired evaluation has no reported result.*

## Abstract

A pair of sewing edges tells a simulator what to connect. It leaves open whether their lengths should agree, differ within a bound or follow a gathering ratio. We attach a directed length relation to each stitch generated from an image. Construction programs provide training labels. A local solver adjusts shared vertices, and an independent evaluator checks the result against the target garment. We separate the effect of executing an instruction on a fixed drawing from the effect of learning to generate the drawing and instructions together. On 500 development images, the predicted instructions verified 76 patterns compared with 59 under equal-length projection on identical drawings. One contour structure accounted for 11 of the 17 net gains. Resampling whole structures gave a 95% interval that included zero. A training lookup verified 73 on those drawings and 76 on independently generated geometry. Compared with uncorrected geometry, joint generation and projection improved the T2 pass rate by 5.6 percentage points while mean stitch F1 fell by 0.0238. Neither generator recovered a complete correspondence on any of 111 unfamiliar oriented contours. Executing relations can help an existing drawing. Generating them has yet to outperform retrieval while preserving the intended design.

## 1. The ambiguity of a stitch

Suppose a designer specifies a 180 mm cuff and a sleeve edge. Reusing the same stitch pair, one design calls for a 180 mm edge and another for a 225 mm edge gathered at 1.25 to 1. Applying a length-matching repair to the second design would remove intended fullness. Inferring a ratio by dividing the two observed lengths would also accept a sleeve drawn incorrectly. To decide which change is warranted we need information about the join that is independent of the present coordinates.

A procedural generator can propagate such decisions across components. A model that draws free contours can choose different boundaries and connections. The research question is whether an image-conditioned generator can combine that freedom with explicit construction requirements, including for configurations absent from its training set. We study the part of constrained sketch generation where the references are pairs of sewn edges. We test three separable claims.

1. Executing the predicted relations improves independent verification relative to a universal equality rule on identical panels.
2. Emitting the relations during generation improves over retrieving them from the training set, conditional on the same image and movement budget.
3. A better seam score represents more usable garments, retaining the intended outline, connectivity and range of designs.

The second and third claims place stronger demands on the method. A system can satisfy its own declarations by changing their meaning. A system that omits difficult seams can also make a partial evaluation easier to pass.

![The same sleeve and cuff pair supports three different construction requirements](one_stitch.svg)

*Figure 1. With the cuff held fixed, a proposed sleeve edge of 188 mm falls within the 5% ease allowance. It needs shortening for equality and lengthening for a gather at 1.25. This example shows the exact constraints before applying any tolerance or movement budget.*

## 2. Relation to prior work

**Predicting structure before parameters.** [GarmentWeaver](https://arxiv.org/html/2608.30550v1) selects relevant branches of a garment specification and fills their parameters before conversion to GarmentCode. Our [pair experiment](../docs/typed-pair-results.md) separates the number of joins between generated panels from the operations on those joins. For example, a pair joined twice could require one equality and one gather. The decoder must still decide which particular edges carry each request.

**Fabrication from images.** [Suzuki et al.](https://arxiv.org/html/2612.24894v1#S6) report manual adjustments to adjoining edges after aligning panel heights. Equal heights permit unequal arc lengths. We check the sewing lines directly and score subdivision separately, since smooth curves admit several segmentations.

**Procedural and free-form patterns.** [GarmentCode](https://doi.org/10.1145/3618351) coordinates panel dimensions across reusable components. [GarmentCodeData](https://arxiv.org/abs/2405.17609) provides procedural training examples. [AIpparel](https://arxiv.org/abs/2412.03937) generates patterns from images and text. [PatternGSL](https://arxiv.org/html/2606.24564v1) addresses stitched edges by panel and edge indices. We add the operation, the side supplying extra length and the numerical parameter.

[DressAgent](https://arxiv.org/html/2610.15582v1) extends GarmentCode with additional panel constructors and layer relationships. Its feedback loop revises design parameters after simulation. A single parameter change can therefore coordinate many panel decisions. [Garment Particles](https://arxiv.org/html/2605.26391v1) generates corresponding 2D and 3D points and recovers a vector pattern. Its [decoder](https://github.com/garment-particles/GarmentParticles/blob/main/src/datasets/garment_edge_dataset.py#L529-L537) pairs edges using predicted stitch tags. We study how to attach a separately testable length requirement to each proposed pair.

[SewFusion](https://arxiv.org/html/2609.23548v1) conditions continuous panel geometry on discrete topology and exposes its geometry predictor to model-generated topology during training. [Cao et al.](https://arxiv.org/html/2601.17740v1#S3.SS3) recover stitching from the geometry and spatial arrangement of generated edges. They subdivide edges to turn many-to-many matches into individual pairs for simulation. [AutoSew](https://arxiv.org/abs/2602.22052) and work on [seam correspondence](https://arxiv.org/abs/2607.21213) predict connections among supplied panels. Our generator draws the panels and chooses both operands. Each operation refers to one edge on either side. Subdividing a gathered edge would also require a decision about how the excess length is distributed across its new pairs.

**What a seam specifies.** [Son and Nam](https://www.iacst.org/iacst/Conferences/icct2026/program_paper_view.php?submitno=1721) label boundary intervals by function, including partial and one-to-many joins. Identifying a sleeve cap and its armhole still leaves their admissible length difference open. We call the operation and donor of a single edge pair its *role*.

[EASE](https://arxiv.org/abs/2606.29419) controls body-relative allowance through directional scale fields. Bartol et al. disable seam length compatibility for gathers. We ask what enforcing a directed ratio adds once a solver knows which edges to exempt from equality.

[EasyFashion](https://arxiv.org/html/2609.18483v1) maps predicted garment attributes into a predefined specification for parametric drafting. [Refashion Studio](https://arxiv.org/html/2510.11941v1) lets a user gather an edge by doubling its length and propagates the edit to adjacent seams. We ask whether an image-conditioned model can identify the two edges on its own generated outlines, select the operation and donor, and estimate how much extra length to allow.

**Executable constraints.** The role of a graph also depends on where it enters the pipeline. [GenPattern](https://doi.org/10.1016/j.jmsy.2025.11.005) uses graph convolutions to encode geometric and semantic dependencies during sequence generation. Our output graph exposes each sewing operation for execution and checking after decoding. [InverseDraping](https://arxiv.org/abs/2604.02764) infers a structured intermediate mesh from a draped 3D garment before recovering parametric patterns. Our image-conditioned experiments have no measured surface at inference.

In CAD, [ConCAD](https://arxiv.org/html/2609.34494v1) evaluates structure and executed geometry separately. Sewing poses a further evaluation problem. Changing the apparent shape of a panel can change which target requirement a geometric evaluator assigns to its seam.

[Casey et al.](https://autodeskailab.github.io/aligning-constraint-generation/) use solver feedback to train CAD constraint generators while penalizing distortion and solver failures. Garment seams pose a different objective. A flat join can satisfy equality perfectly even when the design calls for gathering. Our evaluator checks the intended operation separately from the residual of the predicted one. [SemDraft](https://arxiv.org/abs/2610.21579) recovers sequences of patternmaking edits from two supplied patterns and verifies them by recompilation and replay. Here the image-conditioned generator must supply the boundaries and identify which pairs carry each relation.

## 3. A stitch-indexed program

### 3.1 Representation and supervision

Let a drawing contain closed panel boundaries and an ordered list of stitches $s_i=(u_i,v_i,f_i)$. Each operand names a panel and a local boundary edge. The orientation flag $f_i$ specifies sewing order. In the same order the model emits a list of equalities or triples giving a relation type, a side bit and a numerical parameter. The side bit selects the edge carrying excess material, independently of the orientation flag. The [compiler](../sewable/gen/stitch_program.py) resolves references without measuring the drawing. The list encoding cannot introduce a second, conflicting set of edge addresses. An incorrect original pair, however, propagates directly to the constraint.

With the excess side ordered first, denote the curve lengths in mm by $a,b$. We define the directed residuals

$$
d_{\rm equal}=|a-b|,\qquad
d_{\rm ease}=\max\{0,a/(1+e)-b,b-a\},\qquad
d_{\rm gather}=|a/r-b|.
$$

Ease permits $b\leq a\leq(1+e)b$. Gathering prescribes $a=rb$. A stitch passes the directed test when its residual is at most 3 mm. This tolerance is in receiver-length units. The bound on ease between two sewn edges is distinct from garment clearance around a body.

The source [GarmentCode interface](https://github.com/maria-korosteleva/GarmentCode/blob/d449629979028123a5c4dc9e732a2ec19b7fce31/pygarment/garmentcode/interface.py#L12-L105) already associates ruffle coefficients with sections of a boundary. Our task is to predict an executable relation on a pair of edges that the image model itself has drawn and connected. We [extract supervision](../sewable/harvest/hooks.py) by linking each stitch to its construction declaration and restoring operand order. We omit measured arc lengths from the targets. Converting a nonunit coefficient ratio below 1.10 to a local ease allowance is a [modeling choice](../docs/ease-semantics-results.md). The source uses projected interface lengths. A bound on one stitch may lose information about the requested amount.

### 3.2 Projection

Our [solver](../scripts/solve_local_seam_graph.py) activates vertices incident to violations and freezes circular-arc endpoints to avoid a branch change. We linearize the two signed inequalities of every operation, including those already satisfied. Let $h_{ik}$ denote a signed residual branch, $\Delta$ the stacked displacements, and $z_i$ a nonnegative slack. The local step solves

$$
\begin{aligned}
\min_{\Delta,z}\quad &\sum_i z_i+0.02\sum_v\|\Delta_v\|_1\\
\text{subject to}\quad &h_{ik}+\nabla h_{ik}^{\mathsf T}\Delta\leq 2.99+z_i\quad\forall i,k,\\
&z_i\geq0\quad\forall i,\\
&\|\Delta_v\|_1\leq 10\ {\rm mm}\quad\forall v .
\end{aligned}
$$

We represent each signed displacement as a difference of nonnegative variables. Sharing a vertex couples all incident edges in the same system. We remeasure nonlinear curve lengths at step scales $1,1/2,1/4,1/8$. We take the first step that reduces summed excess over 2.99 mm, preserves all previously passing supplied requirements at 3 mm and passes the degeneracy check. Otherwise we keep the input. This protects the supplied program. A wrong instruction can still damage an independently correct seam.

### 3.3 Generators and controls

Two adapters use the [same Qwen3-VL-8B-Instruct revision](../configs/stitch_8b_sha256.json) and 10,000 paired training designs. Geometry ends after generating stitches. Program appends the operation sequence. The planned global batch is 64 over 314 steps. The preflight token counts are 17.55 million and 18.85 million respectively, so the schedules match while token budgets differ. Each arm receives one image and the same prompt, then draws its own panels and pairs by grammar-constrained greedy decoding with an 8,192-token cap. No target declarations enter decoding.

On each drawing we evaluate the raw result, equality projection, and two predictors with the same [training lookup](../scripts/fit_stitch_address_table.py). The lookup backs off from named edges and panel sizes to named edges, then to local sewn/free sequences and finally equality. It votes for the operation and side and takes the median log parameter within the selected class. **Length** estimates labels from training curves. **Procedure** uses the construction labels. Both train on 301,662 stitches. **Emitted** executes Program's own output. The projection budget is identical. Replacing a prediction with a reference declaration is reserved for diagnosis.

**Removing panel names.** Our [rooted graph control](../docs/rooted-reader-results.md) reads only cyclic boundary order, stitch partners and sewing flips. It starts once from each end of a stitch. On entering a new panel, it numbers that panel by discovery order and takes the entering edge as the start of a cycle. The smaller of the two traversal codes defines a consistent order for training votes and donor prediction. If the codes coincide, exchanging the endpoints preserves the entire observed structure. A deterministic rule invariant to relabeling cannot select just one donor in that case. We use equality as a fallback and report those cases separately.

## 4. Evaluation

We use 500 development images that informed design decisions. A reference program is transferred to the initial drawing by geometric correspondence. Each matched stitch is checked against its reference, including when the model declares a different operation. Generated stitches without a match receive an equality fallback in T2. We retain rejections, missing matches and solver failures in the denominator.

* **T2** requires a match, coverage of all generated stitches by the checker and a passing structural and seam assessment under the fixed warning rules. It permits omitted reference stitches.
* **Strict** additionally requires a complete initial one-to-one correspondence. **Verified** further requires the directed test, passing cutting checks and stable directed rematching after projection.
* **Joint** requires verification, correct recovery of every target operation and compliance with the predicted program. For numerical recovery we reapply a predicted parameter to the reference receiver and require the [resulting error](../scripts/score_rule_recovery.py) to be at most 3 mm. An operation on the wrong side fails even if the observed lengths happen to agree.

We report mean panel intersection over union (IoU) and stitch F1 over all inputs, with zeros for rejected outputs. Unless otherwise specified, we compute 95% percentile intervals from 10,000 paired resamples of designs, seed 1212. The comparisons are exploratory and unadjusted for multiple testing.

The 3 mm tolerance in the projection and the [T2 checker](../sewable/check/t2_seams.py) serve different purposes. For example, the [ease check](../docs/paired-validation.md) first uses a 1 mm allowance and then applies a ratio and deficit test for warnings. Meeting the projection tolerance alone does not guarantee a T2 pass. Stitch F1 ignores the sewing flip, which the ordered graph test preserves.

## 5. Results

### 5.1 Executing a declaration and predicting it are different questions

| Drawing | Policy | T2 | Strict | Verified | Joint | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Geometry | Raw | 80 | 64 | 59 | — | .682150 | .634299 |
| Geometry | Equal | 102 | 68 | 65 | 34 | .678495 | .626414 |
| Geometry | Length | 91 | 70 | 66 | 47 | .680376 | .627507 |
| Geometry | Procedure | 109 | 81 | 76 | 63 | .680168 | .626655 |
| Program | Raw | 83 | 61 | 58 | — | .673921 | .617298 |
| Program | Equal | 96 | 61 | 59 | 32 | .670257 | .612879 |
| Program | Length | 89 | 67 | 62 | 44 | .671916 | .607579 |
| Program | Procedure | 104 | 76 | 73 | 58 | .671923 | .609740 |
| Program | Emitted | 108 | 78 | 76 | 64 | .671157 | .610480 |

**Table 1.** All counts are out of 500. Raw has no instruction-recovery endpoint. The table uses the [independent generation records](../reports/paired8_generation_scores.csv) for Raw and the [common three-condition Joint definition](../reports/paired8_lookup_scores.csv) for each executed policy.

**End to end.** Emitted gains 37 T2 passes and loses nine against raw Geometry, a difference of +5.6 percentage points [3.0, 8.2]. Its mean stitch F1 decreases by .0238 [−.0462, −.0020] and IoU by .0110 [−.0290, .0063]. Of the 28 net extra T2 passes only 14 remain as a net gain under Strict. Against Geometry with equality projection the T2 difference shrinks to +1.2 points [−1.8, 4.2]. The more informative learned-versus-retrieved comparison is Emitted against Geometry with Procedure. They verify 61 common designs and 15 different designs each, a paired difference of 0.0 points [−2.2, 2.2]. A zero estimate does not establish equivalence.

**Why the same total hides different failures.** We [crossed both drawings with both instruction sources](../docs/verification-paths-results.md) on the 30 discordant inputs. Continuing a Geometry drawing with the Program adapter requires an additional image pass. Changing only the instruction source recovered six losing drawings. Seven had complete initial matches but failed with both sources. The remaining 17 lacked a complete geometric match. Of those, 12 already reproduced the cyclic order and orientation of the sewn edges when free edges were ignored. Only one of the 12 admitted a complete match at tied geometric cost. The other 11 required a higher panel or edge assignment cost. This distinguishes errors in the sewing order from disagreement between geometry and correspondence. We retain the original verification scores.

**Sensitivity to boundary subdivision.** We [split unsewn edges](../docs/free-competition-results.md) at their parameter midpoints, keeping curves, stitches and panel matching fixed. Subdividing the generated side alone changed complete correspondence for 20 Geometry and 15 Program outputs. Matching only sewn edges on both sides restored nine of the 12 incomplete correspondences with correct signed order described above. This diagnostic uses the target’s sewing status and can hide a misplaced free interval.

![A free segment takes the match from an unchanged sewn edge after the free boundary is subdivided](free_competition.svg)

*The example on the left illustrates how an extra endpoint changes geometric assignment. The counts on the right measure complete initial matches on the development set. No generator or solver changed.*

Under [sewn-only matching](../docs/sewn-verification-results.md), Emitted verified 84 designs and Geometry with Procedure verified 81, with 14 gains and 11 losses. All four policies on the Program drawings gained eight verifications each. Of the 13 additional verified outputs across the two primary pipelines, [12 retained the positions of free intervals](../docs/free-intervals-results.md) in cyclic order but subdivided them differently. The remaining output also matched their counts. These comparisons measure the sensitivity of verification to correspondence. Table 1 retains the original evaluator.

**Retaining free geometry.** We [represented each continuous free interval](../docs/interval-matching-results.md) by its piecewise curve, sampled at 16 equal distances along a polyline approximation. Free intervals competed with sewn edges for matches. On both sides together this preserved all original verifications and recovered all 13 additional passes. Doubling the sampling density for the polyline changed no complete decision. Applying the representation on the generated side alone reduced complete Geometry matches from 141 to 139 and raised Program matches from 126 to 127. Agreement on how to represent a boundary matters even when the curves stay fixed. Neither matching variant recovered a complete correspondence on the 111 unfamiliar contours.

**Fidelity of the gains.** Of the 37 T2 gains over raw Geometry, 25 preserved both panel IoU and stitch F1 for the same input. Eighteen of those also passed verification. The [paired breakdown](../docs/paired-fidelity-results.md) locates the largest contribution to the mean F1 decline in the 383 designs that failed T2 under both policies. Against Geometry with Procedure, the T2 difference was −0.2 points [−2.6, +2.2]. For this comparison, mean IoU changed by −.0090 [−.0270, +.0083] and stitch F1 by −.0162 [−.0385, +.0055]. These intervals do not establish preservation of either metric.

**Same drawing.** On Program's drawings Emitted gains 20 verified designs and loses three against Equal, +3.4 points [1.6, 5.4]. Against Procedure, the counts fall to five gains and two losses, +0.6 points [−0.4, 1.6]. Joint improves by six with no losses. This can coexist with *fewer* individually recovered instructions, 6,557 versus 6,604. The whole-design criterion depends on where errors concentrate. Across 7,632 matched stitches Emitted repairs 332 and introduces 140 violations. Of the newly damaged stitches, [115](../docs/paired-policy-disagreement.md) receive a gather where Procedure predicts a different type. These observations caution against using a model's declaration as its own evaluation target.

**Exempting seams.** On Program drawings, [enforcing only predicted equalities](../docs/exempt-seams-results.md) verified 71 designs. Adding ease verified 75, adding gathers instead verified 72, and enforcing both verified 76 (five gains, no losses over exemption, exact two-sided paired p = 0.0625). Exemption removes a request from both optimization and the guard against new violations.

**How broadly do these gains transfer?** The 500 designs include 325 distinct target contours when we retain edge order, partnerships and sewing orientation but ignore coordinates and panel names. In a [post hoc sensitivity analysis](../docs/grouped-generation-results.md), we resampled these structures with replacement, keeping every image of a selected structure together. Each of 10,000 replicates divides its paired net gain by its own image count. Only five contour groups gained verified designs on balance against Equal, and three lost them. One group supplied 11 of the 17 net gains. The 95% interval for the difference widened to [−0.44, +8.75] percentage points. Giving each group equal weight reduced the estimate from +3.40 to +0.70 points.

Grouping more coarsely by the cyclic order of sewn edges and their oriented connections left 262 groups. The verification interval against Equal again included zero [−0.21, +8.91]. The six additional joint successes over Procedure on the same drawings occurred in only three such groups. Their interval reached zero [0.00, +2.83]. In contrast, the T2 difference against raw Geometry remained positive under both resampling schemes. T2 alone cannot establish a benefit over a lookup or preservation of the intended design.

[Paired end-to-end differences](../reports/paired8_generation_contrasts.csv) · [Paired policy differences](../reports/paired8_lookup_pairs.csv)

**How much do panel names matter?** The [rooted graph reader](../docs/rooted-reader-results.md) recovered 71 complete instruction sets on Geometry and 67 on Program, compared with 70 and 64 for Procedure. All five newly recovered sets on each source contained ease and had a training key for every rooted component. The reader lost 126 and 114 correct individual instructions overall. After projection, Joint rose from 63 to 66 and from 58 to 62, while Verified fell from 76 to 75 and from 73 to 69. Cutting failures increased by nine and eight. We retain Procedure as the retrieval baseline.

**Do the predictions distinguish designs that share a graph?** We grouped the generated drawings by named panels, boundary sizes and stitch addresses with flips. On 110 complete matches in repeated groups, Emitted recovered every type and donor on 86 designs. A [fixed answer per graph](../docs/paired-program-peer-results.md#beyond-the-best-discrete-lookup) could recover at most 84, even with access to all reference answers when building the table. With numerical tolerances included, the comparison reversed to 61 versus a ceiling of 74. The first contrast is specific to this subset. Including the 16 singleton matches gives 96 type-and-side successes versus a ceiling of 100.

### 5.2 Where does generation lose the intended structure?

Geometry rejects 26 images and Program rejects 32. Another ten and eleven, respectively, have no match. Geometry achieves complete initial matching on 141 designs, Program on 126. Both achieve zero complete matches among [111 targets](../reports/paired8_generation_capacity.csv) with a training-unseen oriented contour graph. This graph encodes cyclic boundary order, partners and flips, ignoring coordinates and panel names. Novelty within one procedural corpus cannot demonstrate coverage beyond its component library.

**A bound on further improvement.** Of the 126 completely matched Program drawings, 67 recovered all instructions and 64 already passed the joint test. A [post hoc feasibility check](../docs/guarded-autonomous-results.md) excluded the remaining three. Even allowing each edge to move its endpoints independently within the original budget, at least one requested seam per drawing could not reach tolerance. The original joint count of 64 is therefore optimal for endpoint projection with these drawings, fixed commands, fixed curve controls and pinned circular arcs. Iteration increased compliance with the model's own instructions from 156 to 171, without adding a single independent verification. The bound does not constrain approaches that redraw the panels or change the stitch plan.

**Where does the program gain whole designs?** We [matched the generated sewing graphs](../docs/ordered-drawings-results.md) up to panel renaming and cyclic offsets, preserving every stitch and flip. Ignoring unsewn edges, 182 Program drawings recovered the sewing order. Of those, Emitted recovered every operation type on 141 designs and Procedure on 117. The gain shrank from 24 to eight after checking donors and amounts. Preserving the entire boundary reduced the latter gap to four (58 versus 54). Geometry with Procedure reached 60. Neither 8B generator recovered even the sewing order on any of the 42 training-unseen panel multigraphs.

**Are the necessary parts available?** In a separate [proposal experiment](../docs/star-assignment-results.md), we pooled the two 8B predictions with four proposals from a smaller [image-conditioned planner](../docs/bundle-graph-search.md). On the 42 novel panel multigraphs, 14 appeared intact in these lists. Recombining panels with compatible contacts raised target-assisted coverage to 16. Even if panel names and all stitch partners could change, only 20 designs admitted a complete assignment of predicted panel slots to the reference counts of sewn edges per panel. In the other 22 cases the emitted choices already preclude the target graph. The evaluator used the target to test existence. These counts give no estimate of automatic selection accuracy.

**How does graph diversity affect boundary recovery?** A [regional image planner](../docs/regional-panels-results.md) selected compatible panel states from a vocabulary of 3,318 local options. We kept its global model's first prediction fixed and [reserved two of four proposals](../docs/graph-reserve-results.md) for graphs absent from training. On 42 unfamiliar targets, coverage rose from 3 to 8 graphs. On all 500 images it rose from 342 to 367 graphs but fell from 232 to 214 boundaries. A [paired audit](../docs/graph-reserve-results.md#what-changed-on-the-same-designs) traced 26 newly covered graphs to 18 new boundary matches, seven complete sets of directed operations and no complete numerical programs. Of 36 boundary losses, 35 designs lost a correct boundary while retaining a correct graph. Several boundary orders can realize the same connectivity. Committing to one order per graph can discard the required stitch operands.

**Can correct orders rescue the instructions?** In a [separate search](../docs/order-command-distance-results.md) using only the smaller planner, we pooled two four-proposal lists that shared the first item. Nine of the 42 novel designs had a correct signed sewing order in this pool. We allowed the target to choose the proposal, a single consistent correspondence and either of two lookup predictions at each seam. Even then, at least 97 of 457 instructions on those nine designs had the wrong operation type. Both lookups made the same type error on 96 of the 97 stitches in the selected minimum-error assignments. The 33 remaining designs lacked a compatible order and have no assigned seams in this diagnostic.

**Can the same formats express a different construction?** We tested the two 8B models on [112 front views from NeuralTailor](../docs/external-fronts.md#external-8b-results), 16 per template family. The families limit the number of distinct construction decisions sampled. Sixteen sleeveless jackets use two fronts and one continuous back. The pinned [default upper choices](https://github.com/maria-korosteleva/GarmentCode/blob/d449629979028123a5c4dc9e732a2ec19b7fce31/assets/design_params/default.yaml#L3-L8) instead [join two back halves](https://github.com/maria-korosteleva/GarmentCode/blob/d449629979028123a5c4dc9e732a2ec19b7fce31/assets/garment_programs/bodice.py#L427-L482). This identifies a specific decomposition outside that branch. It does not exclude a similar appearance or establish library exclusion for the remaining designs.

With the reference panels and connections supplied, [both grammars](../reports/external_8b_capacity.csv) accepted all 112 designs and preserved all 1,536 undirected stitch addresses. For this capacity check we filled the operation fields with equality placeholders. With only the image and prompt, [Geometry and Program](../reports/external_8b_transfer_scores.csv) generated the correct panel count on eight and two designs respectively. Neither recovered a complete unsigned contour graph. Geometry raw recovered ten reference stitches and Program with Emitted recovered four, with 24 and 15 generation rejections retained in the denominator. We cannot evaluate operation correctness on this collection because it lacks independent construction declarations. The gap between encoding and image generation leaves both the rendering change and the training distribution as possible sources of error.

We also [replayed the source declarations](../docs/harvest-roundtrip-results.md) against the development references. Of 14,266 seams, 664 fail the directed tolerance on harvested coordinates and 652 on serialized drawings, with 642 failures in common. Most discrepancies are already present before serialization. We keep the declared labels and report this source of uncertainty. These discrepancies alone do not establish which measurements or declarations are incorrect.

**Sensitivity to the meaning of ease.** Of 1,089 ease labels, [1,000](../reports/ease_origins.csv) came from explicit coefficient pairs. At those matched addresses we additionally required $|a/(1+e)-b|\leq 3$ mm, keeping the correspondence, prediction and solved coordinates fixed. This asks whether the drawing also realizes the full allowed excess. Of the 76 verified designs in each arm, [69 remained](../reports/ease_scenarios.csv) under Program with Emitted and 73 under Geometry with Procedure. The [paired comparison](../reports/ease_scenario_pairs.csv) changed from 15 gains and 15 losses to 11 gains and 15 losses (−0.8 points [−2.8, +1.2]). The added condition probes a stricter interpretation of the label. It supplies no physical ground truth.

### 5.3 How much does correspondence matter?

Changing a panel's shape can change which reference edge the evaluator assigns to a generated stitch. We examine this confound in a separate [controlled image experiment](../docs/curve-assignment-results.md). Two coordinate heads receive the same generated sewing plans and instructions. Shape adds a sampled contour loss. Graph adds the difference between minimum assignment costs with and without a sewing-incidence constraint. Let $S_{ij}$ count passing matched stitches after projection using geometry $i$ and the pre-projection reference assignment from drawing $j$. The evaluator can cross these inputs because the generated stitch addresses are identical.

| Final geometry | Shape assignment | Graph assignment |
|---|---:|---:|
| Shape | 8,879 | 8,936 |
| Graph | 8,881 | 8,936 |

**Table 2.** The diagonal uses the original assignments. The off-diagonal is a [fixed-address diagnostic](../docs/fixed-stitch-cross-results.md). Unmatched reference stitches contribute zero. No reference was used to choose an output.

Across the two columns, swapping Shape for Graph adds two and zero passing stitches, respectively. Averaging the two orders attributes one of the 57 additional passes to geometry and 56 to reassignment. Both estimates have paired intervals spanning zero. The heads each verify 117 designs, with three gains and three losses. Better matching can be useful, but this comparison gives little evidence of improved length execution on the same reference seams.

### 5.4 Editing, export and assembly

**Should an edit preserve the observed proportion?** Where the emitted and lookup roles disagreed, we [changed either edge by ±6 mm](../docs/locked-edge-results.md), pinned it and updated the opposite edge within a 10 mm per-vertex budget. A local pass requires the intended length change, a passing independent target, no newly broken matched neighbor and no cutting failure. Of 1,589 Program disagreements, 572 matched a reference and 226 passed before editing. On these 226, the mean success rate over 73 designs was 39.96% for emitted roles, 51.51% for lookup and 71.96% for propagating the measured ratio. The latter reuses lengths already known to satisfy the check.

![Local edits before and after separating initially passing seams](locked_response.svg)

*Means give each contributing design equal weight. The columns use different scales. The 98 Program designs with a failing target and the 73 with a passing target overlap. The initial reference status was used only for analysis.*

On the other 346 matched Program disagreements, emitted roles recovered the type and donor on 225 seams against 72 for lookup. Local success was still only 8.04%, compared with 2.70% for lookup and 0.34% for preserving the ratio. We then kept the ratio whenever either proposed role fit the starting lengths and used the emitted instruction otherwise. Over all 138 contributing designs this reached 30.54% against 30.72% for simply matching lengths (paired difference −0.18 points, 95% interval −1.27 to 0.98). We found no editing advantage over this simpler control. These local tests do not require all other seams to match.

**Export and assembly.**

We [read back the exported sewing lines and separately measured the triangulated rest boundary](../docs/paired8-transfer-results.md) at a nominal 25 mm resolution. All 76 verified designs in each of Program with Emitted and Geometry with Procedure retained the independent requirements on both branches. One Geometry with Procedure design lost compliance with its own instruction. Retained joint counts were 64 and 62 respectively. The rest mesh is generated directly from the analytic drawing.

A 5% increase in the first emitted gather passed the edited requirement and all remaining references through both conversions on 14 eligible parents. Those parents were selected for prior joint success. A second control supplied the first reference gather address and donor on **all 19** eligible independently verified Program drawings. The emitted starting multiplier and a measured ratio bounded below by 1.10 both delivered 19 analytic passes. The latter had smaller mean target error, 2.016 versus 2.991 mm. This test provides no advantage for an image-specific multiplier given that edit handle.

**Do the 2D disagreements persist in simulation?** We evaluated [all seven Program drafts](../docs/discordant-assembly-results.md) for which only one of Emitted and Procedure passed independent verification. Five passed only with Emitted, two only with Procedure. We simulated both versions with the same [XPBD](https://doi.org/10.1145/2994258.2994272) settings using their generated placements and separate 25 mm triangulations. The earlier [selected example](../reports/transfer_assembly.csv) was the only pair to meet the simulator’s convergence criterion. Its emitted version ended with three nonlocal intersecting triangle pairs against 21 for Procedure. Across the other six designs, the verified version had fewer intersecting pairs once, the same number three times and more twice.

![Within-design changes at the last simulated frame](discordant_assembly.svg)

All fourteen trials reached frame 239. In four designs every vertex of both garments ended below the lowest point of the procedural body. Of five designs with an independent directed length error above 3 mm, four were among these falls. On only one of the five did an offending seam have the largest mean spatial gap in the failed version. We simulated the seven corresponding [source patterns](../reports/discordant_references.csv) with their own geometry, stitch addresses and placement metadata in the same setup. Exactly the same four fell entirely below the body. The shared outcome points to a need to check body compatibility, placement and support in the assembly pipeline. These observations limit the use of final seam gaps as proxies for intended cut lengths.

**When does cloth first cross itself?** Six of the seven source patterns started clear and developed nonlocal triangle intersections before gravity. In a [controlled replay](../docs/assembly-forces-results.md), we retained the original virtual seam exclusions and varied the sewing projection and the body collider independently. All six crossed during sewing even without the body, despite a median mean seam gap of only 1.01 mm at frame 39. All six stayed clear without sewing, leaving a median gap of 231.37 mm.

The [additional experiments](additional_experiments.md) examine the numerical controls, alternative planners and the onset of cloth intersections. They separate estimates from autonomous generation, tests with a supplied structure and searches in which the evaluator can choose an answer using the reference.

## 6. Interpretation and confirmatory test

**When should a predictor choose the relation?** In a [separate development study](additional_experiments.md#s60-does-joint-selection-explain-the-gain), we selected compatible local panel boundaries by maximizing image scores under shared stitch indices. Choosing the roles jointly gave 68 verified programs on 500 designs. Reading the same image after fixing the untyped panel layout also gave 68. Each method gained one and lost one. Joint selection reduced mean panel IoU by .00858 relative to the late reader. Restricting the late reader to a training mode reduced its count to 50.

**Which movements help?** We then [kept a projection](additional_experiments.md#s65-when-should-a-projection-be-kept) only when every predicted request passed its own tolerance. Otherwise we returned the original drawing and kept the requested list. Attaching the late reader's instructions to this policy's equality outputs gave 49 joint successes. Executing those instructions gave 68. Of the 19 gains, 15 repaired a failing input and four avoided damaging a passing one. Independent verification alone rose from 58 to 76, with a paired interval of [-0.23, 8.93] percentage points. Relative to the original drawing, mean stitch F1 still fell by .00264, exceeding our .002 margin. In all 13 designs with a change in F1, at least one panel was matched to a different reference panel or changed its matched status. No stitch endpoint was relabeled during projection.

**Correct roles can conceal wrong amounts.** On the Coupled graph, an [image-conditioned operation classifier](additional_experiments.md#s49-restoring-the-addresses-and-amounts) increased complete cyclic role matches from 188 to 201. Full numerical agreement fell from 113 to 109. Of 26 newly correct role lists, two passed the numerical test and none passed jointly. Of 13 lost role lists, three had passed jointly. The classifier retained the previous amounts at unchanged addresses. Under independent geometric assignment, replacing incorrect retained gather ratios with reference values in cases where these were the only instruction errors recovered ten joint successes. This last intervention measures the effect of supplying hidden information.

**Why did better ratio estimates leave whole programs unchanged?** We froze the first layout of a separate image planner and tested the instructions before coordinate generation. Among 500 inputs, 138 had a consistent cyclic assignment with the correct operations and donor sides. Of these, 78 contained gathers. [Transferring signed prediction errors](../docs/deleted-gathers-results.md) reduced the mean discrepancy on their 410 gathered seams from 22.55 to 15.11 mm. Both readers got every gather right on 22 designs and all numerical instructions right on 75 of 500. We then [allowed the evaluator to choose](../docs/gather-mixtures-results.md) a different value at each gather, leaving ease limits fixed. Even a perfect choice among six readers could recover only 84 complete programs. Allowing any intermediate value raised this ceiling to 98, compared with 130 for unrestricted gather ratios. Thus 32 designs required a ratio outside the predicted range under every otherwise valid assignment. These counts concern numerical agreement before solving.

How much could a better predictor gain by changing only the instructions? In a [reference-only diagnostic](../docs/declared-projection-results.md), we transferred the exact requests onto the 179 fully assigned patterns in a later image model. The other 321 remained failures. Of 500 designs, 84 passed jointly with the emitted instructions, 87 after substitution on the same coordinates and 115 after a new projection. Thus 28 of the 31 recoveries needed the drawing to change. A [blind panel selection experiment](../docs/panel-source-choice-results.md) with a different starting selector recovered just one additional design. These results separate the value of executing correct requests from the ability to predict them.

[Request-guided interpolation](additional_experiments.md#s53-conditional-vertices) and a fixed midpoint recovered the same three additional designs. Of 321 incomplete assignments, 110 had all required edges. Supplying the reference wiring and declarations on those 110 yielded only three verifications. For 99, satisfying all requests exceeded the linear solver's 10 mm budget.

[Jointly placing free edges](additional_experiments.md#s26-choosing-free-edges-on-correlated-panels) recovered six more contours than independent decisions on 500 images with fixed sewing orders. Only two of those six became verified designs with correctly executed programs.

A stitch-indexed program gives a solver a way to preserve intended differences in cut length. On fixed drawings, the observed benefit over equality concentrates in a few recurring structures. The training lookup accounts for much of the benefit. On independently generated drawings the advantage over that lookup remains unresolved, stitch F1 falls relative to raw Geometry, and unfamiliar connectivity remains a major failure mode. A local, fixed-address solver cannot recover omitted stitches or correct a wrong partner. This limits the current claim to the seam relations that are actually represented.

The central limitation is the gap between specifying a construction and producing its operands. An incorrect partner changes which curves the constraint acts on. Even a correct pair can receive the wrong operation. A projection can reduce a declared residual in either case. The paired evaluation therefore reports the matched target, the declared command and the geometry together. The source discrepancies and selected assembly trials also limit conclusions about manufacturability. We have no physical validation of the generated patterns.

The [frozen primary test](../docs/reserved-e1.md) compares Program with Emitted against raw Geometry on the same 2,000 reserved images, using a two-sided exact McNemar test at 0.05. It retains both discordant counts, Wilson intervals by arm, paired uncertainty and the registered controls. It has **no reported outcome**. A positive T2 result would still require a separate assessment against Procedure on independently verified designs, together with fidelity and coverage.

[Additional experiments](additional_experiments.md) · [Experimental supplement](stitch_program.md) · [Reproduction guide](reproduction.md) · [Program implementation](../sewable/gen/stitch_program.py)
