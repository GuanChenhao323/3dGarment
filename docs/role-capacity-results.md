# Which generated drawings can carry the correct instructions?

[Shared drawing study](role-drawing-results.md) · [Capacity protocol](role-capacity.md) · [Length bounds](../scripts/role_capacity.py) · [Daily record](../reports/daily/2026-12-19.md)

The Program reader recovered all instructions on 98 of 500 development designs. We found that **16 of these 98 had no solution in the original projection model within 10 mm**, even for a solver given the independently declared instructions. For the other 82, the original solver already satisfied the emitted instructions. Two designs failed cutting and one lost three stitch matches after projection. This left 79 joint successes.

![Structure, matching and minimum motion in generated patterns](../paper/role_capacity.svg)

## What the graph predicts

Each policy used the same raw Latent drawing generated from the image. An anonymous panel multigraph retains panel incidence, loops and multiplicities. The exact signed contour also includes cyclic boundary order, free edges and stitch flips. Neither test compares actual coordinates. Geometric correspondence uses outline distance to match panels and then edges. It compares unordered pairs of matched edges, so a complete match can occur despite a different boundary graph.

Among 319 designs without complete correspondence, 181 already differed in panel multigraph, 77 had a correct multigraph but a different contour, and 61 had an exact contour. These disjoint strata concern **whether a prediction matched its own target**. The separate set of 42 inputs whose target graph never occurred in training had zero complete correspondences. It cuts across those strata.

| Program and controls | Different graph | Correct graph only | Exact signed contour | All |
|---|---:|---:|---:|---:|
| Designs |181|140|179|500|
| All stitches matched |0|63|118|181|
| Program joint |0|29|50|79|
| Measured joint |0|14|35|49|
| Mode joint |0|27|48|75|
| Shift joint |0|29|45|74|
| Separate joint |0|9|42|51|
| Equal joint |0|9|26|35|

The 30 paired gains in joint success over Measured split evenly between correct graphs with different contours and exact contours. Program gained two over Mode in each group. Neither control gained a joint success on an image where Program failed. Of the 29 successes with different contours, 28 retained sewn edge order and flips. The other one shows why reporting structural fidelity separately matters.

[All stages and denominators](../reports/capacity_funnel.csv) · [Paired changes](../reports/capacity_pairs.csv)

## Which constraint fails?

For each of the 181 complete matches we solved a linear program minimizing the maximum L1 vertex motion. A shared endpoint has one variable across all incident edges. Each sewn edge retains its chord direction and scales its curve with its chord. Unsewn straight edges can turn. Motion bounds include curve support. We imposed the directed 3 mm constraints for the transferred reference. We then added the model's constraints on the same edges for every fully recovered instruction set. This second step matters because two nearby ratios can disagree once applied to a new edge length.

We reconstructed each witness and checked actual curve lengths and vertex displacements to 0.00001 mm. This tests a specific family of edits. A solution above 10 mm leaves open other degrees of freedom such as changing curvature. Conversely, a witness within 10 mm need not pass cutting, T2 or geometric rematching.

* **75 exceeded the budget.** Of those, 50 were excluded even by individual endpoint bounds. Six more failed under the solver's fixed directions and curve limits. Nineteen required solving for shared vertices and closure to show the budget shortfall. Among 103 individually blocked stitches, 69 were gathers, 22 equalities and 12 ease intervals. Stitch counts are correlated within a design.
* **24 had a feasible reference and an incorrect Program instruction set.** Three missed one instruction and 21 missed several. Sixteen had an amount error, ten a type error and three a donor error. A design may contain several kinds of errors. Mode and Measured recovered none of these 24 in full. Separate recovered three.
* **82 passed the instruction check and admitted a simultaneous witness.** The predicted constraints excluded no further design among correct instruction sets with feasible references. This empirical observation applies to these generated drawings. Previous [incompatible requests](ratio-set-coverage.md) used other drawings and did not require full instruction agreement.

The first two categories are ordered. Fifty-nine of the 75 blocked designs also missed at least one instruction. Improving their geometry alone would still leave an instruction error on the frozen mapping. With the same drawings and reader, the set of 16 blocked designs with correct instructions is the important group for a construction intervention.

[Bounds by group](../reports/capacity_limits.csv) · [Instruction errors](../reports/capacity_errors.csv). The fields “fits” and “feasible” refer to numerical feasibility. The column “executed” requires the complete instruction set to be correct as well as satisfied.

## Construction under a shared motion limit

[Protocol](reserve-motion.md) · [Predict](../scripts/reserve_motion.py) · [Regrade](../scripts/grade_reserved_motion.py) · [Summarize](../scripts/summarize_reserved_motion.py) · [Trace the original failures](../scripts/trace_reserved_motion.py)

The original cap is 10 mm. In a separate development comparison we allowed 30 mm in total. The choice was informed by the 16 original cases with correct instructions outside the radius. Seven required between 10 and 20 mm and a further five required between 20 and 30 mm. These minimum radii apply to a single projection with its original edge restrictions. A second projection can recompute the edge domains.

We tested six instruction sources on the same 500 drawings. The original output stays in place whenever it satisfies its own requests. Otherwise Direct tries the same objective with 30 mm available. Staged uses that trial displacement field to construct an intermediate drawing. For each panel with peak supported L1 motion R above 10 mm, it applies the fraction (R − 10)/R of the field, including its changes to curved edges. A panel with R = 25 mm moves by at most 15 mm in this first step. A panel with R = 8 mm stays put. The usual 10 mm projection runs from this intermediate drawing. Both policies retain the original output when a candidate fails the safety or execution checks.

The independent checker uses the same original correspondence for both schedules and rematches each final result. The larger budget does not enter the reserved 2,000-design comparison. This is an exploratory comparison on development images. In particular, a policy which retains every prior output satisfying its own requests cannot lose an existing joint success under the fixed correspondence. It can still lose independent verification by executing a wrong request.

### The paired comparison

| Instruction source and schedule | T2 | Verified | Own program satisfied | Joint | IoU | Stitch F1 | Chamfer mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Program, original 10 mm |120|84|155|79|.73305|.76425|16.838|
| Program, staged |156|100|326|89|.73094|.76177|16.992|
| Program, direct |156|100|326|89|.73094|.76255|16.992|
| Mode, direct |141|100|324|83|.73613|.76340|17.182|
| Shift, direct |134|87|258|81|.72861|.76345|17.725|
| Measured, direct |116|79|333|53|.73544|.76502|16.965|
| Separate, direct |163|102|342|53|.73718|.76214|17.094|
| Equal, direct |159|81|255|36|.73438|.76363|17.791|

Staged and Direct Program had the **same successes on every image** for verification and joint success. The primary difference and both paired intervals were zero. The schedule did not meet its [adoption test](../reports/motion_decision.csv). F1 decreased by .000783 for Staged relative to Direct. We use Direct to study the effect of extra space. We do not infer equivalent performance on other data.

For Program, Direct accepted changes on 171 of the 500 designs. Another 155 already satisfied their own instructions. There were five assignment rejections, 27 unsafe candidates and 142 with residual errors. Assignment failures stay in all denominators, with zero IoU and F1. Chamfer is averaged over the valid outputs. Direct increased joint success by 10 over the original (+2.0 percentage points, paired 95% interval +0.8 to +3.4 by image and +0.87 to +3.26 by contour group). IoU dropped by .002113 and F1 by .001703. The 42 training-unseen graphs had zero joint successes under either schedule.

With the same Direct budget, Program gained six joint successes over Mode and lost none (+1.2 points, grouped interval +0.22 to +2.33). Independent verification had six gains **and six losses**. Program had .005186 lower all-image IoU. Relative to Measured, Program gained 37 joint successes and lost one. Independent verification gained 24 and lost three. Separate had two more independent verifications than Program. These secondary comparisons reuse the development inputs and the grouped intervals do not account for model selection or training seeds.

[Scores and peak movement](../reports/motion_scores.csv) · [Candidate decisions](../reports/motion_gate.csv) · [All paired effects](../reports/motion_pairs.csv) · [Response by original radius](../reports/response_groups.csv). Bootstrap resampling used 10,000 draws with seed 1212, pairing within the same 500 images or within 325 signed contour groups.

## Editing and digital transfer

All ten additional joint successes came from the 16 correct instruction sets beyond the original budget. Six of seven with minimum simultaneous displacement up to 20 mm passed. Four of five in the next 10 mm passed, with one cut failure. None of the four above 30 mm passed. We kept **all sixteen** in the [conversion study](motion-transfer.md).

| Direct, 16 scheduled designs | Available | Analytic pass | DXF pass | Rest mesh pass | Passed all three |
|---|---:|---:|---:|---:|---:|
| Original instructions |16|10|4|5|3|
| First predicted gather increased by 5% |3|3|1|1|1|

The three columns test structure and both sets of seam constraints on fixed addresses. DXF and rest meshes come separately from the analytic pattern. The DXF sewing lines were read back and externally checked. The rest mesh used paired 25 mm sampling. Every unedited Direct drawing passed both structural conversion checks. Seven of the ten new joint successes nevertheless lost a constraint in at least one representation. The Staged totals were identical.

Only three designs had an editable gather. The other 13 remain in the overall denominator. Each of the three Direct edits met the revised requirement on the edited pair in all three representations. Two still had problems elsewhere. The original 10 mm schedule had zero whole-design passes across all representations before or after the edit. The edit uses its own 10 mm allowance. These comparisons do not re-estimate generation accuracy after editing.

[Conversion and edit counts](../reports/conversion_motion.csv) · [Reconstruction and exports](../scripts/transfer_role_motion.py)

## Protecting equality seams across representations

The [margin comparison](motion-margin.md) was triggered by the conversion failures. Across all 16 Direct drawings the actual DXF and the 25 mm rest meshes each introduced 15 new reference violations. Every new violation occurred on a plain equality seam. On the ten new joint successes, 13 crossings occurred in DXF, of which 12 exceeded the 3 mm tolerance by at most 0.01 mm. The largest excess was 0.0160 mm. The mesh introduced 11 crossings, only one this small. The largest excess was 0.7694 mm. These counts are per format. The same join can fail in both.

Each crossing started at a residual of at least 2.98 mm on the analytic curves. The solver targets 2.99 mm on plain seams. Approximating a curve with chords can shorten either side of a join and formatting DXF points can also change measured length. We kept the 3 mm evaluation criterion fixed. A small numerical crossing is not evidence of a physical sewing defect.

We extended the [conversion guard](boundary-transfer.md) to asymmetric ease intervals. For example, if the predicted donor length is D and receiver length is R, an ease cap e gives two one-sided deviations, D/(1+e) − R and R − D. Each format's local estimates of D and R use separate edge scales. The Fixed method targets 2.90 mm on the analytic curves. Scaled targets 2.98 mm in DXF and 2.99 mm on the curves and rest mesh. Both must preserve passing predicted joins and respect the original 30 mm motion and curve support bounds plus a 1 mm cap on the correction. The solver uses only the emitted program and generated geometry on this reference-selected cohort. We sealed the corrections before independently grading and converting the actual outputs.

| Method, 16 designs | Adjusted | Largest adjustment mm | Joint before conversion | Joint retained through both | IoU | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Direct |0|0|10|3|.812603|1.000000|
| Fixed |5|.940|10|7|.812609|1.000000|
| Scaled |6|1.000|10|8|.812618|.988281|

Five designs did not satisfy their own requests on the curves. Three required no correction. Among the remaining eight, three Fixed and two Scaled trials exceeded the original curve support limit and reverted. Both methods preserved all ten analytic joint successes. Scaled retained all seven Fixed successes and one additional design. F1 fell on one other design with a cutting defect and three lost matches. The one-design difference does not establish a general advantage. This conditional result motivates testing the full curve support limit inside the small correction problem and checking any gains on a broader cohort without selecting by the reference.

[Margin solver and audit](../scripts/motion_margin.py) · [Violation types](../reports/margins_crossings.csv) · [Corrected outputs](../reports/margins_scores.csv)

## One digital assembly, including the target

Three designs had a gather edit and distinct Original and Direct drawings. We selected the first by frozen rank before using the assembly outcomes. We ran each drawing for 240 frames with the supplied placements, procedural body, 25 mm paired sampling, cotton, 60 frames per second and ten substeps on the CPU Warp backend. After observing the failures we ran the target of this same design under the identical configuration. The simulator consumes geometry and sewn vertices. A predicted ratio influences it only through the resulting drawing.

| Drawing | Analytic reference violations | Mean gap mm | Maximum gap mm | 95th percentile absolute strain | Nonlocal pairs at frame 239 | Drop m |
|---|---:|---:|---:|---:|---:|---:|
| Original |1|0.113|1.694|5.21%|27|12.888|
| Direct |0|0.145|3.269|7.07%|41|12.992|
| Direct after edit |0|0.108|2.125|6.06%|16|13.069|
| Independent target |—|0.167|2.275|6.56%|70|13.018|

All four runs started with zero nonlocal intersecting triangle pairs. This count excludes pairs touching at virtually sewn vertices. Triangulations differ. Drop is the change in the mean vertical coordinate of all mesh vertices. **None of the four runs converged.** The target also fell away from the body. This case cannot validate three-dimensional fit or identify a unique cause of failure. Before using drape as evidence, a reference control must demonstrate stable support on the body. We checked rest meshes, supplied positions, final coordinates and the recorded trajectory, and recomputed seam gaps, strain and intersection counts from the saved states.

[Simulation](../scripts/assemble_role_motion.py) · [Assembly outcomes](../reports/assembly_motion.csv) · [Reference run](../scripts/control_role_motion.py) · [Reference outcome](../reports/control_motion.csv)

## Reproduction

Use the [one-thread setup](boundary-role-results.md#replay) and sealed [shared drawings and grades](role-drawing-results.md#replay). No new data are needed. Store the private solutions and evaluation proofs under the same study directory. Generate the complete motion archive before scoring. The motion generator reads only the drawings and predicted instructions. Keep the mesh and simulation dependencies from the [gain study](gain-assembly.md#reproduction). The simulator runs on the CPU. The transfer and assembly pilots each cover one selected design.

```bash
twice scripts/role_capacity.py "$star" "$paired" "$refs"
twice scripts/reserve_motion.py "$star"
twice scripts/grade_reserved_motion.py "$star" "$paired" "$refs"
"${cpu[@]}" scripts/summarize_reserved_motion.py "$star"
"${cpu[@]}" scripts/trace_reserved_motion.py "$star"
twice scripts/transfer_role_motion.py "$star"
twice scripts/assemble_role_motion.py "$star"
"${cpu[@]}" scripts/control_role_motion.py "$star" "$paired" "$refs"
twice scripts/motion_margin.py "$star" "$paired" "$refs"
twice scripts/motion_margin.py "$star" "$paired" "$refs" --grade
```

On a completed study the following commands repeat the capacity analysis, regenerate the motion schedules, check the 500 evaluation records against their parent digests, repeat the 16 pilot evaluations, repeat the conversions and margin test, verify the archived simulations, rebuild summary tables and check the public figure.

```bash
"${cpu[@]}" scripts/role_capacity.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/reserve_motion.py "$star" --replay
"${cpu[@]}" scripts/grade_reserved_motion.py "$star" "$paired" "$refs" --verify
"${cpu[@]}" scripts/summarize_reserved_motion.py "$star" --published
"${cpu[@]}" scripts/trace_reserved_motion.py "$star" --published
"${cpu[@]}" scripts/transfer_role_motion.py "$star" --published
"${cpu[@]}" scripts/assemble_role_motion.py "$star" --published
"${cpu[@]}" scripts/control_role_motion.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/motion_margin.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/motion_margin.py "$star" "$paired" "$refs" --grade --published
"${cpu[@]}" scripts/plot_role_capacity.py
git diff --exit-code -- paper/role_capacity.svg
```
