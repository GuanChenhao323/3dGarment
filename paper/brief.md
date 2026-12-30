# What Does a Sewing Edge Pair Leave Unspecified?

*Development draft · 31 December 2026 · No results from the reserved test*

## Abstract

A digital sewing pattern can identify the two edges of a cuff without saying whether to gather the sleeve. We train an 8B image model to attach a length relation to each pair of edges it generates. A geometric solver executes those instructions. An independent checker uses the construction history of the target to decide whether the result preserves the intended join. On 500 development images, executing predicted instructions verified 76 patterns, compared with 59 under equal-length projection of the same drawings. One recurring boundary structure contributed 11 of the 17 net gains. Retrieving instructions from training data verified 73 of the same drawings and 76 drawings from an independent geometry model. Neither 8B generator recovered a complete correspondence on any of 111 unfamiliar boundary structures. A separate planner using learned panel slots recovered 14, of which seven passed both verification and instruction recovery. These results distinguish the benefit of executing a relation on existing pieces from the difficulty of generating the pieces to which it applies.

## 1. The design decision behind a seam

Suppose a model draws a sleeve edge 188 mm long and connects it to a 180 mm cuff. Should the edge get shorter or longer? A plain seam calls for shortening. A gather at 1.25 to one calls for a 225 mm sleeve edge. An ease allowance of five percent permits the proposed length. The coordinates and the stitch address are identical in all three cases.

![One proposed sleeve edge leads to shortening, no change or lengthening according to the operation.](one_stitch.svg)

*Figure 1. Holding the cuff fixed makes the effect of the command visible. The diagram shows exact targets before numerical tolerance and the movement limit. A bounded solver may be unable to reach a target in one step.*

A drafting program can make this decision once and propagate it to both pieces. Changing the silhouette beyond the available components may require a new construction. A generator that draws closed outlines directly can choose different pieces and connections. We ask whether it can retain that freedom while stating a requirement that crosses panel boundaries. Measuring a ratio on its own drawing cannot answer this question. By construction that ratio accepts the drawing even if the generator misplaced the seam.

We study a constrained sketch in which the vertices are shared unknowns and the stitch list also indexes a program of geometric relations. We distinguish three interventions. First we change only the program on a frozen drawing. Then we change the generator itself and compare against a training lookup with access to the same construction labels. Finally we follow the seams through export and assembly. A join can meet its predicted length and still attach to the wrong piece. We therefore count failures to generate the intended pieces and correspondences throughout.

## 2. Related work

**From rules to outlines.** [GarmentCode](https://doi.org/10.1145/3618351) coordinates panel dimensions in a procedural construction. We use its interface coefficients as supervision on examples from [GarmentCodeData](https://arxiv.org/abs/2405.17609). [AIpparel](https://arxiv.org/abs/2412.03937) generates sewing patterns from multimodal input. [PatternGSL](https://arxiv.org/html/2606.24564v1) makes the topology explicit through references to panel edges. [SewFusion](https://arxiv.org/html/2609.23548v1) models discrete topology separately from continuous panel geometry. We retain the generated edge references and ask which geometric relation the model should assert at each address.

**What a solver should enforce.** [EASE](https://arxiv.org/abs/2606.29419) controls clearance relative to the body. Here ease bounds the extra length one partner can contribute along a sewing line. [SewCert](https://www.mdpi.com/1424-8220/27/1/101) specifies signed targets on paired sewing arcs, projects curves and checks the serialized result. Its sleeve example illustrates why checking separate arcs matters. We investigate the source of those targets when the system must also generate the panels. Learning a constraint that solves cleanly can reward a trivial design. [Casey et al.](https://autodeskailab.github.io/aligning-constraint-generation/) address distortion and solver failures in parametric CAD. In sewing, even an undistorted drawing may embody the wrong operation.

## 3. From an image to executable relations

### 3.1 Operands, orientation and supervision

Each closed panel consists of an ordered sequence of edges. A stitch $s_i=(u_i,v_i,f_i)$ identifies two edges by panel and local index, with a flip $f_i$ for sewing orientation. The generator appends one command per stitch. A plain seam takes no parameter. Ease and gather commands include a scalar and a bit identifying the donor of extra material. Flipping traversal and choosing a donor are independent decisions. The [compiler](../sewable/gen/stitch_program.py) resolves command $i$ against $s_i$. Commands cannot silently introduce new partners, but an erroneous pair propagates to its constraint.

At training time we trace the construction declarations through each [interface](https://github.com/maria-korosteleva/GarmentCode/blob/d449629979028123a5c4dc9e732a2ec19b7fce31/pygarment/garmentcode/interface.py#L12-L105) and restore the operand order of the exported stitch. We exclude measured arc lengths from the instruction labels. Interpreting a nonunit coefficient ratio below 1.10 as a local ease bound is a modeling choice. A bound permits less fullness than an exact ratio. We test sensitivity to this interpretation in Section 5.

Let $a$ be the donor length and $b$ the receiver length in millimeters. For ease allowance $e$ and gather ratio $r$, define the directed residuals

$$
d_{\rm equal}=|a-b|,\qquad
d_{\rm ease}=\max\{0,a/(1+e)-b,b-a\},\qquad
d_{\rm gather}=|a/r-b|.
$$

Ease allows $b\leq a\leq (1+e)b$. Gathering requires $a=rb$. A directed check accepts a residual up to 3 mm in receiver units. The choice of denominator matters. For a 110 mm donor gathered onto 100 mm at 1.1 to one, a solver following a reversed command could shorten the donor to $100/1.1$ mm. The reversed command now holds exactly. The independent residual is $|100/1.1^2-100|\approx17.36$ mm.

In the [curved sleeve example](../docs/stitch-program-replay.md), a gather command with side zero names the first operand. Exchanging the two operands requires toggling that bit to preserve the donor. Reversing the sewing traversal alone leaves it unchanged.

### 3.2 A bounded joint step

The [projector](../scripts/solve_local_seam_graph.py) activates vertices incident to violations and fixes circular arc endpoints to avoid changing branches. Its decision vector $\Delta$ contains one displacement per active vertex. Both edges sharing a corner depend on that displacement. For each command we linearize both signed residual branches $h_{ik}$, including branches of satisfied commands. With slack $z_i$ the step solves

$$
\begin{aligned}
\min_{\Delta,z}\quad &\sum_i z_i+0.02\sum_v\|\Delta_v\|_1\\
\text{subject to}\quad &h_{ik}+\nabla h_{ik}^{\mathsf T}\Delta\leq 2.99+z_i\quad\forall i,k,\\
&z_i\geq0\quad\forall i,\\
&\|\Delta_v\|_1\leq 10\ {\rm mm}\quad\forall v .
\end{aligned}
$$

We split displacements into positive and negative parts. We measure the actual curve lengths again at step scales $1,1/2,1/4,1/8$, in order. We accept the first scale that reduces the sum of excesses over 2.99 mm, passes a degeneracy check and keeps every previously passing supplied command within 3 mm. If none qualifies we keep the original coordinates. The 0.01 mm gap separates the optimization target from the pass threshold. This single step offers no convergence guarantee.

## 4. Experimental design

**Independent drawings.** Two adapters share a [Qwen3-VL](https://arxiv.org/abs/2511.21631) 8B-Instruct backbone revision, 10,000 training designs and a 314-step schedule. Geometry generates outlines and stitches. Program also emits commands. Preflight counts were 17.55 and 18.85 million training tokens respectively. The extra tokens are a cost of supervision. Each adapter sees the same image and prompt and decodes greedily under a grammar with an 8,192-token limit. Neither receives a target panel roster, pairing or operation.

**Fixed drawings.** Raw retains the proposed coordinates. Equal projects every join to equal length. Two [lookups](../scripts/fit_stitch_address_table.py) share 301,662 training stitches and the same fallback order. They use panel and edge identities with panel sizes, then identities alone, then the local sewn and free edge sequence, finally equality. They vote on operation and side and take a median log parameter within the winning class. Length obtains labels from training curves. Procedure obtains labels from drafting declarations. Emitted uses Program's own commands. Every projected policy receives the same displacement budget. Neither the projection nor the lookup sees reference assignments.

**Independent scoring.** We transfer construction relations to the initial drawing by geometric correspondence. A predicted gather at a plain seam still faces the target equality. We retain all 500 development images, including rejections, solver failures and missing matches. The outcomes are nested.

* **T2** requires a match, checks every generated stitch and applies the [structural and seam rules](../sewable/check/t2_seams.py), including allowable warnings. Unmatched generated stitches receive an equality fallback. A missing reference stitch can escape this check.
* **Strict** also requires a complete initial one-to-one correspondence. **Verified** adds directed residuals, cutting checks and stable directed rematching after projection.
* **Joint** adds recovery of all target commands and compliance with the supplied commands. We check type and donor, then apply the predicted parameter to the reference receiver with a 3 mm tolerance. Raw supplies no commands.

**Matching protocol.** The [evaluator](../sewable/eval/metrics.py) aligns panels by area centroid and minimizes total symmetric Chamfer cost on boundary samples at nominal 2 mm spacing. A second assignment uses 16 samples per edge. We fix the initial map for reference requirements and rematch after projection for fidelity. Missing target panels get zero overlap.

We report mean panel intersection over union (IoU) and stitch F1, with zeros for rejections. F1 ignores flips. We also compare cyclic edge orders with orientation preserved. The designs informed development. We use 10,000 paired bootstrap draws with seed 1212 for design intervals and separately [resample entire reference contours](../docs/grouped-generation-results.md) to probe dependence. These comparisons are exploratory.

**Calibration.** We [replayed all 500 serialized targets](../docs/paired-validation.md). All 14,266 stitches matched and both fidelity measures were perfect. Only 282 raw targets passed T2. Equal broke 2,220 previously passing gathers and left 174 T2 passes. Executing the supplied declarations gave 448 passes, including 64 with cutting failures. This probes source discrepancies under known correspondence.

## 5. Results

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

**Table 1.** Counts out of 500 for independently generated Geometry and Program drawings. Within each block the initial coordinates and partners are identical. The last two columns measure design fidelity. Raw has no Joint score.

### 5.1 What changes on the same drawing?

Program produced 126 complete initial correspondences. On its 500 attempts, Emitted verified 76 designs against 59 under Equal. Twenty passed only under Emitted and three only under Equal. The paired advantage was 3.4 percentage points, with a design-level 95% interval of 1.6 to 5.4 points. Against [Length](../docs/reader-paths-results.md), Emitted gained 15 and lost one. Ten of those gains also passed Equal and Procedure. The [remaining five](../docs/verified-policy-intersections-results.md) were exactly the five lost when we enforced only predicted equalities. Restoring ease recovered four and restoring gathers recovered the other. These five span just three contour groups. Only two passed [Joint](../docs/paired8-instruction-channels-results.md). Requiring a fixed amount for explicit ease coefficients retained only the gather case. Choosing the longer edge as donor preserved all 500 verification decisions, even though it reversed six correct ease instructions among the five.

![Paired changes and two uncertainty intervals comparing emitted instructions with equality and lookup controls.](seam_contrasts.svg)

*Each row subtracts the listed control from Program with Emitted. The points use the same 500 inputs. The intervals resample images individually or keep all images of a reference contour together. Gains and losses count designs that change pass status.*

Procedure verified 73 Program drawings. Against this control Emitted gained five and lost two, a difference of 0.6 points with an interval of $[-0.4,1.6]$. The stricter Joint outcome rose from 58 to 64 with six gains and no losses. Yet Emitted recovered fewer individual instructions, 6,557 against 6,604. A design passes Joint only when every instruction is correct, so the concentration of errors matters. Against independent targets, executing Emitted repaired 332 violations and introduced 140 across 7,632 initially matched stitches.

**Orientation.** [Every complete initial assignment](../docs/paired8-direction-results.md) preserved signed order. Including flips in F1 changed the deficit against raw Geometry from 0.0238 to 0.0236.

**How many structures benefit?** Grouping by cyclic boundary order, partners and flips while ignoring coordinates and names gave 325 reference structures. Five groups gained verified designs on balance against Equal, and three lost them. A single group contributed 11 of the net 17 gains. Resampling groups with all their images widened the interval to $[-0.44,8.75]$ points. Weighting the 325 groups equally instead gave an estimate of 0.70 points. The fixed-drawing result is sensitive to which styles recur.

### 5.2 What changes when the model must draw the pieces?

Program with Emitted passed T2 on 108 designs against 80 for raw Geometry. There were 37 gains and nine losses. Ten Program passes and seven Geometry passes used too few stitches. Requiring [both panel and stitch counts](../docs/header-coverage-results.md) reduced the margin from 28 to 18 (91 versus 73). Geometry with Procedure retained 95 passes. Requiring complete initial matches instead left a margin of 14 over raw Geometry. Mean stitch F1 fell by 0.0238, with a 95% interval of $[-0.0462,-0.0020]$. The mean IoU change was $-0.0110$ with interval $[-0.0290,0.0063]$. Of the 37 gains, [25 preserved both fidelity measures](../docs/paired-fidelity-results.md) on that input and 18 of those passed verification.

Geometry with Procedure passed T2 on 109 designs. It verified 76, as did Program with Emitted. The methods shared 61 successes and each had 15 exclusive ones. The paired verification interval was $[-2.2,2.2]$ points. This tie leaves room for an effect in either direction. On the 30 discordant inputs, [exchanging instruction sources](../docs/verification-paths-results.md) rescued six losing drawings. Seven others had complete matches but failed with both sources. The remaining 17 lacked a complete initial correspondence. This diagnostic requires an additional adapter pass on Geometry.

![Subdivision of unsewn boundary edges can change the geometric assignment of a seam.](free_competition.svg)

*The left example holds the outline fixed and adds an endpoint to a free segment. The assignment then gives a reference seam to an unsewn edge. The right panel reports changes in complete correspondence on all 500 images.*

**Sensitivity to segmentation.** We [split unsewn generated edges](../docs/free-competition-results.md) at their parameter midpoints. The continuous curves, panel assignments and stitches stayed fixed. Geometry gained one complete match and lost 19. Program gained four and lost 11. Assigning only sewn edges increased complete matches from 141 to 152 and from 126 to 139 respectively, yet reduced Program's total matched stitches from 7,632 to 7,607. This diagnostic uses target sewing status. We retain the original scores.

**What if ease specifies an amount?** Of 1,089 ease labels, 1,000 arose from explicit coefficient pairs. At those matched addresses we [also required](../docs/ease-semantics-results.md) $|a/(1+e)-b|\leq3$ mm, holding coordinates and predictions fixed. Program with Emitted retained 69 verifications and Geometry with Procedure retained 73. The meaning of the target affects the comparison.

### 5.3 What is missing on unfamiliar designs?

Geometry rejected 26 attempts and Program rejected 32. A further 10 and 11 had no initial match. Geometry reached 141 complete matches, compared with Program's 126. Neither reached one on the 111 designs whose oriented contour structure was absent from training. Even after ignoring free edges, neither reproduced the signed sewing order on any of the 42 unfamiliar panel multigraphs. Moving vertices cannot add an omitted join.

Across [seven fixed-role predictors](../docs/degree-selection-results.md), mean structural log probability selected six of 14 available graphs. All seven missed the stitch count on 26 of 42 inputs. Both counts occurred together in training for 22 of those 26, yet either 8B model supplied both on only one, including [rejected outputs](../docs/header-coverage-results.md). A [four-plan search](../docs/edit-margin-results.md) favoring coordinated edits covered 12 graphs. Image selection recovered seven.

**Does this failure persist with a different representation?** A separate [image planner](../docs/boundary-energy-results.md) selects panel boundaries and stitches from alternatives learned for each panel slot. The coordinate model draws continuous outlines, with no target roster or reference commands at inference. On the 111 unfamiliar contours this [slot-based model](../docs/joint-command-drawings-results.md) reached 14 complete matches, eight verified drawings and seven Joint passes. Only one of the 42 unfamiliar graphs passed Joint. The slot vocabulary constrains structural choices. This diagnostic cannot substitute for the matched 8B comparison.

On all 500 inputs we held the planner, coordinate weights and projection commands fixed. Replacing modal instructions with predicted instructions at drawing time increased Joint passes from 98 to 102 but raised cutting failures from 72 to 85. Of 211 designs with the correct discrete boundary, [79 still failed geometric transfer](../docs/panel-rotation-transfer-results.md). On 77 of these, the geometric assignment of whole panels was already incompatible with the intended sewing order.

We also ran the 8B models on [112 front views](../docs/external-fronts.md) from [NeuralTailor](https://arxiv.org/abs/2201.13063), 16 per template family. Given the reference patterns, both grammars encoded all 1,536 undirected stitch addresses using placeholder commands where needed. Given only the image and prompt, Geometry recovered the correct panel count on eight designs and Program on two. Neither recovered an exact unsigned contour graph. The images differ in rendering as well as construction. The seven families do not establish broad coverage, and their lack of independent declarations precludes scoring command accuracy.

## 6. From a verified drawing to cloth

We [read back DXF sewing lines and measured triangulated rest boundaries](../docs/paired8-transfer-results.md) at nominal 25 mm mesh resolution. The rest mesh came directly from the analytic drawing. All 76 verified designs per method retained their independent requirements under both conversions. Program with Emitted retained 64 Joint passes. Geometry with Procedure retained 62 of 63. A five percent increase in the first emitted gather survived both conversions on 14 eligible parents selected for prior Joint success. This is a conditional edit test.

![Seven paired simulations compare intersection counts and seam gaps for the two command sources.](discordant_assembly.svg)

We ran [all seven disagreements](../docs/discordant-assembly-results.md) between Emitted and Procedure on identical Program drawings through [XPBD](https://doi.org/10.1145/2994258.2994272). Each pair shared initial placements but used separate meshes. Only one pair converged. Its verified version ended with three nonlocal triangle intersections against 21 for the other. Among the remaining six, the verified version had fewer intersections once, the same count three times and more twice. None of the 14 trajectories converged and ended clear of intersections. Four garments fell below the body under both policies.

We simulated cotton for 240 frames on the same body, excluding triangle pairs sharing a virtually sewn vertex from intersection tests. The verified solution reduced the 95th percentile of absolute edge strain on five designs and the mean seam gap on only one. In a [controlled replay](../docs/assembly-forces-results.md), six initially clear source garments developed intersections during sewing even without a body collider. All six stayed clear with sewing disabled, leaving a median mean gap of 231.37 mm at frame 39.

With [rigid correction](../docs/generated-zones-results.md), five pairs started clear and stayed clear at sampled substeps. Two started intersecting and count as failures. In the [240-frame replay](../docs/gravity-zones-results.md), both policies converged and retained the opening on the same two clear pairs. Every corrected garment with a peak seam gap within 3 mm had fallen. Crossings between samples remain possible.

## 7. Discussion

Execution helps on recurring structures, where training lookup also works well. On independent drawings the gain over raw Geometry coexists with lower stitch F1. A single view may admit several constructions. We measure agreement with one documented target and cannot rule out other usable solutions.

**Limits.** Protecting a supplied command can preserve the wrong donor. Edge subdivision can change which reference applies. Physical validation of the generated garments remains open.

The [reserved test](../docs/reserved-e1.md) compares T2 with raw Geometry on 2,000 images using a two-sided exact McNemar test. We report no outcome here. The [long study](manuscript.md), [supplement](additional_experiments.md) and [reproduction guide](reproduction.md) document controls and failure cases.
