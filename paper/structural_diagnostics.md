# From the proposed sewing graph to verified instructions

Supplement to [§S6](additional_experiments.md#s6-execution-on-each-predicted-graph). These tests reuse the same 500 development inputs. They address three possible causes of failure. A proposal can omit the correct sewing structure, the reader can assign unsuitable instructions, and the geometry can fail to realize the chosen instructions. When we use the reference to search among possible answers we label that result as a diagnostic. A feasible program still has to survive the geometric checks.

## What can a new correspondence rescue?

Only 4, 4 and 6 of the 111 unseen signed contours had complete stitch correspondence on the Typed drawings. Even with reference instructions, satisfying the seam bounds required more than the allowed 10 mm of motion under our original direction constraints on every one of these matches. A diagnostic allowing stitched edges to rotate and tightening the ease residual to 0.99 mm recovered two distinct designs with predicted instructions across the fits. A frequency control recovered as many. This selected comparison supplies no evidence that the image model resolves unfamiliar connections.

Could the geometric evaluator be rejecting usable drawings because it chooses a different correspondence? We [allowed arbitrary sewing-graph isomorphisms](../docs/native-matching-results.md), ignoring edge order and orientation flags, and assigned parallel seams independently. For each proposed edge we bounded its possible length under endpoint similarities with 10 mm L1 motion. We relaxed vertex sharing but required the reference and emitted requests to hold on the same lengths and assignment. Among the 111 unseen contours, 108 had an incomplete prediction in at least one Typed fit. Of those, 34 had a compatible stitched graph among their incomplete predictions. Only three survived the relaxed reference length test, and two also admitted the predicted instructions, even allowing either reader and any of the three fits. Improving correspondence alone therefore has little scope under these controls.

![Assignment limits on held-out contour signatures](native_matching.svg)

## What information does the planner use?

The generator often omitted panels. We therefore [adjusted structural scores](../docs/structural-frequency-results.md) using the training frequencies of panel degrees and pair multiplicities before exact cover. Across three Typed fits on the same 500 development images, the signed panel deficit fell from 356 to zero, while the sum of absolute errors rose from 780 to 810. Correct graphs increased on 29 predictions and decreased on 50. On the 42 unseen multigraphs, even choosing the best of four prior adjustments (including the unmodified scores) per image with reference access would recover only 0, 2 and 1 additional graphs in the respective fits. We retained the original decoder.

On 319 development images with an alternative graph over the same named panels but different partners, Typed scores [assigned two renders to their respective graphs](../docs/graph-image-exchange-results.md) 89.95% of the time. Only 2.14% of the comparisons by anchor weight matched both totals. When the alternative had to be [the graph actually predicted in error](../docs/realized-graph-errors-results.md), only 19 such anchors per fit had counterparts and assignment accuracy ranged from 39% to 50%. These selected cases limit what we can infer about the visibility of individual connections.

A [training-context comparison](../docs/matched-edits-results.md) tested references against the model's own mistakes without requiring the entire alternative to occur in the development set. We looked for two sets of training garments differing in exactly the same named panel presences and pair multiplicities, in an otherwise common context. We averaged normalized image features with equal weight per shared context. Among 110 errors across the three Typed fits on novel graphs, 82 admitted such a comparison. The reference centroid was closer on 27 queries, compared with 38 after rotating the images. Since the original query was selected for a model error, this cannot establish that the front view is uninformative.

We also [selected whole generated plans](../docs/graph-ridge-results.md) from the nine fits without reference access. Voting on the named graph recovered 330 of 500 anonymous graphs, compared with 312 for a linear readout on the same image features and 308 for the first Typed fit. Voting and the first fit each recovered 72 complete instruction programs at named addresses. Among the 42 novel multigraphs, 11 had at least one graph-correct proposal and none had a proposal with a complete named program under its assigned reader.

We [combined unprojected regional features with pixel statistics](../docs/regional-programs-results.md) in three new generators with matched training budgets. Typed recovered 324 panel graphs and 71 complete named programs, compared with 329 and 69 under Marginal, and 326 and 62 under Shuffled. Holding the old Typed addresses fixed, the new reader gained one correct stitch in aggregate and lost two complete programs. We retained the existing reader.

**Training against feasible alternatives.** We [added a margin](../docs/switch-margin-results.md) to the pooled structural scores for 73,814 balanced replacements of training assignments. With the original decoder and seed 1212, Typed recovered 317 graphs instead of 308 on the 500 development images. Complete programs stayed at 113, with six gains and six losses. On 42 novel graphs it recovered five under either loss, exchanging one success for one failure. The modified Shuffled and Marginal controls recovered six and seven respectively. This screen did not support expanding the comparison to additional seeds.

## Which instructions can the predicted structures express?

**What can the generated sewing orders express?** We pooled the nine original and three regional proposals for a reference-assisted diagnostic. We [preserved cyclic order and sewing flips](../docs/ordered-instructions-results.md) while permitting panel renaming and ignoring free-edge subdivisions. Of the 42 novel designs, 13 had the correct panel graph somewhere in the bank and nine admitted the correct sewing order. Only one could recover all operation types with the emitted instructions, and it failed the amount check.

All nine admitted the intended types and directions when we allowed a choice among the training vectors for each predicted structural option. We [intersected the admissible numerical intervals](../docs/ordered-amounts-results.md) for the changing entries of each vector to test a shared scalar within its training range. With the emitted roles and training medians, zero novel designs admitted a complete program. Reselecting roles alone and adjusting amounts alone each admitted one. Allowing both admitted seven. This diagnostic uses the reference at selection time and imposes no geometric constraints. It identifies a potential gain from joint prediction while placing 33 of 42 designs beyond the reach of any reader that preserves the generated sewing order and flips.

![Ordered instruction feasibility under reference-assisted choices](ordered_amounts.svg)

## Can image neighbors recover those instructions?

**Blind interval prediction.** We [weighted training intervals](../docs/interval-neighborhood-results.md) by learned visual similarity and selected the whole role vector and shared amount with maximum covered weight. On the same generated Typed plans, mean ordered recovery rose from 112.33 to 120 of 500 (paired change +1.53 percentage points, image bootstrap interval +0.13 to +3.00). A role-only objective on the same eligible anchors also reached 120. The three structural seeds shared one trained reader. Neither the original nor the interval reader recovered a complete ordered program on the 42 novel graphs in these three fits.

**Transfer to generated drawings.** We [projected the sealed interval decisions](../docs/interval-drawings-results.md) onto the same Free drafts. Of 37 newly correct ordered plans, 19 passed joint verification. Nine lacked complete geometric correspondence, seven violated their own requests and two failed remaining verification. Mean joint successes increased from 74.67 to 78 per 500 (paired image interval for the difference −0.40 to +1.80 percentage points). Cutting failures rose by 13 across the three fits, and both IoU and stitch F1 decreased slightly. The reader failed our preservation criteria. On unfamiliar contours, only 4, 4 and 6 drawings per fit had complete correspondence. Even reference requests yielded zero joint successes there.

## How much additional search would be necessary?

**Coordinated changes of sewing structure.** Given two feasible plans, we connected changes that must cancel in a shared edge balance. Switching an entire connected component preserves these balances. We checked the global limits separately. With 64 training neighbors per image, [local voting](../docs/port-components-results.md) lost two of five correct Typed graphs on the 42 novel designs. A [trained selector](../docs/port-ranking-results.md) chose among the original and three low-cost alternatives. It recovered four of the nine graphs available in its menu.

We then allowed the reference to choose among three planners and [all single and disjoint double changes](../docs/port-reach-results.md). Across 100,508 proposals on these 42 designs, 20 designs admitted the correct oriented sewing order. Although 17 admitted complete instructions with reference-assisted vector and amount selection, [the tested readers](../docs/port-readers-results.md) recovered all types on only six designs and all numerical requests with correct roles on one. Uniform weights and shifted images also reached this one design before search expansion. These are development diagnostics before coordinate generation.

**How many decisions need to change?** For each feasible proposal, we [minimized the number of changed bundles](../docs/operation-distance-results.md) under one correspondence and verified each reconstructed program. A bundle contains all seams between a pair of panels, or all seams within one panel. Even with reference selection of one reader and proposal per design, one of the 17 feasible designs required two corrections and 15 required at least four. The selected solutions changed 163 bundles, including 104 whose type and direction were already correct. Selecting a reader separately for each bundle reduced the total to 159.

## Can one shared decision repair several mistakes?

**Sharing a command across panel pairs.** We searched the first 8,000 training examples for pairs of local options whose operation labels corresponded one to one and whose varying scalars agreed. With the local vocabulary fixed on all 10,000 training examples, the [153 inferred links](../docs/bundle-alias-results.md) agreed in 7,727 of 7,751 joint occurrences on the remaining 2,000. For generated plans we grouped mutually linked options with consistent label maps. We selected a common state and scalar by summing the estimated probability of satisfying each member. Across three Typed runs on 500 development images, [sharing](../docs/tied-bundles-results.md) raised complete ordered programs from 360 to 362. Both additional successes also occurred when only the numerical value was shared. At the original addresses, 62 more commands had the correct type and direction, but 42 fewer passed the 3 mm test. A [reference-assisted audit](../docs/tie-capacity-results.md) found 43 gains and 85 losses. Every previous hit could have been retained simultaneously within the shared representation on each plan. This separates a limitation of the prediction rule from the cost of tying the commands.

We then [estimated the probability that all members succeed on the same training example](../docs/joint-occurrences-results.md). Among 1,648 groups with all addresses matched, 560 passed, compared with 539 when summing member scores using the same examples and weights. Complete ordered plans fell from 362 to 361 in this comparison. On the 42 novel graphs only 11 of 126 plans had compatible sewing order across the three runs, and none recovered all requests.


## What do the unmatched and misclassified panels tell us?

The [panel execution check](../docs/panel-stars-results.md) retains every target panel incident to a directed operation. On 111 unfamiliar contours, the three fits supplied 3,852 such panel evaluations and 663 complete initial matches. A [geometry-free assignment](../docs/panel-star-limits-results.md) allowed a new bijection of incident edges and neighbors for every center. Matching the loop count and neighbor multiplicities, with distinct generated centers, admitted at most 3,117. Requiring the predicted instructions reduced that bound to 303. Neighbor assignments can disagree across centers, so the bound need not be realizable.

At the [actual retained assignments](../docs/panel-role-limits-results.md), 218 of 521 panels first failed on type, 26 on donor and 188 on amount. The [existing vocabulary](../docs/panel-kind-errors-results.md) could express the intended types at 205 of the 218 panels. In 128 of the failures, all incorrect joins confused ease with gathering in a single direction within that panel. Switching all panels to the training mode on the same addresses corrected 61 and lost 75. These data identify a difficulty in type selection without establishing that the distinction is visible in one image.

Do these confusions matter at the scale of a 3 mm residual? [Holding the reference receiver fixed](../docs/ease-gather-confusion-results.md), the predicted and reference rules had disjoint sets of acceptable donor lengths for 185 of 185 affected joins on unfamiliar contours. We counted a join once per design and fit, even when both incident panels qualified. For 174 the gap exceeded 3 mm. On the actual projected drawings, 100 passed only the predicted test, six passed only the reference test and 79 failed both. These outcomes compare complete instructions, including 53 donor reversals. They cannot isolate a causal effect of changing the type alone.

[GarmentCode's interface](https://github.com/maria-korosteleva/GarmentCode/blob/main/pygarment/garmentcode/interface.py) computes projected lengths from coefficients. For example, [the sleeve code](https://github.com/maria-korosteleva/GarmentCode/blob/main/assets/garment_programs/sleeves.py) can supply distinct coefficients at the sleeve opening and cuff. Converting a small excess into a range of allowable lengths is [our encoding decision](../sewable/harvest/hooks.py). None of the 185 joins had both nominal multipliers within the registered neighborhood of 1.10. This rules out small rounding differences across that boundary as a sufficient explanation in this subset. It does not validate the boundary as a physical distinction.

## Can the generated curves arbitrate between predicted instructions?

We [selected between two complete vectors](../docs/permission-vote-results.md) on each panel pair whenever the equality positions agreed but the directed types differed. Switching for a reduction greater than 3 mm in summed excess residual on the unprojected drawing recovered 444 of 4,029 directed instructions across the three fits on 111 unfamiliar contours. Keeping Original recovered 435 and switching every eligible vector recovered 452. On 42 new panel graphs, Length recovered 129 compared with 136 for Original. All 12 lost requests came from a single design and five were gained elsewhere. Only 14 of 333 initial drawings on unfamiliar contours matched all reference stitches, involving seven distinct designs. Even picking each vector with full reference access would raise complete programs from nine to at most ten on those fixed matches.

## Counts and panel correspondence

![First mismatch and oracle exchange reach](typed_gap.svg)

The [fixed-curve analysis](../docs/typed-gap-results.md) spans 1,500 predictions on 500 images. Panel and stitch totals already differed in at least one coordinate for 105 of the 126 predictions on 42 novel graphs. Of the remaining 21, 16 matched the panel multigraph including parallel stitches and loops. Eleven also matched sewn cyclic order and flips. None of those 16 attained complete geometric correspondence. Every complete assignment required a higher panel cost under the independent matcher. For 111 unfamiliar contours, allowing the reference to choose one exchange of equal-sized boundary sequences and cyclic shifts on all panels could recover only 11 of 70 incomplete graph matches. We held coordinates and the original geometric assignment fixed. The three cohorts overlap and each design contributes three fits.

A [training test](../docs/count-balance-results.md) gave each example a weight inversely proportional to the square root of the training frequency of its panel and stitch totals, normalized to mean one. We repeated the original three supervision conditions at seed 1212. On 42 novel graphs the number of Typed plans with both counts correct stayed at six, with three paired gains and three losses. Correct panel graphs decreased from five to four. Among 30 targets in the higher-weight group, graph recovery fell from four to two. On all 500 designs the same model gained five graphs but lost one complete ordered program. We stopped before drawing.

## At what stage do missing panels disappear?

We compared the panel set selected by a local presence threshold of one half with the set after enforcing consistent use of sewing edges. Among 42 targets with unseen panel graphs, 66 of 72 panel instances omitted by the final plan were already missing locally. [Conditioning panel-pair supervision on one endpoint being present](../docs/anchored-links-results.md) retained every positive and reduced empty training labels from 1,838,058 to 94,913. The corresponding omission count became 67 of 76. Correct graphs fell from five to three.

A separate [decoding experiment](../docs/stitch-risk-results.md) kept the original model fixed. We summed the probabilities of all candidate bundles that agreed on a given stitch, then chose a feasible plan to minimize estimated per-stitch and panel errors. Including the operation in this decision recovered one complete ordered program and lost one relative to reading the operations after planning. On 500 inputs the new decision lost 20 net graphs relative to the original. In a subsequent check the predicted reduction of 244.67 units in the combined loss corresponded to an observed increase of 104, of which 91 came from presence and mask errors. These development results concern discrete planning at a single seed. They give no estimate of the benefit of executing relations on geometry.

## Are unseen graphs missing familiar parts?

[Local panel inventories](../docs/panel-inventory-results.md) retain the cyclic order of sewn contacts on each panel, with repeated neighbors and flip bits. For 40 of 42 unseen panel graphs, at most two training designs could supply all required local orders if the evaluator selected and connected the panels. Four novel graphs even shared a complete inventory with a training design. The Typed planner chose four correct orders. Across 3,944 generated proposals we found correct orders for 16 designs, but correct types and donors on only one. On 12 of the other 15, every correctly ordered proposal already had locally observed roles. The remaining ambiguity concerns which admissible operations apply together.

![Local order support and fixed-plan command comparison](panel_inventory.svg)

On the original Typed plans, visual message passing raised whole-design donor recovery from 127 to 158 relative to a matched network without neighbor messages. The original predictor still recovered 199. When numeric values were checked too, the graph reader gained two designs and lost 13 relative to the original. This diagnostic uses generated links and omits coordinates. It supplies no evidence of better post-solve geometry.

## Which new donor assignments survive the amount test?

The [shape study](../docs/cycle-shape-results.md) reuses the independently generated Geometry outputs. Shape predicts operations from an image, the sewing graph and the relative outlines. Procedure reads the same stitch addresses using training votes. Shape recovered all donors on 36 designs that Procedure missed. It lost 13 that Procedure recovered. Of these two groups, 28 of 36 and four of 13 respectively contained a nonmodal gather. Only six designs in each group passed the common amount test. Even with reference selection on the 30 remaining Shape-only cases, the fixed training pool could rescue 18 and four suggestions per stitch could rescue two.

![How directed successes carry through to the amount check](cycle_shape.svg)

The results depend on the geometry source. On the 122 Geometry drawings with the correct signed boundary, a reader using absolute and relative chord lengths lost 19 complete donor assignments and gained four when supplied coordinates were replaced by generated ones. The reader using relative outlines lost four and gained one. This comparison holds topology fixed and measures sensitivity to the change of coordinates and edge descriptions.

## A limit on recalibrating a single gather score

Let a stitch have scalar score x, target gather multiplier t and positive receiver length L. An acceptable multiplier lies between max(1.1, t − 3t/L) and t + 3t/L. A nondecreasing function of x can hit all such intervals exactly when each lower endpoint is no larger than every upper endpoint at an equal or higher score. Necessity follows by monotonicity. For sufficiency take the running maximum of lower endpoints, including ties. The criterion involves only pairs of observations. We represent a complete role-preserving correspondence by one vertex, drop internally incompatible vertices, and join compatible assignments from different designs. The maximum clique cardinality is exactly the number of programs the best common curve could recover on this finite cohort. We [verify a constructive curve and an independent upper bound](../docs/monotone-gathers-results.md).

![Synthetic interval conflict and shared versus individual calibration bounds](monotone_gathers.svg)

On the 500 Geometry outputs with Shape roles and Contour ease, 139 designs had every donor correct and 132 also had acceptable ease. Even allowing the evaluator to fit all labels, one nondecreasing function of measured ratio could recover at most 90 programs. It could preserve at most 86 of the 87 original Contour successes. Replacing the ratio by the unrounded Shape estimate raised the ceiling to 94. The bound concerns recalibration after the score order has been fixed.

Of the 48 eligible designs containing a nonmodal gather, 35 needed more than one extra value beyond 1.1. Tying multipliers on the same directed pair of panels permitted all 48 under the 3 mm tolerance while reducing 252 scalar slots to 176. The evaluator chose the values, so these are representational capacities.

## Selecting amounts together

Only three of the 45 designs failing solely on gathers could be repaired by changing repeated contacts alone. We [estimated all multipliers together](../docs/gather-vector-results.md) using the image and summed arc lengths of each directed panel pair. Each training garment containing all requested pairs contributes one tolerance box. We maximize the weight of boxes containing the chosen vector. The marginal control maximizes coverage of each coordinate separately with identical weights. Both methods recovered 86 of 500 programs. The joint decision gained one and lost one relative to the marginal decision.

![Conditional coverage and retrieval of training garments](gather_vectors.svg)

Of the 45 failures, 30 had a training neighbor satisfying all requested amounts. Ranking by generated arc lengths placed such a neighbor in the first ten on two designs. Using both reference arc lengths placed one in the first ten on 15 to 25 designs, depending on the consistent correspondence chosen. This intervention uses target measurements that encode the drafting ratio. In contrast, retrieval by the frozen visual descriptor alone reached 11 with the correct image and 6.80 on average with the other 499 images. The paired improvement of 4.20 designs had a 95% interval of 0.39 to 8.48.

## Does a better fit to the generated arcs recover the intended amount?

We trained [matched predictors of nominal arc lengths](../docs/arc-target-results.md) from images and relative panel shape. The interval predictor puts probability mass on actions within 3 mm on every contact in a directed pair. It reduced mean absolute log-ratio error from 0.152 to 0.077 on 65 eligible designs with gathers. It recovered 86 of 500 sewn programs, the same count as the point classifier. Giving the interval predictor the target relative outlines, partners and directions still recovered just two of the 48 eligible nonmodal designs. On supplied outlines the first action recovered every gather group on 169 of 324 nonmodal training designs and 10 of 303 nonmodal development designs.

![Contact selection and actual instruction recovery](arc_targets.svg)

For each generated pair we tested the eight most likely interval actions in order. We accepted the first multiplier t with |D/t − R| at most 3 mm on every contact, using the generated donor and receiver lengths D and R. If none qualified, we minimized the largest mismatch. The median worst mismatch across the 48 designs fell from 41.76 to 14.73 mm. Fifteen designs gained pairs satisfying this internal check. In those same designs the number of pairs matching the reference stayed constant on twelve and decreased on three. Selection changed only the multiplier. No geometric optimization was applied.

## Generalization within the training pool

We [assigned entire designs](../docs/arc-internal-results.md) to fit, selection and check partitions of 8,000, 1,000 and 1,000. The inputs include supplied relative panel shapes and directions. Among nonmodal designs, the original interval model recovered all gather amounts on 2,864/5,204 fitted designs and 31/646 checked designs. The proposed binary predictor with image masking passed 27/646, gaining 12 and losing 16 relative to the original interval model. No image variant showed a positive lower interval for whole-design improvement over both its matched no-image and shifted-image controls.

The original image predictor did reduce mean worst receiver error per design from 66.70 mm without images to 54.00 mm. In a post hoc comparison of 315 pairs of designs sharing a directed panel address and differing in multiplier by more than a factor of 1.25, it ordered the amounts correctly 72.7% of the time, counting ties at half credit. The no-image reader reached 64.1% and shifted images 56.5%. On 315 pairs differing by at most a factor of 1.10, the advantage over no image was uncertain at 5.1 percentage points [−1.9, 11.9].

## Replaying the joint endpoint on the geometric map

For a fixed initial assignment, an incomplete map or a single wrong directed role precludes joint success. On every role-perfect design we [checked all predicted Contour commands](../docs/shape-map-results.md) for exact agreement with the stored request list before reusing its projection. The three previously executed controls agreed on all 500 inputs. The implication only determines joint success and does not determine T2 when a role is wrong.

![Role gains and joint outcomes on Geometry](shape_map.svg)

Among 303 nonmodal designs, Shape recovered every role under the original geometric correspondence on 34 Geometry drawings. The reference length bound excluded 23. Three passed jointly. Supplying the exact values recovered all 11 unblocked cases. The upper bound depends on the original pairs and the pinned 10 mm endpoint model. Neither generator produced a complete initial geometric match on the 111 unfamiliar signed contours.

## Local changes and initial structure

On the 111, [first discrepancies](../docs/panel-excision-results.md) included a wrong panel count on 66 designs per model. After rejections and differences in panel or stitch counts, only six Geometry drafts and five Program drafts remained. The reference panel multigraph matched three Program drafts and no Geometry drafts. Even allowing the reference to choose either draft and replace up to two panels per side, only four designs could preserve all remaining boundary slots and fixed interface locations under the specified retention test.

![Assignment failures and proposal recall](connected_donors.svg)

We also [spliced two connected groups](../docs/connected-donors-results.md) from retrieved training patterns before scoring. Keeping 64 entries per image, the distance-ranked list recovered eight of the 111 exact signed contours and three of 42 new panel multigraphs. No candidate on the 111 combined an exact contour and the right operation and donor at every stitch. Preferring agreement at the join reduced proposals with a source conflict from 3,656 to 453 across 500 images. Both policies reached the same 12 of 111 on sewn order with roles. These are candidate recall tests with named attachment points. They do not test coordinates, autonomous selection or physical feasibility.

### Where do the wrong instructions come from?

We [reconstructed the spliced candidates](../docs/connected-readers-results.md) and used independent frozen readers. On the eight unfamiliar exact boundaries Graph recovered all roles twice, Shape once and Metric never. On the same set, leaving the source commands on internal stitches made all eight impossible even if every new crossing command could be chosen using the reference.

![Directed roles and the exhaustive source comparison](connected_readers.svg)

Over the 111 unfamiliar contours we enumerated 95,024 eligible joins before deduplication. There were 110 exact matches across the same eight designs. None carried the correct types everywhere. Allowing the reference to choose both a source combination and a coherent correspondence lowered the minimum total number of incorrect roles from 65 to 49. Over all 500, the same relaxation gained 16 exact role hits, all on familiar contours. This bounds one named two-source mechanism with its original 32-source pool, cut limits and command precedence. It leaves open methods that generate new instructions jointly with the structure.

### Does committing to a command change the generated connections?

A [matched decoding experiment](../docs/joint-command-choice-results.md) used 500 images with three seeds per model. The same Typed logits either sum over operation alternatives for each connection or commit to one vector during exact cover. Both rules emit that option's most likely vector. Commitment changed 26, 17 and 19 plans, with net full sewn program changes of +1, +1 and 0. Across fits, 15 plans lost stitches and three gained them. Multigraph changes were −2, +1 and −2. This failed the test for advancing the new decoder to coordinate prediction.

![Joint and marginal decoding under the same Typed model](joint_commands.svg)

A post hoc path on the same inputs attributed most of the complete sewn instruction difference from Marginal with lookup to changing the commands on fixed Typed plans. This step gained 28 and lost five image and seed combinations, with 13 positive and four negative design means. The gains were much smaller for matching full boundary cycles and for unseen structures. The analysis tests cyclic instruction recovery before a geometric map or physical solve.
