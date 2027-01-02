# Additional experiments on executable sewing instructions

Companion to [Learning executable seam relations for free-form sewing patterns](manuscript.md). Sections S1–S3 examine the independent generators. Later sections study planners, readers, projection and assembly. [S106](#s106-where-does-the-cutting-trade-off-enter) covers the cutting trade-off and [S107](#s107-how-much-evidence-comes-from-distinct-structures) examines repeated structures. [S108](#s108-which-structures-can-benefit-from-gathers) traces the 22 gains to eligible drafts. [S109](#s109-can-relative-panel-dimensions-improve-matching) evaluates relative panel supervision. [S110](#s110-can-a-better-connectivity-prediction-carry-through-to-length-verification) examines connectivity. [S111](#s111-how-many-gains-require-a-learned-multiplier) and [S112](#s112-when-does-a-correct-amount-survive-execution) compare predicted gather ratios with simple controls at garment and seam level. [S113](#s113-does-sharing-vertex-motion-during-training-improve-feasibility) and [S114](#s114-do-the-same-drawings-pass-independent-verification) compare feasibility and independent grades for the same drawings. Unless stated otherwise, these analyses reuse the development cohort. Compare methods within the same planner and level of reference access.

## S1. Changing the parameter while keeping the original role

This experiment begins on the Program model's drawings with its own emitted operations.

We fixed the emitted types and donors and [changed only the numerical estimates](../docs/contour-amount-results.md). Choosing the number that satisfied the most training intervals at the same directed address increased complete instruction recovery from 67 to 72 of 500. Weighting those intervals by the proximity of both generated arc lengths also gave 72. Neither recovered both complete instruction sets in any of the 41 conflicting pairs for which the model got both sets of types and donors right. These pairs share 29 designs.

Under the original projection, the extra numerical hits did not yield more verified garments. With the length-weighted estimates, compliance with the model's own requests rose from 156 to 193, while independent verification fell from 76 to 73 and joint success from 64 to 63. Conversely, with the numerical estimator held fixed, replacing the lookup roles with emitted roles gained four joint successes without a loss under each estimator. A [paired identity check](../reports/carc_overlap.csv) showed these were the same four images. Independent verification gained only one image under each estimator and cutting failures increased by ten with unweighted estimates and three with weighted estimates.

The [first failure on each design](../reports/relay_stages.csv) isolates a problem in execution. All six newly correct instruction sets with length weighting satisfied their own predicted constraints. Four exceeded the independent length tolerance and one failed T2. For donor and receiver lengths $D,B$ and predicted and true multipliers $p,t$, the independent residual $D/t-B$ equals $(D/p-B)+(D/p)(p/t-1)$. Small errors in the same direction can exceed the tolerance in combination.

We tested [one additional projection step](../docs/receiver-reserve-results.md) within the original displacement budget. Targeting 0.99 mm on directed requests raised joint success from 63 to 68 of 500. Accounting for uncertainty in the multiplier reached 69. The difference of one design fell below the prespecified minimum of two. With lookup roles and the same length estimator, the two steps recovered [exactly the same five and six designs](../reports/reserve_overlap.csv), respectively. These gains indicate sensitivity to the numerical target shared by both approaches. All draws in this comparison came from Program.

![Complete instruction sets and incompatible pairs under numerical substitutions](amount_hull.svg)

*On each seam, the most permissive mixture of the four estimates can return any value between their extremes. Even choosing with the reference, this range admits both complete programs on only 17 of 41 pairs. This is a limit on interpolation before solving. An independent comparison with the training pool allows different numbers.*

## S2. Projection and correspondence

The [crossed comparison in Table 2](manuscript.md#53-how-much-does-correspondence-matter) separates effects of moving a vertex from effects of changing the reference assigned to an edge. The following controls use auxiliary models.

**Can a stronger assignment loss remove the bottleneck?** We [trained two further heads](../docs/orbit-results.md), comparing a constant margin with one that decreases for geometrically similar target panels. The latter raised complete matches from 191 to 200 against Graph, but independent verification rose only from 117 to 119. Its IoU and cutting checks failed the predeclared comparison with the original Free head. We retain Free.

Among 14 newly complete drawings against Graph, ten met every predicted request and still failed a directed reference check. Substituting all reference requests during final projection rescued just two. On the other eight, the [minimum-motion LP](../docs/orbit-radius.md) required more than the permitted 10 mm. For every one of the eight, even a single reference request could exceed the budget with all other requests removed. This result is conditional on the selected designs and the final solver's deformation family.

Moving the same privileged requests [before panel closure](../docs/orbit-results.md#moving-the-same-request-upstream) made all eight length problems feasible. Four drawings lost complete correspondence and another failed cutting, leaving three additional verifications. All eight changed at least one closed vertex by more than 10 mm relative to the earlier drawing. The final projection limit was unchanged, but total movement was not controlled across closure. This comparison identifies a trade-off between satisfying a join and preserving which panels the evaluator recognizes.

We then [jointly selected a closure state for each panel and a final projection](../docs/closure-choice-results.md) under the same privileged instructions. On the eight difficult designs the mean vertex path fell from 9.62 to 8.12 mm, and six instead of four retained the original correspondence at projection entry. Only three passed all checks in either arm, with two gains and two losses. One lost design entered projection with all 44 matches and ended with two missing and two reassigned. Reducing average travel alone did not preserve stitch identity.

This limit also appears outside the newly matched cases. Of 186 designs completely matched by both Graph and Adaptive, the [same 67 failed a directed measurement](../docs/shared-reach-results.md). In 39 of those, even independent movement of edge endpoints within the original 10 mm limit could not achieve the target with normalized curve controls fixed. Joint constraints excluded one more. Of 27 with feasible reference lengths, only two could also meet every predicted instruction. This bounds what changing the final projection objective could achieve under those constraints.

### Choosing the command before closing panels

In a separate experiment we freeze the image planner, generated pairs and initial edge vectors. For each proposed stitch a shared network reads the two endpoint states of each edge in both orders. A single distribution covers equality and 97 inverse gather factors in each direction. We train two copies on identical examples with [matched schedules](../docs/material-choice.md), one using program declarations and one using measured geometry. This experiment maps ease to equality for prediction. The evaluator retains the original directed allowance.

For a candidate represented by a ray $w=(1,1)$, $(r,1)$ or $(1,r)$, project the proposed curve lengths $l$ to $w(w^T l)/(w^T w)$. In this experiment **Declared** denotes a learned decision with access to declarations only during training. It sums the probabilities of all operations that accept that pair of lengths at 3 mm and chooses the candidate with the highest sum. **Median** chooses the most probable role first and then its conditional median bin. Both use the same distribution. **Measured** uses the first decision with geometry supervision. The chosen lengths enter two panel balancing steps before the bounded final projection. All three share the Free vector proposal, isolating decision and supervision downstream of a common planner.

**Does choosing the most likely length pass preserve the instruction?** With the same image plans and raw vectors, [Declared improves T2 from 181 to 216](../docs/material-choice-results.md) over Free. Of this net increase, 29 passes come from T2 on incomplete matches. Verification rises from 115 to 120 (difference +1.0 percentage point, 95% contour bootstrap interval −0.20 to +2.27). Joint success falls from 60 to 56, cutting failures rise from 80 to 82 and stitch F1 falls from .7694 to .7633. Measured verifies 117 and Median verifies 116. All four verify seven of the 111 designs with training-unseen signed contours. We retain Free.

![Decoding under a common distribution](material_stages.svg)

On the [original 10,158 matched stitches](../docs/material-stages-results.md), switching from Median to Declared gains 80 projected length passes while losing 51 gather passes. Of the 42 removed gather commands with at least 90% predicted probability of gathering, 40 are true gathers. Probability mass dispersed over many multipliers can lose to a concentrated equality prediction. Fixed preserves Median's sites and directions and selects only the amounts. Count optimizes the sites as well, subject to Median's predicted number of gathers per design. Neither recovers the missing length performance on true gathers. These last two comparisons use intended cut lengths before closure.

We [restored high-probability gathers](../docs/protect-gathers-results.md) wherever the length decision had requested equality. Of 104 restorations, 42 had an original match. The longer side was correct on all 40 confirmed gathers, yet only two reached the target length. [Supplying the true multiplier](../docs/restored-amounts-results.md) or its nearest inverse-grid value brought all 40 within tolerance. Only one of the 35 affected designs verified. Under the exact multiplier, 31 designs lacked a complete match at projection entry and three others retained excessive length residuals. Here, numerical resolution was sufficient and the intervention affected too few of the requirements for a whole garment.

Choosing the multiplier that maximizes the predicted pass probability on the given side, [without selecting sites by reference](../docs/conditional-restoration-results.md), recovered one additional design under both policies. With low-probability gathers also suppressed, verification rose from 115 under Free to 121 and joint success from 60 to 61. The verification difference was +1.2 percentage points, with a 95% interval of −0.20 to +2.71 points when resampling contour groups. Panel IoU fell from .7410 to .7359, stitch F1 from .7694 to .7654, and cutting failures rose from 80 to 82. Both verified seven of the 111 training-unseen contours. We retain Free under the development decision rule.

**Can a gather edit change the measured outcome of an equality?** On identical Program drawings we kept the training lookup's operations and borrowed emitted gather ratios only where both agreed on the donor. This [exchange](../docs/shared-targets-results.md) raised local passes on gathers with a ratio other than 1.1 from 8 to 18 out of 2,463, even as correct instructions on those targets fell from 37 to 32. Whole-design verification remained at 73 of 500. Among 231 equality targets that switched local outcome, 200 involved a change in correspondence despite passing the fixed-map length test. Of those, 199 changed panel assignment. In 41 cases an assignment retaining the original incident panel matches tied the optimum within numerical tolerance. We retain these failures under the original evaluation. A change in global assignment can affect a seam whose own instruction is unchanged.

**Following the target instead.** In the 41 ties, [none of the displaced stitches](../docs/final-stitch-results.md) mapped to a reference seam with the same ordered sewing neighborhood across its whole component. Yet in 33 cases the original target was still supplied somewhere on the final drawing. Across all 14,266 requests, checking final assignment alone reduced the deficit of Emitted against Geometry with Procedure from 231 to 173 local passes. Emitted gained 198 passes over equality on identical drawings under this definition. Neither definition changed how many designs recovered every target.

## S3. Structural and numerical coverage

The 8B generators missed the complete signed sewing order on all 42 designs with unfamiliar panel multigraphs.

We checked whether these 42 graphs required unfamiliar [local panel structures](../docs/panel-inventory-results.md). For 40, an evaluator could select all needed panel cycles from at most two training garments if given the desired contacts and their order. A separate planner using named slots recovered four orders from the images. Even allowing the evaluator to choose among its 3,944 proposals recovered only 16 orders and one complete set of types and donors. Local coverage leaves both selection and joint operation prediction unresolved.

**Can shape recover missing decisions?** On the same Geometry drawings, a [reader using relative panel outlines](../docs/cycle-shape-results.md) recovered all operation types and donor sides on 139 designs, compared with 116 for Procedure. It gained 36 designs and lost 13. Of those 36 gains, 28 contained a gather with a multiplier other than 1.1. After applying the same training-based amount estimator to both readers, each recovered 87 complete programs at the 3 mm tolerance. This comparison concerns the instructions before execution.

Could a better calibration of the generated length ratio close the gap? We held the Shape decisions and the Contour ease values fixed. A [finite-sample bound](../docs/monotone-gathers-results.md) allowed the evaluator to choose any nondecreasing function of that ratio after seeing all reference multipliers. At most 90 of 500 designs could pass. Allowing a separate curve per garment raised the ceiling to 120. This identifies conflicts between designs for a shared scalar rule. It leaves open whether images or panel context can resolve them.

We then [estimated one multiplier per directed panel pair](../docs/gather-vector-results.md) using the input image and generated arc lengths. Choosing all multipliers together recovered 86 programs, the same count as choosing each separately with identical training weights. Relative to Contour, the joint estimate gained two and lost three (paired change −1, 95% interval −6 to +3). Among 45 failures attributable solely to gather amounts, 30 had a training garment with a compatible set of multipliers. The joint estimate recovered two of these 30.

**Can the drawing check its own instruction?** We [trained an interval predictor](../docs/arc-target-results.md) and used generated lengths to choose among its eight highest-ranked gather multipliers. On 48 eligible designs with nonmodal gathers, this lowered the median worst projected mismatch from 41.76 to 14.73 mm. Of the same 176 directed panel pairs, the count satisfying the generated length check rose from 26 to 58 while the count matching the independent reference fell from 36 to 28. Selecting a request to fit the current drawing can therefore improve internal agreement while losing the intended construction.

The [original geometric assignment](../docs/shape-map-results.md) gives a different test from cyclic correspondence. Shape recovered all roles on 109 Geometry drawings and Procedure on 97. Of 23 designs where Shape alone recovered every role, 13 could not satisfy the reference within the 10 mm motion budget. Five passed jointly. Procedure alone recovered the roles on 11 designs and also passed jointly on five. Both methods reached 71 joint passes with Contour and Tight, a paired difference of zero [−6, 6]. We reconstructed these verdicts by checking command identity against archived projections on role-perfect drawings. A role error already precludes joint success.

![Whole-design differences at each level of structural and numerical agreement](ordered_drawings.svg)

*The structural comparisons require one correspondence for all stitches. The geometric test uses the original predicted and reference shapes. In a sensitivity check we constrained panel assignment to preserve the entire boundary whenever possible, without using operation labels to select panels. Joint rose from 64 to 69 for Emitted and from 63 to 69 for Geometry with Procedure. All generated coordinates stayed fixed.*

**Can a common multiplier survive different subdivisions?** All 4,487 training groups with multiple gather stitches between the same directed panel pair shared a multiplier. A [shared visual estimate](../docs/interface-gather-results.md) reduced mean error from 30.22 to 26.67 mm against edge-wise prediction on 454 correctly directed nonmodal gathers. Hits within 3 mm fell from 68 to 64. Only 37 of 303 designs with a nonmodal gather had complete correspondence on Program drawings. Complete instruction recovery on those designs rose from two to three.

**Which seams did both generators recover?** We [paired predictions by reference edge pair](../docs/shared-targets-results.md). Of 14,266 requested seams, both generators initially matched 6,520, only Geometry matched 1,303, only Program matched 1,112 and neither matched 5,331. Both matched 52.5% of equalities but only 22.7% of gathers.

For a local pass we required the same ordered assignment after projection, agreement with the reference instruction and satisfaction of both the predicted and reference requests. On common targets, Program with Emitted gained 264 local passes and lost 388 against Geometry with Procedure (−1.90 percentage points, 95% design bootstrap interval −3.33 to −0.49). Across all requests the difference was −231 passes (−1.62 points, −3.42 to 0.17). Restricting evaluation to the 113 designs both generators matched completely gave a net gain of four passes on 1,666 seams. The whole-design verification tie therefore conceals a deficit on partially recovered designs. This local diagnostic does not penalize extra stitches or test cutting feasibility.

**How much can a finite vocabulary express?** On 42 designs with training-unseen panel multigraphs, we let the reference choose any consistent combination from a separate planner’s [dictionary of local panel masks and stitch bundles](../docs/ordered-dictionary-results.md). These 42 and the 111 above use different definitions of novelty. Preserving the cyclic order of sewn edges while ignoring free edges, the search recovered all 42 structures and 39 complete sets of operation types and donor sides. Assigning each bundle its class median left only three complete programs within 3 mm. Allowing one continuous scale per varying bundle recovered 34, the same count as independent scales at each varying position. A five-bit choice per varying bundle recovered 28. Keeping the full boundary order including free edges reduced these last two counts to 33 and 26. The bit cost excludes the structure and operation choices. The search measures what can be encoded with access to the answer.

We then [fixed the three image-generated Typed plans per design](../docs/scale-reader-results.md) and varied only the amounts. Across 500 images, five-bit prediction recovered 115, 115 and 116 complete ordered programs, compared with 117, 115 and 116 using equal training weights within each predicted class. Relative to the class median the mean gain was 0.60 percentage points (paired 95% image interval −0.60 to +1.80). On the 42 unseen graphs only four, four and three outputs preserved the sewn structure. None also recovered all operation types. Even perfect amounts would leave every one of these outputs incomplete.

To test whether a partial program could guide these decisions, we [trained a planner to fill in masked panel and seam choices](../docs/masked-plans-results.md). At inference, its most confident first-pass predictions supplied context for a second global solve. On 500 images this raised signed sewn-order recovery from 303 to 308 but reduced recovery of order and operation types together from 210 to 206. Complete programs increased from 109 to 110, below the original model’s 113. On the 42 unfamiliar graphs, 39 targets admitted correct directed operations if only predicted absences were fixed. Requiring the confident panel masks and link choices left 16. Of the 23 lost targets, 16 were already excluded by either family of choices alone. This last check forced retention of hints that the actual solver could revise.

We next [withheld each panel and its incident seam bundles together](../docs/panel-blocks-results.md) and recomputed every decision before solving one global cover. Random groups matched the number of votes per slot and the composition of each group. The two approaches differed on 46 discrete structures and 49 further sets of commands. Grouping by incidence gained no complete programs and lost one (110 versus 111 of 500).

Even a supplied plan leaves geometry unresolved. In a [separate diagnostic](../docs/witness-dimensions-results.md) we supplied an exact discrete plan on the same 42 designs. Only five recovered complete correspondence. Supplying reference rule values cannot repair the missing identities.

## S4. Can changing coordinates recover the intended instructions?

A complete stitch match pairs all panels incident to stitches one to one. We can therefore [bound program recovery](../docs/program-relabeling-results.md) without assuming any movement budget. Remove isolated panels and consider every isomorphism of the remaining panel multigraphs. Within each mapped panel pair, assign parallel stitches at minimum cost, charging one for each incorrect operation, direction or amount. A self-stitch can be reversed. No sewing edge participates in two stitches, so these assignments are independent across panel pairs. Minimizing their summed cost over panel maps gives a lower bound on how many commands must change for complete recovery. A positive cost rules out joint success for these fixed instructions. Zero need not be realizable by an actual drawing.

The distinction matters for the [Free generator with learned ease](../docs/joint-ease-results.md). Separate can issue equality or gathering. On the same 500 drawings, allowing Interval to replace equalities with directed ease raises joint success from 60 to 91. All geometry stays fixed, including the 115 verified outcomes. A control trained on measured lengths with matched class counts achieves 65 joint successes. The bound permits 117 designs under Interval. Of the 26 remaining opportunities, 23 lack complete geometric correspondence and three recover the program but fail other checks. On 111 training-unseen contours Interval already achieves all seven joint successes that its commands permit. The other 104 first proposals fail on stitch count (68), incidence among stitched panels (6), operation type (25), direction (1) or amount (4).

Changing the plan can also affect correspondence. Using [four proposals per design](../docs/four-free-plans-results.md) with Separate, reference selection raises multigraph coverage from 316 to 375, verification from 115 to 124 and joint success from 60 to 63. Each maximum permits a different selection. Requiring the full panel multigraph alongside joint success lowers 63 to 62. Matching every stitch can leave isolated panels unaccounted for. On the 42 novel multigraphs, 14 lists contain a correct graph, one yields a complete stitch match, and none verifies. These are diagnostic ceilings for this candidate set and reader.

## S5. One material parameter for multiple sewing lines

A [matched training study](../docs/typed-capacity-results.md) splits each structural option for a panel pair into vectors of sewing operations. All models pool the refined classes when choosing the graph. Typed learns the correct vector from the image. Marginal learns only the pooled structural class and uses the most frequent vector for each selected option. Shuffled learns a vector permuted within its structural option. These models can recombine training options but cannot create an arbitrary new local mask. Across three initializations on the same 500 images, Typed increased the fraction permitting full program recovery by 1.73 percentage points relative to Marginal (95% contour bootstrap interval +0.46 to +3.10). On 111 unseen contours the mean difference was zero. These comparisons concern the necessary condition in §S4.

We also [tested one consistent cyclic assignment](../docs/joint-command-choice-results.md) for all operations, donor directions and amounts. Holding the Typed plans fixed, replacing the training mode with the predicted commands increased complete instruction recovery by 1.53 percentage points (95% contour bootstrap interval +0.43 to +2.76). Requiring the entire boundary including free edges reduced the difference to +0.67 points (−0.19 to +1.66). With the same weights, choosing a single operation vector during graph selection instead of summing over alternatives added just 0.13 points on the sewn test. These outcomes precede coordinate prediction and projection.

The numerical vocabulary limits this model. For a fixed panel pair, structural option and directed role vector, we found 331 training groups with several varying parameters. In all 7,266 training occurrences the varying slots within each occurrence carried identical log amounts. This equality held in all 387 corresponding development occurrences across 152 garments. We therefore let one scalar govern these slots. Holding the generated graph fixed, we allowed the reference to choose a role vector and one of 33 positions along the leading direction of training variation, or its median. On unseen contours this increased the mean number of feasible programs from 5.3 to 20.0. Fixing the model's predicted roles reduced that count to 8.3.

![Relaxed program coverage for predicted and reference-selected instructions](bundle_axis.svg)

An image-conditioned ridge predictor for the scalar achieved only 4.0 on this stratum, the same mean as using the median. Across all 500 designs it averaged three fewer feasible programs than the median and tied a control that shifted the image only for predicting the amount. The representation can express more programs than the image model selects. The added capacity has yet to produce a gain in verified garments.

We also [coupled decisions across pairs of panels](../docs/forest-results.md). A maximum-weight forest of associations learned from training programs allowed exact joint selection of operation vectors on each generated graph. On the 500 development images it gained 5.3 direction-compatible programs per fit on average, with a cost of 143 fewer correct local operation and donor assignments per fit at named addresses. With these roles fixed, we selected amounts that passed together on the same training examples. This gained three feasible programs per fit over independently maximizing each bundle’s hit rate. Across the three fits, the nine gains came from four distinct designs. All four had training-seen contour signatures. These results concern compatibility under relaxed assignment.

## S6. Execution on each predicted graph

We [drew the outlines](../docs/native-forest-results.md) on the Typed and Marginal models’ own generated graphs using a common frozen contour model. On 500 development inputs, paired amount selection achieved joint success on 75, 73 and 78 garments across the three fits. Original Typed achieved 74, 72 and 78. Marginal with a training-mode instruction at each chosen connection achieved 72 in each fit. The paired method improved joint success by 8.20 percentage points over universal equality on the same graph, but only 0.67 points over Marginal with mode (95% contour interval −0.52 to +2.06). Compared with original Typed, cutting failures increased by 3, 3 and 5. We retained the original method.

The larger bottleneck was finding the right connections. On 111 training-unseen contour signatures only 4, 4 and 6 drawings per fit achieved complete correspondence. We [relaxed the correspondence and motion constraints](../docs/native-matching-results.md) to bound possible recoveries. Among 108 designs with an incomplete drawing in at least one fit, just two admitted a length-compatible reassignment of an incomplete prediction under the reference and emitted instructions.

To separate missing structure from incorrect instructions, we gave the reference a choice among 12 generated plans on each of the 42 training-unseen panel graphs. Nine designs admitted the correct cyclic sewing order and flips. Even allowing the reference to choose operation vectors and continuous amounts within the trained ranges, only seven admitted a complete program. This bound ignores coordinate feasibility. A separate search over 100,508 proposals from three planners admitted 17 complete programs with reference assistance. The seven tested readers recovered a complete program on just one design. The [supplement](structural_diagnostics.md) details the search, the image controls and the geometry checks.

We then tested whether an improvement in ordered programs leads to better drawings. An [image-conditioned reader](../docs/interval-neighborhood-results.md) chose the operation and amount with the most support among training intervals. It recovered 120 complete ordered programs per 500 inputs on average, compared with 112.33 for the original reader. Only 19 of the 37 newly correct programs across the three runs [passed joint verification](../docs/interval-drawings-results.md). Cutting failures increased by 13 and mean panel IoU and stitch F1 both fell. We kept the original reader.

**Do individual panels benefit?** We [checked every incident stitch](../docs/panel-stars-results.md) on panels with at least one ease or gather. Among the 111 unfamiliar designs, 104 had such panels. Across the three runs, 663 of 3,852 panel evaluations had every join and no extra join at the initial geometric assignment. Of these, 521 kept the same endpoints after projection, 89 also recovered every instruction, and 55 passed both length and cutting checks. The training mode passed 63. The paired difference in the per-design fraction was −0.31 percentage points (95% image interval −1.36 to +0.43). A local pass did not require the remaining panels to match.

![Progressive checks on target panels with ease or gathering](panel_stars.svg)

**Does local shading reveal missing pieces?** We [added a spatial image encoder](../docs/spatial-panels-results.md) to the discrete planner. Two equally sized models differed only in access to six fine-scale brightness channels. Among 828 reference panel instances on 42 unfamiliar graphs, the independent panel decisions omitted 63 with coarse inputs and 67 with fine inputs. After joint decoding both omitted 66. On all 500 images the fine model recovered two additional graphs but lost eight net complete ordered programs. These single-seed results give no support for adding these channels to the planner.

**Do recurring panel combinations affect coverage?** We [rebalanced the training examples within each local structural label](../docs/panel-context-results.md) by the presence of a second panel. On the 42 unfamiliar graphs the independent panel decisions missed 59 of 828 panel instances, down from 80. After decoding, the model selected all and only the correct named panels on 21 designs, up from 19. Sixteen of those 21 still had the wrong stitch count. Correct multigraphs fell from five to four, compared with three after randomly permuting weights within labels. Across all 500 designs the count of correct graphs rose from 308 to 318, while complete ordered instructions fell from 113 to 111. We stopped at the registered structural screen.

**Can a better search recover the sewing graph?** Keeping the predicted panels fixed, we [pooled compatible plans by named graph](../docs/cover-vote-results.md). On 42 unfamiliar graphs, 11 candidate lists contained an isomorphic match, but the primary vote selected only four, unchanged from the original. On all 500 images the vote preserved 318 correct graphs and 111 complete ordered programs. For diagnosis we then constrained every pair to its reference multiplicity on the 16 designs with correct panel names and incorrect stitch totals. All 16 admitted a feasible plan in the learned vocabulary. In 14, even 128 copies of the best correctly named solution would carry less weight than the original prediction alone at unit temperature. This score bound applies only to the specified names and scoring rule. It leaves other isomorphic assignments open.

**Where does a correct candidate disappear?** We [regressed pair multiplicities on image differences within identical training panel sets](../docs/within-roster-results.md). Over 500 inputs, selection corrected 17 graphs and broke 32. On the 42 unfamiliar graphs it gained three and lost three. We then supplied reference answers to check every archived alternative. Of 42 lists, 11 contained the right graph and ten preserved oriented sewing order. Only one contained a plan with every operation type correct. Its predicted instructions passed the amount test, but its free edge subdivisions differed. No modal instruction program passed on these 42. This limits what a different selector can achieve with the same candidates and readers.

![Availability of complete programs in the archived lists](cover_programs.svg)

*Each bar counts designs. The dark segment shows the original choice. The extension uses reference answers to search all archived plans for a witness at each level. The final check requires a common mapping for both the complete boundary and its instructions. Coordinates are evaluated separately.*

**Training with shared sewing positions.** Each panel mask and its incident stitch bundles must agree on whether an edge is sewn. We [transferred scores between these decisions](../docs/port-price-results.md) during training using the ratio of their predicted occupancies. Every feasible plan retained its total score under each transfer. The local normalizers changed, allowing the update to affect learning. The trained model gained 23 correct panel graphs and lost 17 compared with Typed on 500 images. Of the 23 gains, 20 preserved cyclic sewing order and flips, six had all operation types correct, and two recovered the full program. Complete programs remained at 113 overall. On the 42 new multigraphs the model recovered six graphs, against five originally and seven with a batch-average correction. We retained the original planner.

Local conflict counts alone can mislead this comparison. At fixed model weights, 20 such transfers reduced the original independent endpoint conflict count from 3,098 to 1,666 while leaving the relative score of every feasible plan unchanged.

**Matching the numerical treatment across generators.** We gave Geometry the same length estimator and directed correction in a [development comparison](../docs/symmetric-execution-results.md). With lookup roles, switching from Geometry to Program reduced joint passes from 71 to 64. Replacing the lookup with emitted roles on the Program drawings recovered four passes, reaching 68. The total difference against Geometry was nine gains and twelve losses (−0.6 percentage points, paired 95% interval −2.4 to 1.2). Verification fell from 80 to 78, T2 from 115 to 110, mean IoU from .6799 to .6713 and stitch F1 from .6227 to .6082. Among 113 designs with complete initial assignments under both models, each pipeline passed 63 jointly. Geometry alone had complete assignments on 28 further designs and passed eight. Program alone did so on 13 and passed five. Neither achieved a complete assignment on any of 111 unseen signed contours.

On those 111 designs, each generator produced the wrong panel count 66 times. After excluding rejections and differences in either panel or stitch count, six Geometry and five Program drafts remained. Of these, only three Program drafts had the target panel multigraph. The [structural diagnostics](structural_diagnostics.md#local-changes-and-initial-structure) examine how much of the initial structure a local replacement could preserve.

![Paired effects of the drawing and role source](symmetric_roles.svg)

*The first three rows compare single adapters. The final row uses both adapters, giving the Program reader a second image pass with Geometry's drawing fixed. All rows use the same length estimator and directed correction.*

This second pass increased joint success from 71 to 74 on Geometry drawings (four gains and one loss). Verification stayed at 80 (one gain and one loss). On both drawing sources, [every joint gain from the model's roles](../reports/continued_roles_paths.csv) occurred where lookup already passed independent verification. Only one of the four gains was shared across drawing sources. The improvement concerns which instructions were recovered, with little change to the number of drawings that passed the independent geometric checks.

**What would a perfect operation classifier buy?** We [fixed the numerical estimator and projection](../docs/masked-seam-results.md) on each 8B drawing. A joint success requires the correct operation and donor at every stitch. At those roles both downstream steps are deterministic. Giving the correct roles therefore sets a ceiling on joint success for this particular pipeline. Continued on Geometry and Emitted on Program each fell seven designs short of their respective ceilings of 81 and 75 out of 500. Keeping their roles and supplying the reference numbers instead gained 13 and 10 successes. The order reversed for the training lookup, where supplying roles helped more. These interventions use the reference and do not estimate autonomous performance. An estimator trained to reward accuracy over a range of tolerances improved complete instruction counts at 1 mm but lost four designs on each drawing source at the specified 3 mm threshold.

Could other seams in the drawing resolve those numerical errors? We [reweighted training examples](../docs/conditional-stitch-lengths-results.md) using predicted lengths at other directed joins, holding the operations and drawings fixed. At 2 mm each 8B arm gained two complete instruction sets. At 3 mm the same 77 Geometry and 72 Program designs out of 500 passed before and after reweighting. This screen checked the instructions alone, before projection.

## S7. Which recovered instructions can the drawing satisfy?

We [tested a second image generator](../docs/panel-role-projection-results.md) with named panel slots, predicted partners and continuous outlines. For each of three fixed fits we kept the 500 generated drawings unchanged across interventions. Counts below refer to 1,500 image–fit events. We averaged paired differences within each image before resampling 325 contour groups.

For each panel, we looked for a single training profile that agreed with the predicted operations and donors around its boundary. Each disagreement cost log(2) in the sum of class logits. An endpoint control could select a separate profile for each edge. Sharing a profile increased complete programs from 235 to 239. Only one additional drawing passed jointly. Each of the other three required at least 11.705 mm of movement in our linear model, above the 10 mm limit.

Holding these roles fixed, we estimated amounts by matching the two incident boundary sequences to training examples. Including surrounding roles increased complete programs from 270 to 273 but left the same 219 joint successes. The extra three programs required 18.941–20.628 mm. On the 111 unseen contours, only 14 of 333 generations had complete geometric matches. All seven recovered programs in this comparison exceeded the motion budget. These bounds concern the permitted deformation family and precede cutting and rematching.

![Fixed-drawing role and numerical comparisons](panel_role_projection.svg)

*Structure uses boundary connectivity. Context also uses predicted roles. Both improve joint success over Panel, but neither surpasses the original Typed reader. Context adds one cutting failure net and lowers mean stitch F1 by 0.00235 relative to Panel, failing both preservation criteria.*

**Choosing the instructions together.** On a fixed set of Joint Free drawings, we [selected training records](../docs/program-box-results.md) whose type, donor and continuous acceptance intervals were mutually compatible at every generated stitch. Maximizing the total weight of compatible records yielded 98 correct programs out of 500, compared with 95 for independent per-stitch selection and 94 for Typed. The same joint rule recovered 99 with shifted query images and 100 with uniform sampling and weights. It did not qualify for additional projection tests. These are pre-solve counts.

Of the 181 drawings with complete correspondence, 175 had common training records. With access to the answers, 124 of these could recover all instructions within a single retained record's intervals. Requiring agreement with every selected record reduced that bound to 95. The final readout recovered 94. Four other drawings succeeded via fallback. On 37 designs with both compatible and incompatible amounts at the correct roles, cosine ranking with the original image improved by 0.75 percentage points over using another image with identical generated structure (95% interval −3.99 to +9.17). The comparison leaves the contribution of these image features to numerical prediction uncertain.

## S8. Changing the initial outline

We tested whether a better initial drawing puts otherwise correct instructions within reach. For fit 1212 we [estimated a local shape distribution](../docs/local-shape-prior-results.md) from training panels with cyclically compatible seam positions. We aligned the closest 32 available panels by vertex order, after removing their centroids and normalizing their RMS radii. The decoder moves a query toward the local mean most strongly in directions of low training variance, then restores its centroid and radius. Conditioning the neighbourhood on predicted operations and donors yielded the same 85 feasible correct programs as conditioning on boundary structure alone. Only the former met the initial fidelity and coverage screen.

![Generation and projection with a local shape prior](local_shape_prior.svg)

*Paired counts on 500 development images. The generated partners and instructions are identical across rows. The 10 mm limit applies from each decoder's own initial coordinates. Relative to Free, the new decoder moved at least one vertex by over 10 mm on 455 designs.*

With predicted instructions, the revised drawings gained 14 verifications and lost three, a difference of +2.20 percentage points [0.43, 4.13] under paired contour-group resampling. Joint successes increased from 74 to 83. Mean IoU rose by .00484 and mean pairing F1 fell by .00144. The training mode also benefited, verifying 92 revised drawings against 88 for the predicted instructions. The geometric improvement does not establish that the learned instructions outperform this control.

Neither decoder verified a design among the 111 unseen contours. Only five revised drawings had complete initial correspondence. One satisfied its own requests, the reference lengths and T2 but retained a self-intersecting panel. The experiment therefore missed the specified criterion for testing additional fits.

How many of the other 106 unseen designs could a coordinate change recover? We [allowed arbitrary panel and sewn-edge correspondences](../docs/local-shape-prior-results.md#how-much-can-another-coordinate-decoder-recover) while preserving the generated partners. Fifty drawings had too few stitches and 26 too many. Six more failed the panel count or degree test. Among the remaining 24, 18 had incompatible operation types and five more failed the numerical requirement under every allowed map. At most one of the 106 could recover the full program with these partners and instructions held fixed.

Could the 76 stitch-count discrepancies simply reflect different subdivisions? [Joining adjacent stitches](../docs/continuous-contacts-results.md) that continue on both panels reconciled five totals. Two then agreed in signed sewing order. Neither recovered all directed operations. In 64 of the 76 cases the number of distinct external panel pairs differed.

We next [added co-occurrence scores](../docs/occupancy-tree-results.md) for panels and their contacts during structural decoding. On the 111 unseen contours, statistics from the 64 nearest training images raised multigraph recovery from 29 to 30. Statistics from the entire training set yielded 32. Neither added an independently verified design. For one [six-panel pattern](../docs/occupancy-execution-results.md) the global model recovered all instructions under a consistent renaming of panels and cyclic shifts of their edges. The shape-based panel assignment admitted no such alignment, even allowing all cyclic shifts. Only 12 of 20 stitches matched geometrically.

We then [replaced the vertex decoder](../docs/assignment-prior-results.md) with a model trained to disfavor panel assignments incompatible with sewing incidence, keeping the local shape estimator. On the six-panel pattern, only one of 720 panel permutations admitted the correct instructions and cyclic order. The shape matcher exchanged two panels relative to that permutation under both decoders. Imposing the compatible panel assignment allowed the ordinary edge matcher to recover all 20 stitches, at an additional summed Chamfer cost of 4.68 mm with the new decoder. We retain the independent match in all reported outcomes.

Across all 500 images, this replacement gained ten complete correspondences and lost six. Only one gain included every correct command, and it required over 20 mm of motion in the linear model. The number of correct programs feasible within 10 mm fell from 85 to 79 (−1.2 percentage points, 95% paired contour bootstrap interval −2.22 to −0.39). On the 111 unseen contours the new decoder yielded six complete matches, four correct programs and one feasible correct program. That drawing passed the sewing and cutting checks but lost three stitches when matched again after projection.

In an [exploratory solver test](../docs/assignment-motion-results.md) we minimized the largest vertex displacement and then the sum of displacements. Bounding all seam-line errors at 2.99 mm preserved correspondence on that case, but ten short ease seams failed the independent ratio check. Tightening only the internal ease bound to 0.99 mm retained all matches and passed both the independent checks and the generated instructions. Peak motion was 8.257 mm and IoU fell from .759 to .749 relative to the original projection. This gave one joint pass on the 111 unfamiliar contours and none on the 42 unfamiliar panel graphs. The failure on this same design informed the solver change, so this is an exploratory feasibility example.

The [two other planner fits](../docs/assignment-repeat-results.md) failed to reproduce this result on the motivating design or on any of the other 110. Neither fit recovered the initial correspondence on the motivating image. Of 12 complete outputs across both fits, six recovered all instructions, covering three distinct designs. Even at the original uniform 3 mm tolerance, each of the six needed more than 10 mm of movement in our linear model. In five, a single equality was sufficient to exceed the budget.

We explored whether [planning panel sizes](../docs/panel-scale-results.md) could place these drawings within reach of the local solver. We allowed up to 10 mm of isotropic resizing about each panel's vertex mean before the 10 mm projection. Selecting scales with a feasible future projection recovered one design in both fits. Minimizing immediate seam violations under the same size limits recovered none. The recovered design had 34 equalities. A subsequent control allowing 20 mm in one projection recovered that same design and one more with ten ease allowances. We therefore attribute no advantage to the staged method over direct projection.

On those two designs the predicted commands matched the training modes exactly. Executing equalities also yielded two verified designs but only one correct program. Supplying privileged declarations on the original drawings raised joint success from two to four distinct designs out of 111 at 20 mm. Across the two additional designs, each fit misclassified six of the twelve nonplain seams. Among those with correct types, four and five amounts respectively missed the reference tolerance. These post hoc controls isolate errors in the predicted instruction and leave the original 10 mm comparison unchanged.

## S9. Weightless sewing and body support

The [downstream study](manuscript.md#54-editing-export-and-assembly) compared both versions of each of seven generated drawings. It also simulated the seven corresponding original source patterns. Four garments in each arm fell below the procedural body.

We tracked the [highest opening](../docs/assembly-support-results.md) in each source pattern. Its median cut length was 845 mm. A closed loop that encircles the procedural torso without penetration within its cylindrical section requires at least 1025 mm. Only one opening still encircled the body at a mean height of at least 940 mm in the final frame. Temporary support through frame 59 increased that count to two. Substituting a neutral mesh with a nominal 843 mm waist, without support, reduced it to zero. Four garments fell completely on each unassisted body, with three falls in common. These diagnostics show why body dimensions and early retention alone cannot establish stable assembly.

Emitted had lower final 95th percentile absolute edge strain than Procedure on all seven designs. This was an exploratory observation among several diagnostics. At frame 40, before any complete fall, six favored Emitted. The sign varied during sewing, with three favoring Emitted at frame 20. Independent triangulations, incomplete drapes and selection on 2D disagreement prevent an inference of physical improvement.

**When does cloth first cross itself?** Six of the seven source patterns started clear and developed nonlocal triangle intersections before gravity. In a [controlled replay](../docs/assembly-forces-results.md), we retained the original virtual seam exclusions and varied the sewing projection and the body collider independently. All six crossed during sewing even without the body, despite a median mean seam gap of only 1.01 mm at frame 39. All six stayed clear without sewing, leaving a median gap of 231.37 mm.

![Onset of nonlocal cloth intersections and four controlled simulations](assembly_forces.svg)

*Left, first observation in the archived trajectories. Right, every frame was checked on each initially clear source pattern. Frame counts and gaps are medians across six designs. The seventh source already intersected at placement.*

With both sewing and body contact active, clearing velocity at every substep reduced the number of intersecting designs from six to one. The median mean gap rose from 23.14 to 125.14 mm. None reached half its starting gap. We could not establish a reduction in intersections at comparable closure. A small spatial gap and an intersection-free trajectory each fail separately as evidence of a successfully assembled garment.

We next [preserved the rigid component of each panel's velocity](../docs/assembly-forces-results.md#preserving-whole-panel-motion). All six reached half their starting gap. Two reached that point without an observed intersection, compared with three under the original dynamics. Neither rigid velocity nor translation alone kept any design free of intersections through frame 39 while closing to within 1 mm of its original mean gap.

We [traced the first substep that ended with a crossing](../docs/assembly-substeps-results.md) on each initially clear source with the body present. Of 14 intersecting face pairs, nine last became intersecting during integration and five during vertex–triangle correction. Of the nine, four received no direct vertex–triangle response. For four more, the response failed to separate the pair even in isolation. The [isolated replay](../docs/assembly-substeps-results.md#which-crossings-received-a-direct-response) therefore gives two reasons to treat a failed assembly cautiously when evaluating a 2D program. Crossings also occur on source patterns, and the same visible failure can arise with or without a direct contact response.

## S10. Which decisions remain after generating four proposals?

We [integrated the probability of a join meeting its receiver tolerance](../docs/seam-probability-results.md) over log length errors estimated on the training set. On the same four Joint proposals per development image, this changed 26 choices. Correct panel graphs increased from 316 to 322 out of 500 (nine gains and three losses). With the original training vote supplying each join's instruction, complete ordered programs rose from 100 to 102. An equal-length selector recovered the same 102 programs. Even a reference-assisted choice among these proposals could recover only 106 with the votes fixed.

On the 42 new multigraphs, eight designs had a proposal with the correct cyclic sewing order and flips. None also had all types correct. Allowing the evaluator to choose any type previously seen at each matching training address made seven of the eight reachable. This bound ignores direction and amount. On the original Joint proposal, choosing directed classes from nearby training examples using both image features and generated seam addresses improved full recovery from 100 to 107 across the 500 designs. Each cue alone also recovered 107. All seven additional successes were on familiar contour structures. These development checks leave two separate problems on new graphs. Most inputs lacked a proposal with the required order, and the predicted instructions failed even on the reachable subset.

**How many choices are missing?** For each panel slot and panel pair, we collected every local option emitted across the four proposals. We [minimized the number of choices outside these sets](../docs/option-distance-results.md) needed for one legal assignment with the target's signed sewing order. A change to absence also costs one if every proposal used the slot or connection. Recombination raised attainable orders from 350 to 363 on 500 images and from eight to ten on the 42 new graphs. Among the remaining 32 new graphs, 27 needed both new panel masks and new connection bundles. Twenty-five needed at least six decisions beyond those already proposed.

![Minimum new choices and stage-specific dictionary limits on 42 novel graphs](option_distance.svg)

*Each search uses the reference. The training dictionary admits all 42 orders but only three complete programs when numerical requests are fixed at training medians. The [continuous scale study](../docs/ordered-dictionary-results.md) raised the latter bound to 34. These limits concern different stages of the generator and do not measure drawing accuracy.*

**What if the generator spends the same four proposals on different choices?** We [normalized excess cost by the number of new choices](../docs/option-ratio-results.md) relative to either the first proposal (Base) or all earlier proposals (New). New increased attainable orders after recombination from 363 to 404 out of 500. Whole proposals covered 356 against 350 for the original sum and 370 for Base. On 42 new graphs, New covered nine as whole proposals and 14 through recombination. Base covered ten and 12 respectively. These comparisons use the same output budget and different search costs.

Of the 48 orders available only by recombining New's choices, 43 could be assembled from two proposals. Requiring one of these to be the first proposal reduced that number to nine. Thus a decoder that keeps its preferred proposal as the starting point and borrows choices from one alternative misses 34 opportunities even with perfect knowledge of the target. The other five require at least three proposals. These are coverage results before generating coordinates and commands.

We [exchanged one connected component of decisions](../docs/plan-exchange-results.md) between two proposals and ranked the resulting assignments by total image cost. We retained the original first proposal and selected three other distinct profiles without the reference. Allowing any pair recovered 17 of the 34 opportunities that exclude the first proposal. Across 500 designs this gained 17 orders and lost six compared with requiring the first proposal in each exchange (367 versus 356). It still trailed Base (370) and tied Base on new graphs (10 of 42). These figures measure whether a list contains the right order. All methods retain the same first choice.

**Would the right training example be enough?** For the 32 new orders that recombination missed, we [allowed one additional training design to supply any subset of its choices](../docs/option-source-results.md). Searching all 10,000 designs with reference access made 19 orders attainable. Restricting the source to the 64 closest training images made nine attainable, compared with one using neighbors of a different image. A blind selector scored a legal assembly by the sum across groups of the mean of its image probability and its frequency among neighbors. It recovered none of these nine. On all 500 images, ordered successes fell from 301 to 295.

We then gave the selector the best possible matching source and correspondence while keeping those scores fixed. On each of the nine, every correct assembly scored below a feasible competitor that borrowed nothing. Even allowing a separate convex mixing weight for each group left five cases strictly excluded. This limits what a better source selector can achieve with the same marginals. It leaves open whether evidence about a coordinated change can improve the ranking.

**Can a model pick one of the four proposals?** We [trained a selector on candidate lists](../docs/heldout-choice-results.md) from a separate planner fitted to 8,000 training designs. Of 2,000 additional training images, 1,343 yielded lists containing both correct and incorrect orders. On the original development planner's four proposals per image, selection changed on 29 of 500 designs. It gained six signed orders and lost four, +0.40 percentage points [−0.82, +1.68]. The 43 remaining images with an incorrect first choice and a correct alternative all retained the first choice. Only one of the six order gains recovered a complete program. With the instructions fixed for each candidate, full recovery rose from 100 to 101, below the seam-tolerance selector's 102. We did not advance this selector to drawing.

**Can a partial sewing structure recover the commands?** We [held out 1,600 training patterns](../docs/paired-traversal-results.md) and supplied their correct edge cycles and stitch pairs. A vote indexed by progressively longer traversals from the two ends of each stitch recovered all directed roles on 618 designs. Using only the shortest traversal and the complete component recovered 583. The named address vote recovered 680. After the numerical check, the traversal and named votes recovered 357 and 343 programs. Holding the named roles fixed and substituting traversal values only on agreed operations gained four and lost four. The higher original program count therefore did not transfer as a numerical improvement. These supplied patterns give no estimate of image generation accuracy.

**What happens when a generated boundary has extra free edges?** Number a sewn edge by its position among sewn edges from the same panel origin. Keep the panel name and stitch orientation. This preserves the lookup key when free edges are inserted, provided the sewn order and origin stay fixed. It drops gap information from the fallback. On [2,000 training holdouts](../docs/sewn-address-transfer-results.md), the change increased full programs on the first proposal from 369 to 400. It also helped when supplied with the correct structure (441 to 499). Pooling examples across related boundaries could contribute to the gain. [Adding the same labels at generated addresses versus supplied addresses](../docs/generated-address-training-results.md) yielded no net gain in complete directed assignments for either reader.

On [500 development images](../docs/sewn-address-development-results.md), the fixed change increased complete programs under a consistent signed mapping from 100 to 110 on the first Joint proposal. The original reader could recover at most 106 even with reference selection among four. Only one net gain came from the 111 unfamiliar contours. Neither reader recovered all types on any of the 42 unseen graphs.

On the [8B Geometry drawings](../docs/sewn-address-drawings-results.md), joint success rose from 63 to 66, while verification remained at 76 and cutting failures rose from 28 to 36. The fixed initial correspondence revealed [two different outcomes](../docs/sewn-address-failures-results.md). On 141 drawings with a complete match, the two readers each damaged 35 previously passing seams. On 333 drawings with incomplete matches, damage rose from 33 to 170. The remaining 26 drawings were rejected. A metric requiring complete correspondence gives both readers zero on every incomplete drawing and hides these losses.

On [Joint Free](../docs/sewn-address-joint-results.md), 11 structural gains yielded seven gains under the initial geometric map and three additional joint successes. All three already passed geometry verification with the original commands. Across all 500 designs verification fell from 78 to 77. A [whole-drawing fallback](../docs/sewn-address-backoff-results.md) allowed the change only when each modified command had an exact training key including both sewn degrees. It reduced the damaged seam count on Geometry to 67 but left an extra cutting failure and one fewer T2 pass relative to the original reader. None of the three streams passed its replacement criteria.

## S11. Can independently plausible panels work together?

We supplied the exact sewing plan to the [same drawing model](../docs/exact-witness-results.md) on the 42 unfamiliar panel multigraphs and 42 approximately count-matched familiar designs. This removes the need to infer connections. It lets us ask whether the model can draw panels that are recognizable individually and compatible at their joins. These experiments do not measure generation from an image alone.

**Retrieving intact outlines.** All 828 panel slots in the novel group had at least one training outline with the same cyclic mask of sewn edges. [Replacing each panel](../docs/panel-library-results.md) with the closest such outline by centered vertex distance reduced the number of designs failing the cutting check from 23 to 14. Complete geometric correspondence fell from five to four. The number of seams violating their declarations rose from 557 to 1,400 out of 2,194. Allowing the query to see the target outline improved complete correspondence to 14. Restricting that privileged query to the 32 nearest candidates to each predicted panel reduced it to six.

**Checking whether compatible choices exist.** For seam e joining panels i and j, let C_e(a,b) denote its directed residual in mm when i takes outline a and j takes outline b. A self-join uses a single candidate. We [minimized the largest residual](../docs/panel-library-compatibility-results.md) by testing a sequence of thresholds. Each threshold restricts which candidate pairs may be selected together. Intersect the restrictions of parallel seams, remove choices without a viable partner and branch on remaining alternatives. This gives an exact answer for the fixed candidate set and the supplied addresses.

| Choices allowed on 42 novel plans | Every seam possible separately | Every panel pair possible separately | All panel choices consistent |
|---|---:|---:|---:|
| 32 nearest, independent declarations | 4 | 3 | 0 |
| Also allow each original outline | 10 | 9 | 1 |
| Same extended choices, predicted requests | 38 | 38 | 24 |

The middle row rules out an explanation based solely on poor ranking. On 32 designs at least one seam had no candidate pair within tolerance even in isolation. On another nine designs the choices needed by different seams conflicted. The third row illustrates how often a model could satisfy its own requests while missing the target. The comparison ignores cutting checks and rematching. On familiar designs the corresponding whole-design counts with original outlines allowed were three and 27.

**Allowing continuous motion.** With the original [10 mm local solver](../docs/panel-library-motion-results.md) on the starting drawing, 34 of the 42 novel designs satisfied every predicted request. Only one of those 34 satisfied every independent declaration. Using the independent declarations directly in the solver gave two passes. Even allowing adjacent edges to move their common vertex inconsistently excluded 38 of 42 on that starting drawing. With training panels available before the 10 mm adjustment, this optimistic test excluded 19. A fixed selection minimizing the worst initial error still produced only two passes after solving. These tests use the supplied seam addresses throughout. They isolate a limitation of late correction under the specified controls and budget.

## S12. Can every requested length be attained simultaneously?

For the same fixed panel selections under independent declarations, individual edge intervals excluded 25 of the 42 novel plans. A [joint bound](../docs/panel-shared-motion-results.md) excluded one more. Two requests at a shared vertex were separately feasible but together required a residual of at least 3.95 mm. We found feasible displacements for all 16 other plans. Recomputing the length derivatives with a cumulative movement limit added 14 successes to the original two. Only three of these additional solutions passed cutting checks. Ten of the 14 selections already had cutting defects before adjustment. These results assume the designer supplies the correct seam plan and declarations.

## S13. Does better projection improve autonomous generation?

On 500 paired development images, we [tested the same iterative solver](../docs/guarded-autonomous-results.md) on the models’ own drawings and seam assignments. We accepted a replacement only if it met all requested lengths within budget and passed cutting checks. Program satisfied 171 of its own instruction sets, up from 156. Thirteen of the 15 additional cases lacked a complete correspondence and two had instruction errors. T2 increased from 108 to 110. Independent verification remained at 76 and joint success at 64. On Geometry with procedure lookup, joint success increased from 63 to 65.

A post hoc bound explains the unchanged joint count for Program. Only 67 outputs recovered all rules under the initial correspondence. On the three remaining failures, both independent edge intervals and replayed dual bounds exclude simultaneous satisfaction of the emitted commands. Holding the original drawing, requests, controls and 10 mm motion budget fixed, 64 is the maximum joint count attainable by endpoint projection on this development set.

## S14. Which panel choices are missing before drawing?

To test whether the generators supply complementary parts, we [recombined local sewing patterns](../docs/merge-stars-results.md) from the first Joint prediction and the two 8B drafts for each image. Each chosen panel retained the positions of all its sewn edges. Both ends of every connection had to agree on multiplicity, the ordering of parallel seams and their flips. The initial list limit of 256 combinations recovered 340 of 500 target multigraphs compared with 329 using intact plans alone. The reference picked any successful list entry. None of the 42 training-novel graphs benefited.

An [uncapped search](../docs/star-assignment-results.md) found one additional graph overall. On the 42 novel designs it recovered six graphs, the same six already available intact. Adding the next three Joint proposals raised coverage to 16, including 14 intact. We then allowed every predicted panel slot to represent any target panel with the same number of sewn edges, ignoring all stitch partners. Under this relaxation only 20 of 42 designs admitted a complete assignment. For each failure, a subset of slots had fewer compatible target items than slots even after accounting for absence. Thus 22 designs require new local choices before any rewiring can recover the graph. This limitation concerns the emitted proposals. It does not establish that the full model vocabulary lacks the required panel degrees.

## S15. Do new panel degrees permit new commands?

During [four-proposal decoding](../docs/degree-coverage-results.md), we rewarded previously unrepresented degrees at each panel slot. The lists contained a correct graph on seven additional images but lost four earlier hits. Every gain required a degree choice absent from the original list under anonymous reassignment. The four lost hits still admitted a degree assignment without any proposal connecting those panels correctly. The same 106 of 500 images retained at least one complete program with the training lookup. On 42 novel multigraphs the new and original lists each contained 14 graph hits, eight signed-order hits and zero complete programs.

Pooling both lists supplied a compatible sewing order for nine of the 42. We [minimized operation errors](../docs/order-command-distance-results.md) across proposals, admissible maps and two lookup readers, allowing either reader at each seam. On the nine designs at least 97 of 457 stitches had the wrong type. We [compared the permitted cut lengths](../docs/order-command-ranges-results.md) at each fixed reference receiver on a recorded minimizing assignment. On 76 of these 97 seams, even the closest predicted and reference lengths differed by more than 10 mm. Only two operations preserved both endpoints within 3 mm. The error count is a minimum over the specified alternatives. The length discrepancies describe the chosen assignments and can depend on ties.

## S16. What can a second generated draft supply?

On the same 500 development images we held Joint's first proposal fixed and [transferred instructions](../docs/cross-draft-contact-results.md) from a second, independently decoded 8B Program draft. We retained the Ordinal training lookup where no transfer was available. Reading a consistent emitted instruction between two named panels gave 191 designs with all types correct versus 174 for Ordinal, but only 105 complete programs versus 110. Inferring roles and amounts from the ratio of total raw arc lengths yielded 25 complete programs. The two policies have different coverage. This experiment costs an additional generator pass.

We [matched individual contacts](../docs/cross-draft-fields-results.md) only when multiplicities, permutations and flips agreed. Changing the instruction only when type or donor differed gave 106 complete programs, three gains and seven losses relative to Ordinal. The grouped 95% interval for the difference was −1.95 to +0.22 percentage points. Rotating compatible operation vectors between images gave 87. All 199 designs with incompatible signed sewing orders remained failures. These scores concern structural instruction recovery before geometric projection.

Even with a reference choosing between Ordinal and the complete transferred instruction, [selection per seam](../docs/cross-draft-choice-results.md) on a common map improved on choosing one reader per design by only one full program, from 117 to 118. The same per-seam search could recover all types and donors on 201 designs. How much new numerical information would close this gap?

We allowed extra values tagged as ease caps or gather multipliers. Each could be assigned to any subset of stitches already offering the correct role. We [minimized the number of new values](../docs/additional-material-values-results.md) under the 3 mm test on each reference receiver. Of the 83 designs with missing values, 28 required one, 43 required two and 12 required at least three. [Direct enumeration](../docs/two-material-values-results.md) confirmed the first two counts. Of the 43, 37 required two different gather multipliers. A pair with one slot per type allowed 150 full programs including the original successes, compared with 189 for freely chosen types. The search was given the references, the assignment and the new values. None of the 42 novel graphs had enough correct roles for any numerical intervention alone to succeed.

## S17. Predicting shared values and their locations

The ceiling of 189 in S16 assumes access to the target. We [trained a second-stage reader](../docs/learn-material-values-results.md) to predict the 3 mm hit indicator from a frozen image representation at each sewn address. For each proposed value the model estimates a vector of gains over the better original command at each seam, clipped below at zero. Given two such vectors $a,b$, their combined gain is the sum of their coordinatewise maxima. This equals half the sum of both vectors' entries plus half their L1 distance. We searched every pair on a fixed grid of 67 ease caps and 161 gather multipliers, including the option of leaving either slot unused. Each stitch could keep an original command or use a compatible proposed value. Training labels used the declared role, value and decoded training receiver. The original graph and both role offers came from the generators.

In a training-only check with supplied layouts, fitting on 8,000 designs and evaluating on 2,000 gave 507 complete programs compared with 498 for the lookup and 515 for training frequencies. After refitting on all 10,000 we evaluated the 500 generated first proposals. The adaptive pair raised full recovery from 110 to 115 compared with Ordinal, but selection from the original offers alone also gave 115. Each method gained five and lost five relative to the other (95% paired interval for the difference −1.19 to +1.27 percentage points across 325 contour groups). Training frequencies gave 116. At least one number was reused on multiple stitches in 308 images.

Allowing a reference to allocate the predicted values and original offers gave 129 complete programs. Holding the predicted roles fixed reduced this to 126. The [best decision to keep or replace](../docs/material-slot-acceptance-results.md) each assigned number could achieve 119 with a single compatible default. Of the seven remaining designs, five required placing a value on a different stitch, one required access to a second original number, and one could succeed either way. A [learned contextual model](../docs/material-slot-placement-results.md) moved values on 169 designs but recovered none of those seven. Its 112 complete programs fell short of the local model's 114. The broadest reference reassignment with these roles still gave only three full programs on 111 unfamiliar contours and none on 42 novel panel graphs. These comparisons concern program recovery before geometric projection. None qualified for the planned drawing comparison.

## S18. Sharing local evidence before graph selection

The numerical interventions in S17 could not address incorrect signed orders. We returned to the Typed planner and [tied scores for recurring local structures](../docs/recurring-structures-results.md) across panel locations. We added half the mean score from compatible options in other decisions, preserving the original score for each location. The additional linear operator has maximum absolute row sum at most one half. Adding it to the identity gives an invertible map. The intervention changes training dynamics while preserving the function class.

On the 42 development designs with novel panel multigraphs, matching local link patterns and operation directions raised graph recovery from five to eight and signed order recovery from four to six. Shuffling the shared groups within decisions also gave eight graphs. Ignoring operation roles during sharing gave ten. Across all 500 designs the directed variant gained two and lost eight complete programs compared with Typed. For each of the 42 novel cases, all four first proposals failed to recover the complete set of operation types under a common signed mapping. No method was advanced to a drawing comparison on this evidence.

A [target-assisted search](../docs/conditional-role-limit.md) could choose any feasible structure from the full dictionary, retaining each model's first command vector for every possible bundle. It recovered all directed roles on at most 11 of the 42 for any one model. Allowing the search to select within the first two vectors per bundle raised Directed's ceiling from nine to 26. Training frequency alone allowed 27. Even with unrestricted role selection the fixed training medians allowed only three complete programs. These are limits on candidate coverage with access to answers.

## S19. Joint selection around a panel boundary

We [trained two transition tables](../docs/boundary-transitions-results.md) for consecutive sewn edges that belong to different panel pairs. One table covers touching edges and the other covers gaps of unsewn edges. States express a command from the current panel's viewpoint. A single variable chooses a vector of commands covering all parallel stitches in a pair. We trained on 10,000 patterns by conditional likelihood given the other true vectors. At inference we maximized the joint score exactly over the first two predicted alternatives at each pair, retaining cycles.

On Typed's generated structures, the new policy gained five and lost six complete sets of directed operations on 500 development images. The paired difference was −0.2 percentage points (95% interval −1.52 to +1.09 across contour groups). Full programs fell from 113 to 111. A second planner, Directed, also lost one net directed program. Neither recovered any complete directed program on the 42 novel graphs.

The [structure and command comparison](../docs/cross-structure-menus.md) gave the reference control of each decision separately. Keeping Directed's first structure allowed zero of the 42 with its top two command vectors per bundle and four with every vector. Choosing among four generated structures raised those limits to one and six. The 26 and 39 attainable with the full structural vocabulary in S18 therefore require substantial changes to structural generation. Fixed medians further limit numerical accuracy.

## S20. Training on exchanged sewing structures

We [exchanged a connected set of panel and sewing decisions](../docs/exchanged-training-results.md) between two training examples, requiring both products to satisfy the coverage equations and retain every local operation vector with its structural option. Both new named graphs had to be absent from the original training catalog. The 2,036 disjoint pairs produced 2,720 distinct named graphs. In six of 18 epochs we replaced the participating rows with their mixtures, holding all other labels and optimization steps fixed. We used a linear map from training graph indicators to image features to estimate a corresponding feature change.

![Whole graph recovery by original and synthetic training exposure](exchange_results.svg)

The model recovered 325 panel graphs on 500 development designs compared with 308 for the original fit. Permuting the channels of the added change gave 323. The difference from the original split into 19 net gains on familiar graphs and two losses on the 42 novel graphs. Five novel graphs occurred in the exchanged rows up to panel renaming. On the remaining 37, the original fit recovered three and the new fit one. We found no basis to attribute the overall gain to correct visual simulation of a sewing edit. The result concerns discrete proposals before drawing.

## S21. Can a visual prediction correct the generated structure?

We [searched up to two compatible edits](../docs/visual-residual-results.md) from the original Typed proposal. Each edit transfers a balanced set of local decisions from one of 64 training neighbors. Disjoint edits preserve the linear edge coverage equations. The score combines the original planner cost with half the squared error between observed features and the features predicted from the candidate graph, whitened by a regularized estimate of the training residual covariance. Each candidate receives its own predicted operation vectors. We checked the selected scores against direct calculation.

![Available and chosen sewing structures on 42 new graphs](edit_pool.svg)

On all 500 designs this score corrected 15 graph errors and introduced seven (+1.6 percentage points, 95% contour-group interval −0.20 to +3.62). Of 37 original errors on novel graphs, 23 lacked a correct graph among the candidates. On all 14 remaining cases a wrong graph had a strictly better score. The exact target graph itself explained the input features better than the original wrong proposal in only 17 of 37 under whitened error.

An [independent ranking model](../docs/learning-edit-choice.md) learned from a separate planner's errors within the training split. Across 767,897 candidate proposals for 2,000 training inputs it found 1,747 lists with both correct and incorrect panel graphs. On the same 167,584 development candidates, the learned model recovered 311 graphs versus 316 for the fixed score and 308 for the original. It recovered the same five novel graphs as the original. Even with a reference choosing the best generated plan for each endpoint, the 42 novel designs allowed 19 correct graphs, 16 signed sewing orders, one complete directed role program and zero complete numerical programs. Ranking alone cannot supply the missing construction instructions.

## S22. Edge roles before partner selection

We [predicted a seven-way distribution](../docs/edge-contracts-results.md) at each possible sewing position, conditional on its use. An assignment of compatible roles to all edges of a proposed bundle has a probability under the product of these distributions. We summed over training-observed assignments and added half the log probability to the bundle score. The same probabilities select a directed operation vector. Separate used the same supervised endpoint loss but kept this term out of structural training and decoding.

![Structural and instruction matches before and after role interventions](edge_roles.svg)

On 500 images Coupled recovered 321 graphs compared with 315 under Separate (+1.20 percentage points, 95% contour-group interval −1.71 to +3.98). It recovered 116 complete commands within 3 mm compared with 110 (+1.20 points, −0.18 to +2.60). Permuting training instructions within each structural option reduced the number of complete directed role assignments from 204 to 137. On 42 unfamiliar graphs Coupled recovered six graphs compared with eight under Separate. Neither recovered a complete numerical program there.

A [reference-assisted diagnostic](../docs/contract-rank.md) kept each endpoint's probabilities but swapped the winner with the correct role wherever it was wrong. Of 81 new complete sets of directed operations, 72 were on already correct graphs. Among unfamiliar graphs, correcting every such ranking recovered seven graphs. Switching to a different incorrect label at those same sites recovered eight. Both changes use the reference. These results motivate separating the question of material allocation from the evidence that an additional panel must be present.

## S23. Releasing local boundary and stitching restrictions

We [generated the state of every possible edge](../docs/atomic-edges-results.md) as absent, free or sewn. Each individual stitch receives a symmetric score from the log probabilities of choosing it at its two endpoints. The solver chooses contiguous panel boundaries and disjoint stitches. Keeping the weights and images fixed, we first required training-observed masks and joint stitch groups, then released the groups, then released both restrictions. The model still uses named panels and the 2,318 individual stitch alternatives from training.

![Effect of releasing local restrictions](atomic_edges.svg)

The number of matching panel graphs fell from 307 to 244 to 197 on 500 designs. Removing both restrictions gained three graphs and lost 113 (−22.0 percentage points, 95% contour-group interval −26.63 to −17.23). Of the 113 losses, 103 retained the correct panel roster under both policies. In 89 of those designs the number of seams became incorrect. Only ten of the 89 recovered a signed sewing order under synchronized seam contraction. Even among those ten, eight contained at least one reference run with a change of instruction, donor panel or amount.

At fixed names and edge positions, the expanded vocabulary could express 496 target structures compared with 495 before relaxation. Its 272 proposals containing locally new combinations yielded no complete contour matches. The individual-stitch model with true operation supervision recovered 81 full numerical programs versus 70 with marginal training and 52 with shuffled operations. All three recovered zero on the 42 unfamiliar panel graphs. These tests concern discrete generation. They provide no independent evidence of a geometric improvement.

## S24. Predicting how many stitches connect each panel pair

A pair of panels may meet along several edge segments. We [predicted contact and conditional stitch counts separately](../docs/join-counts-results.md). For each positive count, we normalized the weights of all subsets of that size before enforcing disjoint endpoints. The training labels admitted multiple positive counts for 47 of 202 panel pairs. We kept the original image-based edge scores, operation readout and training vocabulary of individual stitches.

![Image prediction and progressively supplied reference information](join_counts.svg)

Against training frequencies with identical contact odds, predicting counts from the image gained 47 correct panel graphs and lost one on 500 designs (+9.2 percentage points, 95% contour-group interval +5.64 to +13.26). Complete numerical programs increased from 78 to 99. Both methods recovered exactly the same six graphs, three signed orders and one complete program on the 42 unfamiliar graphs. The planned generalization criterion failed.

In a separate diagnostic, supplying the full panel graph, boundary lengths and sewn positions yielded nine signed orders on the 42 designs. Ignoring flips raised this to twelve. Supplying correct partners and flips left 40 feasible designs. The model selected all directed operations correctly on six. Reference-guided selection among the available labels at fixed addresses could recover 36 complete sets of directed operations, but only three programs met every numerical tolerance. Of 498 gathers on those 40 designs, 398 had a compatible operation and donor but no stored value within 3 mm. This limits what a more accurate correspondence predictor can achieve with the current numerical representation.

## S25. Using neighboring stitches to choose partners

We held the generated panel graph fixed, including the number of stitches on each pair of panels. The [new decoder](../docs/sewn-neighbors-results.md) can change the length of the discrete boundary, the positions to be sewn, their partners and flips. On each panel a stitch endpoint predicts the next sewn endpoint around the boundary. A mixture with its marginal occurrence rate keeps unseen transitions available. A sparse integer program selects the stitches and rewards observed transitions only when no selected endpoint lies in the open interval between them.

![Image generation and the separate experiment with supplied sewing positions](sewn_neighbors.svg)

On 500 generated graphs the original model recovered 242 signed orders. Adding endpoint frequencies gave 250, shuffling training successors within each panel gave 231 and using the true training adjacencies gave 288. Against the original model this gained 47 orders and lost one (+9.2 percentage points, 95% contour-group interval +6.33 to +12.45). The number of full programs rose from 99 to 111. On the 42 unfamiliar graphs only six graphs were correct. Signed orders rose from three to five and the full count remained one. With supplied graphs and sewn positions, correct orders rose from nine to 21 on those designs. This assisted comparison concerns partner assignment only.

In a follow-up we applied the frozen scorer to the panel graphs proposed by Coupled. The cyclic score raised the number of signed orders from 256 to 309 on those graphs. Coupled's original planner recovered 308. Against that planner we gained seven complete programs and lost ten. Of 89 transferred proposals using a new mask or new local stitch combination, 42 matched the signed order, ten matched all instructions and none recovered the complete discrete contour. We therefore retain the local finding about adjacency without claiming a broader range of correctly generated designs.

## S26. Choosing free edges on correlated panels

We held fixed the generated panels and the ordered stitches of S25, including flips and predicted operations. We changed the free edges between stitches and reassigned the absolute edge addresses by their rank in the sewing order. The [boundary experiment](../docs/free-positions-results.md) first used the frequency of each layout given the ordered partner names and flips. This recovered 182 exact contours on 500 images, compared with 170 for the original layout. Adding the direction and type of the predicted operations yielded 181. With reference answers, choosing a layout from the training dictionary for each panel could recover 295. Of the 114 additional recoveries relative to the role-conditioned layout, 87 would require changing multiple panels.

![Free-edge decisions with image evidence and separate reference-assisted limits](free_positions.svg)

For panel pairs with correlated layouts in training, we used identical image regression weights to score the two layouts independently or as a pair. Joint prediction recovered 191 contours versus 185 for independent prediction, with six gains and no losses. Restricting independent decisions to the same set of observed pairs gave 186. All six gains were on familiar contours. The 42 unfamiliar graphs yielded three exact contours under both visual rules and zero complete geometric matches after projection.

Using the same coordinate model and predicted commands, joint prediction gained four verified designs over independent decisions and lost none (76 versus 72, +0.8 percentage points, 95% contour-group interval +0.19 to +1.67). Two of the six additional exact contours became verified full programs. The simpler partner-frequency layout verified 78 designs. This comparison supports a local role for pair scoring without establishing a better overall generator.

On the joint layouts, projection to equality, a training mode or a predicted operation verified 62, 80 and 76 designs respectively. Requiring full instruction recovery and execution in addition gave 35, 62 and 74. Predicted operations gained 12 verified full programs over the mode without a loss, but gained only three verifications and lost seven when the instruction requirement was removed. These comparisons reuse development images and the same raw drawings within each layout. They cannot decide the reserved test of separately trained generators.

## S27. Conditioning stitch counts on the presence of both panels

When a garment has no sleeve, it supplies no observation of how a sleeve would attach. We trained an image predictor of stitch counts on examples containing both panels and compared it with one that treats missing operands as zero contacts. Both use the same generated panels. With combined image kernels, the conditional predictor recovered 325 complete multigraphs versus 306 on 500 development images. All 16 infeasible assignments remain in its denominator. The [study record](../docs/contact-image-results.md) separates the initial projected features from the corrected spatial inputs.

![Instruction recovery for predicted contact graphs and two diagnostic subsets](contact_programs.svg)

The conditional predictor gained 28 signed orders and lost nine. Of those 28 gains, three recovered all numerical instructions and two passed verification with the full program. Even with reference selection among 324 proposals on 42 unfamiliar graphs, the decoder recovered only eight orders and no full programs. Grouping operations by panel pair and transferring numerical values between readers did not improve whole-program recovery.

On the same conditional drawings, predicted instructions yielded 77 verified full programs versus 65 for the training mode, a gain of 12 with no loss. Geometric verification alone favored the mode by three designs (85 versus 82). Relative to the earlier Coupled generator with the Partners layout, mean IoU and stitch F1 dropped by .0259 and .0243. Rejections accounted for .0225 and .0199 of these drops. The original generator remains the comparison method.

## S28. Testing whether the stitched edges need to turn

For the 78 Coupled designs with exact contours and instructions from S27, geometric matching lost ten before any projection. Fixing the panel assignment returned by the geometric matcher excluded the correct signed cyclic structure on all ten. Among the other 68, thirteen failed T2. In these thirteen cases, even reference declarations had no feasible solution under the original fixed-direction closure constraints within a 10 mm L1 displacement per vertex. Only three were excluded by the looser bound that lets the endpoints of each seam move independently and retains normalized curve shape.

We allowed the chord of each stitched line or Bézier curve to rotate. A Bézier control stays at a fixed complex coordinate relative to its chord. Its displacement depends linearly on the endpoint displacements. Bounding the displacements of all controls bounds the entire curve. We linearized length at most five times, rechecked the nonlinear residuals and accepted only complete solutions of the predicted requests. Both the fixed-direction control and this alternative used the same initial drawings and the same total movement bound.

The [rotation experiment](../docs/turning-seams-results.md) yielded 166 designs satisfying their own predictions, compared with 157 for the fixed-direction control and 152 for the original decoder. Only two of the thirteen T2 failures became verified full programs. Across all 500, verified full programs rose from 75 to 77 and cut failures rose from 67 to 68. The acceptance check guarded against a new defect relative to the raw drawing. A cut defect corrected by the original solver could persist in the alternative. We retained the original solver.

## S29. Choosing between two drawings of one sewing program

We held the Coupled panel graph, Partners layout, curve tokens, signed stitch addresses and commands fixed across two coordinate heads. Free balances outgoing edge vectors around each panel. Direct predicts vertices. Each head uses the original projection with 10 mm of motion from its own initial drawing. For a selected rule list we keep Free unless it fails its own instructions and Direct both satisfies them and passes the cut check. This selection uses no reference data.

![Separate interventions on coordinate choice and rule execution](placement_choice.svg)

The [choice experiment](../docs/placement-results.md) selected Direct on 70 of 500 images. Verified full programs rose from 75 for Free to 86 for the choice (+2.20 percentage points, 95% contour-group interval +0.88 to +3.84). The policy preserves existing full-program successes by construction. It recovered all eleven additional successes available from Direct, ten among the thirteen T2 failures in S28. Mean panel IoU changed by −.000232 and stitch F1 by +.000808. Neither head recovered complete correspondence on the ten geometric assignment failures. Only one of 111 unseen contours and none of the 42 unseen graphs yielded a verified full program.

Choosing by equality and then executing the predictions recovered 85 verified full programs. Choosing by predicted instructions gave only one more. On the same drawings chosen by predicted instructions, switching execution from the mode to predictions increased the verified full-program count from 71 to 86. Independent geometric verification alone gained six and lost seven. The development evidence supports complementary coordinate predictions and better recovery of intended requests. It leaves the geometric benefit over the mode uncertain.

## S30. Does joint shape prediction restore correspondence?

For similar generated panels we estimated the covariance of their centered vertices using up to 64 neighboring training pairs. We held the predicted slots, edge masks, curve tokens, stitches and commands fixed. Over the 500 Direct drawings, complete matching rose from 176 to 191 using the paired covariance. Independent marginal updates yielded 178, and shuffling the pairing within each neighborhood yielded 174. The number with a complete match, correct commands and a feasible linear projection rose from 85 to 92. This screen starts the 10 mm budget at the newly predicted coordinates. A vertex could move by as much as 401.346 mm in L1 distance during prediction.

Only one of the ten assignment failures from S29 recovered, below the required two. Greedy selection had already allocated a member of 16 of the 21 conflicting pairs. We stopped the [shape experiment](../docs/shape-execution-results.md#s30-jointly-drawing-similar-panels) before nonlinear verification.

## S31. Does a correct program require a different drawing?

We crossed the lists reported in S29 with the projected coordinates, keeping the original drawing choice and initial correspondence fixed. A full success requires independent geometric verification, a correct list and satisfaction of every reported request within 3 mm.

![Mode and predicted requests crossed with their projected coordinates](shape_execution.svg)

Eleven of the 15 additional verified programs in S29 already met the predicted requests on coordinates obtained with the mode. The remaining four needed both changes. The [increment from execution](../docs/shape-execution-results.md#s31-holding-the-commands-fixed-when-evaluating-execution) was +0.80 percentage points (95% contour-group interval +0.19 to +1.68), short of the prespecified five designs. Independent geometric verification fell by one. With the predicted list attached throughout, projecting for equality recovered 65 full programs, projecting for the mode recovered 82 and projecting for predicted requests recovered 86. The small difference against the stronger baseline limits the claim for unedited designs.

## S32. Editing a drawing that already satisfies its instructions

We tested four size changes per stitched panel on 90 independently verified drawings selected and projected with the mode. The remaining 410 images yielded no verified parent for this comparison. We fixed the correspondence, applied identical changes to each policy and checked 1,812 proposed edits against the original independent declarations. The mode approved 240 of 250 valid edits with no false approvals. Predicted commands approved 242 but also allowed six invalid edits. The mean paired change in error per parent was −0.23 percentage points (95% contour-group interval −1.49 to +1.04).

In the [edit analysis](../docs/placement-edit-results.md), all six false approvals occurred on drawings that satisfied the predictions before the edit. They shared one contour group. Across these edits the predicted list permitted ease where the reference required equality nine times, gave the wrong direction six times and the wrong amount eleven times. Verifying an initial length cannot establish that the permission is valid for a later edit.

## S33. Storing a supported allowance before the edit

We compiled a single list of requests before evaluating any edits. Where the mode required equality and the model proposed ease, we compared the two cyclic boundary neighborhoods against 10,000 training programs, ignoring panel names. Each training design contributed its smallest matching allowance, with zero for a different kind or donor. We required at least 20 designs and capped the proposal at the largest amount supported by at least 95% of them. This retained 26 of 154 proposals. The upstream generator still uses predicted panel slots.

![Error counts on the same edits and verification of the same initial drawings](compiled_allowances.svg)

In the [edit test](../docs/compiled-allowance-results.md#primary-edit-test), the stored list recovered six additional valid edits over the mode, with no false approvals. Mean error fell from 1.06% to 0.23% (paired difference −0.83 percentage points, 95% contour-group interval −1.81 to −0.17). Five of 36 groups improved and 31 tied. The two-sided exact sign test on non-tied groups gave p = 0.0625. Keeping the full predicted amount after checking direction and kind gave the same decisions. The edit result therefore gives no evidence that clipping the numerical allowance helped.

## S34. What changes when we execute the stored list?

We fixed the S29 mode choice of drawing for all 500 images. The [compiled projection](../docs/compiled-allowance-results.md#s34-executing-the-same-stored-list) changed the mode list on 25 drawings and the final coordinates on 23. Independent verification passed on exactly the same 90 designs. Full programs rose from 71 to 79. All eight gains were also present when we attached the new list to the mode coordinates without solving. The original predicted list recovered 84 full programs with 87 verified geometries. A stored permission can matter when the user changes a panel even if executing that permission adds no verified design at generation time.

## S35. Can predicted connections be recombined?

Among 500 development images, 42 have panel multigraphs absent from the training split. Ten of the 42 had a correct graph among the original proposals. An exact search allowing panel renaming found that 15 could be assembled from the predicted contact counts. The other 27 require additional choices even with perfect selection.

## S36. Which combinations survive a fixed proposal budget?

Within 64 candidates per image, prioritizing familiar local neighborhoods retained all 15 attainable graphs. Five were first choices. Decoding stitch order on all correct graphs gave ten designs with correct signed order, two with all operation types and one with a complete program and exact cyclic positions. The reference identified the graph hits for this diagnostic.

## S37. Can an image choose the recovered program?

![Graph selection and execution on 42 unfamiliar panel multigraphs](graph_selection.svg)

The image reader for whole panel neighborhoods improved first choices from 321 to 336 on all 500 but fell from six to two on the 42. We kept the original predictor. Both coordinate heads could execute the one complete program, which the reader ranked 13th. The training mode also passed the geometric check on that candidate. This [diagnostic](../docs/contact-recombination-results.md) uses the same procedural source across splits. It leaves generalization beyond the component library open.

## S38. Changing missing stitch counts

![Local changes under a fixed cap and at matched output counts](contact_substitutions.svg)

The [local substitution test](../docs/contact-substitution-results.md) introduced counts absent from all previous predictions on the same image. On the 42 unfamiliar designs the new pool gained two correct graphs and lost one at a cap of 64 per design. Matching actual output counts erased the gains. A post hoc check kept every previous proposal and used only vacant slots. It recovered 17 graphs and 12 signed sewing orders, with no additional complete program.

## S39–S41. Separating command assignment, selection and numerical coverage

Among those 12 order-correct designs, keeping the existing types but allowing arbitrary reassignment left at least 45 errors. A reference selecting from the decoder's original options could recover all types and donors on nine designs, yet only one also met the numerical criterion. Pooling options across edge indices and allowing all training values plus their median raised that upper bound to 12. With seven quantiles per address and role, pooling reached only four. These [command diagnostics](../docs/contact-substitution-results.md#s39-can-a-different-seam-assignment-restore-the-intended-types) use reference selection twice and omit geometry. They establish neither blind prediction nor independent verification.

## S42. Blind selection from training values

We [tested a single image-conditioned choice](../docs/visual-seam-vote-results.md) on every development design. Local neighborhoods weighted the votes of seams from visually similar designs. All readers used the same generated boundaries, addresses and starting coordinates.

![Design-level verification with visual retrieval and controls](visual_seam_votes.svg)

Pooled recovered 90 more commands than the original predictor at matched pairs. Of these net gains, 81 occurred on designs with incomplete correspondence. It recovered fewer gather instructions. Joint success changed from 84 to 85 designs, with four gains and three losses. The 95% paired contour-group interval was −0.66 to +1.07 percentage points. The new reader failed the replacement criterion. The original predictor remains the comparison method.

## S43. Voting for the operation before its amount

[Separate voting](../docs/separate-role-vote-results.md) correctly identified 878 of 1,300 matched gather types versus 552 for Pooled. Complete lists fell from 91 to 83 of 500. Retaining Program's roles and changing only amounts gained 55 correct commands but lost one complete list in net terms. Neither arm advanced to a new solve.

We then gave a diagnostic selector access to the reference on the same generated drawings. Choosing among 15 complete lists could not increase joint success above 84 on the fixed Program solution. Choosing instructions independently for every stitch raised the upper bound to 86. Only 87 of the drawings passed geometric verification. This limits selection on those fixed coordinates.

## S44. Projecting the correct requests

[Transfer the independent declarations](../docs/declared-projection-results.md) only on the 179 completely matched drawings. Keep the other 321 failures in the denominator. On the S42 raw predictions chosen with Mode, 84 of 500 passed jointly with Program. Substituting the reference on the existing solution raised this to 87. Solving again within 10 mm raised it to 115. All 15 recoveries on the 40 amount-only errors required new coordinates. This diagnostic uses privileged information.

## S45. When independent edges cannot reach the intended lengths

Of 64 remaining failures on fully matched drawings, two passed the linear screen. Of the other 62, [36 had a stitch outside the length bounds](../docs/declared-projection-results.md#s45-why-did-64-fully-assigned-drawings-still-fail) even with independent 10 mm motion of endpoints and controls. A different raw drawing could address errors beyond this local budget. No unfamiliar graph had complete correspondence.

## S46. Selecting panel coordinates from predicted instructions

![Privileged diagnostics and blind choices](projection_gap.svg)

The [blind selector](../docs/panel-source-choice-results.md) chose between two image predictions independently for each panel under pairwise length restrictions. Program accepted ten mixtures. Seven lacked complete correspondence and two had wrong commands. Joint successes rose from 86 to 87. Even allowing the geometric assignment to change, increasing the eight-trial limit could recover at most three additional designs under these two sources. None of the 42 unfamiliar graphs allowed the right incident instructions on every panel under arbitrary edge permutations.

## S47. What does the training vocabulary cover?

For the 42 unseen multigraphs, training covered all 1,403 positive panel-pair multisets of directed operations. Requiring the whole neighborhood of each panel to occur in training covered only 32 designs. [These counts](../docs/typed-pair-results.md) use panel names and omit numerical settings, edge order and absent contacts.

## S48. Predicting the operation multiset before ordering stitches

Keeping Coupled's image-predicted graph and replacing its operation multiset for each pair raised directed graph recovery from 196 to 213 of 500. The gain was 31 designs with 14 losses (+3.40 percentage points, 95% paired interval +0.75 to +6.32). A consistent bijection must respect all pair multiplicities and donors between panels. With a separately predicted panel roster, first marginalizing over types to choose a count recovered 216 directed graphs. Taking the highest scoring bundle in a single step recovered 212. Both approaches recovered the same two [unfamiliar directed graphs](../docs/typed-pair-results.md#s48-what-does-the-image-tell-us-about-the-operations). These comparisons precede edge assignment.

## S49. Restoring the addresses and amounts

![Binding the same two readers on generated panel graphs](bound_roles.svg)

Using the Coupled graph, [binding the predicted multisets](../docs/bound-role-results.md) gave 201 complete cyclic role matches versus 188 before. Once amounts were included, we recovered 109 full programs versus 113. Independent verification with correct, satisfied instructions fell from 75 to 72. On the count-first graph, the corresponding changes were 193 to 203, 115 to 112 and 77 to 75. We retain the original reader.

## S50. Which numbers need to change?

Where the roles matched under cyclic correspondence but the numbers failed, changing only the newly assigned numbers could recover six of 92 designs on the Coupled graph and seven of 91 on the count-first graph. Changing only inherited values could recover 73 and 70. These are [reference-assisted cyclic bounds](../docs/bound-role-results.md#s50-which-numbers-are-still-wrong).

## S51. Repeating the correction on geometric assignments

[Reprojection with correct numbers](../docs/bound-role-results.md#s51-can-an-actual-matched-drawing-execute-the-corrected-list) recovered 13 joint successes in each comparison. In each, ten required changes only to retained gather ratios. On the count-first graph, one of the 42 unfamiliar designs had complete geometric matches with every role correct. Correcting ten ratios on this design still left the raw drawing outside the solver's linear motion budget.

## S52. Joint errors in estimated gather ratios

Among 500 Mode-selected drawings the original image reader recovered 92 full instruction lists under independent assignment. On the same inputs, a [joint model of image regression errors](../docs/conditional-drawing-results.md) recovered 90, a marginal choice 89 and an empirical frequency control 94. The graph and roles were unchanged. No new reader passed the adoption criterion.

## S53. Conditional vertices

![Acceptance and independent verification of new drawings](conditional_drawings.svg)

We [interpolated the two image predictions](../docs/condition-vertices.md) with one weight per panel. Program guidance and a simple midpoint both raised joint successes from 84 to 87, on identical cases. Joint ratio guidance yielded 55 accepted replacements, but 30 failed complete assignment and 22 failed the instruction test. All gains disappeared when final vertices had to stay within 10 mm of the original raw drawing.

## S54. Inverting the edge assignment

Under the original geometric assignment, 211 of 321 incomplete designs lacked a target panel or a required edge. On the 110 admitting [reference wiring](../docs/inverse-ports.md), equality and transferred declarations recovered the same three verified designs. The latter corrected 1,452 violations and introduced none. All wiring substitutions used target information.

## S55. Limits on the rewired drawings

On 99 of these 110, the [linear projection](../docs/inverse-limits.md) could not meet all declared requests within 10 mm. Among the 11 inside this screen, seven passed T2 and then lost one or more matches, one had residual violations and three passed verification.

## S56. Checking stability with less motion

The [least-motion choice](../docs/short-wiring.md) across two solver targets and shortened variants recovered one additional verified design. Even the union of all four proposals stopped at four of the 110. The [full results](../docs/conditional-drawing-results.md) include the two unfamiliar subsets and reproducibility instructions.

## S57–S58. Selecting local boundaries and drawing the panels

We generate entire panel boundaries, with a shared ordinal for each contact between panels. A [joint optimizer](../docs/port-panel-results.md) selects compatible boundaries. Plain enforces agreement on the endpoints and sewing flip. Typed additionally requires agreement on the operation and its direction. Typed recovered 110 complete ordered command lists on 500 development images. Plain with a training mode recovered 63. Crossing both layouts with two coordinate regressors separates the selection step from drawing geometry.

## S59. Can the local choices assemble unseen targets?

Both vocabularies can express 38 of the 42 unfamiliar panel graphs with every free position and stitch in the correct cyclic order. Each predictor selected just one. Requiring the correct directed operation leaves 29 attainable targets for Typed. Requiring numerical agreement with its training medians leaves three. This [existence test](../docs/port-capacity.md) ignores curve classes and coordinates.

## S60. Does joint selection explain the gain?

![Paired effects of when and how each predictor uses the image](port_contrasts.svg)

A [reader given the same image](../docs/late-port-reader.md) recovered 110 complete ordered lists after Plain had already fixed its layout. Typed gained two and lost two against this control. The 95% paired interval across contour groups was [−0.80, 0.81] percentage points. Shifting only the reader's image reduced the count from 110 to 91. The initial comparison confounded image access at the role decision with the order of prediction.

## S61. How often did the model select an unfamiliar graph?

Among the 42 unfamiliar panel graphs, Typed [returned a familiar graph](../docs/port-panel-results.md#s61-what-did-the-model-actually-recombine) on 24 designs, a different unfamiliar graph on 15, and the intended graph on three. Just one preserved every boundary position.

## S62–S64. What counts as a different proposal?

The same connections may use different panel names. We [ranked distinct named graphs](../docs/port-certificates-results.md) and then checked for repeated graphs after renaming. Among 500 Typed lists with four proposals apiece, 301 contained a repeat. Following the ranking until four different multigraphs were present added 324 graph choices across inputs. It also discarded 167 different cyclic boundary layouts on the existing graphs. These are counts of generated alternatives. They do not measure target recovery.

The [original four candidates](../reports/port_menu_scores.csv) contained a correct graph on just six of the 42 unfamiliar graphs in each arm. Removing isomorphic proposals added no correct graph on that subset. All 4,000 scores matched across two solvers at eight decimals. Ordered lists of named plans could differ at tied scores. We preserved each original list for its registered comparison.

## S65. When should a projection be kept?

Returning the raw drawing unless every requested relation passed the solver tolerance retained all 68 Late joint successes. It reduced T2 passes from 112 to 111 and increased mean stitch F1 from .79834 to .80961. The [execution study](../docs/port-acceptance-results.md) compares this with partial repairs, equalization and attaching the same commands to unchanged geometry. Independent verification rose by 18 over similarly filtered equality, with a grouped interval that includes zero.

## S66. What caused the remaining loss in stitch F1?

Of the 13 cases in which Late Complete changed F1, 12 showed no F1 change when the original panel assignment was held fixed. In the [ordered decomposition](../reports/port_drift_components.csv), whole-panel reassignment contributed −.002563 of the −.002643 mean difference. A prediction-only veto based on similar panel shapes cost four joint successes. We did not adopt it.

[Main article](manuscript.md) · [Full reproduction guide](reproduction.md) · [Structural diagnostics](structural_diagnostics.md)

## S67. Were the new matches tied?

We [exchanged the two assignments](../docs/port-switch-results.md) while holding coordinates fixed at each endpoint. Of eight Late Complete F1 losses, three were tied after projection. Seven had a margin of at most 1 mm per replaced pair at both endpoints. Changing panel assignment first reproduced the net F1 change, while changing it last accounted for 97% of that change. This dependence on order limits attribution. We retain the independent scores.

## S68. How much movement was dispensable?

We [minimized movement along the original edit directions](../docs/port-contraction-results.md) under the predicted relations. A shared scalar shortened ten drawings and left F1 unchanged. Separate scalars shortened 49, with one T2 gain and five losses. Joint success fell from 68 to 65. Neither policy preserved both fidelity measures within .002 of raw. All 42 unfamiliar graphs still failed.

## S69. Does a smaller peak motion protect the matches?

[Reallocating displacement](../docs/port-peak-results.md) with a 2.99 mm internal allowance on every seam gave 64 complete programs. Reserving 0.99 mm on ease recovered two programs and six T2 passes. The resulting 66 successes remained below Complete's 68. The mean stitch F1 loss relative to the original drawing was .00300, outside the .002 criterion.

## S70. Can local choices be recombined?

On 42 unfamiliar graphs the original four predictions contained six correct graphs in each arm. [Exhaustive recombination](../docs/port-recombine-results.md) raised coverage to seven for Plain and eight for Typed. Ignoring partner consistency and checking only the availability of the target multiplicities on distinct slots gave the same upper bounds. The complete training vocabulary could supply 38 of these boundaries in S59. The short lists typically lacked the local panels needed to take advantage of this support.

## S71. Changing the candidate panels

[New local connection patterns](../docs/port-profiles-results.md) helped cover the multiplicities of unfamiliar target panels. When the reward ignored partner names, the necessary profile test admitted 17 instead of seven designs under Plain and 18 instead of eight under Typed on the 42 unfamiliar graphs. Yet four complete proposals contained only four and three correct graphs respectively, down from six each. Rewarding new named neighborhoods under Plain made 14 targets possible by recombination, with no improvement in direct hits.

## S72. Which constraints blocked recombination?

We [kept the four predicted garments fixed](../docs/port-agreement-results.md) and varied reciprocal checks when recombining them. On the 42 unfamiliar graphs the Typed Named list contained a correct graph on three inputs. Combining its panels while requiring agreement on sewing operations admitted nine. Deferring operations admitted 16. Removing ordinal and flip agreement added none. Across 500 images the corresponding counts were 357, 399, 428 and 428. These are reference-assisted opportunities.

## S73. Can the original image score choose these assemblies?

[Single-output selection](../docs/port-assemble-late-results.md) recovered one of the seven newly possible unfamiliar graphs. Typed Named moved from three to four graph hits among 42 and from 315 to 317 among 500. The objective increased on 80 designs but changed only three multigraphs. Exact contour recovery stayed at 185 of 500. We retained the original generator because the intervention missed the two-hit requirement on unfamiliar graphs.

## S74. Anonymous neighborhood scores

We trained the image kernel to predict [panel neighborhood histograms](../docs/port-neighborhood-results.md) and scored the same feasible assemblies. On 500 inputs Neighborhood selected 303 correct graphs versus 110 when the scoring image was shifted by 250 positions. It gained 25 graphs and lost 39 against S73. On the 42 unfamiliar graphs, none of the 16 reachable graphs won. Of the 12 that S73 missed, four scored higher than the S73 choice but lost to other candidates. The other eight scored below the S73 choice.

## S75. Can subtracting training prevalence repair the ranking?

Using the same lists and image scores, we [subtracted each graph's mean similarity to the training set](../docs/port-prevalence-results.md). The selected graph was correct on 306 of 500 inputs and two of 42 unfamiliar graphs. Among those 42, 26 lists lacked the target. In 14 more a single rival scored strictly higher than the target both before and after subtraction. The difference is linear, so even a coefficient chosen separately per design in [0,1] cannot recover these 14. The other two were recovered at full subtraction. We checked the bound by independent interval intersection and line-crossing enumeration. This bound is specific to the neighborhood score.

## S76. Training on actual alternatives

We fitted the proposal generator to the first 8,000 training images and [generated alternatives](../docs/port-shadow.md) for the remaining 2,000. We retained 81,447 named assemblies. Search reached its node limit 21 times on 19 images. Eight images had fewer than four proposals, one reached the assembly cap, and none had an empty list. We sealed all lists before reading their targets. The 2,000 queries belong to the training set and contribute no evaluation examples.

## S77. Learning to select panel contacts

We [trained a pairwise selector](../docs/contact-preference-results.md) on 1,650 lists containing both a correct graph and an error. Only 48 lists offered a chance to correct the incumbent on a graph unseen during proposal fitting. On 500 development images, the selector corrected 54 incumbent errors and introduced 43. Its 328 graph hits exceeded the 311 obtained without local image comparisons. Relative to the incumbent's 317 hits, the 95% group bootstrap interval for the difference spanned −1.81 to +6.11 percentage points. All net gains came from familiar graphs. Unfamiliar graph hits dropped from four to three of 42, and exact contours fell from 185 to 184 overall. This missed our preset criteria for generating coordinates.

## S78. How much can an ideal selector recover?

Among the 42 unfamiliar graphs, [26 lists lacked the graph and nine others lacked its cyclic boundary](../docs/shadow-contour-support-results.md). All seven remaining exact contours survived graph merging. Local selected two. Even a reference-informed selector could add only five exact contours to these predictions. Across all 500 images, merging removed just one of 239 available contours. Of 54 graph corrections only 25 restored an exact boundary, while 26 of 43 graph regressions lost one. These measurements concern the candidates that survived the earlier named assembly search.

## S79. Which panel alternatives deserve a place?

We [allocated the same 12,592 local choices](../docs/boundary-beam-results.md) across 500 images using either complete garments or scores balanced between the endpoints of each seam. A reference-guided search could recover 319 exact contours with balanced allocation versus 241 with whole garments. In the first four predictions the difference shrank to 234 versus 211. In the first prediction it was 187 versus 185, with the same 75 numerical programs recovered in each condition. Only eight unfamiliar graphs admitted an exact contour, below our threshold of ten.

## S80. Adding reciprocal alternatives

When an option lacked a partner, we [reserved the required panels together](../docs/beam-bundle-results.md) within the existing budget. This retained 1,080 additional states across 500 images but added just four feasible contours. All four new opportunities were on familiar graphs. None of the 500 first-output success indicators changed for structure, contour, direction or numerical instructions. On the 42 unfamiliar graphs, this left eight reachable contours, three in the first four predictions, one in first place and zero complete numerical programs in first place.

## S81. Image evidence on a fixed candidate set

Holding local options fixed, [shifting only the scoring image](../docs/cyclic-evidence-results.md) reduced first-choice exact boundaries from 187 to 86 of 500. With the correct image, pooling score mass over cyclically equivalent training boundaries gained 16 and lost 23 against the original objective. Numerical instruction recovery fell from 75 to 71. In 91 of the 132 reachable failures of the original objective, a valid reference witness occupied exactly the same panel slots as the winning layout. The two differed in which boundaries occupied those slots.

## S82. Which limit excludes correct local boundaries?

A [reference-assisted search](../docs/slot-ceiling-results.md) on the 42 unfamiliar graphs recovered eight exact contours under the original budget. Removing the total budget while keeping four states per panel slot raised this to ten. Allowing sixteen per slot recovered 27 and the complete training-local alphabet recovered 38. All witnesses passed independent cyclic comparison. These are upper bounds on boundary availability. They give no credit for predicting the correct assembly or the commands it needs.

## S83. Partial credit for neighboring contacts

At the same panel budget we [scored adjacent pairs of cyclic contacts](../docs/ring-credit-results.md), preserving multiplicity, free edges and the closing transition. This increased the number of available target boundaries from 319 to 345 of 500. First-choice exact contours rose from 187 to 189, with 22 gains and 20 losses. The change in complete numerical programs was one net gain, with five gains and four losses. Among 42 unfamiliar graphs, 13 targets were available, two were selected and none recovered all numerical instructions. Using adjacent contacts without operation labels made 15 of these boundaries available. The experiment supports a distinction between supplying a correct local option and learning to select it.

## S84. Supplying an option and selecting it

We [crossed three panel banks with three assembly objectives](../docs/ring-cross-results.md). Keeping the original objective, switching to the Plain bank made 42 additional targets feasible and removed 14. Only four first predictions changed and none changed first-output contour or numerical success. When both bank and objective used adjacent pairs with roles, 20 of the 22 newly selected correct contours had already been feasible. Even a different reference-guided choice among the nine first outputs on every image would recover at most 80 numerical programs, compared with 75 under the original method. None of the nine recovered a complete numerical program on any of the 42 unfamiliar graphs. This is a bound on those first outputs only.

## S85. Which instructions can any assembly recover?

We [replayed the image reader](../docs/bank-readout-results.md) at all 408 addresses. Reference selection over all feasible assemblies inside the three local banks can raise complete numerical hits from 80 among the nine first outputs to 106 of 500. Allowing training values in place of the median raises this bound to 221. Permitting different roles with their medians yields 126. Allowing both reaches 355 of 362 feasible boundaries. Of the 16 reachable unfamiliar graphs, the current reader can recover one numerical program. Ten of these designs require both changes. The additional freedom describes a reference-assisted bound on programs before solving.

## S86. Joint decisions from incomplete training programs

We held each predicted assembly fixed and [maximized agreement with training programs](../docs/partial-vote-results.md) over all shared seam addresses simultaneously. Against independent per-address voting on the same evidence, this improved the training objective for 226 of 500 Old/Old designs. Against the original reader, numerical successes rose from 75 to 77 with five gains and three losses. Direction successes fell from 138 to 99. Keeping the original roles and changing only numbers also yielded 77 numerical hits. Shifting the image yielded 80. On Pair/Pair, the corresponding numerical counts were 76, 78, 78 and 82. None of the six readers succeeded on the 42 unfamiliar graphs. We retained the original reader.

## S87. Which numerical information is missing?

We [masked lengths and amounts during alignment](../docs/receiver-intervention-results.md), leaving the original first plans and roles fixed. A training lookup with access to the actual receiving length raised complete numerical programs from 75 to 79 of 500 on Old/Old. It missed our five-design threshold. Copying only the declared gather ratios instead raised the count to 130. Copying only ease limits reached 82, and supplying both reached 138. Pair/Pair showed 76, 80, 127, 83 and 135 respectively. These privileged comparisons locate an opportunity for estimating gather ratios. Neither generator recovered more than one complete program among 42 unfamiliar graphs even with both kinds of numerical request supplied.

## S88. Signed error transfer on generated gathers

The [image reader](../docs/deleted-gathers-results.md) fit log ratios on training images at each directed address and transferred signed residuals obtained by omitting each training observation. On 78 Old/Old designs with correct directions and gathers, receiver discrepancy fell from 22.55 to 15.11 mm, and 3 mm hits rose from 105 to 135 of 410. The number with all gathers correct remained 22. Across all 500 images the method corrected one complete program and lost one. Regressing numerical hit indicators directly gained three net designs on both generators. No reader met the registered requirement for coordinate testing.

## S89. Is the correct ratio among the predicted values?

We [allowed reference-assisted selection](../docs/gather-mixtures-results.md) among the six aligned readers in S88. A single reader selected per design could recover 81 complete lists on Old/Old. Choosing independently for each gather reached 84 and interpolating per gather reached 98. With no restriction on ratios, 130 would be possible. The 32 remaining designs required at least one ratio outside the six predictions' range under every feasible assignment. Pair/Pair yielded 82, 86, 97 and 127 respectively. No selector or interpolation could recover any of the 42 unfamiliar graphs. These bounds concern this fixed set of outputs before geometric execution.

## S90. Learning a different image region for each panel

Using the full local vocabulary, we [learned a mixture of three spatial regressions](../docs/regional-panels-results.md) for each panel slot. Holding out graph families in calibration yielded 333 correct first multigraphs, compared with 328 for a global regression and 333 for random folds. Grouped calibration and the global regression recovered the same two of 42 unfamiliar graphs. Even a reference choice among the first four cyclic predictions from all four aligned methods could recover only three. The four positions in a list can differ in boundary detail while retaining the same connectivity.

## S91. More different graphs, fewer correct boundaries

We [changed the exclusions during search](../docs/graph-reserve-results.md) while retaining the first output on each image. Reserving two of four slots for previously unseen multigraphs raised graph coverage on 42 unfamiliar targets from three to eight. It raised coverage across 500 from 342 to 367, while correct discrete boundaries fell from 232 to 214 and complete numerical programs fell from 85 to 75. Even a reference choice over 32 named graphs could recover only 17 of 42 unfamiliar targets. None of the four policies returned a complete numerical program on this subset.

![The effect of distinct graph proposals on four-candidate coverage](graph_reserve.svg)

## S92. Generating connections before edge positions

We [separated graph generation from cyclic placement](../docs/split-assembly-results.md). Allowing four placements per selected graph restored all 35 previous boundary losses where the correct graph was still available. Under a common maximum of 16 outputs, directly ranking cyclic layouts recovered 304 boundaries and 104 numerical programs. Taking four placements on each of the four best graphs recovered 261 and 86. Scoring the neighbor multiset of each panel directly also failed to improve unfamiliar graph coverage at 32, reaching 17 of 42 with one gain and one loss.

## S93. A limit on improving the layout alone

With [reference assistance over all local states](../docs/full-readout-results.md), the current reader admitted 486 exact discrete layouts, 298 programs with the correct operation types, 272 with the correct directions and 130 with acceptable numerical values on 500 development inputs. Among the 42 unfamiliar graphs the corresponding counts were 38, five, five and one. With reference access to training-supported directed operations and values, 35 numerical programs were feasible on that subset. In 28 cases neither changing only the values nor selecting another role at its median sufficed. These are feasibility bounds under supplied references.

## S94. Conditioning on neighbors of a generated seam

We [predicted image residuals above a structural prior](../docs/adjacent-roles-results.md) while preserving every proposed layout. On the first Flat predictions, all 500 inputs included, the number with every seam type correct rose from 147 to 148. The adjacent-edge reader gained three designs and lost two. Using only panel edge counts and seam multiplicity in addition to the address gave exactly the same successful designs for types, directions and values. Removing the direct image term reduced type successes to 108, and shifting only that term to another image gave 106. We retained the original reader. The experiment supports a contribution from aligned image evidence within this model and provides no evidence of an additional advantage from local neighbors.

## S95. Supplying correct partners and positions

Giving the same readers [the intended edge layout](../docs/supplied-roles-results.md) raised the Adjacent type count to 305 of 500, compared with 294 for Original and 301 for Size under this condition. On 42 unfamiliar graphs the Adjacent reader recovered all types on eight and all numerical requests on two. Every target type was present in the training records at its seam address. Of 122 ease seams, 59 were predicted as gathers. Of 518 gathers, 422 had the correct type and only 103 passed the numerical check. These counts use the supplied edge identities.

![Seam confusion with the intended layout supplied](supplied_roles.svg)

## S96. Does a separate decision about slack preserve equality?

We [split the five directed operations into three decisions](../docs/role-tree-results.md). On 42 unfamiliar graphs with the intended partners supplied, the number of ease seams labelled as gathers decreased from 59 to 54. Equal seams incorrectly assigned slack increased from 61 to 84. On all 500 first Flat outputs, type-complete designs fell from 148 to 146 and numerical successes from 75 to 74. Neither the proposed mechanism nor the screen for drawing was supported.

## S97. Errors shared across readers

[Reference selection across five readers](../docs/reader-overlap-results.md) added no complete numerical program to either first generator compared with Direct. On the 42 unfamiliar graphs with correct layouts supplied, allowing independent choices at every seam recovered all types on nine designs. Each of the remaining 33 contained a seam whose type all five readers missed. Correcting every ease-to-gather error in Tree could restore all types on just three of the 35 failing designs.

## S98. Do the two image channels give complementary evidence?

[Crossing five visual comparisons](../docs/visual-cross-results.md) produced 25 combinations of layout generation and instruction prediction. Mean and Product each passed the numerical checks on 75 of 500 first predictions, with four gains and four losses. On 42 unfamiliar graphs with the correct boundaries supplied, at least one new reader predicted the right type on 46 of the 213 seams missed by every prior reader. This made complete type recovery possible for just three more of the 33 previously missed designs.

![Numerical recovery by image comparison and stage](visual_cross.svg)

## S99. Which failures could better values prevent?

[Choosing complete outputs using the reference](../docs/visual-stages-results.md) raised the count from 75 to 82. Five of those seven gains required only a different layout predictor, one required only a different reader and one required both. With the original Mean predictions fixed, ignoring only the numerical tolerance on gathers raised the count to 128. All 53 additional designs had the correct operation types and donor directions. This diagnostic locates failures without establishing that the ratios can be inferred from the input. It recovered no additional design among the 42 unfamiliar graphs.

## S100. Predicting errors in gather amount from image detail

In a [training-only comparison](../docs/detail-errors-results.md) with known gather addresses and directions, the multiscale correction increased individual 3 mm hits from 1,591 to 1,665 of 9,197. Among 1,001 designs with every gather covered, full recovery declined from 24 to 21. We did not advance this correction to generation.

## S101. Why 76 verified designs differ from another 76

Of the 30 [discordant verifications](../docs/verification-paths-results.md), 17 lacked a complete match on the losing drawing. Twelve of those 17 had the correct signed cyclic order of sewn edges. One of the twelve admitted a complete correspondence without extra geometric assignment cost. All official scores retain the original geometric assignment.

## S102. Sensitivity to free-edge subdivision

[Splitting only the generated free edges](../docs/free-competition-results.md) changed complete match decisions on 20 Geometry and 15 Program drawings. Neither the stitched curves nor the panel assignment changed.

![Free-edge competition and initial correspondence](free_competition.svg)

## S103. Verification under sewn-only matching

[Matching only sewn edges](../docs/sewn-verification-results.md) added 11 complete Geometry matches and 13 Program matches. Five and eight of these passed verification under their respective primary policies. All four policies evaluated on Program drawings gained eight verifications each.

## S104. Free interval locations

[Tracing the actual signed matches](../docs/free-intervals-results.md) found no missing or extra unsewn intervals among those 13 verified outputs. Twelve subdivided corresponding free intervals differently. The cyclic presence test alone does not assess interval shape or length.

## S105. Continuous free intervals

[Retaining free geometry as piecewise curves](../docs/interval-matching-results.md) on both sides reproduced the 13 verification gains without losing an original verification. On the generated side alone, complete matching changed by −2 Geometry and +1 Program drawings. These secondary checks leave the registered evaluation unchanged.

## Operation choice and amount recovery

**When should a predictor choose the relation?** In a [separate development study](additional_experiments.md#s60-does-joint-selection-explain-the-gain), we selected compatible local panel boundaries by maximizing image scores under shared stitch indices. Choosing the roles jointly gave 68 verified programs on 500 designs. Reading the same image after fixing the untyped panel layout also gave 68. Each method gained one and lost one. Joint selection reduced mean panel IoU by .00858 relative to the late reader. Restricting the late reader to a training mode reduced its count to 50.

**Which movements help?** We then [kept a projection](additional_experiments.md#s65-when-should-a-projection-be-kept) only when every predicted request passed its own tolerance. Otherwise we returned the original drawing and kept the requested list. Attaching the late reader's instructions to this policy's equality outputs gave 49 joint successes. Executing those instructions gave 68. Of the 19 gains, 15 repaired a failing input and four avoided damaging a passing one. Independent verification alone rose from 58 to 76, with a paired interval of [-0.23, 8.93] percentage points. Relative to the original drawing, mean stitch F1 still fell by .00264, exceeding our .002 margin. In all 13 designs with a change in F1, at least one panel was matched to a different reference panel or changed its matched status. No stitch endpoint was relabeled during projection.

**Correct roles can conceal wrong amounts.** On the Coupled graph, an [image-conditioned operation classifier](additional_experiments.md#s49-restoring-the-addresses-and-amounts) increased complete cyclic role matches from 188 to 201. Full numerical agreement fell from 113 to 109. Of 26 newly correct role lists, two passed the numerical test and none passed jointly. Of 13 lost role lists, three had passed jointly. The classifier retained the previous amounts at unchanged addresses. Under independent geometric assignment, replacing incorrect retained gather ratios with reference values in cases where these were the only instruction errors recovered ten joint successes. This last intervention measures the effect of supplying hidden information.

**Why did better ratio estimates leave whole programs unchanged?** We froze the first layout of a separate image planner and tested the instructions before coordinate generation. Among 500 inputs, 138 had a consistent cyclic assignment with the correct operations and donor sides. Of these, 78 contained gathers. [Transferring signed prediction errors](../docs/deleted-gathers-results.md) reduced the mean discrepancy on their 410 gathered seams from 22.55 to 15.11 mm. Both readers got every gather right on 22 designs and all numerical instructions right on 75 of 500. We then [allowed the evaluator to choose](../docs/gather-mixtures-results.md) a different value at each gather, leaving ease limits fixed. Even a perfect choice among six readers could recover only 84 complete programs. Allowing any intermediate value raised this ceiling to 98, compared with 130 for unrestricted gather ratios. Thus 32 designs required a ratio outside the predicted range under every otherwise valid assignment. These counts concern numerical agreement before solving.

How much could a better predictor gain by changing only the instructions? In a [reference-only diagnostic](../docs/declared-projection-results.md), we transferred the exact requests onto the 179 fully assigned patterns in a later image model. The other 321 remained failures. Of 500 designs, 84 passed jointly with the emitted instructions, 87 after substitution on the same coordinates and 115 after a new projection. Thus 28 of the 31 recoveries needed the drawing to change. A [blind panel selection experiment](../docs/panel-source-choice-results.md) with a different starting selector recovered just one additional design. These results separate the value of executing correct requests from the ability to predict them.

[Request-guided interpolation](additional_experiments.md#s53-conditional-vertices) and a fixed midpoint recovered the same three additional designs. Of 321 incomplete assignments, 110 had all required edges. Supplying the reference wiring and declarations on those 110 yielded only three verifications. For 99, satisfying all requests exceeded the linear solver's 10 mm budget.

[Jointly placing free edges](additional_experiments.md#s26-choosing-free-edges-on-correlated-panels) recovered six more contours than independent decisions on 500 images with fixed sewing orders. Only two of those six became verified designs with correctly executed programs.

## S106. Where does the cutting trade-off enter?

In the [500-image comparison](../docs/blind-radius-results.md), the neutral draft failed cutting on 77 designs and the draft closed with predicted gathers on 83. Projection within 10 mm of the conditioned draft left 80 failures. Giving the neutral draft the larger of 10 mm and the early result's peak displacement from neutral left 64. Eighteen designs failed only under early execution. Two failed only under late execution. On ten of those 18, early execution had a failure signature absent from the neutral draft. Eight retained only existing signatures. Nine of the 18 neutral drafts initially failed and passed after late projection. Self-intersection affected 12 of the 18 and spikes ten, with overlap.

A [single projection](../docs/cut-route-results.md) following a pre-check of both drafts reduced early failures to 71 and retained all 111 signed verifications. The matched late-priority control had 70 failures and mean IoU higher by .001620. The primary rule failed. When the decision followed both projections, prioritizing early execution gained 16 signed verifications and lost two compared with prioritizing late execution. Both priorities had 62 cutting failures by construction. The comparison passed its secondary threshold. The [conditional replay](../docs/cut-cascade-results.md) reproduced every early-priority result in 580 calls. It gained one verified design over always taking Early.

In a separate [training comparison](../docs/chord-frame-results.md), supervising both components of edge direction and length reduced cutting failures from 80 to 65. Signed verification improved by only one. On 111 unfamiliar signed contours it fell from three to one. Neither the added supervision nor the priority rules yielded a complete assignment on any of the 42 new panel multigraphs.

## S107. How much evidence comes from distinct structures?

On the fixed neutral drafts, [both budgets](../docs/route-clusters-results.md) favored predicted gathers over equality on the same 22 designs and favored equality on the same one. Of 325 signed target structures, four had a net gain and one had a loss. A single structure contributed 11 of the 21 net gains. The 4.2-point design-weighted gain shrank to 0.77 points with equal weight per structure. Omitting any single group left a positive count, but the structure-resampled interval reached zero. These repeated comparisons support a benefit within this cohort. They do not establish transfer to new structures.

A separate [sampling check](../docs/sampling-phase-results.md) varied the reference sampling phase on 177 exact structures. Of 39 designs with changed panel assignments, 15 changed whether all panel connections agreed. Of the 19 designs with at least one [near-coincident pair](../docs/support-collision-results.md), all 19 changed assignment but 14 kept incompatible graphs throughout. The original evaluator remains fixed.

## S108. Which structures can benefit from gathers?

In the [10 mm neutral comparison](../docs/gather-opportunity-results.md), 338 designs spanning 247 target structures required gathers. Only 81 had complete matches before solving. Of these, 78 across 31 structures also preserved sewn order and orientation. None passed with equality. All 22 gains occurred within these 78 designs. Every out-of-tolerance length in the 22 equality solutions belonged to a gather. The single regression came from a design without reference gathers.

We transferred the reference gathers onto these 78 drafts and kept every other seam equal. This privileged solve retained all 22 successes and recovered 12 more. Nine of the 12 had correct sites and donors but inaccurate gather amounts. Three had incorrect sites. Transferring ease as well changed no outcomes. Two of the 44 remaining failures failed cutting, and the other 42 still had length errors. Among 95 gather-bearing designs with unfamiliar contours, only one reached the signed comparison and it failed all projections. The comparison provides little evidence about instruction quality on unfamiliar contours.

## S109. Can relative panel dimensions improve matching?

We compared errors in the support of individual panels with errors in the difference between two panels' supports. During [training](../docs/panel-extent-results.md) we paired similar shapes whose exchange would change stitch incidence. Inference used the same image-generated plans for both predictors. Relative supervision gained 12 complete matches and lost six against individual supervision on 500 designs (+1.2 percentage points, paired 95% interval −0.4 to +3.0). It recovered seven of 59 missing matches on structurally exact plans compared with two for individual supervision. None of the recovered drawings verified. Relative supervision reduced cutting failures from 80 to 69 against the original Free head, with four signed verification gains and four losses. We retained Free.

## S110. Can a better connectivity prediction carry through to length verification?

We [took a plurality vote](../docs/graph-vote-results.md) among nine image-conditioned plans for each of 500 images. Vote gained 30 multigraph hits and lost eight against the first model. Signed verification stayed at 86, with one gain and one loss. Among 338 designs requiring gathers, Vote increased correct multigraphs from 178 to 198, but signed initial matches fell from 84 to 82. The same 23 designs verified with either planner.

Of the 30 additional graph hits, five had incompatible signed order and 22 failed geometric matching. We [allowed any consistent signed correspondence](../docs/vote-reach-results.md) on those 22 and transferred the reference instructions. Eighteen still failed a necessary individual length test. Two more failed the coupled 10 mm test within the fixed-direction model. None of the 20 gather-bearing designs in this group had a fully correct predicted program on any such assignment. These failures require more than a change in the choice of matching.

## S111. How many gains require a learned multiplier?

On the [same 500 neutral drawings](../docs/neutral-lookup-results.md), the training lookup and learned instructions each achieved 85 signed verifications. They differed on two garments. Fixing the ratio to 1.10 at the model's predicted sites and donors yielded 84. Each simple control reproduced 21 of the 22 learned wins over equality. For learned minus lookup the structure-resampled 95% interval was −0.54 to +0.59 percentage points. For learned minus fixed it was 0 to +0.63. The extra signed Joint success over each control also had a zero lower endpoint. These results do not establish a garment-level advantage for learning the amounts.

## S112. When does a correct amount survive execution?

Of 2,463 reference gathers with a ratio other than 1.10, 1,314 had no initial match. We kept these in the denominator. A [strict local pass](../docs/stable-gather-results.md) requires the correct instruction and flip, an unchanged ordered reference assignment after solving, and compliance with both the target and proposed relations. Of 159 correct learned instructions, 103 also passed the target length test before rematching and 86 passed all checks. The training lookup passed 35 and the fixed ratio 11. Late gained 67 and lost 16 against lookup, or +.102 passes per design (95% structure interval +.047 to +.160). Against Fixed the counts were 82 and seven (+.150, +.090 to +.219). Excluding gains accompanied by any lost strict pass in this family, lost stable lengths anywhere, or a new cutting failure left 22 design gains and three losses over lookup, 20 and three over Fixed. On the 129 gathers at 1.10, Late gained one strict pass and lost eight to Fixed. No entire design with an unfamiliar contour verified.

## S113. Does sharing vertex motion during training improve feasibility?

We trained two drawing heads with the same per-seam supervision and 10 mm endpoint budget. Independent counts each incidence separately. Shared [sums the motion coefficients at each vertex](../docs/shared-budget.md) before accounting for motion. On 500 development images, the number of neutral drawings with [a joint solution for the predicted requests](../docs/motion-stages-results.md) was 158 for Free, 185 for Independent and 182 for Shared. Shared gained 17 and lost 20 against Independent (−0.6 points, paired 95% interval −3.0 to +1.8). Incorporating the requests during closure raised those counts to 476, 477 and 478. Closure can exceed the 10 mm allowance, which starts again at the linked drawing for this second test. The actual projection from that drawing met all executable length requests on 475, 476 and 478 designs. These checks use the generated partners and requests throughout.

## S114. Do the same drawings pass independent verification?

[Both new heads](../docs/shared-budget-results.md) verified 112 of 500 designs with the signed test and achieved 88 signed Joint passes. Shared gained three and lost three signed verifications versus Independent (0 points, paired 95% interval −1.0 to +1.0). Against Free it gained three and lost two (+0.2 points, −0.6 to +1.0). Shared had 78 cutting failures versus 83 with Independent and 80 with Free. Of 478 Shared projections meeting the model's own length requests, 292 lacked complete initial correspondence. All three methods failed to recover a complete match on any of 42 unfamiliar panel graphs. We retained Free.

## S115. Can different seam subdivisions explain the count errors?

Among 159 self-compliant Shared projections with incomplete matching and an incorrect stitch count, 80 also differed in panel count. [Contracting contiguous pairs](../docs/interface-split-results.md) on both sides of a seam and collapsing free runs gave a common contour on 13 of the remaining 79. This generous test ignores changes of command. Of the 159 cases, a reference could find the right stitch count on 87 using four Original and nine typed-family proposals. Both counts matched on 84. Only 64 had a candidate with the correct signed order. We kept the original scoring convention.

## S116. Which primitives touch first on the source controls?

On five initially clear source garments with persistent integration crossings, all nine affected face pairs first touched along two edges under [linear interpolation of the integration step](../docs/crossing-update-results.md). With the body present, five additional pairs entered during vertex correction, all through vertex–face contact. Without the body, all seven persistent integration pairs began with edge contacts. These counts identify a candidate intervention on six fixed trajectories per condition. They do not measure detector recall.

## S117. Does an edge correction help in the affected substep?

On [six matched source replays](../docs/edge-substep-results.md) with the body, we selected the time from the archived failure but chose edge contacts using only the integration endpoints. A single inverse-mass-weighted normal projection cleared all nine persistent integration pairs with no new terminal intersections. Restoring the same endpoints left one. Five of six garments ended the substep clear after projection, four after restoration and none without intervention. The only garment still intersecting after projection retained four pairs from the original vertex correction group.

## S118. Does the delay survive online sewing?

We removed access to the failure time and [detected contacts at each integration](../docs/edge-prefix-results.md) until the first failed substep. Across six original garments with the body, both interventions delayed failure on five, but only two per method gained at least ten substeps. One of those two in each arm exceeded the allowed 0.1 mm rise in mean seam separation at frame 39. No garment stayed clear throughout. Of 240 frame ends, the original had 167 with intersections, restoration 144 and projection 160. We stopped interventions confined to integration.

## S119. Why can F1 decline when projection leaves the stitch list unchanged?

On 500 paired 8B development images the F1 difference between Program with Emitted and raw Geometry was −.02382. The [difference between raw drawings](../docs/stitch-f1-loss-results.md) was −.01700. The remaining −.00682 arose during projection on Program. We [crossed the initial and final panel assignments](../docs/paired8-panel-switch-results.md) with both sets of edge coordinates. Averaging the effects in the two orders attributed −.00796 to panel reassignment and +.00114 to the remaining edge changes. Geometry with Procedure had a similar panel contribution of −.00710 against its own raw drawing. These are sensitivities of the geometric evaluator. Either assignment can be wrong.

## S120. How much improvement remains on seams that still fail?

We [selected individual endpoint positions](../docs/partial-projection-results.md) from each generated drawing and its projection. On drawings with unmet requests we minimized travel while protecting requests satisfied by the projection, then checked mixed drawings for cutting failures. On Program, net repairs under the standard checker rose from 192 to 247, cutting failures fell from 38 to 12 and stitch F1 rose by .00472. Verified and Joint outcomes stayed unchanged. Under the independent directed test, total reduction of excess beyond 3 mm fell from 6,136 to 1,612 mm. Seams still above tolerance in both positions accounted for 5,327 and 464 mm of the respective savings. Geometry with Procedure retained just 15% of its excess reduction. Both policies studied, minimum travel and acceptance by connected group, failed the continuous safeguard.

## S121. Which movements does a second reader protect?

A [second reader](../docs/second-estimate-results.md) flagged violations of previously satisfied requests on the same generated drawing. On Program the reader retrieved training declarations. On Geometry, which already used that lookup, the reader retrieved estimates fitted to measured lengths. Switching a whole drawing to Minimum whenever it created fewer such violations retained only 69.3% of the original excess reduction on Geometry.

We then [restricted the switch](../docs/connected-correction-results.md) to rescued requests and neighbors sharing changed vertices. We kept the common cutting screen. Over 500 development images, Program retained 90.5% of its excess reduction. It had 311 directed repairs and 45 new violations against 328 and 136 under full projection. Of the 87 violations avoided directly on triggering seams, 85 had an incorrect primary instruction and a correct second estimate. Geometry retained 76.4% of excess reduction and lost 11 net directed repairs. No Verified or Joint outcome changed. The two sources use different second readers, limiting attribution to the generator.

![Selective correction at fixed generated addresses](connected_motion.svg)

## S122. Does the choice of primary instruction matter?

We [exchanged the two readers](../docs/exchange-primary-results.md) on identical Program drawings, giving both methods the same information and movement limit. When the model supplied the primary instruction, 64 of 500 drawings passed Joint and 76 verified, compared with 58 and 73 when Procedure supplied it. Neither primary gained a Verified or Joint outcome from the connected correction. Both finished with 12 cutting failures. Emitted primary achieved 311 directed repairs against 285 and broke 45 previously passing seams against 30. Neither primary met all selection criteria. The drawing is common to the two hybrids, so this test isolates the choice of instruction source after generation.

## S123. Preserving requests that the drawing already satisfies

[Least rollback](../docs/protect-raw-results.md) selects a subset of moved vertices to return to their initial positions. When the primary still fails and the other reader detects a new violation, we minimize the distance returned while retaining every initially feasible request under both readings. We enumerate the endpoint choices of each protected seam and exclude combinations whose nonlinear residual exceeds 3 mm. Returning all vertices is feasible.

With Emitted primary this changed 30 of 500 generated drawings. Directed repairs fell from 311 to 308, new directed failures fell from 45 to 19, and we kept 97.6% of the reduction in excess error. With Procedure primary 11 drawings changed and net repairs stayed at 255. Neither order changed a single Verified or Joint decision. The gain concerns seam quality on partial outputs. The six additional Joint successes with Emitted primary predate the safeguard.

We [resampled complete target structures](../docs/protection-groups-results.md) to check dependence on recurrent designs. Deleting any one contour or sewn order retained at least 19 additional net repairs. The reader contrast was more sensitive. Four of the six additional Joint passes under Emitted belonged to one sewn order. Giving each order equal weight reduced the difference from 1.20 to 0.10 percentage points. The bootstrap interval from resampling orders for the original image-weighted contrast included zero.

![Seam and whole-drawing differences under image and sewn-order resampling](protected_effects.svg)

## S124. Transferring protection to the other generator

The [Geometry transfer](../docs/protection-transfer-results.md) supplied the Program adapter with the same image and the complete Geometry prefix to generate the missing instructions. The pipeline used both trained adapters. With this continuation as primary, Least changed 33 connected outputs. New directed violations fell from 77 to 38 and net repairs rose from 241 to 269. Resampling target sewn orders gave an improvement of .056 net repairs per image [.004, .122]. Reversing the reader roles lost two net repairs under the same intervention. Neither policy changed a Verified or Joint decision on either reader.

## S125. Initial coverage and independent generation

At fixed addresses, making the neural reader primary added six Joint passes on each generator under protection. Changing the drawing source cost five passes in the opposite direction with either primary. The [one-pass comparison](../docs/reader-coverage-results.md) of protected Program with Geometry followed by a training lookup gave 64 versus 63 Joint passes, 76 versus 76 Verified and 110 versus 109 T2. Geometry had higher mean IoU and stitch F1 by .0079 and .0125. Both drawings had complete initial matches for only 113 of 500 images.

Among these 113 cases Program gained six Joint successes and lost two. It gained five more on drawings complete only under Program and lost eight on drawings complete only under Geometry. [Four of these eight](../docs/reader-failures-results.md) had the correct stitch count. Twelve other Program designs verified with incorrect instructions. Switching between the two protected readers on these same drawings recovered none of the twelve. This comparison tests two specific predicted programs per drawing. It leaves open a reader that proposes different instructions.

## S126. Can a different reference correspondence explain the missing matches?

[Removing ordering restrictions on free edges](../docs/equal-count-mapping-results.md) restored three of the four Program losses with the right stitch count in a sensitivity analysis. We retained the primary assignment. On 40 Program and 34 Geometry drawings the geometric panel assignment blocked every correspondence that preserved sewn order, orientation and partners, although such correspondences existed. An [exhaustive search](../docs/signed-panel-cost-results.md) found only six and eight with a common map that explained both the predicted instructions and the final lengths. Limiting the increase in total panel assignment cost to 2 mm reduced the counts to one and two.

We then [supplied target declarations](../docs/signed-panel-reach-results.md) and allowed a fresh solve from each initial drawing. With fixed Bézier controls, pinned arc endpoints and 10 mm L1 motion per vertex, even independently moving each seam's endpoints ruled out every signed map for 32 of 40 Program and 21 of 34 Geometry outputs. On the remaining eight and thirteen drawings the solver satisfied all target lengths on seven and eleven. None recovered a complete correspondence under independent geometric rematching. These oracle interventions contribute no successes to the main comparison.

## S127. A conditional ceiling on solver improvements

We [fixed the initial correspondence](../docs/fixed-program-bound-results.md) and intersected each pair's length box with the two sets of inequalities from predicted and reference commands. Of 126 initially complete Program drawings, 30 had a wrong type or donor, 29 more missed a numerical target and another three lacked length support. The remaining 64 all passed Joint. With these drawings, assignments, commands and motion constraints, improving the endpoint solver alone cannot add a Joint success. Geometry with the training reader passed 63 with an upper bound of 68.

Allowing a reference-informed choice between Program's own instructions and the training reader at every stitch increased the ceiling to 67. Allowing perfect numbers with unchanged Program roles gave an upper bound of 79. The comparable observed result with contour-conditioned amounts and a tighter execution target was 68. The bounds give priority to numerical prediction over reader selection on these drawings.

![Observed attrition and upper bounds on the original correspondence](fixed_commands.svg)

## S128. Estimating continuous amounts before execution

We [searched numerical intervals](../docs/robust-amount-results.md) for the amount supported by the largest training weight under the original instruction tolerance. Among equally supported numbers we also tried favoring those that would satisfy a training example's reference residual if the predicted residual were at most 0.99 mm. Both searches used the same roles, length-conditioned weights, solver and refinement. On 500 images each, both selected the same set of Joint successes, 66 Program and 69 Geometry. The observed-number control achieved 68 and 71. Each generator lost one case to an incorrect number and one to a final reference length violation. All four losses exceeded the threshold by more than 0.01 mm.

## S129. Locating sewn edges on a correctly connected drawing

The Vector generator reproduced the signed sewing order of 301 out of 500 targets. We [restricted correspondence to signed maps](../docs/vector-seam-location-results.md) and selected the map minimizing the sum over panels of outline Chamfer and mean sewn-edge Chamfer. All 301 maps stayed fixed after projection. Of 113 drawings with complete instruction recovery, every one passed the directed reference residual test and four failed cutting. This gave 109 diagnostic successes compared with 87 under the original signed evaluator. The extra 22 depend on supplying the reference sewing graph at evaluation time.

An [independent enumeration](../docs/vector-location-scale-results.md) checked the maps and minimized the worst location error over them. Only ten of the 301 drawings placed every sewn endpoint within 20 mm of its target before and after solving under a common signed map. Fitting one global scale per drawing removed a median 9.6% of the squared error on the original 87. Midpoint displacement accounted for a median 66.4% of the error. A [rigid edit of consecutive sewn edges](../docs/sewn-run-slide-results.md) preserved the original lengths and cut checks on all 99 drawings admitting a change. Even with target coordinates supplied, translating each run toward its target removed only 3.38% of pooled squared error over the 109 after recentering.

## S130. An intrinsic check on seam placement

![Single-edge and between-edge obstructions at fixed correspondence](seam_spacing.svg)

Two points each within a distance h of their targets can differ in separation by at most 2h. This necessary condition survives any rotation and translation of a panel. At h = 20 mm, [67 of 109 diagnostic successes](../docs/intrinsic-seam-spacing-results.md) failed this test on a single sewn chord. Seventeen more failed between two different edges. We also checked the least possible panel RMS under proper rigid motions. The union of all obstructions was 84. Of the remaining 25, fourteen had an observed alignment placing every endpoint within the limit and eleven remained unresolved. All tests use the same signed correspondence. Changing the correspondence and rotating the panels jointly remains untested.

## S131. Does enforcing the predicted relation displace the seam?

We [fixed one signed correspondence](../docs/closure-localization-results.md) per compatible image using only its uncoupled drawing and the target. We checked the actual reference residuals, cutting and the RMS of sewn endpoint positions after a separate rigid alignment per panel. Before final adjustment, 60 of 500 drawings using predicted relations passed all checks at 20 mm RMS, compared with 38 using equality and 37 with the same requests shifted by one address. Against equality there were 23 wins and one loss. The gain was 4.4 percentage points with a paired 95% interval of 0.39 to 9.75 points when resampling the 262 target orders. All three arms passed on only one of 111 unfamiliar contours and none of 42 new graphs. Target topology enters this diagnostic at scoring time.

## S132. Can simpler requests preserve the same seam locations?

For [the preceding comparison](../docs/closure-lookup-location-results.md) we also reconstructed each outline using two stronger alternatives. Local retrieved gather sites, donors and amounts from a training table. Fixed kept the predicted sites and donors and supplied 1.10. Local passed the 20 mm test on 58 designs and Fixed on 59, compared with 60 for Predicted. Each reproduced 22 of the 23 gains over Equal. The signed-order bootstrap intervals for Predicted minus Local and Fixed were 0 to 1.05 and 0 to 0.67 percentage points. Only Predicted and Fixed retained the one unfamiliar contour that passed under equality. The result gives little evidence that learned numerical amounts explain the gains.

## S133. Does the effect persist after final projection?

We [projected the same five construction and timing controls](../docs/projected-localization-results.md). The final 10 mm adjustment left the sets of successful designs unchanged for Predicted, Equal and Shift at 20 mm RMS. Using the same unclosed coordinates in both arms, late prediction gave 55 successes and late equality 35, with 20 gains and no losses. Predicted gained five over late prediction. Its mean peak displacement relative to the common draft was 27.07 mm versus 9.37 mm for late prediction. Construction changes the available movement as well as the timing of the request.

## S134. Can the acceptance test distinguish another amount?

![An example of overlapping length tolerances and the separated subgroup](gather_separation.svg)

On [the 23 wins before projection](../docs/gather-separation-results.md) all measured lengths were incompatible with at least one counterfactual equality, but only one drawing excluded setting every gather to 1.10. At the target receiving length y, a gather ratio r excludes a joint solution with 1.10 under both 3 mm residual tests when |r − 1.10| y > 3(r + 1.10). Among 296 images with at least one such gather, 143 matched the signed order, 22 also met the location threshold, 16 also recovered all sites and donors, and one passed the remaining amount and geometry checks. Without the location threshold only two of 143 recovered every gather command. Geometry and numerical recovery both limit performance.

On [joining the archives by drawing](../reports/gather_win_identity.csv), the single win that excluded 1.10 was also the only one of the 23 missed by both the constant and training lookup controls during construction. The remaining 22 wins passed under both controls.

The 23 initial gains and the 22 independent neutral verification gains shared 19 images. The largest single full contour contributed ten net gains on the first endpoint and eleven on the second. Weighting each full contour equally reduced the effects to 1.33 and 0.77 percentage points, respectively.

## S135. Which seam measurements help when supplied?

![Changing the ratio and norm of each pair of lengths](pair_magnitude.svg)

[We factorized the requested lengths](../docs/pair-magnitude-results.md) into a unit vector specifying ratio and donor, and a norm specifying size. We intervened before the two closure steps and reused the original signed map. Among the 296 designs above, supplying the declared gather directions and ratios raised combined passes from one to 24. Supplying only the measured norm of each seam raised location passes from 22 to 51, yet only two drawings passed the length test.

Supplying both quantities yielded 49 combined passes, gaining 25 and losing none against supplying directions alone. The paired change was 8.45 percentage points (95% interval by signed order 4.46 to 12.83). A single fitted scale with correct directions yielded 28. Per-seam size can therefore help beyond a whole-garment correction. Cut passes fell from 122 with directions alone to 118 with both. Even with both, no new graph passed all checks in the 42-image subgroup. This intervention uses reference measurements on all sewn pairs, including ordinary joins. It measures sensitivity to information that a generator would have to infer.

## S136. Can an image predict the missing size?

We [trained two matched heads](../docs/learn-seam-size-results.md) on the same frozen features. Both saw the four endpoints and the two proposed lengths. One applied a single symmetric log correction to their norm and the other corrected each side separately before computing the norm. Each retained the original predicted direction. On the 500 development images, the original closure and the uncorrected raw norm both passed 60 designs, the separate estimates passed 62 and the shared estimate passed 61. The shared estimate gained two and lost one versus the original (0.20 percentage points, 95% interval by signed order −0.48 to 0.79). It lost two cut passes.

The shared estimate reduced mean norm error on 169 of 301 compatible images. All 169 retained a lower error after closure, but only 38 also reduced endpoint RMS and reached 20 mm. On the 296 designs with a distinguishable gather, all four constructions gave one combined pass each. A reference measurement helped when provided in S135. Our learned replacement did not establish the same benefit.

## S137. How much of the direction effect requires only a better amount?

Among the 296 images in S135, 70 had the correct sites and donor sides for every gather. [Replacing only their ratios](../docs/amount-stratum-results.md), with the original norm at each seam, raised combined passes from one to 14. Twelve of the 13 additional draws already met the location criterion. The gain was 4.39 percentage points (95% interval by signed order 1.12 to 7.78). Supplying directions on the remaining matched designs raised the count to 24. These results identify a possible benefit of precise numerical instructions on familiar structures. They rely on knowing both where to intervene and the correct multiplier.

## S138. What can the image add to a local geometry estimate?

![Paired request error and changes of hit status](conditional_amount.svg)

We [matched each predicted gather](../docs/conditional-image-amount-results.md) to at most 64 training designs with the same local structure and donor orientation, using distance in predicted geometry. A local ridge regression estimated the log ratio. A second regression used the image features left unexplained by the first fit to predict the remaining log-ratio error. On the 70 designs in S137, mean error was 30.41 mm for Geometry and 28.89 mm after adding brightness, contrast and gradient features. Rotating the residual features among the training neighbors gave 30.42 mm. The signed-order intervals favored the aligned features against both controls. They did not establish improvement against Original (28.56 mm).

The two image representations have the same width. The first run used projected vision tokens. We [identified the mismatch](../docs/conditional-image-source.md) before inspecting scores, retained it as a supplementary comparison and replayed the registered features. Projected gave 27.75 mm. Neither image regression recovered an entire gather program on the 296 separated images. Original recovered two.

## S139. Are the required numbers already available?

In a [reference-assisted test](../docs/conditional-amount-coverage-results.md), a selector could choose Original, Fixed, Lookup, Geometry or either image regression independently per gather. It could recover four complete gather programs on the 296 designs. Choosing any value inside the interval of estimates raised this bound to 33. Of the 13 designs that gained under amount correction in S137, the two bounds covered one and ten. Removing both visual regressions left the counts unchanged. Even with both, 113 of 374 gathers on the 70 correct-direction designs required a higher value than the interval could provide. No additional access to the reference was available during autonomous prediction.

## S140. Learning a ratio within the available range

We [trained four small networks](../docs/learn-amount-interval-results.md) to combine candidate ratios. They saw 8,748 correctly directed training requests under target action prefixes. At inference we kept every predicted request. Minimizing a smooth approximation to the 3 mm miss rate increased individual hits from 128 to 149 on 740 matched gathers in the 296 separated designs. It added only one complete gather program, from two to three. Removing the two additional image estimates gave 153 hits and the same three programs. The paired 95% interval for the gain over Original included zero under both image and signed-order resampling.

Of the 33 designs with feasible intervals in S139, 26 still missed multiple amounts. Even a reference-selected common multiplier on all predicted ratios in a design could cover only seven of these 33 within the legal range. The learned models did not reach the five-program threshold for testing construction. No improvement in downstream feasibility follows from the individual hits.

## S141. Are the missing gather programs on another proposed order?

We [rechecked the archived four-plan lists](../docs/gather-proposal-coverage-results.md) using their original training lookup throughout. On the 296 separated images, the first proposal missed signed order on 153. The remaining proposals supplied 35 new orders. Nine also had the correct set of directed gathers, and none recovered every amount. Across all four proposals 178 designs had a compatible order. Only 67 also had a proposal with the right number of gathers. All 67 had some witness with the correct sites. This is a reference-assisted coverage test with a common signed assignment within each proposal. It leaves open how often a neural reader on a single drawing misses the count.

## S142. Agreement between independent measures after projection

![Paired changes in verification and T2 with the initial correspondence breakdown](projected_match_effects.svg)

On the 500 images of S133 the [independent geometric matcher](../docs/projected-localization-results.md#independent-matching-after-projection) gave 111 signed verifications for Predicted and 92 for Equal. Signed Joint was 58 versus 39. The signed-order intervals for the differences in percentage points were [−0.75, 10.00] and [0.46, 8.99]. Both policies had two signed Joint passes on the 111 unfamiliar contours and none on the 42 novel graphs.

T2 fell from 229 to 181, a difference of −9.6 percentage points [−16.80, −1.63] by signed order. Among 178 images with complete initial geometric matches under both policies the net T2 change was +18. Among 308 with incomplete matches under both it was −63. The other 14 accounted for −3. This post-hoc partition depends on the two predictions. The stricter verification endpoint excludes incomplete matches by definition. Neither the fixed-map gains nor the independent verification gains establish a T2 improvement.

## S143. Number of gathers or location of gathers?

Of the 143 compatible orders in the separated population, the [original neural reader](../docs/neural-gather-count-results.md) recovered the right number of gathers in 77, all sites in 76 and the correct sites and donors in 70. We ranked stitches by the probability of the preferred donor divided by the probability of a flat seam. Selecting the original count from this list reproduced every original prediction. Selecting the mode of the count distribution under independent site probabilities reduced directed successes to 42. Supplying only the true count raised them to 104. The latter diagnostic recovered 34 of 67 initial site errors with the right donors, yet gave the same two complete gather programs. Numerical instructions remain a separate obstacle.

## S144. Does the rule for unmatched seams explain the loss?

We [rechecked T2](../docs/projected-fallback-results.md) on the 1,000 projected drawings of S142. Of the 81 losses against Equal, 39 failed only on unmatched seams checked under equality, 18 only on matched seams and 24 on both. All 328 failed unmatched seams in these losses carried predicted gather instructions. Their intended operations remain unknown. Granting credit to failures confined to unmatched seams on both sides would change the net T2 difference from −48 to +6. Registered T2 remains unchanged. Forty-two of the losses still have failures at known addresses.

## S145. Does planner confidence predict correspondence?

We [paired designs by generated size](../docs/plan-confidence-results.md), matching panel, stitch and gather counts. Of 137 pairs, only the higher-scoring image recovered the signed order in 26 pairs, and only the lower in seven. Requiring both Predicted and Equal to have complete geometric correspondence gave 31 versus 18 (two-sided sign test, p = 0.085). Among 87 pairs where both orders were correct it gave 14 versus 17. The 226 images without a size-matched partner accounted for 40 of the 48 net T2 losses. These observations do not support using competition among plans to choose the drawing method.

## S146. Can a model predict how many sites to take?

The [learned count scorer](../docs/learn-gather-count-results.md) kept the site ordering, preferred donors and conditional median ratios from S143. It increased correct counts from 77 to 85 and directed successes from 70 to 77 on the 296 separated images. The directed change of +2.36 points had a paired interval of [−0.58, 5.54] by signed order. Shifting the additional image inputs also gave 77 directed successes. Both models lost one of the two complete gather programs and added none. These results do not warrant changing construction.

## S147. Was the instruction wrong or did the solver miss it?

We [crossed the final coordinates](../docs/projected-match-cross-results.md) on the same generated stitches, retaining the reference transfer of the arm that lost T2. Every failed matched seam in either arm satisfied the losing arm's own request to 3 mm. In 73 of 116 such Predicted failures, the generator requested gathering on a plain or ease seam. Equal's coordinates passed all 73 at the same transferred targets. On the other 43, Equal still failed when checked against the same request. In its own scoring all 43 had lost their match and were checked as equal. The reverse comparison found 66 failures of Equal on reference gathers. Predicted passed all 66 with unchanged assignments. These observations localize the failures on discordant images and cannot estimate overall accuracy.

## S148. Image exchange under identical generated actions

The [conditional test](../docs/plan-matched-exchange-results.md) crossed 1,734 target and command combinations within 308 plans. With 241 singleton plans removed, exact assignment counting gives a one-sided conditional probability of 0.00000358 for 157 or more complete directed sets. Across the 67 repeated plans, 20 needed different directed vectors to satisfy every compatible target. Choosing the best constant vector separately for each plan with reference access could reach 163 successes. Choosing one of the observed vectors separately for each image could reach 170. Neither is an inference result. On targets separated from 1.10, just two of 296 images recovered every amount. Even reference selection from the observed vectors reached only five.

## S149. A matched loss can prefer the right assignment while misreading one image

In [the training comparison](../docs/paired-role-results.md), ordinary cross entropy recovered 231 complete directed sets, the paired loss recovered 224 and the independent loss on the same contested roles also recovered 224. The two augmented readers traded 13 successes each. Ordinary cross entropy raised the original 70 directed successes on the 296 separated designs to 86, while the same two drawings passed all amount checks. We retained the original reader for geometry.

A [decomposition of the paired score](../docs/paired-role-advantages-results.md) compared two supplied role vectors at the stitches where they differed. Of 138 comparable pairs across 20 generated layouts, the paired model preferred the correct assignment on 115. Only 78 also preferred the correct vector for each image separately, and only 56 recovered every role on both images. The joint preference cancels the layout bias but does not by itself identify the correct decision for a single input.

## S150. Limits of using the recorded parameter name

For each design, the [lineage audit](../docs/gather-parameter-bound-results.md) grouped gathers with one identified ruffle parameter and allowed the reference to choose the best common amount. Among separated designs with correct directions, only two of 68 missed Original programs and six of 84 missed CE programs could be repaired this way. Respectively 64 and 77 designs required a correction outside these groups. The audit measures how far the available annotations reach. A calculation may depend on unrecorded parameters.

## S151. How many amounts does a component join need?

In the [sewing-call audit](../docs/gather-call-bound-results.md) we allowed an evaluator to correct the amounts only where the original construction program joined adjacent components. Independent corrections recovered 53 of the 68 remaining Original misses and 59 of the 84 CE misses. Requiring a single value per changed call reduced recoveries to 14 and 19. A separate amount for each ordered panel pair within the call restored all 53 and 59. These are upper bounds with reference information. A panel pair is visible to the generator, while a source call identifier is not.

## S152. Grouping without construction records

We [trained matched readouts](../docs/panel-amount-results.md) using the same 55,096 training requests. Grouping by the two generated panel addresses and direction, without a call identifier, admits a feasible amount for each group on all 70 directed separated cases. Only 22 contained a group with multiple requests. The learned group model recovered 80 of the 374 requests compared with 72 under Original and 77 after averaging the individual readout's logits at inference. Against each control it gained one complete design and lost another. All methods passed two of the 296 separated designs. We found no benefit to complete programs from this form of sharing.

![Whole-design counts and reference-assisted ceilings for panel-level amounts](panel_amounts.svg)

The left panel retains all 296 separated designs. The right panel includes only the 70 with correct directions. Orange bars count the two already correct designs together with any reference-assisted recoveries.

## S153. Search at distinct stitch counts

A [four-proposal search](../docs/count-frontier-results.md) restricted each proposal to a distinct stitch count. In 366 of 500 designs at least one proposal matched the oriented sewn order, compared with 350 for the original search and 353 for degree diversity. The gain of 20 over the original search came entirely from previously missing counts. For each of the four losses, the original list had a correct proposal at the same count as a cheaper, incorrect proposal in the new list. Coverage of complete instructions rose only from 106 to 108. On 42 novel graphs both lists covered eight signed orders and zero complete programs. This comparison uses reference selection.

## S154. Selection from the count-diverse lists

With [votes for the stitch count](../docs/count-vote-results.md), a single selected proposal matched the signed order on 311 of 500 designs for both the original and count-diverse lists. Two designs changed each way. The count-diverse list had 366 possible hits. Of these, 343 had a vote for their count. Voting recovered 100 complete programs compared with 101 on the original list.

## S155. Scoring a plan by the number of contacts and extra stitches

An [additional image readout](../docs/contact-count-selector-results.md) estimated the number of unordered panel pairs in contact and the number of additional stitches across those pairs. Scoring by both predicted quantities selected five of the eleven newly available orders that received no votes in S154. A training prior alone selected three. Over all 500 designs this readout reversed 23 errors but introduced 42 new ones relative to the first proposal (−3.8 percentage points, 95% paired interval −7.0 to −0.8). The vote remained stronger overall.

## S156. Can global weighting preserve more of the correct plans?

We [enumerated the exact score crossings](../docs/count-score-bound-results.md) for each pairing of planner cost or votes with Direct or Parts. The best shared weight in each family could reach 312, 309, 311 and 313 signed orders respectively. With a separately chosen weight for each image the corresponding upper bounds were 335, 332, 332 and 330. These bounds use the answers to select weights.

## S157. Two assignments on the same generated stitches

Of the 73 excess gathers in S147, [a second signed assignment](../docs/role-transfer-results.md) could check 38 and confirmed the non-gather label on 37. The CE reader from S149 removed 16 of 73 and preserved the correct donor on all 66 useful gathers from the opposite T2 disagreements. Across all 10,158 geometrically matched addresses it reduced missed gathers from 265 to 182, while wrong donors rose from 37 to 54. We kept the original drawing policy.

## S158. Donor choice conditional on identical requests

The [transition table](../docs/donor-transition-results.md) attributes 11 of the 17 extra reversals in S157 to a net change from missed gathers to reversed gathers. Forcing both readers to choose a donor on the same 1,262 matched reference gathers gave 1,198 and 1,197 correct choices. CE reduced false gathers by 19 on 763 matched ease seams and by one on 8,133 plain seams. Exchanging only donor preferences did not improve the count of complete numerical programs.

## S159. Local consequences of mistaken instructions

We trained on the hypothetical 3 mm tolerance violation incurred by redistributing the combined length of two stitched edges for each possible command. [Seam-specific costs](../docs/action-consequence-results.md) gave 91 false gathers on 763 matched ease seams, compared with 108 for cross entropy and 89 when shuffling costs within each declaration class. Missed gathers increased from 182 to 228 relative to cross entropy. Complete signed roles fell from 231 to 222 of 500. These fixed-plan results did not justify redrawing.

## S160. Is ordering the limiting factor?

On 296 designs distinguishable from a fixed gather ratio of 1.10, Original predicted 70 complete sets of sites and donors but only two complete amounts. A [reference-selected monotone function](../docs/amount-order-test-results.md) of the median bin could recover 13 complete sets across designs, or 51 with a separate function per garment. Comparing the same donor and stitch between images with identical generated layouts, ordering accuracy averaged 66.7% over 16 layouts with disjoint target intervals (95% interval 48.5% to 83.1%). This does not establish reliable ordering across images.

## S161. Can an image determine the curve?

A [garment-specific piecewise linear curve](../docs/garment-curve-results.md) reduced mean request error from 28.57 to 25.80 mm on the 70 directed successes in S160. Complete numerical sets fell from two to one of 296. An edge-conditioned control recovered two. Removing the direct image input or shuffling it during training each gave one. We obtained passing coefficients for at least 46 designs with reference access and replayed them through the same floating-point decoder. The curve can express substantially more valid outputs than the learned predictor recovered.

## S162. Replacement across a cyclic attachment

We kept part of the image generator's first proposal and replaced a connected group of panels with a training fragment. A legal replacement preserves the cyclic order and flip bits of the exposed seams on each retained anchor. A [matched control](../docs/connected-replacement-results.md) exchanges prefixes and suffixes with the same image neighbors whenever both cuts have the same number of unfinished seams.

![Three stages of a connected replacement across two retained panels](connected_replacement.svg)

*The [synthetic example](../tests/test_connected_figure.py) keeps panels H1 and H2. The first anchor's flip sequence (0, 0, 1) matches (1, 0, 0) after rotating the start by one. The transferred group adds one panel and one internal stitch. The labels distinguish the illustrated panels and are unavailable to the matcher.*

With the original proposal and up to 64 replacements, the connected method offered correct signed order on 369 of 500 images and the serial control on 366. Exact contour counts were 255 and 269. Among the 42 training-novel graphs, the unmodified generator matched four signed orders. Connected replacement reached five and serial exchange eight. These counts allow the reference to choose a candidate separately for each endpoint. Neither method added a signed hit on those 42 at four edits.

## S163. How many missing layouts can one replacement reach?

We [cut each target](../docs/retained-remainder-results.md) to check which parts could have survived from the image-generated host. We then [searched the joins independently](../docs/exhaustive-joins-results.md) using the same 32 training neighbors. The two checks agreed on every connected-replacement outcome for 111 unfamiliar contours. On the 42 new graphs, five of the 38 signed misses were already incompatible with the retained portion. Another 24 lacked a suitable donor block. Nine had legal replacements, but only one appeared in the finite list. Exhaustive connected search therefore reached 13 designs including the four original hits. Exhaustive serial search reached 12, with eight shared. Even choosing between both families with the reference leaves 25 of 42 without a signed match.

## S164. Can nine image predictions choose a replacement?

![Selection, finite coverage and exhaustive bounds](mixed_replacements.svg)

*Each row shows three counts. The filled dot marks a single blind choice. The circle marks the best result among the original proposal and up to 64 replacements. The end tick marks the exhaustive bound from S163. Overlapping dots indicate equal counts. The last three rows use both families of edits. The same 42 new graphs are included in the left panel.*

We [varied the allocation of replacement slots](../docs/mixed-replacement-results.md) across the same attempts. On 42 new graphs, grouping by panel degree increased the sum of per-image distinct degree profiles from 1,914 to 2,691 out of 2,730 slots relative to alternating the two edit families. The number of images with a correct signed order in the list fell from six to five.

Across all 500 images, 70 initially incorrect orders became available in the degree-grouped lists. On 36 of these images none of the nine frozen predictions supported the correct degree profile. Selecting by degree votes, with signed and exact votes as tie breakers, corrected 15 designs and broke nine. The change was +1.20 percentage points (95% interval −0.67 to +3.12, resampling 308 initial plans). We retained the original single proposal.

## S165. Can the initial placement of each training panel guide image reading?

We used the median height of each panel or seam bundle in the placed training drawings to [assign it a window](../docs/height-routing-results.md) in the supplied front or back render. The window does not depend on the test drawing. All alternatives for the same key, including absence, share the window. All three models also see the entire image.

Routing by height recovered 323 signed orders on 500 designs. Reading the average of four windows recovered 306 and reversing their assignment recovered 298. The paired advantages were 3.4 percentage points (95% interval 0.20 to 6.77) and 5.0 points (1.79 to 8.39), resampling 325 reference contours. The original regional model without an added local branch recovered 313 (difference 2.0 points, −1.27 to 5.41).

The height model recovered all named commands on 77 designs, compared with 75 using the mean. On 42 new graphs it recovered six signed orders but only one complete set of named addresses and no complete command set. An improvement in cyclic order can leave the numerical program unresolved.

## S166. Does spatial assignment help execute instructions on a fixed drawing?

We [froze the same 500 image-generated drawings](../docs/height-execution-results.md) and allowed each of the readers in S165 to choose the operation, direction and amount for the selected edges. Relative to taking the most frequent training vector for each bundle, Height recovered 193 additional commands among 10,138 matched stitches. It gained five complete instruction sets with no losses. Geometric verification gained four designs and lost five. Requiring verification, full command recovery and satisfaction of the issued program gave 77 passes for Height and 74 for lookup. All three differences favored Height, but the 95% paired interval by reference contour included zero (0 to +1.54 percentage points).

Height and Mean passed this joint check on precisely the same 77 images. Reverse also passed 77, with one success unique to each side of its comparison with Height. The ordering effect in S165 did not produce a comparable advantage from changing the instructions alone.

## S167. Does learning operations improve the generated layout?

With [the same height reader](../docs/height-supervision-results.md), learning the construction instructions recovered the signed sewing order on 323 of 500 designs. Summing probabilities of the possible operations during training recovered 326 with the same initialization and parameter count. Height gained 23 designs and lost 26, a difference of −0.6 percentage points (95% grouped interval −3.36 to 2.21). Shuffling operation vectors within a structural option recovered 328. We found no reliable advantage in layout.

Height recovered the complete named program on 77 images. It gained 16 and lost five against the shuffled reader (2.2 points, 0.21 to 4.25). A lookup on the shuffled model's own plans recovered 75 programs, nine more than its learned reader. The two structure-only planners with lookup each recovered 75. Neither paired interval for Height against those planners excluded zero. No model recovered a complete named program on the 42 new panel graphs. These checks precede coordinate generation and projection.

On the same 500 Height layouts, 191 of the 282 net additional correct instructions relative to lookup belonged to designs with [incomplete named addresses](../docs/height-supervision-results.md#where-do-correct-instructions-accumulate). On the 42 new graphs all 45 net gains occurred on such designs. On the fully addressed subset of the 500, 91 net additional instructions yielded five more complete programs. The assignment of names precedes geometric matching.

## S168. Can a common correspondence reveal missed command gains?

We held the [same proposed stitches and two complete command lists](../docs/height-common-maps-results.md) fixed. The evaluator may rename participating panels and reassign parallel stitches. It must use a single correspondence for both readers, including the donor orientation of a self seam. Of the 282 additional correct commands in S167, 110 occurred on drawings whose stitch counts or multigraphs precluded complete recovery.

On 500 images, 121 admitted a correspondence satisfying the emitted commands, 112 admitted one for lookup and 111 admitted a common success. Ten admitted an emitted-only command win. Five of those wins were already present at named addresses. The remaining five could meet the projected length requirements on a common assignment where lookup failed command recovery. This is a diagnostic of possible correspondences. On 42 new graphs, 34 drawings had incorrect stitch counts and the other eight still lacked a fully correct list under every admissible assignment.

## S169. Can a better layout rescue the current reader?

On the 34 new graphs with the wrong stitch total, we let the reference [choose any legal combination of local structures](../docs/height-vocabulary-results.md). We dropped cyclic order and flip requirements and kept exact port conservation. One design admitted a complete program with the original image-conditioned decisions. Three did with any training vector and its numerical medians. Ignoring amounts increased these counts to 11 and 33. All searches resolved. These are necessary conditions before drawing. A new layout alone cannot clear the registered target of 17.

## S170. Whole-bundle agreement favors equality when amounts are uncertain

We [selected entire command vectors](../docs/height-bundle-choice-results.md) using the probability that all parallel stitches agree on the same training example. Height's image probabilities weighted the training refinements. Holding the 500 generated layouts fixed, the new decision raised complete named programs from 77 to 81 (five gained, one lost). The 95% interval for the paired increase was 0.00 to 2.15 percentage points. Correct operation types fell by 152. We retained the original model.

A breakdown by independent reference type accounted for the change. Equal-length requests contributed 66 extra correct commands, ease contributed six and larger gathers lost six. Of 1,423 larger gathers, the original reader identified 1,192 as gathers and the new decision identified 969. An objective that rewards tight numerical agreement can favor equality on an uncertain gather.

## S171. Do correct sewing orders survive coordinate generation?

Height's [independent drawings](../docs/height-drawings-results.md) recovered 323 signed orders, compared with 306 for Mean and 298 for Reverse. Joint passes were 78, 74 and 79. All seven gains and three losses against Mean occurred where the two models generated different action streams. The paired difference was +0.8 points (95% interval −0.46 to +2.24). Replacing Height's commands by training lookup on the same drawing reduced joint passes to 74 but increased verified designs from 83 to 84. Height did not meet the criteria for promotion.

Of Height's 323 correct orders, 137 lacked a complete geometric assignment, 92 more failed instruction recovery and 16 more failed downstream checks. None of the 111 unfamiliar contours passed jointly. Of the five additional opportunities in S168, two yielded actual joint gains and three lacked a complete match.

## S172. Correcting role and amount errors separately on Height drawings

On the [same 500 drawings](../docs/height-interventions-results.md) we replaced instructions only where the initial map was complete. Attaching every reference command to the original projection raised joint passes from 78 to 83. Solving with those commands gave 104. The 21 additional passes over attachment correspond to 4.2 points (95% interval 1.58 to 7.35). Repairing wrong types or donors alone gained 10 passes, correcting numerical errors alone gained 13 and repairing both added three beyond their sum. The paired contrast between the single repairs included zero. Among 111 unfamiliar contours only seven had complete matches. None passed jointly with the privileged intervention.

## S173. Hard movement limits with correct commands

We [minimized required motion](../docs/height-motion-results.md) on the 189 initial matches in S172. Of 85 failures after exact execution, 38 had a seam excluded even with independent endpoint and control motion. Another 23 had an isolated exclusion only with fixed directions, three failed single requests under closure and 14 failed only under multiple requests. Seven remained within the linear screen. All seven initially matched drawings with unfamiliar contours exceeded the 10 mm limit in the original geometric family.

## S174. Rotating chords and changing normalized curve shapes

We [retried failed requests](../docs/height-curve-motion-results.md) without reference labels. Of 500 image-generated Height drafts, 143 already satisfied their own commands and 265 had an isolated seam outside the relaxed 10 mm motion bound. Of the remaining 92, rotating the stitched chords with fixed normalized curve shapes gave 14 accepted replacements. Independently moving the interior Bézier controls gave 13. Both methods verified the same 86 drawings, including the same 80 joint successes. Relative to the original projection each gained two joint passes. Neither produced an accepted replacement on the 111 unfamiliar contours.

## S175. A matched comparison with layout supervision and training lookup

The [autonomous drawing comparison](../docs/height-supervision-drawings.md) used the four planners from S167. Height emitted achieved 78 joint passes against 75 for Direct lookup, 77 for Marginal lookup and 68 for Shuffled emitted. Only the interval against Shuffled excluded zero. All ten net gains against Shuffled came from identical layouts with different command lists. Both Direct and Marginal lookup verified 86 drawings against Height's 83. Relative to unprojected Direct geometry, Height's mean IoU fell by 0.002636. None of the four arms passed jointly on a new panel graph.

## S176. Reference intervention on the independently trained layout control

[Direct with lookup](../docs/height-interventions-results.md#transfer-to-direct-with-training-lookup) had 192 complete initial assignments. Attaching exact declarations increased joint passes from 75 to 86 and executing them raised the count to 102. The paired gain over attachment was 3.2 points (95% interval 1.30 to 5.35). Correcting role sites alone added 17, correcting amount sites alone added seven and correcting both gained three beyond their sum. The interval comparing individual repairs again included zero. We saw no joint success on new graphs.

## S177. A wider movement allowance changes the ranking on T2

On [500 autonomous Height drafts](../docs/relative-drift-results.md), minimizing the worst relative edge-vector change reduced the mean of that quantity from 0.5825 to 0.1716 on 176 common accepted retries. The matched minimum-movement solver achieved 85 joint passes and the relative objective 84. Both lost more than .002 in mean IoU and stitch F1 against the archived 10 mm policy. We retained the original policy.

With the relative objective and a common 30 mm limit, forcing equality passed T2 on 162 designs against 144 for predicted commands. Under complete initial matching predicted commands led 105 to 92. Under incomplete matching equality led 70 to 39. In a [post hoc replay](../reports/relative_drift_sources.csv), 23 of 46 equality-only T2 wins involved failures solely on predicted seams without a reference match, which the checker treats as equal. The data do not reveal the intended rule for those seams. Independent verification favored predicted commands 93 to 86. Neither policy verified a new panel graph.

## S178. Can compatible image regions teach unfamiliar layouts?

In a [paired composition study](../docs/height-composition-results.md), we exchanged the lower part of each of 821 pairs of training plans with identical cross-boundary port use. We exchanged the corresponding image features and kept the training budget fixed. Signed orders fell from 323 to 317 of 500 and from six to four of 42 novel panel multigraphs. Even with a reference choosing among the four model outputs, only ten new graphs had the correct signed order, two recovered every donor and none recovered the entire numerical program. The original fit remains the control.

The mixed training examples contained six of the 42 new graphs up to renaming. A [reference-assisted search](../reports/composition_bound.csv) established that exhaustive pairing at the same split could provide twelve. Letting each target choose any one of three splits raised that to seventeen. This limit concerns direct exposure by regional exchange. A network can produce a graph that never appears in training.

## S179. Source count for a complete named program

We allowed [local choices from different training designs](../docs/local-parent-support-results.md) while fixing the original names, seam addresses, free slots and flips. On the 42 new panel graphs, reciprocal exchange between two training designs could supply 31 layouts and 17 directed programs. Allowing a reference to set a shared scale in each bundle's training range gave 14 complete programs with two sources. Thirteen more required three and two required four. Training-wide class statistics were available for calibration. Copying complete observed vectors from selected occurrences instead reached three with two sources and 24 with unrestricted sources. These are representation checks before generating geometry.

## S180. Choosing the sources from the image

The [blind four-source generator](../docs/source-selection-results.md) selected each successive training row by the probability of the positive typed choices it added. It recovered 321 signed orders and 118 complete signed programs on 500 images, compared with 323 and 119 for unrestricted Height. The new graphs yielded four signed orders and no complete program. In the separate named capacity check, four selected rows retained only four of the 29 adjustable programs in S179. An exploratory extension to 64 rows retained 24 if the reference supplied the scale and only two under class medians. This extension measured candidate availability only.

## S181. Decoding the longer lists

[Extending both source policies to 64 rows](../docs/wide-source-results.md) returned six signed orders and zero directed programs on the 42 new graphs for each policy. Greedy64 and unrestricted Height agreed on every signed, directed and full pass across 500 designs. With the correct layout supplied on the 28 new graphs where Greedy64 offered all required roles, it selected three complete directed programs. This diagnosis gives the reader the missing addresses and flips.

## S182. Errors within the same sewing call

We [traced the decisions from S181](../docs/call-type-results.md) to the original calls that issued the sewing instructions. On those 28 layouts, 55 of 134 type errors had a correct sibling in a call requesting a uniform type. On 56 errors the model made the same wrong decision on every segment in the call. A plurality vote with privileged call membership raised complete type recovery from three to eight designs but repaired only 13 segments at a cost of eleven new errors. The vote ignores donor and amount.

![Autonomous and supplied-layout outcomes for the same 24 designs](supported_layout_errors.svg)

**Two diagnoses on the same 24 designs.** We restricted both panels to the designs for which the reference could select the correct named layout and roles from Greedy64 and adjust the scale in each bundle. The autonomous decoder used medians. In A, a design leaves the count at its first error. In B, we supplied the masks, addresses and flips. A sibling is another segment of the same recorded call. Apart from mixed calls, all segments within a call requested one type. The bars in each panel use its own denominator. The [plot script](../scripts/plot_supported_layout_errors.py) checks that both partitions are exhaustive.

## S183. Image evidence conditional on a supplied layout

In the [branch replacement study](../docs/branch-role-results.md), we held the 64 image-selected training sources and the reference layout fixed. On the same 28 designs the original model selected 546 correct types among 610 sleeve, BodiceHalf and cuff seams. Replacing just the local input with that from another design reduced the count to 527. The difference came entirely from sleeve and BodiceHalf calls, with a gain of 21 there and a loss of two at cuffs. Complete type recovery stayed at three. Replacing just the global input reduced the number of correct directions across all seams from 1,301 to 1,261 but increased the number of completely correct directed plans from three to six. These are conditional controls on an exploratory development subset.

## S184. Conditional supervision of directed roles

We [added a conditional operation loss](../docs/branch-supervision-results.md) to one branch of the Height model while retaining the original labels and joint loss. We summed the probability mass of refinements with the same types and donor sides given the correct connection. At prediction time the model had to choose its own connections. The local auxiliary term gave 208 complete directed plans versus 201 for the original loss. It lost 56 correctly directed requests at named addresses. The global auxiliary term gave 221 directed plans and a net gain of 78 named directions. Requiring amounts as well reduced the counts to 120 for Local, 119 for Height and 118 for Global. No new graph passed the complete program check.

## S185. Availability of amounts for the additional plans

We selected Global for [a follow-up after seeing S184](../docs/branch-amount-results.md). It gained 32 complete directed programs and lost twelve against Height. A reference could choose a shared amount within each bundle's training range for 31 of the 32 new directed programs. Two passed at the training medians. Across 500 development images Global permitted 218 signed programs at these reference-selected scales. This is a feasibility calculation conditional on a predicted layout, refinement and donor. It does not recover scales from the image.

## S186. Transferring and selecting numerical predictions

A [frozen image regression](../docs/branch-axis-results.md) applied to Global's directed choices yielded 114 complete signed programs against 118 with training medians. Within the 32 newly directed cases, every individual numerical reader passed two. Even with the reference selecting the best complete vector [for each panel pair](../docs/reader-cover-results.md), only two could pass. Of the remaining thirty, twenty needed changes on at least three panel pairs and 26 required a gather correction at every minimum-error assignment. This limit applies to the current menu of predictions.

## S187. Local dependence of failed gather amounts

We [replayed 26 native designs](../docs/gather-response-results.md) from S186 and perturbed 22 control values per design at two step sizes. Of 572 pairs of interventions, 571 preserved the tracked declarations and layout with stable responses. All 177 failed gathers responded to a tested control, including 65 with no recorded parameter path. In the 20 designs with three or more failing gather bundles the local ranks summed to 40 for 122 bundles. Every design in this subset had lower rank than its bundle count at both steps.

## S188. Sharing an amount through local edits

[Grouping by response signs](../docs/gather-sharing-results.md) produced 37 groups across the same 20 designs. Eleven admitted one continuous ratio per group within 3 mm that remained compatible under shared multiplicative changes across all tested edits. Eight admitted one value per garment at baseline. All nine failures of the response grouping already occurred before any edit. Native response signs are privileged evidence. These checks concern only selected failed declarations and do not establish recovery from pixels.

## S189. Sharing amounts on the generated graph

We [grouped all predicted gathers](../docs/panel-gather-sharing-results.md) using only the donor and receiving panel graph. The evaluator then chose continuous values for each group at a fixed signed correspondence. Of 221 correctly directed plans, 114 had at least one gather. All 114 admitted one value per ordered panel pair. Choosing the side with fewer panels in each connected component reduced 476 variables to 315 but left only 90 designs feasible. Seven of the 24 conflicts would have been missed by testing only the failed gathers. Holding ease at the predicted medians, feasible full programs fell from 199 to 179 of 500. The unmodified median predictor passed 118. We retain separate outputs per ordered pair.

## S190. Voting with local image evidence

We [intersected the training intervals](../docs/local-gather-vote-results.md) within each selected refinement and donor side and gave each contributing design one vote. We predicted the ratio covered by the most votes among 32 neighbors in a five-row image window. All other instructions and generated connections remained fixed. On 500 development images the local method gained three complete programs and lost three compared with the original 118. All three losses and two gains also occurred when voting without image selection. Using a window from the opposite height yielded 120 complete programs. These observations give no clear advantage to the proposed spatial assignment for predicting amounts.

## S191. Crossing layout and instruction prediction

We [used a single frozen instruction predictor on two generated layouts](../docs/crossed-readers-results.md). On Height it gained four joint successes over lookup, including two from replacing commands on unchanged lookup coordinates. On Marginal it gained three, including two without moving a vertex. Switching from Marginal to Height under lookup lost three on net. Thus the four additional successes on Height account for the one-design net difference between the original systems after including the layout effect. The comparison on Marginal requires two models and measures transfer. It does not match the inference budget of a single generator. Neither layout met the registered criteria for a reliable joint gain with preserved geometric verification.

## S192. Which matches account for the extra correct commands?

On the [same assignments](../docs/cross-reader-opportunity-results.md), 147 of 190 net additional correct commands on Height and 122 of 150 on Marginal occurred on partially matched designs. Within fully matched designs both models gained correct ease instructions and lost correct equal-length instructions. Even allowing the reference to choose between the two readers independently at every generated stitch gave only 97 complete instruction sets per layout, one more than the Height image predictions and equal to the Marginal image predictions. On the fixed lookup coordinates this added no joint successes.

![Matched instruction differences for Height and Marginal](crossed_gains.svg)

## S193. A motion bound with mobile curve controls

On the image policies of S191, 17 Height and 16 Marginal drawings had complete correct instructions and residual errors. We [bounded maximum directed error from below](../docs/cross-motion-results.md) while allowing each shared vertex and Bézier control to move independently by 10 mm in L1. Circular arcs could translate. Replaying the dual variables excluded 13 and 12 drawings respectively at 3 mm tolerance. The exclusions agreed for predicted commands alone and for the independent declarations. Each layout had two verified solutions and two unresolved cases. The recovered images coincided between layouts. The Marginal search used independent declarations, so its witnesses have diagnostic value only. This limits the scope for a new optimizer on these drawings. It leaves open how well a different generator could place the original curves.

## S194. Exchanging predictions within one sewing layout

In 53 repeated Height layouts we [exchanged predictions between all distinct images](../docs/layout-exchange-results.md). We averaged over donors for each of 214 targets and resampled layouts. On the original drawing, target instructions improved joint success over donor instructions by 1.60 percentage points [−0.23, 3.45]. On a donor drawing this fell to 0.02. The interaction was 1.59 [0.48, 3.00]. With instructions fixed, target geometry improved joint success by 3.65 [1.63, 5.71] and panel IoU by 19.93 [16.38, 23.26]. Only one of 42 new graphs had an eligible donor. The result is conditional on predicted layouts that recur.

![Effects of replacing only geometry or only instructions on repeated layouts](layout_exchange.svg)

## S195. Sharing a length target while learning corner vectors

The [corner-conditioned generator](../docs/corner-requests-results.md) used the image planner of S191. Each vertex received both incident requests and the signed length changes needed on the sides touching it. All variants used the same frozen plan and 10 mm final projection. Their raw drawings could differ. Relative to Free, the mean over designs of the maximum vertex displacement before projection was 57.73 mm for Coupled. The fully trained head gained 19 joint successes and lost one against Free (+3.60 percentage points, 95% interval +1.78 to +5.61). The interval included zero against both the frozen allocation and training lookup. Every completely matched and correct Coupled image program passed jointly. That condition held on just 96 of 500 inputs and none of the 42 new graphs. Stitch F1 fell by .00735 relative to Free.

## S196. Checking the cut before choosing coordinates

After observing the cutting failures in S195 we [selected Free coordinates whenever the proposed drawing failed T1](../docs/cut-before-solving-results.md). The selected coordinates retained the same commands. On Coupled image we used Free 87 times. Cut failures fell from 86 to 60 with six fewer T2 passes. No joint or verified outcome changed. Against the original Free generator the joint gain was 18 and stitch F1 fell by .00123. Applying the same selection to lookup yielded 92 joint successes and 58 cut failures against 96 and 60 for the image policy. The difference in joint success remained uncertain. Only one of the 97 completely correct image programs failed joint verification.

![Matched T2 results and exploratory cut intervention](corner_outcomes.svg)

## S197. Supplying the intended sewing plan on unfamiliar graphs

On the [42 development designs with new panel multigraphs](../docs/novel-realization-results.md), the autonomous Coupled model passed none jointly. When given the exact anonymous layout and directed declarations, it met every reference length on the intended edges of 36 designs after solving. Of those, 17 also passed cutting. Three passed joint verification, the same three as the frozen Late model with declarations. All 14 losses between the intended-edge cut check and joint verification had incomplete initial matches. Holding the target panel identities fixed for diagnosis let the original edge matcher recover every stitch on these 14. This shows sensitivity to panel assignment even when the discrete plan is correct. It gives no additional credit under independent scoring. The serialized references themselves exceeded 3 mm on 95 of 2,194 seams. None of the generated drawing's 27 residual failures under declarations coincided with these.

## S198. Panel dimensions and normalized outlines interact

We [changed only the panel assignment step](../docs/outline-factors-results.md) on the 42 supplied layouts of S197. Replacing each bounding box by its intended dimensions reduced mean centered distance to the intended panel from 18.06 to 9.56 mm, yet complete geometric assignment rose from five to seven designs. Replacing the normalized shape alone raised the count to ten. Replacing both raised it to 33. A single reference-derived garment scale also attained ten despite increasing mean distance to 18.22 mm. Each condition held generated edge coordinates fixed. The substitutions provide evidence of assignment sensitivity and cannot be used to count additional joint successes.

![Feasibility after solving and effects of width, height and normalized outline on panel assignment](novel_geometry.svg)

## S199. Predicting changes to normalized shape across sewn panels

On the same 42 designs we [trained two residual heads](../docs/panel-feedback-results.md) with identical parameter counts over frozen Coupled vectors. Each predicted vertex shifts in units of the panel spans before reallocation and closure. Local pooled information on the current panel. Neighbor also pooled features of the panels joined to it. Under supplied actions and declarations, Local and Neighbor each raised joint success from three to four. They recovered different fourth designs. Both continued to pass the same 17 intended-address and cut checks. Under autonomous plans both improved mean stitch F1 from .536 to .554 but lost the only complete initial assignment and retained zero joint successes. The experiment provides no evidence that the extra neighbor message improves joint success relative to Local.

Crossing old and new initial panel assignments with both sets of generated edges reproduced both gains and losses by changing the panel assignment alone. After solving, Neighbor reduced distinct autonomous cut defects from 78 to 66 while retaining all 25 failing designs. Reducing defect counts can leave an entire set of unusable designs unchanged.

## S200. Do curved edges cause the self-intersections?

On the 42 supplied plans of S197, the original Coupled projection reduced the number of intended seam errors from 70 to 27. The same 25 panels still exhibited crossings. [Straightening every edge](../docs/curve-crossings-results.md) removed eleven of those flags, introduced nine elsewhere and left 256 seam errors. Of the 14 panels still flagged under straightening, twelve also crossed when assigned the reference curves. Supplying intended vertices instead resolved the original flags on all 14. Across all panels this last substitution increased the number of intended seam errors to 269. Vertex position and curve description jointly affect the outline, and either substitution can break a length relation.

## S201. A finite change that preserves every length

Following S200, we [reflected consecutive chains](../docs/cut-reflection-results.md) of straight and Bézier edges about the line between their endpoints. A single reflection retained both endpoints and the internal lengths. Only two of 2,537 nontrivial alternatives on the autonomous plans produced cut-safe panels within 10 mm of the unsolved drawing. Neither cleared a whole design. Under supplied plans one design cleared cutting. Changing more than one edge offered no gain in whole designs over reflecting individual curves. Even ignoring the cap, only four autonomous designs had a clean candidate on every failed panel in this search.

## S202. Which lengths need to stay fixed?

We [optimized vertices and Bézier handles](../docs/continuous-cut-results.md) under the same 10 mm bound and rechecked each proposed panel. Holding every solved length fixed repaired four of 54 failing autonomous panels and left 25 designs failing. Allowing changes to unstitched lengths on the remaining failures repaired six more panels. Only one whole design cleared cutting. On the supplied plans both variants cleared three designs. No T2 or joint pass changed. Every vertex on 17 failing autonomous panels touched a circular arc. Fixing arcs in this formulation left those panels with no free variables.

## S203. Can moving arcs unlock the remaining panels?

We [allowed rigid arc motion and then changes in sweep](../docs/arc-cut-results.md) on panels with no free variables in S202. Both searches retained all earlier corrections and bounded displacement along the entire curve. Neither repaired any of the 17 locked autonomous panels. Of 16 such panels with supplied plans, one passed after a rigid movement. Another failure on the same design prevented a complete pass. The optimizer often failed to converge, so these results apply only to the tested searches.

## S204. Do different segment counts account for missing graphs?

Among the 42 unfamiliar graphs, 18 proposals had a different panel count and 16 more had the right number of panels but a different number of stitches. We [merged neighboring stitches](../docs/seam-subdivision-results.md) only when they continued through a common partner vertex with consistent direction on two distinct panels. Just two of the 16 agreed on cyclic runs and free intervals after this relaxation. The other 14 differed even in which panels touched, including self joins. This rules out subdivision alone on these 14 without assigning manufacturing equivalence to the remaining two.

## S205. How far are the 14 incorrect contact graphs from the reference?

We [enumerated single contact changes](../docs/single-contact-results.md) under arbitrary panel relabeling. Keeping self joins fixed, only two of the 14 could be recovered, both by adding a missing contact between distinct panels. Ignoring self joins entirely accounted for two other cases. Even under that relaxation ten required more than one inter-panel change. Together with the 18 incorrect panel counts, these ten account for 28 of 42 designs beyond the reach of a single cross-panel edit on a fixed set of panels. This diagnostic uses reference graphs and gives no new generation successes.

## S206. Training the choices around a panel together

For each panel in a training design we formed a tuple of its boundary mask and all its incident sewing decisions, including absences. We [added a local softmax over observed tuples](../docs/incident-training-results.md) to the Height training objective. At generation the original decoder could still combine edges in new ways. Including operation categories in those tuples gave 338 correct panel multigraphs on 500 images compared with 331 for the original training. The new planner gained 26 and lost 19 (+1.4 percentage points, 95% interval −1.28 to +4.08). It lost five on net among the 111 unfamiliar contours. On the 42 unfamiliar multigraphs it gained three graphs and lost three. Including operation categories recovered 81 complete named programs against 86 using only stitch addresses in the auxiliary objective. Neither training rule met the criterion for replacing Height.

## S207. Comparing the resulting drawings

We [drew all four sets of plans](../docs/incident-drawings-results.md) with the same frozen model. Incident gained five joint passes and lost three against Height. Repeat, which only changed the weighting of local training decisions, tied Incident at 80 of 500. Holding Incident coordinates fixed before projection, predicted commands passed jointly on 80 designs versus 36 for equality and 77 for the training mode. On independent geometry verification the respective counts were 84, 69 and 90. Thus a net gain of three joint passes over the lookup accompanied six fewer verified drawings. All four planners under their own commands failed jointly on all 111 unfamiliar contours.

## S208. How much of the remaining error can the solver correct?

For the 191 Incident proposals with complete initial correspondence, [attaching reference declarations](../docs/incident-interventions-results.md) to the projected drawings added four joint passes. Executing those declarations from the raw coordinates added 22 more. The 309 incomplete cases retained their failures. Repairing just the operation and donor or just the amount added eleven passes each on disjoint designs. Four more required both changes. The original and new planners each gained 26 designs in total. The difference between their improvements was 0.00 points (95% interval −0.81 to +0.76). None of the 42 unfamiliar graphs passed even in this diagnostic. Only two had all stitches initially matched, and neither retained complete matching after exact execution.

![Paired changes under the new training objective, lookup and transferred commands](incident_pairs.svg)

## S209. Can a different correspondence rescue the generated programs?

Across [four image-conditioned plans per design](../docs/tuple-reach-results.md), 30 of the 42 unfamiliar graphs never have the correct stitch count. A further design has no compatible panel multigraph. Seven fail at geometric panel assignment and four have a fully matched proposal. Even permitting arbitrary permutations of participating panels and matched stitches, only one design admits its entire predicted program at 3 mm. The original independent joint criterion passes none. Each coverage count permits reference-assisted selection of one intact plan per design.

## S210. Signed command errors and geometric obstructions

Nine designs have a proposal preserving sewn order and flip. Across their 423 seams, at least 37 commands require a type change. The minimum rises to 117 when donor and amount must also be correct. Even with exact declarations supplied, [independent length intervals](../docs/tuple-reach-results.md#signed-order-and-limited-movement) exclude at least 73 seams under the current 10 mm projection. Relaxing the bound to 20 mm would still exclude 29. The minima are optimized separately. They describe this projection family on these generated drawings.

![Whole-plan coverage and the minimum number of unattainable seams on signed matches](tuple_reach.svg)

## S211. Drawing under predicted and transferred commands

On the same 42 unfamiliar graphs, [Incident with Coupled](../docs/tuple-allocation-results.md) satisfied its own commands in 36 cases, up from zero with Free. Cutting failures increased from 18 to 24 and stitch F1 fell from .571 to .549. None of the twelve autonomous combinations achieved an independent joint pass. Supplying declarations by signed sewing order on generated layouts gave three joint passes across four Coupled planners. Each planner passed just one case. The other 33 designs without a signed layout remained failures in the denominator.

## S212. A command change before drawing and after projection

The [three assisted successes](../docs/tuple-allocation-results.md#which-designs-changed) already passed before final projection. Only one overlapped the three successes [on supplied layouts](../docs/novel-realization-results.md). On the four planner/design pairs contributing these three successes, the autonomous drawings met their own requests and passed cutting. Applying the transferred requests to their unchanged final geometry left 42 of 182 seams outside tolerance, affecting all four proposals. Selection on assisted success limits this comparison to a mechanism check.

## S213. A shared latent choice for command prediction

We conditioned two [four-component mixture models](../docs/shared-program-mixture-results.md) on the same image features and generated Height layouts. The models shared the same architecture, initialization and optimization schedule. Marginalizing one latent choice per garment recovered 122 complete programs under signed correspondence. Independent choices per seam recovered 118. There were 12 gains and eight losses, a difference of +0.80 percentage points (paired 95% interval −0.98 to +2.52). Shared incurred 41 additional command edits across 323 structurally compatible designs. Even a reference choosing per seam between the four component modes and the marginal mode recovered no additional complete programs among the 42 unfamiliar graphs on any planner. This test fixes the generated layout and measures command recovery before geometric execution.

## S214. Selecting commands by probability of agreement

We used the generated receiver length to [pool the probability of commands](../docs/mixture-windows-results.md) that agree within 3 mm. On the same 500 layouts this improved the number with correct types and donors from 208 to 213 but reduced complete program recovery from 122 to 117. There were four gains and nine losses (−1.00 point, 95% interval −2.29 to +0.22). Two losses concerned roles and seven retained all roles but missed amounts.

## S215. Error due to discrete numerical support

For 38 of the 86 designs with all roles correct but incomplete programs under Shared, at least one required amount fell outside the tolerance of every available value. All 68 such sites were gathers. On the remaining 48 designs every required numerical request had a compatible value. [This partition](../docs/mixture-windows-results.md#which-errors-could-more-numerical-precision-address) conditions on the generated roles and does not infer that the render determines the commands.

![Comparison of whole-program recovery and the errors due to numerical support](mixture_recovery.svg)

## S216. Learning the amount within a gather interval

On the 500 development layouts produced by Height, we held predicted operation types and donors fixed. We trained three [continuous gather predictors](../docs/physical-ratio-results.md) on 55,096 training gathers. Using the receiver length to set the width of a 3 mm training tolerance recovered 125 complete signed programs compared with 124 using conventional supervision. Of 38 designs excluded by the former discrete values, one became correct. Returning each predicted amount to its discrete representative recovered a different design for the same total of 125.

## S217. Following the same changes through geometric projection

We [projected the programs on identical generated drawings](../docs/physical-ratio-results.md#projection-on-the-original-drawings). Two of three signed gains against conventional supervision became joint successes. The third drawing lacked complete spatial correspondence. Neither signed loss cost a joint pass. Joint success increased from 77 to 79 of 500 (+0.40 percentage points, paired 95% interval 0.00 to +1.26). The interval included zero. Of the 111 unfamiliar contours, three passed T2 under the physical loss, all with incomplete correspondence. No unfamiliar contour passed jointly.

## S218. Penalizing exchanges of two panels

We [trained the same outline correction](../docs/panel-swap-loss-results.md) with and without a penalty for swapping two similar panels within one garment. Before projection, the penalty gained seven complete assignments and lost one (+1.20 percentage points, paired 95% interval +0.19 to +2.46). Against the original Coupled generator it gained five and lost five. All three methods kept the same 500 image layouts and seam instructions.

![Effect of the exchange penalty relative to the matched and original controls](panel_swap.svg)

## S219. Which exchanges matter after projection?

Of the seven new complete matches against Point, two led to new joint passes. One already passed with Coupled. Among eight changes in initial matching, [crossing the panel assignment with the coordinates for edge matching](../docs/panel-swap-loss-results.md#which-geometry-determines-the-change) attributed five to panel exchanges and three to the edge matcher. The training proxy reproduced none of the five changes in preference. Each involved a cost gap below 0.1 mm on at least one drawing.

## S220. Sensitivity of joint success to boundary sampling

We [recomputed the panel assignments](../docs/panel-swap-loss-results.md#full-cohort-sensitivity-check) before and after solving at 1 mm instead of 2 mm. Nothing moved in the stored patterns. At 1 mm, Swap, Point and Coupled passed jointly on 97, 96 and 95 designs. At the registered 2 mm they passed on 96, 94 and 96. Only one of Swap's two gains against Point at 2 mm survived on the same design. None of the 42 unfamiliar multigraphs passed jointly at either spacing.

## S221. Learning panel degree counts

We [added three losses](../docs/degree-count-results.md) to the same image planner. Each used probabilities of the existing mask options. Supervising the degree thresholds of individual panels recovered 340 of 500 graphs, compared with 340 for supervising expected counts, 337 for supervising count distributions and 331 without auxiliary supervision. On 42 unfamiliar graphs the counts were 7, 5, 6 and 8 respectively. The distribution loss gained two and lost three against individual supervision. None met the registered criterion to advance to drawing. The independent-panel approximation may be poor when the decoder must cover every sewn edge exactly once.

## S222. Separating missing proposals from selection errors

We [froze seven first plans per image](../docs/degree-selection-results.md) and selected one intact plan with the seven models' mean structural log likelihood. Adding a score for panel degree counts changed three choices on 42 unfamiliar graphs without changing which six graphs were recovered. The seven plans contained a correct graph for 14 images. On 26 images all seven missed the stitch total. Two more had the correct count available but lacked the correct graph. No candidate recovered all named instructions on any of the 42. These observations bound selection within this proposal set only.

## S223. Can training evidence decide which seam commands to keep?

On the same 500 Program drawings, we [replaced a disputed operation or donor](../docs/role-support-results.md) when the emitted role had never occurred at the selected training key. Rotating these decisions within each drawing retained the same number of replacements. The proposed selection recovered 56 more exact instructions and passed 25 more local checks than rotation, a local difference of 0.175 percentage points with a contour interval of [−0.050, 0.451]. It fell 41 local passes short of using Procedure throughout. Only two of the 91 drawings with different selections had complete correspondence. Neither verified. The two selectors and the original emitted commands all verified the same 76 garments and passed jointly on the same 64.

## S224. Timing the contact response during sewing

In [a controlled replay](../docs/terminal-zones-results.md) we kept six source placements that started without nonlocal intersections. Each garment completed 400 substeps before gravity. In the original solver, 1,666 of the 2,400 substep endpoints had intersecting faces after excluding pairs sharing a virtually stitched vertex. Checking after all position constraints and fitting a local rigid motion before velocity reconstruction left all endpoints clear. So did resetting the affected vertices to their previous positions. Neither method had to undo an entire substep.

We limited extra mean gap to 0.1 mm, extra 95th percentile absolute strain to 0.01 and extra maximum body penetration to 1 mm relative to the unmodified run at frame 39. Five of six garments met all limits with the rigid fit and three with local restoration. The largest excess gap relative to the original under the rigid fit was 0.550 mm. Even with clear sampled positions, the average maximum seam gap across garments was 136.3 mm. Neither continuous contact safety nor seam closure follows from these counts.

## S225. Paired generated garments before gravity

We [transferred the selected rigid correction](../docs/generated-zones-results.md) to seven pairs of generated garments with different 2D verification outcomes. Two pairs began with intersections on both sides and count as failures. All remaining trials were clear at every inspected substep with the correction, but both variants exceeded the limit on mean seam separation on two more pairs. The two command sources met every limit on the same three of seven designs. This result concerns the first 40 frames without gravity.

## S226. What the first two numbers exclude

We [recovered the count headers](../docs/header-coverage-results.md) before the first panel from every development and external attempt, including decoder failures. Of the 26 unfamiliar graphs where all seven S222 planners missed the stitch count, 22 had a pair of totals represented in training. Allowing a reference to choose either raw 8B output supplied both totals on only one of the 26. Even on the five external families with both totals seen together during training, only eight of 80 images had either header correct. These eight all came from one skirt family.

On 500 development images, Program with Emitted had 108 T2 passes, ten with too few stitches and six with too many. Raw Geometry had 80, seven with too few and none with too many. Retaining passes with both counts correct gave 91 and 73, compared with 95 for Geometry with Procedure. Requiring correct counts and requiring complete geometric correspondence are separate sensitivity analyses.

## S227. A closed seam on a fallen garment

We [extended the correction through gravity](../docs/gravity-zones-results.md) for all five initially clear pairs. With the two initial failures included, both command sources went from zero to two of seven designs that converged, ended clear and retained the opening around the body. The same two designs passed under both command sources. One also met all three deterioration limits. Neither had a peak seam gap within 3 mm. In a subsequent cross-check, all five corrected trajectories that met the gap threshold alone had fallen below the body.

## S228. Searching for changes in connected panels

We [ranked graph alternatives](../docs/edit-margin-results.md) by excess structural cost or by that cost per changed graph decision. The latter raised coverage on 42 unfamiliar graphs from 11 to 12 with three gains and two losses. On all five disagreements the other list lacked the correct stitch count. The image selectors recovered six and seven graphs respectively. The shared initial plan recovered eight. Both searches returned four plans per image, but normalization required 6,531 optimization calls against 1,500.

## S229. When rewiring cannot recover the target

Pooling the seven S222 proposals with both lists from S228 left 23 of 42 unfamiliar graphs without a correct stitch count. We [allowed an independent reference to replace all stitches](../docs/boundary-capacity-results.md) while keeping each panel's number of boundary edges fixed. A target is feasible under this relaxation exactly when the panel counts match and sorted target degrees fit within sorted edge counts. Self stitches consume two addresses. Seven designs lacked the right number of panels, one more lacked enough edges in total and six more lacked capacity on individual panels. Thus even unrestricted rewiring fails on at least 14 of the 23. This bound concerns matching the designated construction on these proposals. It does not rule out alternative constructions.

## S230. Learning joint sewn and free edge counts

We [added a training loss](../docs/boundary-energy-results.md) for the joint distribution of panel presence and the numbers of sewn and free edges. On 42 unfamiliar graphs both the joint score and a sum of marginal scores recovered four exact discrete contours, with one gain and one loss. Across all 500 images the joint score recovered 211 contours against 207 with the marginal scores and 195 with Height. All three recovered 77 complete programs under the original address test. Neither new predictor made any of the 14 failures in S229 feasible under arbitrary rewiring.

## S231. Order-based addresses during generation

We [indexed links by their ranks among sewn edges](../docs/ordinal-cover-results.md) during joint selection of panel masks and connections. With unchanged image scores, 170 designs acquired an absolute bundle outside the per-pair training vocabulary. Only one of those designs recovered an exact discrete contour. On 42 unfamiliar graphs, correct signed orders fell from six to three. Weighting ordinal variants by training frequency recovered four.

## S232. Checking all commands under the same mapping

[Permuting panels and rotating the origin](../docs/boundary-program-order-results.md) preserved the structural counts. Of 27 additional signed matches with the joint score in S230 compared with Height, 18 failed on operation type, two on direction and six on value. One passed. Among 309 common signed matches there were three full command gains and six losses. No complete signed program was recovered by any of the six planners on the 42 unfamiliar graphs.

## S233. What a tie rule recovers

Among the 50 signed orders lost by Rank, the [best score for the original named layout](../docs/ordinal-ties-results.md) tied the winning score on 29 designs. On 15 of these, reaching that score for the original layout required changing the source option. A subsequent image-only rule compared the regrets of the two original outputs and used Height on a tie. It recovered the other 14 losses and no additional signed matches. On the 42 unfamiliar graphs it recovered none of the three losses. This retrospective analysis isolates a limitation of the decoder.

## S234. Reassigning sewing operations

All 114 type errors on 336 signed matches in S230 involved [a wrong total number of gathers or ease commands](../docs/boundary-command-support-results.md). With the reference available, reselecting whole vectors of instructions from the training menu for each generated panel pair could recover 108 of these cases. Choosing independently for every seam recovered no additional type sets.

## S235. Predicting two totals from bundle probabilities

[Summing probabilities by operation type](../docs/command-total-decoding-results.md) produced 224 correct type sets on 500 designs. Selecting the most probable pair of garment totals under conditional independence reduced this to 214. Giving the same decoder the true totals after sealing predictions produced 303 correct sets, including 130 with correct directions and values. The original output achieved 222 and 117 respectively.

## S236. Learning counts from the image and generated layout

The [count predictor](../docs/learn-command-totals-results.md) chose among jointly feasible numbers of gathers and ease commands. It recovered all operation types on 234 of the 500 designs, against 203 when trained without direct image input and 159 when given a displaced image. On the primary comparison against the per-bundle choice in S235 it gained 31 and lost 21 (+2.00 percentage points, 95% contour interval −0.85 to +4.91). Full signed command sets rose from 117 to 122. One was on an unfamiliar graph. Geometry was fixed at the discrete planning stage.

## S237. Executing predicted counts on a different planner's drawings

The [S236 count predictor on 500 existing Height drawings](../docs/count-transfer-results.md) recovered 99 complete programs against 96 for the original commands. Joint success increased from 78 to 79 (one gain, no losses, 95% paired interval 0 to +0.61 percentage points). Both methods verified 83 designs independently. A training lookup verified 84 and passed jointly on 74. Neither learned method achieved a joint pass on 111 unfamiliar contours.

Of the 500 designs, 311 lacked complete seam correspondence. After transfer, 90 more lacked a complete program. Nineteen recovered the program but failed the seam test. One failed at cutting or rematching. Under the linear screen in [S251 of the research log](../docs/height-motion-results.md), all 19 required more than 10 mm of movement even with exact declarations. Two had gained full program recovery under transfer. Their minimum radii with the issued commands were 11.29 and 18.46 mm. This screen fixes the stitched directions and normalized curve shapes. [Aligning mesh vertices](../docs/mesh-length-and-command-counts.md) addresses a separate discretization problem.

## S238. A correct drawing can lose its seam correspondence

Among 311 incomplete initial matches in S237, [169 had the wrong stitch count or an incompatible graph](../docs/height-target-order-results.md). Another five had a different signed order. Of the 137 with correct signed order, the chosen panel assignment broke connectivity on 120 and the subsequent edge assignment lost a join on 17. Reversing the list of reference panels removed 37 of the original 189 complete matches and restored none. A separate check exchanging one pair of identical sampled target outlines at a time could restore two of those 137.

![A 225 mm edge and a 180 mm cuff lose their gathering instruction when two identical cuffs trade assignments](target_order.svg)

*The [four-panel example](../tests/test_reference_order_t2.py) has three joins. The vertical join stays matched. The two cuffs have identical outlines, so the geometric assignment can exchange them at zero cost. Both cuff joins then fall back to equality. The 45 mm difference is intentional on the gathered side. Increasing one cuff's height by 2 mm makes the two outlines distinct and both orders pass. This is a constructed control.*

## S239. Reference against itself

We [repeated the comparison through the production transfer and T2 checker](../docs/reference-order-t2-results.md) using every decoded development reference as the input pattern. With the target panel dictionary in its stored order, all 500 patterns had complete assignments and 282 passed T2. Reversing just the target dictionary left 246 complete assignments and 216 T2 passes. Of the 66 lost passes, 61 had a failing fallback equality and no failed matched seam. Five lost every match. No pattern gained a pass. This exposes a sensitivity of the checker on identical physical inputs. Both generators still require a paired comparison.

## S240. Reordering references changes a close comparison

We [reversed the target panel order](../docs/paired-target-order-results.md) on both 8B generators. Among 500 paired development images, the T2 advantage of emitted instructions over raw Geometry moved from 28 to 30 passes. Against a training lookup on Geometry the difference switched from −1 to +2. Eight paired outcomes changed in this comparison. Complete T2 also switched from −3 to +2. On the same Program drawing the T2 difference against lookup stayed at +4. The evidence supports a gain over raw Geometry on these images. It cannot rank the two complete pipelines reliably.

## S241. A lower bound over identical target shapes

![Program T2 differences under three panel order interventions](paired_order.svg)

On 240 of 500 designs at least two reference panels had identical ordered samples after centering. We [counted all orders within those groups](../docs/paired-order-margins-results.md) without changing the panel cost matrix. Program with emitted instructions passed T2 on 104 designs under every allowed order. Raw Geometry passed on at most 80 and equality on Program drawings on at most 96. The gain survives these exchanges. The uniform mean difference against Geometry lookup was only +0.16 percentage points (paired image interval −2.20 to +2.52), and the complete initial match rate was lower for Program by 2.51 points. The sensitivity model covers a restricted set of ties. It does not determine the correct physical correspondence.

## S242. Following the model's own commands is insufficient

We [crossed the instructions used to generate starting coordinates with those sent to the solver](../docs/count-conditioned-drawings-results.md). With the same predicted counts and final commands, giving the drawing model those commands increased self-compliance from 321 to 478 of 500. Among the 157 gains, 133 lacked a complete initial match, 23 had incorrect commands and one passed jointly. The two initial drawings differed by more than 10 mm in peak vertex L1 distance in all 157 cases. Projection stayed within 10 mm of each starting drawing. Joint success rose from 98 to 99 while cutting failures rose from 83 to 86. On the 42 unfamiliar graphs neither variant passed jointly. We retained the existing generator.

## S243. Where a better numerical prediction can help

On the 500 drawings generated with early instructions, [169 lacked a compatible stitch count or participating graph](../docs/early-program-errors-results.md) and 138 others had incomplete correspondence. Of the 193 complete matches, 31 failed on operation totals, one on placement, eight on direction and 54 on numerical agreement alone. The remaining 99 passed jointly. A number-only intervention therefore has room to improve this set. On the 42 unfamiliar graphs, 41 failed before obtaining a complete match and one failed on operation totals.

## S244. A shared image signal improves individual amounts but loses complete programs

We [trained one visual representation across directed gather groups](../docs/shared-gather-intervals-results.md) to predict the ratios satisfying all represented training operations at 3 mm. The model correctly predicted 304 reference gathers on the original 500 development images, compared with 228 for the training median and 281 for an equally sized model trained without direct image features. It recovered one complete program and lost four relative to Median. The full-program difference was −0.60 percentage points (95% contour interval −1.48 to +0.21). We kept the original model. These are instruction grades at the original correspondence, before any new projection.

![The effect of changing predicted amounts on overall programs](amount_recovery.svg)

*Panel A separates first failures for the original S324 AA vector. Panel B changes variable gathers only. Zero input removes the direct visual vector during training and prediction. The generated layout still comes from an image. The two columns of bars in B have separate scales and start at zero.*

## S245. When should a numerical request enter the drawing?

On [54 selected numerical failures](../docs/amount-timing-oracle-results.md) we substituted the independent reference value only where the amount failed. Of 43 gather designs, 10 passed jointly after applying the corrected program to existing coordinates and 35 passed when using it to draw those coordinates as well. Both pathways recovered all 11 ease designs. Every additional pass retained the original initial transfer. This intervention uses privileged information.

Each projection stayed within 10 mm L1 of its own start. [Movement tests](../docs/amount-reach-results.md) excluded all 25 additional gains from the original starting drawing under the fixed-direction solver. Even with independent endpoint and control point motion, at least one seam could not reach tolerance on 15 designs. All 25 final drawings differed from the original start by more than 10 mm even after removing the best translation of each panel. The result establishes the importance of the starting geometry under correct commands. It does not show that an image model can infer those commands.

## S246. Carrying a new layout planner through independent geometry checks

The [Joint boundary planner with Aligned commands](../docs/boundary-to-geometry-results.md) gained 30 exact discrete contours and lost 14 against Height. Of the 30 gains, only two added joint successes. On all 500 paired images the change was four gains and one loss (79 to 82, +0.60 percentage points, 95% contour interval −0.21 to +1.55). Cut failures rose from 72 to 75 and stitch F1 fell by .002522. We retained the prior model.

On the same Joint drawings, Aligned gained six joint passes without loss against training mode. Independent verification fell by one. Removing direct visual features from the count head reduced joint success by only one. One of 42 unfamiliar graphs passed jointly, also under both the shifted image and layout controls. This does not establish a reliable improvement on new graphs.

## S247. Do extra correct gathers complete a garment?

[Tracing S244](../docs/gather-hit-location-results.md) places 61 of its 76 net extra correct gathers on designs still blocked by correspondence or roles. Even a reference-assisted choice of reader per directed group could add only three whole programs. A common continuous value could recover 18 misses but would spoil three successes if mandatory.

We [learned a garment-level decision](../docs/design-gather-actions-results.md) to keep original group values or choose one common amount. Complete program recovery on the frozen initial associations rose from 99 to 101 out of 500 (four gains, two losses). A model using just the generated group indicators reached 102. These results provide no clear evidence that the additional visual features improve complete recovery.

## S248. What five top predictions can recover

For each of 500 development images we [compared five complete proposals](../docs/graph-proposal-votes-results.md). At least one had the correct panel multigraph on 384 images, including 12 of 42 unfamiliar graphs. Agreement on graph, sewing order and contour selected 342 correct graphs. [Scoring every candidate with all five image models](../docs/graph-confidence-results.md) yielded 339, compared with 319 under shifted scores and 347 with Joint alone. The latter comparison gave seven gains and 15 losses. This experiment cannot show a geometry benefit. Each candidate retained its original commands and the selector used five readers.

## S249. Recombining generated parts adds only two graphs

We [searched the per-slot union](../docs/local-graph-support-results.md) of the same five proposals on the 116 images with no correct graph. Across 110 images the available panel degrees and multiplicities between panels already contradict the reference counts. Another four had no valid cover under the length limit. Only two more graphs were found. All 30 missing unfamiliar graphs were excluded by counts alone. This label-assisted ceiling applies to these selected options. It leaves open how to generate new local options from the full vocabulary. S248 and S249 both count isolated panels.

## S250. Does a larger local search space repair missing graphs?

![Selected graphs and the first cost exclusion among shared misses](anonymous_graph_costs.svg)

We [decoded over the complete vocabulary](../docs/full-menu-recovery-results.md) with five frozen readers. Count assigned equal credit to a correct local degree or multiplicity and to a correct detailed option. It used options outside the original five predictions on 37 garments. Against the strongest previous single reader it gained seven correct graphs and lost 20. It recovered none of the 116 graphs absent from all five predictions.

A [target-assisted optimization](../docs/anonymous-score-gaps-results.md) nevertheless found a feasible correct graph for all 116. Even assigning the two target count multisets to slots independently of each other exceeded the selected plan's cost on 103. Requiring shared panel identities and the correct partners accounted for nine further exclusions. Only four first failed on restoring full port coverage and action limits. These are sufficient score obstructions under one fixed objective. They do not establish the cause of a prediction error.

## S251. Does teaching garment-wide operation counts help?

We [trained three matched models](../docs/design-inventory-results.md) that added different auxiliary count errors to Joint. Subdividing bundle counts by operation type reached 336 correct graphs against 347 for Joint (19 gains and 30 losses). Without that subdivision, global count training reached 339. On this latter model's own generated plans, predicted instructions passed the signed program check on 120 designs against 109 for the most frequent training refinement. None of these readers recovered a full signed program on the 42 unfamiliar graphs. The favorable correspondence check precedes coordinate generation.

A [retrospective provenance check](../docs/inventory-views-results.md) confirmed one image per input, including 251 front views and 249 back views in development. The count obstacle in S250 occurred on 51 of the 57 front-view misses and 52 of the 59 back-view misses. Different designs contribute to these groups. No matched second view was supplied.

## S252. Which design decisions change with an optional description?

![Paired changes in structure and instructions for three controls](description_interventions.svg)

An [earlier text reader](../docs/description-rescue-results.md) recovered 19 of the 116 panel graphs missed by five single-view readers. It already recovered 14 with its text removed. We therefore [trained matched regional models](../docs/description-programs-results.md) with aligned or shuffled training descriptions. The [GCD-MM caption procedure](https://igl.ethz.ch/projects/aipparel/aipparel_paper.pdf#page=14) uses design attributes and renders. We treat these descriptions as an additional input modality. All comparisons keep 163 inputs without text in the denominator of 500.

At fixed weights, restoring text added 20 net correct graphs but only two net complete signed programs. Against the original image reader, the multimodal model recovered 17 fewer graphs and six fewer signed programs. On the 116 selected failures it recovered 16 graphs and zero full signed programs. We retained the image reader.

We then [fixed the initial drawing and every predicted stitch](../docs/description-commands-results.md) to isolate changes in the commands. Reading matching descriptions changed 397 commands on 121 designs, with five additional net command hits. Complete instruction recovery reached 100 garments with matching descriptions, 97 with the same model receiving no text, 100 with shifted descriptions and 99 with the original image reader. Independent matching covered every stitch on only 191 designs. No additional projection was performed.

## S253. Do the same matched edges carry and satisfy the right instructions?

![Signed programs, independent verification and controlled motion](projection_outcomes.svg)

On the 500 Joint layouts the image-conditioned count reader issued 122 complete programs under a [signed cyclic correspondence](../docs/simultaneous-transfer-results.md). We checked the final lengths under the very same reference correspondence. Of the 122, 27 failed their own requests, 95 satisfied both request lists and 92 also passed cutting. The original joint evaluation accepted 82, all within those 92. The ten additional witnesses had incomplete geometric transfer. Only three admitted a compatible panel assignment with no additional cost both before and after projection. None retained the original within-panel edge assignments on both drawings.

We [allowed chord rotation](../docs/flexible-control-motion-results.md) and compared similarity motion with independently movable Bézier controls, bounding every vertex and control by the original 10 mm L1 limit. Both retry policies reached 85 joint passes. Relative to the archived output the change was three gains and zero losses, with the paired contour interval touching zero. Neither had an advantage over the other on the joint score.

Of the 27 initial execution failures, 13 had complete matching and survived an isolated motion screen. This subset includes the three new passes. A [shared motion relaxation](../docs/nonlinear-command-reach-results.md) ruled out six repairs. Fitting nonlinear lengths recovered one additional verified program in this reference-selected subset. We exclude it from the blind scores. Three cases remain unresolved.

## S254. Should the same commands guide both drawing and projection?

On 500 image-generated Joint layouts we [crossed the command input to the drawing network with the commands given to the solver](../docs/joint-command-drawings-results.md). Fixing the solver input and switching the drawing input from the training mode to image-conditioned counts raised self-compliance from 265 to 474. Independent verification fell from 109 to 108. Joint passes rose from 98 to 102 (four gains and zero losses, paired 95% contour interval +0.19 to +1.68 percentage points). Cutting failures rose from 72 to 85 and stitch F1 fell by .00436. Both policies passed jointly on one of 42 unfamiliar graphs. The switch failed the prespecified criteria.

The image-conditioned drawing already had 87 cutting failures before projection. Its mean contour distance increased from 17.220 to 20.448 mm during projection. In an [exploratory decomposition](../docs/chamfer-change-results.md), three outputs that failed cutting accounted for 99.69% of this net increase. Recomputing area centroids on these outlines added 1,608.888 mm summed over the three designs, compared with 1.302 mm from moving and resampling outlines in the initial frame. All designs remain in the published means.

## S255. Initial cut defects and the ceiling of selecting a drawing

Every cutting failure after projection in the two S254 timing arms occurred on a design that already failed cutting before projection. We [applied the same initial safeguard](../docs/joint-initial-cut-results.md) to both arms, substituting Free coordinates on a failed initial cut check while retaining the generated partners and instructions. This exploratory intervention reduced cutting failures from 85 to 62 and from 72 to 60. Each arm lost three T2 passes. Neither changed any joint or verified decision. The original gain of four joint passes remains below the specified minimum of five.

The union of joint successes on the three available drawings covers 104 of 500 images. On the 111 unfamiliar contours and 42 unfamiliar graphs it covers seven and one, respectively. The protected image-conditioned arm already obtains those subset counts. A selector restricted to these drawings cannot improve joint coverage on either subset.

## S256. Unseen panel connections and unfamiliar stitch counts

![Different forms of unfamiliar sewing topology and their downstream outcomes](contact_support.svg)

We [rebuilt the training inventory](../docs/connectivity-levels-results.md) with isolated panels retained and arbitrary panel renaming. The 42 unfamiliar multigraphs split into 14 new external adjacency graphs, 19 designs with known external adjacency but unfamiliar placement of self stitches and nine first distinguished by multiplicity. All are within the source design system.

On the fourteen designs with new external connections the S254 image-conditioned policy matched the panel count on six, the multigraph on three and the exact discrete boundary on one. Eleven drawings met their own instructions. None passed independent verification. The single joint success among the 42 occurred in the self-stitch group. It already passed before projection. Across all 500, imposing exact discrete contour recovery in addition to the original joint check leaves 74 of 102 passes. These results limit claims about the expression of new designs.

## S257. Numerical limits before and after selecting stitch addresses

For the fourteen new external contact graphs we [reconciled the complete dictionary search with S314](../docs/contact-dictionary-results.md) by checking equality of the structural options, their operation classes and the numerical banks. Allowing the target to choose a legal layout and operation vector, fixed medians covered zero complete signed programs. A 5-bit menu covered nine and a shared continuous value within the observed range covered eleven.

We [restricted the same question to actual generated layouts](../docs/layout-scale-reach-results.md). Twelve of the fourteen lacked the required signed sewing order. The other two needed different operation choices as well as different amounts. On the full 500, the S321 image-conditioned count reader A recovered 122 complete signed programs before drawing. Of the 378 failures, 164 lacked the required order, 15 further designs lacked a compatible role choice and eleven lacked a feasible shared value even with a role change. Another 94 required changing the role option and 94 admitted a change of numbers alone. These last two groups are disjoint. Only one of the 94 amount-only opportunities came from the 42 unfamiliar multigraphs.

## S258. Shared structural variation in four image proposals

![List coverage and numerical limits](proposal_limits.svg)

We [kept the first Joint plan and generated three alternatives](../docs/linked-layouts-results.md) under three policies. Ranked excluded previously selected panel graphs by named panel presence and seam multiplicity. Linked additionally perturbed scores with the empirical correlations of the training options. Permuted rearranged the same three perturbation vectors separately within each slot. All 4,500 additional assignments compiled.

With reference-assisted choice among four proposals, Linked recovered 396 multigraphs versus 392 each for Ranked and Permuted. Against Ranked it gained eleven and lost seven (95% paired contour interval −0.85 to +2.49 percentage points). Unfamiliar multigraph hits fell from thirteen to twelve. All three lists covered ten unfamiliar signed sewing orders and zero complete unfamiliar programs. The selection criteria failed. On the fourteen designs with new external adjacency, no alternative added a signed order to the two available on the first plan. Neither of those two designs admitted an amount-only rescue under any list's emitted roles.

## S259. Does predicting which panels exist explain unfamiliar sewing errors?

![Recovering sewing order and instructions under successive interventions](contact_interventions.svg)

A sewing pair can be empty because one panel is absent or because two present panels remain separate. We [trained a conditional reader](../docs/both-endpoints-results.md) on the latter negatives and every positive. The exact-cover decoder includes a log probability for the selected bundle only when both endpoint panels are present. It chooses their presence simultaneously with all masks and stitch addresses. At matched initialization and budget this reduced panel multigraph recovery from 347 to 333 on 500 images, with 19 gains and 33 losses. On 42 unfamiliar multigraphs it fell from eight to four. With the original predicted panel sets and new remaining scores, the model recovered five of 42.

[Giving the original Joint reader correct panel names](../docs/crossed-panel-sets-results.md) recovered twelve of the 42 graphs and nine signed orders. Adding the external neighbor list recovered 27 graphs and sixteen orders. Supplying every pair multiplicity including loops made all 42 graphs feasible with their original names and gave 25 correct signed orders. Only eleven also recovered the discrete free boundaries. These interventions use reference information.

On the same 25 signed matches, the available options permitted correct operation types and donor sides for 21 designs. The reader emitted such a choice for three and the training mode for six. With access to the reference, changing both the role vectors and the shared scale within each bundle could satisfy eighteen complete programs on those edges. Choosing among the fixed training medians could satisfy only one. Neither the image reader nor the mode produced a complete program on any of the 42 unfamiliar designs. These comparisons precede coordinate fitting.

## S260. Do shared decisions improve command selection?

On a fixed image-generated layout we [compared two likelihoods](../docs/shared-command-state-results.md) using the same network and training budget. Following the conditional mixture idea of [Li et al.](https://proceedings.mlr.press/v48/lij16.html), one hidden state can affect every active bundle. In the matched control each bundle draws its own state. The outcome at each bundle is a legal categorical refinement containing all of its commands. We computed the most likely sequence by exact branch and bound.

Shared recovered 230 complete sets of roles and donor sides on 500 images, compared with 225 under the independent control (19 gains, fourteen losses, 95% contour-cluster interval −1.17 to +3.15 percentage points). With the same weights, independent marginal choices recovered 226. The earlier count reader recovered 217. Shared and the count reader both recovered 122 programs including numerical targets. On the 42 unfamiliar graphs, Shared recovered one directed set versus two for the count reader, missing the prespecified safeguard.

Supplying the named multigraphs of those 42 designs increased Shared's directed matches from one to five, still fewer than six for the local training mode. On the original image-only plans, reading local geometry in the initial Free drawings increased Shared's directed matches from 230 to 234 and numerical matches from 122 to 123. It added no directed match on the 42. These results describe command choices before geometric execution.

## S261. Can the reader choose feasible numerical instructions?

![Directed roles and complete numerical instructions on the same 500 development images](command_precision.svg)

Panel A summarizes the [role comparisons in S260](../docs/shared-command-state-results.md). Panel B freezes Aligned's roles and uses a training label containing every scale index that satisfies all varying instructions within a panel pair at 3 mm. A four-state mixture predicts these sets. We [maximize the estimated probability of satisfying all pairs together](../docs/acceptable-scale-sets-results.md). Predictions use the image and the generated layout. Only the independent grader sees the reference intervals.

Joint recovered 124 complete programs out of 500, compared with 122 for the training median, 124 for training frequency and 126 with direct image features removed. Joint improved over marginal decisions from the same weights by four gains and zero losses. The primary comparison with the median yielded eight gains and six losses (+0.40 percentage points, 95% contour-cluster interval −0.97 to +1.97). We did not advance this model to geometric execution.

Of 217 designs with correct directed roles, the reference could satisfy 216 with continuous scales within the training range and 202 with the five-bit menu. Thus 78 of Joint's misses had a feasible menu choice. On 42 unfamiliar graphs the menu allowed only one complete program under the frozen roles. All readers recovered that one. These limits apply before projection and depend on the earlier structural predictions.

## S262. Does a design receive more suitable scales from its own image?

We [exchanged the whole vector of scale choices](../docs/scale-exchange-results.md) from S261 among designs with identical predicted layout picks and Aligned commands. These inputs also fixed the active group identities. Of 500 designs, 165 belonged to repeated groups and only 72 had a peer with different choices. The original pairing recovered 124 complete programs. Uniform permutations within groups, including fixed points, recovered 123.38 on average. The exact fraction recovering at least 124 was 0.471. This result concerns the direct input to this particular numerical head. The layout itself depends on the image.

Under the independent signed matching test, 78 misses had a simultaneous grid solution. Six needed one bundle changed and 72 needed multiple changes. An evaluator allowed to recombine all seven readers' answers across bundles could rescue only fourteen. Allowing all 32 indices for gathers alone rescued 68. This motivated a test of whether satisfying the numerical requirement would improve the resulting drawings.

## S263. When the correct gather is out of reach

![Conditional permutation of scale predictions and projection after reference-assisted gather correction](gather_transfer.svg)

Panel A shows the S262 permutation distribution. Panel B returns to the [original generated drawings and Aligned commands](../docs/gather-menu-transfer-results.md). Of 500 drawings, 191 had a complete geometric match and 103 also had correct instructions. On 23 of the remaining drawings, every instruction could be recovered by changing gather amounts alone. For each failing bundle Near took the acceptable value closest to its training median and Center minimized the largest instruction error. Both used reference intervals. We performed 40 new projections because the two choices agreed on six drawings. Both gained the same five joint successes at 10 mm. None of the changes concerned an unfamiliar contour.

Among the 68 Joint cases identified in S262, only 26 had complete geometric transfer. Of the 42 without it, [six could retain the original panel matches](../docs/gather-motion-screen-results.md) under a simultaneous signed correspondence with feasible gather amounts. Separately, among the 23 changed Aligned programs, seventeen failed a necessary length test with fixed edge shapes. Eleven still failed after allowing independent Bézier control motion. Testing every available gather value recovered no additional design under either motion screen. This leaves seven of the eighteen measured misses unresolved under the more permissive screen.

## S264. Changing correspondence and changing the timing of a request

![Outcomes at fixed stitch addresses and timing of a reference-assisted numerical correction](gather_timing.svg)

We [crossed three sets of coordinates and three initial assignments](../docs/drawing-assignment-cross-results.md) on 500 images with the same predicted stitch partners and executed instructions. Using Free addresses throughout, Free, Aligned-conditioned and mode-conditioned coordinates satisfied 7,856, 8,718 and 8,635 of 10,095 transferred seams after projection. Whole drawings passing the fixed check numbered 82, 101 and 98. The latter two coordinate predictions share weights. Among the failures of Aligned-conditioned coordinates at their own addresses, changing assignment alone could recover at most three with either of the two other assignments.

For the 23 interventions from S263 we [supplied the Center amounts](../docs/early-gather-transfer-results.md) at drawing time, projection time, both or neither. Correcting only the drawing yielded zero joint passes, as did leaving both inputs unchanged. Correcting projection alone gave ten. Correcting both gained eleven and lost none relative to correcting projection alone. On the eighteen original Free failures the respective recoveries were six and sixteen. Only the amount changed, with reference access. No unfamiliar contour was selected. The discrepancy between the two starting drawings averaged 52.54 mm in maximum point displacement per design.

Early correction missed the cut criterion by one case. The [raw cutting safeguard](../docs/early-gather-cut-results.md) brought both conditions to 62 final cutting failures on 500 designs. On the 23 changed designs it left the early failure in place and increased the late failures from zero to one. We retain the original negative decision. The two early failures affected different designs. One failed a reference length check and one failed cutting.

## S265. A ratio edit can change the receiving edge

On 500 image-generated drawings we [requested a new gather ratio](../docs/bounded-gather-direction-results.md) using only the generated program. The ratio increased by 25 mm divided by the current receiving length. The receiving edge was free to move. We constrained vertices and curve controls to 10 mm L1 from the same solved drawing and checked the nonlinear lengths. There were 159 drawings without a predicted gather and 341 attempts. Original chord directions, directions taken from a new prediction and their angular reflections passed on exactly the same 218 designs. All three passed on 217 of 260 initially compliant drawings with a clean cut.

The receiving length changed by more than 3 mm on every successful edit. With directions from the new prediction the mean absolute change was 12.66 mm. Our criterion measures compliance with an edited instruction. A request to keep a cuff fixed and add material to its sleeve calls for a separate constraint and a direct check of both lengths.

## S266. Can one change of operation recover a complete garment?

We compared the Aligned program with the independent target under [every consistent signed correspondence](../docs/command-error-classes-results.md). For each mapping between two connected components, we recorded the number of incorrect stitches and the classes of error. Discarding mappings that require a forbidden class, minimizing the number of errors within each remaining component pair and solving a one-to-one assignment gives the smallest feasible number of corrections. Forbidding one class tests whether every mapping requires it. Allowing only that class tests whether it suffices by itself.

Of 336 signed matches among 500 images, 214 failed complete instruction recovery. Nine were one stitch away. Of 102 designs with incorrect types, 24 could be recovered by correcting one directed class of substitutions across any number of stitches. The largest such class, ease predicted where equality was required, accounted for seven. Only five of the seven admitted the same correction at the original geometric addresses. Of 119 garments with a type or donor failure, 78 lacked complete geometric transfer. This overlap motivates separating panel assignment from edge assignment.

## S267. Which level of geometric correspondence fails?

An [analysis of the original Aligned drawings](../docs/panel-rotation-transfer-results.md) found 141 incomplete geometric transfers among 336 signed matches. In 120 cases no signed match could preserve the independently assigned panels. In 21 the panels could be retained but edge assignment failed. Of the 78 failures shared with the type or donor test, 74 failed at the panel level. Fitting a rotation to signed sewing chords from the reference gained eight complete transfers and lost ten. Reversing the angle gained eight and lost seven.

When the entire discrete boundary was correct, 132 of 211 drawings transferred every stitch. Of 79 failures, 77 failed at the panel level. Among 125 further drawings that recovered only sewn order, 63 transferred completely. Of 62 failures, 43 failed at the panel level. Only 13 reference contour structures occurred on both sides. Within them the mean advantage of complete boundary recovery was 16.03 percentage points. The observational comparison concerns different garments. It motivates a test of training supervision on predicted boundaries.

## S268. Transferring supervision across free boundary subdivisions

![An extra free vertex preserves the two sewn addresses under a unique correspondence. The stacked bars show which independent assignments fail on the development split.](sewn_order_transfer.svg)

The left diagram is schematic. Unsewn segments may change count without altering the cyclic sequence of stitched edges. A unique correspondence depends on the full garment including partner edges. In the right panel, bars normalize within each group and labels give counts. Panel failure means no map preserving the sewing order and flip can retain the independent panel assignment. Edge failure means a compatible panel assignment exists but the geometric edge matcher loses a seam.

[SewFusion](https://arxiv.org/html/2609.23548v1) exposes the panel geometry model to predicted topology during training. We asked when such a prediction still admits individual edge targets. On the [first 1,024 training images](../docs/generated-chord-support-results.md), the frozen image planner produced 179 plans with the right signed order and a different boundary. We enumerated all mappings within connected components and required a full matching between components. On 139 designs every panel had sewn edges and every sewn edge had just one possible target. Those designs provide 7,444 directed chord targets, without assigning labels to newly created free edges. Training coverage uses in-sample predictions.

## S269. Supervision under a predicted sewing plan

Using the 139 designs above, we [trained two residual predictors](../docs/exposed-chord-training-results.md) for directed chords before allocation and closure. Teacher saw the annotated sequence. Exposed saw the generated one. They shared the same declarations, images, chord targets, frozen coordinate network, ridge penalty and 10 mm cap per correction. All development runs used the same image-generated boundary sequence, predicted partners and predicted instructions. No development command came from the reference.

| Drawing on 500 images | Complete | Verified | Joint | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Original |199|108|102|85|.74279|.76835|
| Teacher |201|106|100|82|.73736|.76954|
| Exposed |201|107|100|84|.73684|.77153|

Complete refers to initial geometric transfer. The remaining metrics use projected drawings. With the correct sewing order but different boundary subdivisions, Exposed recovered four matches and lost one against Teacher. It lost two net matches on complete boundaries and one on unsigned plans. On 111 unfamiliar contours, Exposed reached 16 matches to Original's 14. Both passed Joint on the same seven designs. The small correction missed the registered threshold for replacing Original. The 2,000 reserved pairs are separate.

## S270. Why does correcting the subdivision leave most of the error?

The following [training diagnostics](../docs/chord-influence-results.md) use the same 139 training garments. In the predicted context, clipped ridge corrections reduced squared error mainly on the 1,306 sewn edges with more than 50 mm initial error. Among the 3,109 edges initially within 10 mm, 2,116 grew less accurate. Holding out one of five contour folds at a time for the correction alone, the Exposed fit raised mean error from 33.453 to 34.352 mm. A radial Huber fit brought it back to 33.504 mm, with 61 designs helped and 78 hurt.

We [located the exposure gap](../docs/chord-context-results.md) by counting free edges between consecutive sewn addresses. The count changed on 204 of 1,247 panels, where the original coordinate head's distance to its target chord rose on average by 7.519 mm. The other panels changed by +0.143 mm. Yet [correcting the counts](../docs/free-gap-intervention-results.md) on the predicted sequences removed only about 0.055 mm from the overall 1.866 mm gap. On 99 garments, the sequence and its chord error then agreed exactly with the annotated context. On 40 garments, 61 panels still started at a different point in the cycle.

![Schematic cyclic renumbering at left and the same 7,444 training edges evaluated under five contexts at right.](cyclic_origin.svg)

[Moving the start](../docs/chord-origin-results.md) preserves every physical connection. It can change the token stream, including which endpoint appears first. We rebuilt the open pointers and checked every directed stitch and flip. On the original generated plans, moving to the reference start where available raised error from 33.453 to 33.974 mm. After supplying reference counts the same policy reduced it from 33.399 to 31.587 mm and reproduced every annotated sequence. Changing either choice in isolation did little or made prediction worse. Inferring a preferred indexing from an image remains unresolved.

## S271. A better bound can coexist with a worse sewing order

The image planner independently scores each panel's sewn edges and the bundles using them. Every declared edge must be used once. Add an amount to every score declaring an edge and subtract it from every score consuming that edge. On a legal layout these changes cancel. On unconstrained local distributions they can reduce the normalizer. We used [two differentiable updates](../docs/edge-partition.md) to tighten this bound during training and left decoding unchanged.

On fixed scores, the two steps reduced the sum of absolute differences between expected declarations and expected uses on all 500 images in each arm. Training with the tighter bound [lost 12 signed orders](../docs/edge-partition-results.md) against Joint. Balanced gained nine and lost 21, a paired change of −2.40 points (95% contour interval −4.68 to −0.34). Both still produced legal assignments on all 500 images.

When we supplied panel names and their stitch counts on every pair, signed orders rose from 7 to 25 for Joint and from 6 to 26 for Balanced on the 42 unfamiliar multigraphs. Neither recovered a complete program. For Joint the best layout respecting those names and counts had a lower score than the unconstrained winner on 35 images. In 32 of them that deficit exceeded the entire further bound reduction from moving to 32 steps. The analogous counts for Balanced were 34 of 36. These restricted solves quantify a ranking error on fixed scores. A named graph leaves boundary order and commands unspecified.

## S272. How often does a familiar layout beat an unfamiliar target?

We added [competition across training graphs](../docs/observed-graph-results.md) to the Joint loss. Observed classified each training example among 2,357 named multigraphs, averaging exponentiated scores over the distinct layouts for each. We retained the same image features, 18 epochs and unconstrained choice among legal assemblies at inference. On all 500 images Observed recovered 123 full programs against Joint's 117, with 11 gains and five losses. The 95% contour bootstrap interval for the difference was −0.38 to +2.76 points. Both recovered four on the 111 unfamiliar contours and none on the 42 unfamiliar graphs. Signed order fell from 336 to 326 overall.

On the 42, Joint and Observed missed 34 and 33 multigraphs. Only six and five of their wrong layouts, respectively, were exact copies of a training layout at the discrete level. However, when we scored all 4,392 distinct training layouts, at least one outscored the best layout with the correct named graph on 25 of Joint's 34 errors and 29 of Observed's 33. This distinction matters for designing the next comparison. A novel wrong output can coexist with a familiar layout that also outranks the intended construction.

## S273. Can an image improve a score without changing the winner?

For each of 42 unfamiliar panel graphs we supplied the panel names and stitch multiplicities to the Joint planner. We compared its best compatible layout with its best layout from the training bank. We [reoptimized both choices](../docs/image-rival-margin-results.md) when replacing the image with the nearest other feature vector. The correct image improved the target margin on 41 designs, yet the target beat the training bank on only 16. The Observed planner also improved on 41, winning on 12. The 42 anchors used 36 distinct nearest images. Two neighbors shared the anchor's anonymous graph. This comparison can reward broad garment recognition.

Without supplying a graph, we reduced the pooled structural scores by one eighth of their means over 10,000 training images. A second intervention used smoothed log option frequencies at the same strength. Both retained eight correct graphs among the 42, matching Joint. The first intervention lost two of Joint's seven signed orders and gained none there. On the full 500 it gained 12 and lost 19. We kept the original model.

## S274. Which sewing decisions survive when two totals are supplied?

We [fixed the target numbers of panels and stitches](../docs/fixed-two-totals-results.md) while leaving panel names, partners, multiplicities and boundary order to Joint. On 42 unfamiliar graphs this recovered 14 signed orders with the correct image, two with the nearest other image and none with a shifted image. Relative to autonomous decoding, the correct image gained seven orders and lost none. We had specified eight net gains to pursue a separate count predictor.

![Recovery of graphs, signed orders and sewing commands under five input conditions](recovery_counts.svg)

Each block represents one design. Rows sort the same 42 designs separately, and numbers on the right are cumulative. Only the first row uses the image alone. The last row receives every named connection and its multiplicity, so all 42 graphs match by construction. With only the two totals supplied, 21 of 22 graph misses already disagreed on which distinct panels touch, ignoring self seams and repeated stitches. Of 14 correct signed orders, only two recovered operation types and donor sides. Neither recovered all requested amounts within tolerance.

## S275. Does counting contacting panels recover their identities?

Two panels that share several stitches contribute one distinct external pair. Self seams contribute none. On the same 42 unfamiliar graphs we [supplied this count](../docs/distinct-contacts-results.md) and let Joint infer the panel roster, the number of stitches and every stitch address. Signed order improved from seven to 11. A separate experiment started with the 14 orders recovered under the panel and stitch totals. Adding the distinct pair count recovered six more orders. Adding the panel names then recovered none, specifying the external pairs recovered four, and specifying all multiplicities and self seams recovered one. None of these transitions lost a previously correct order.

Even with all three totals supplied, Joint missed 15 multigraphs. Providing the panel names corrected two of these. Naming their partners corrected another ten but only four additional signed orders. The gains depend on the order of the interventions. They cannot be interpreted as independent contributions of each input. Every condition recovered zero complete programs.

## S276. Could better voting close the gap?

We used the [16 closest training images](../docs/contact-votes-results.md) to propose either two totals or all three. For each arm we compared the original layout with the best layout satisfying the most frequent proposed counts. We replaced the original only when the smoothed log vote ratio exceeded the score deficit. All 500 predictions preceded access to the development targets. The three-count method gained one graph and one signed order over Joint, with no change in the number of complete programs. Both voting methods changed only five layouts each.

![Original graph recovery, the ceiling from 16 training neighbors and recovery with true counts](contact_vote_bound.svg)

Each block represents one of the 42 unfamiliar multigraphs. All eight correct triples from the original planner already gave correct graphs. Among the 34 errors, the required triple occurred in the 16 neighbors on only two designs. Neither triple won the vote. Even selecting perfectly among the original and all 16 triples would therefore permit at most ten correct graphs. A model that composes a previously unseen combination of counts is outside this bound.

## S277. Can the same 16 examples supply the right parts?

We [allowed each panel mask and stitch bundle to come from a different source](../docs/neighbor-closure-results.md), subject to exact coverage of every sewn address. We included the original Joint choice at every slot. Unlike borrowing a complete count triple, these combinations could recover 21 of 42 unfamiliar graphs, 19 signed orders and 14 exact discrete contours. An otherwise identical menu from displaced images admitted nine graphs, eight orders and five contours. Of 13 additional graph matches over Joint, three required one training source, eight required two and two required three. These counts minimize the number of sources for each target with access to the answer.

For autonomous selection we gave a local option more weight if it occurred more often among the 16 neighbors than in training overall. We held the menu fixed and displaced only the additional evidence as a control. Across 500 designs the matched score gained seven graphs and lost seven against Joint. On the 42, the matched score gained one and lost two. The control retained eight in total. Neither recovered a complete program there.

## S278. Could a perfect choice of bounded weights recover the missed graphs?

![Graph recovery under a bound on each local score change](local_score_limits.svg)

For any candidate, increasing its selected option scores by $b$ and decreasing all others by $b$ gives the largest possible margin against every competitor at once. Each differing slot contributes at most $2b$ to that margin. We [searched for a correct layout that could win](../docs/all-layout-rivals-results.md) by adding a new rival whenever a candidate lost this comparison. At the tested $b=\ln 2$, ten of the 13 reachable misses could never beat the original. Another could pass that check but lost against a different layout. Only two could become unique winners. Even granting the correct answers for setting each score and retaining every original hit would allow ten graphs in total, one short of the eleven required for a drawing experiment. This limit holds for these base scores and menus.

## S279. Does the image predict how many sewn positions two panels should have together?

We trained a separate network to predict [joint degree tables](../docs/degree-forest-results.md) for 74 panel pairs. We rescaled each table to keep both single-panel distributions fixed before enforcing legal stitch coverage. We then added the log ratio of its joint and independent probabilities to the layout score. We retained the complete Joint vocabulary. As controls we used either a different image's tables or the average table over training images, each rescaled to the original image's marginals.

| Table source | Graphs on 42 | Signed orders on 42 | Graphs on 500 | Signed orders on 500 | Full programs on 500 |
|---|---:|---:|---:|---:|---:|
| No added score | 8 | 7 | 347 | 336 | 117 |
| Training mean | 9 | 7 | 346 | 334 | 116 |
| Displaced image | 8 | 7 | 347 | 336 | 117 |
| Original image | 9 | 7 | 341 | 329 | 116 |

On 31 of 42 unfamiliar graphs, the original image gave the true degrees a higher interaction score than the displaced image. But we also need to know what happens to competing layouts. On 33 of the 34 original graph errors, even the best layout with the target panel names and stitch multiplicities still scored below the original choice. Only 16 of 34 [reduced the deficit](../docs/degree-forest-results.md#why-the-extra-signal-rarely-changes-the-answer) relative to both unmodified and displaced scores. The single additional graph also appeared under the training mean. We found no advantage in graph recovery specific to the original image. Degrees alone cannot distinguish a change of stitch partner that leaves every panel's number of sewn positions unchanged.

## S280. Minimum changes to the occupied edges of generated patterns

We asked how many edges must change between free and sewn before the [generated boundaries can carry the intended sewing order](../docs/occupancy-distance-results.md). Consider a panel with $c$ cyclic positions of which $s$ are occupied. If the reference requires $d$ occupied edges with $d\le c$, at least $|s-d|$ positions must change. Keep as many occupied positions as possible, then map the reference positions onto the selected ones in order and copy their partners and flips. This attains the bound, including for loops. Minimizing the sum over panel assignments gives an exact cost. For a complete discrete contour we instead minimize Hamming distance over rotations of equal-length occupancy words, then solve the assignment.

Among the 42 unfamiliar multigraphs, Geometry and Program could carry only five signed orders each even with unrestricted changes of occupancy. At most four changes suffice on four Geometry and three Program cases. We then [ranked edits by local geometry](../docs/occupancy-distance-results.md#can-local-geometry-choose-the-right-edges). Given the correct numbers of additions and removals this yielded a compatible multiset of degrees on zero and one of those cases, respectively. In a separate check, [copying and deleting predicted panels](../docs/occupancy-distance-results.md#does-the-generator-already-have-reusable-panels) could recover the complete discrete contour on one of 28 Geometry count errors and none of 30 Program count errors. Neither diagnostic predicts coordinates or selects a partner autonomously.

## S281. A missing edge count need not imply a missing shape

![Panel widths before and after a split and exclusions by geometric tolerance](outline_width.svg)

A curved edge can be split into smaller intervals while preserving every point of the original outline. To test whether resegmentation might suffice, we [compared directional widths of the continuous boundaries](../docs/outline-width-results.md). For each target panel with an absent edge count we allowed any panel from the same draft to stand in for it. Even granting reflection and a separate uniform scale for each copy, at least 17 of 24 Geometry and 15 of 26 Program designs in this subset lack a source for some such target within 10 mm. At 20 mm these counts fall to seven and six. Passing the width test alone does not certify a shape match, since a boundary and its convex hull have identical widths.

## S282. Drawing a panel with its predicted seam instructions

Using [the same sixteen or fewer image neighbors](../docs/operation-contours-results.md) for each generated panel, we weighted training examples by agreement with predicted stitch roles. Complete transfers rose from 191 to 199 of 500 relative to the original coordinates. Uniform weights also gave 199. Cutting passes rose from 419 to 463, but mean panel IoU fell from .747301 to .736208. On the 42 unfamiliar graphs each policy matched one design completely. These results concern the slot planner before projection.

![Paired seam gains and losses relative to uniform image weights and training lookup](fixed_operation.svg)

[Holding the original 10,095 matched requests fixed](../docs/fixed-operation-requests-results.md) separated improved lengths from changes in matching. Predicted weights yielded 4,349 passing seams, against 3,334 on the original drawings and 4,387 with uniform weights. Compared with the training lookup, predicted weights gained 19 passes overall. Only two of those net gains came from the 908 stitches whose labels differed. Changing a label can move other edges on the same panel. We retained the original coordinate head.

## S283. Protecting adjacent edge lengths during gather correction

![Reference types and changes from correcting failed generated gathers](gather_neighbors.svg)

On the 500 autonomous Program drawings, [a second step](../docs/gather-neighbors-results.md) targeted every predicted gather still in violation after the first projection. We kept the original 10 mm motion limit. Restricting non-target edge lengths removed 479 changes larger than 0.50 mm. It did not prevent new failures against the independent declarations. Nineteen of the 21 losses were on the targeted pairs themselves. Of 1,519 targets, 1,059 had no independent match and 180 had a different reference type. These two groups have different interpretations. The former cannot be checked at fixed addresses, while the latter receive an incorrect operation.

The adoption criterion overlooked a [previous upper bound](../docs/fixed-program-bound-results.md) of 64 joint successes with these fixed commands. The original Program model had already attained it. Even for the two lookup controls, no design with a complete correct program that failed the joint test had an outstanding predicted gather to trigger this step.

## S284. Did the new numerical estimates reach the correct stitches?

We [withheld all predicted gathers](../docs/neighbor-gather-readout-results.md) from a temporary projection and used the resulting edge lengths to estimate their multipliers. The application of equalities and ease constraints changed one or both measured lengths on 365 of 2,288 emitted gathers. The training lookup selected different numbers on 36. Of those, 19 had no independent match, 16 had a different reference type and one had a reversed donor. None could be made correct by changing its number alone.

Nineteen of the 500 original Program outputs had complete correspondence, correct roles, and numerical failures confined to gathers under the Contour estimator. Neither the new reader nor the reverse-direction control changed a multiplier on any of them. All three recovered 72 complete programs. We stopped before the final execution comparison. These results concern where the numerical predictions changed. They cannot determine whether the intended ratios are recoverable from the images.

## S285. Does supervising both ends of a stitch improve the predicted operation?

For each possible endpoint we summed the probabilities of local alternatives that would use it, including alternatives that chose different partners. We trained three [image planners](../docs/endpoint-supervision-results.md) to predict occupancy, operation type or the directed role at each endpoint. All kept the same image features, original typed objective, parameter count and decoder. Each model proposed its own panels, sewing order and commands.

With fixed edge addresses, Directed recovered every type and physical donor on 127 of 500 images. Kind also recovered 127. Nine gains canceled nine losses. Only two Kind predictions with correct partners and types failed on direction alone. Directed recovered neither. Occupancy reached 132. Requiring numerical agreement left 82 passes for Directed, 84 for Kind and 82 for Occupancy. None reached the registered structural thresholds on the 42 unfamiliar panel graphs. These are discrete predictions from a model that uses a learned slot vocabulary.

## S286. Can the direction result be explained by panel names?

We compared the [same plans under a single alignment for each design](../docs/endpoint-supervision-results.md#s409-allowing-panel-renaming). We allowed panel renaming and cyclic rotation and checked the orientation of every stitch. Retaining free edge positions gave 139 complete role programs for Directed and 146 for Kind. Comparing only cyclic sewing order gave 211 and 216. Of the 317 designs where both predicted orders were compatible, Directed gained four role passes and lost nine. Gains and losses canceled on the designs where just one predicted order was compatible.

![Paired differences in whole program recovery under the three correspondence rules](endpoint_supervision.svg)

The same Directed plans recovered 117 complete numerical programs under the sewn-only comparison, versus 111 with modal training commands. Kind also recovered 117. The benefit over lookup does not isolate the additional supervision. No model recovered a complete numerical program on any of the 42 unfamiliar graphs under either anonymous check. We did not advance these fits to the coordinate or projection stages.

## S287. How often are the right stitches on the wrong edges?

Fix the predicted pairing between ranks in each panel's sequence of sewn edges. Preserving the origin and order forces a unique map to any proposed set of occupied positions. Of the Joint planner's 342 designs with incorrect named pairs on the [500 development images](../docs/rank-transfer-results.md), 94 could recover the intended pairs by changing these positions alone. Only 38 of the 94 would then recover every instruction including the amount. On the 42 unfamiliar graphs four plans had the correct rank pairs, and none of the four recovered all types and donors.

On 111 unfamiliar contours the original four numerical passes could rise to six if arbitrary positions were available. Neither additional design could be repaired with the originally predicted number of boundary edges on every panel. Choosing a mask separately for each panel from the four models in S285 also failed to cover either design. A new position predictor using the nearest 16 training panels of the same slot and degree brought both within reach in a reference-assisted test. Its image-conditioned prediction using operation labels recovered one of the 111, losing three and gaining none against the original.

## S288. Choosing a single training garment for all boundary changes

With the independent answers available, a single retrieved garment could supply all the required changes on 32 of 36 additional numerical successes available from the nearest lists. For blind selection, we summed the changes in the image model's local panel scores over all eligible slots supplied by each garment. The unchanged proposal scored zero.

![Numerical passes gained and lost when choosing a single training garment](rank_selector.svg)

[Common](../docs/rank-transfer-results.md) gained two numerical programs and eleven exact contours relative to selecting each panel independently. Against the original planner, it gained five numerical programs and lost two, while gaining three exact contours and losing 37. Keeping all stitch ranks and orientations fixed did not preserve free edge positions. No method in this comparison changed the four numerical passes on unfamiliar contours except the displaced-image control, which lost them all. These tests concern discrete predictions. We retained the original planner without drawing the changed proposals.

## S289. Can increasing the weight of rare sewing patterns correct panel allocation?

Of the 35 early failures on 42 previously unseen graphs in S288, [one](../docs/profile-balance-results.md) disappeared under panel permutation. Eighteen drawings had a different number of active panels, 15 others had a different stitch total, and one distributed the same total differently. Restoring isolated panels, Joint recovered the sorted degrees in 347 of 500 attempts. All 347 also matched the panel multigraph. This correspondence is empirical. The control below recovered 339 degree profiles and only 338 multigraphs.

We fitted two additional planners on 10,000 images with the same initialization, inputs and 18 training orders as Joint. Within each pair of panel and stitch totals, Rare weighted the full objective by inverse square root of profile frequency, normalized to mean one. Permuted shuffled those weights within the same stratum. On the 42 new graphs, Rare recovered six profiles and Permuted eight. Rare gained two and lost four, all through changes to the totals (difference −4.76 percentage points, paired 95% contour bootstrap interval −16.67 to +7.14). Across 500 attempts, the numbers of complete numerical programs under signed correspondence were 115 for Rare, 120 for Permuted and 117 for Joint. None passed on a new graph. These measurements precede drawing coordinates. We retained Joint.

## S290. Which panel count errors preserve the original assembly?

We [compared](../docs/panel-edits-results.md) parsed drawings from the two image-conditioned 8B generators with their reference sewing graphs before projection. We retained all 500 attempts per arm, including 26 Geometry and 32 Program rejections. The first test attaches or deletes panels while preserving the signed sewing order among surviving panels. The second splits or merges connected groups while preserving self seams and all stitch multiplicities between groups. It leaves order and flip free. The reference may select the best edit in either family. We did not compose them.

![Attachment and splitting opportunities for the two 8B generators](panel_edits.svg)

On new graphs, neither family explained any of the 28 Geometry count errors. One of the 30 Program errors admitted deletion. Independent connected-set enumeration resolved every unfinished contraction search and verified all earlier witnesses. Even with the reference, these edits have little scope when the target sewing graph is unfamiliar.

A passing T2 score can coexist with a count error. Of 80 raw Geometry passes, four had the wrong panel count and three of those admitted the signed edit. Of 108 executed Program passes, 12 had the wrong count and four admitted that edit. These intersections use the original scores. We did not apply edits or change the reserved 2,000-input comparison.

## S291. A shared latent decision for panels, partners and commands

We gave [one binary variable](../docs/construction-mixture-results.md) control over the entire discrete drawing, including which panels exist. Each sign adds a learned contrast to the image scores for the 4,350 typed options. Shared integrates the sign once per design during training and selects a legal plan and sign jointly at inference. Independent integrates it separately at each of 277 slots. Structure uses a shared sign without per-example command supervision and attaches the training mode. Each model has 2,039,514 parameters and saw the same 10,000 images in the same order for 18 epochs.

Shared and Independent recovered 120 complete numerical programs each on 500 attempts (five gains and five losses, paired 95% contour bootstrap interval −1.24 to +1.25 points). Shared gained 15 and lost four relative to Structure's 109. Of this net gain, nine came from switching from training modes to learned commands on the same Shared plans. Both signs carried substantial training posterior mass. Changing the sign changed the panel count and at least one retained pair's stitch multiplicity together on 53 images. Yet neither sign recovered the correct graph on 35 of 42 unfamiliar graphs. The fitted selector recovered five, compared with eight for Independent. No sign produced a complete numerical program on this subset. We retained the original planner and did not draw these proposals.

## S292. Do regional choices enable new connections?

We [split the S291 choices](../docs/regional-signs-results.md) at the midpoint of the four training height bands. The matched random control preserves region sizes among panels and among links separately. Both complementary splices were legal for 435 of 500 images under the height split and 204 under the random partition. Neither direct splice procedure added a correct graph to the two original candidates' coverage.

Optimizing all slots again under regional scores gave the reference a choice of four legal candidates. On the 42 unfamiliar graphs, the original pair covered seven, the height list eight and the random list nine. The height model chose a mixed sign on 225 of 500 images, but only ten selected structural assignments differed from both parents. Independent of how the two regions were defined, the autonomous numerical passes remained exactly the same 120 as under a single sign.

## S293. Fidelity on passing designs

For the [paired 8B outputs](../docs/fidelity-survival-results.md) we require the post-solve fidelity thresholds on the very same design as the pass. Summing the pass indicator times panel IoU times stitch F1 independently reproduces the integrated pass count over all threshold pairs. The T2 difference averaged uniformly over the threshold square was +4.10 points relative to raw Geometry (95% contour bootstrap interval +1.53 to +6.98), and −0.17 relative to Geometry Procedure (−2.22 to +1.84). On the same Program drawings, Emitted gained +0.64 points over Procedure (−0.37 to +1.99). These comparisons use the original development scores and provide no new held-out endpoint.

## S294. Moving commands between independently generated drawings

We [transferred Program commands](../docs/parallel-commands-results.md) to the same image's Geometry draft when both generated panel identifiers, edge indices, panel sizes in edges and the flip agreed. Geometry Procedure supplied the rest. Across 500 development images, Joint rose from 63 to 68 with no losses. Only two of the five new successes also gained verification. The gains span four contour groups, giving a two-sided sign sensitivity of 0.125 at group level. Transporting lookup commands through the same addresses yielded 63. A reader given the actual Geometry prefix achieved 69. Both learned combinations require two adapters and two image decodes.

Of 8,046 shared addresses, [both drafts mapped to a reference stitch](../docs/parallel-address-audit-results.md) in 5,770 cases. The endpoints agreed in 5,433. Even on these, transfer gained 107 correct commands and lost 127. Allowing the reference to choose per seam between lookup and transfer yielded 75 fully recovered programs. Extending that choice to the donor command at any address with the same reference stitch raised this ceiling to 77. These last two counts measure command availability before solving.

## S295. A single-decode reader of complete training programs

On the original 500 Geometry drafts we [ranked training patterns](../docs/program-vote-results.md) with identical stitch addresses, flips and panel edge counts by their log arc lengths. Among at most 32 neighbors, we selected a complete program by the number of neighbors whose requests it satisfied together. Unseen keys used the Procedure lookup. This reader passed Joint on 70 images, compared with 63 for Procedure, 69 for independent votes at each stitch and the same 70 for selecting a program by the total number of supported stitches. Evidence for the whole-program objective itself is weak.

Only 216 generated drawings had an exact training key. Those drawings contained all 141 complete Geometry correspondences. Looking up the [target structures separately](../docs/program-availability-results.md) showed that neither 8B generator achieved complete correspondence on any of 42 unfamiliar panel multigraphs. Access to the correct reference could select a fully correct training program on 92 Geometry drafts from the same shortlists, compared with 80 by the blind reader. These counts refer to instruction recovery before solving.

## S296. Holding the neighbor list fixed while changing supervision

When [training requests were inferred from lengths](../docs/measured-program-vote-results.md), the same reader passed Joint on 52 images. Recorded declarations added 18 passes with no losses across ten nonzero target contour groups. All came from drawings with matching training keys. Verification gained 12 and lost one across seven nonzero groups. T2 rose from 92 to 110 with 15 net gains on supported drawings and three from the changed fallback. Mean panel IoU was nearly unchanged and stitch F1 declined by .00181. The label effect on Joint exceeded the corresponding effect under the simpler lookup by 0.4 percentage points, with a 95% contour bootstrap interval of −0.40 to +1.17. This exploratory result supports testing the supervision source separately from the choice of reader.

## S297. Recovering the layout before predicting coordinates

We [combined observed patterns of panel degrees](../docs/band-degree-coverage-results.md) under the same frozen image scores. Each degree counts sewn endpoints, including both endpoints of a self seam. On 42 unfamiliar panel multigraphs, preserving the training vectors intact made six target histograms possible when ignoring panel names. Separate upper and lower vectors made 34 possible, of which 11 ranked in the first four. Independent slots could express all 42 but placed only five in the first four. A histogram does not identify the sewing graph.

We then [summed the evidence for panel and stitch totals](../docs/band-degree-totals-results.md) and required a legal set of partners at the preferred totals. The two-band model recovered four of the 42 graphs versus eight for Height, with one gain and five losses. On the 26 targets where seven earlier planners shared a stitch-count error, the top four two-band count forecasts contained six correct pairs. With reference selection, the solver recovered four graphs, three signed orders and no exact discrete boundary. The ordering and subsequent boundary decisions both limit the usefulness of extra count hypotheses.

## S298. Free boundaries and numerical support on generated sewing orders

On 500 images Height recovered 323 signed sewing orders. Of these, 320 placed the free intervals correctly after consecutive free edges were collapsed, while 195 also matched every subdivision. We [reweighted the scores of links](../docs/rank-mask-energy-results.md) incident to the same panel and optimized the free-edge masks jointly, preserving sewn rank. Two more exact boundaries were recovered with no losses. Neither was an unseen contour. Committing to a single command vector during this optimization produced no further paired change in exact boundaries or complete named programs.

With reference selection, the same admissible mask and bundle choices could recover 319 exact boundaries. Among 124 newly reachable cases, [119 supported the right directions](../docs/rank-command-capacity-results.md) but only 45 supported the numerical requests on all stitches. The original reader stored one median vector per ordered label at each bundle. Adding [all observed training vectors](../docs/rank-observed-vectors-results.md) increased the overall number of feasible exact programs from 129 to 269. A dictionary limited to 15 entries per label by farthest-first selection recovered 181. These figures measure support under reference access. The image-only model still has to predict a compatible sewing order and choose between the alternative values. On 42 unseen panel graphs the enlarged inventory admitted two exact programs.

![Discrete image predictions and reference-assisted command feasibility](rank_capacity.svg)

## S299. Allocating numerical candidates and choosing them from images

A fixed allowance of 15 entries per ordered label [covered 204 exact programs](../docs/receiver-vector-budget-results.md) when a reference could select the layout, instructions and values. For 137 of 3,207 labels the cap precluded complete coverage of their own training examples at 3 mm. We verified that acceptable training vectors form intervals in the observed ordering. Disjoint interval witnesses [certified the required inventory](../docs/receiver-cover-results.md) with the median retained. Reallocating the same 13,933 entries to minimize the worst training error raised development coverage to 262, compared with 265 for farthest-first selection at the same per-label counts and 269 with all observed vectors plus the median. The allocation matters here. The training-optimal representatives showed no advantage over the matched control. Some labels now require seven bits to index their choices.

When we [froze the actual generated addresses, types and directions](../docs/receiver-joint-choice-results.md), a reference could select values giving 121 exact programs. Without reference access, joint selection among training neighbors yielded 82, compared with 78 using medians and 83 with separate votes. On the primary signed test the joint and separate votes each recovered 122 programs, versus 119 for medians and 120 when we shifted the image used for ranking. No numerical choice at the original labels could recover a full program on any of the 42 unfamiliar graphs. These discrete results motivate testing the choice of instruction labels before further changes to the numerical selector.

![Exact command recovery at different levels of reference access](receiver_capacity.svg)

## S300. Relabeling the seams of a generated drawing

We [trained three readers](../docs/draft-role-graph-results.md) on raw coordinates from the frozen generator. Training used the original training structures. On development images, the generator supplied the structure, pairing and coordinates. Given only these drawings, the graph reader recovered the type and donor at every stitch on 194 of 500 images. The same architecture with labels inferred from training lengths recovered 105. Height, which also had access to image features and a learned inventory of ordered bundles, recovered 201.

Adding the graph reader's mean log probability to each Height bundle score increased complete directed assignments to 217, with 21 gains and five losses. Removing cyclic neighbor messages also yielded 217. Replacing the labels with measured proxies yielded 214. The results support a benefit from reading the drawing when scoring bundles. They leave the value of neighboring edges in this setting unresolved.

In the [projection comparison](../docs/draft-role-projection-results.md) the number of drawings satisfying their own commands rose from 143 to 151 with graph fusion. The same 78 passed all three checks for geometric verification, agreement with independent commands and compliance with their own requests. Among the 21 new directed successes, a reference could select acceptable amounts for 19 under the signed correspondence. The generated medians did so for one. None of the 21 passed geometric verification. The panels below report two different correspondence tests. Counts in the lower panel need not be subsets of the corresponding counts above.

![How many images pass each test under the two correspondences](draft_projection.svg)

## S301. Can another amount selector use the revised assignments?

We [kept the revised labels and changed only numerical choices](../docs/draft-amounts-results.md). When a label changed, Local could update that bundle alone. Context could update any bundle in the same drawing. On the signed test a reference choosing from the training dictionary could achieve 124 complete programs under Local and 138 under Context. With the frozen graph reader both produced 120, the same count as the median. Under the geometric correspondence the three methods each recovered 97 complete instruction sets. We did not project new candidates after this screen.

Among the 21 new directed successes in S300, only 10 had a complete initial geometric correspondence. Of these 10, three failed the numerical test only on relabeled bundles, two only on other bundles and four on both. The remaining design passed. All 28 numerical errors on seams in the unchanged bundles concerned gathers. This small diagnostic identifies a limitation of revising only the changed labels. It cannot establish whether the affected gathers share a common design parameter.

## S302. Which gather amounts can be linked?

On the 152 designs with complete geometric correspondence and correct directions after graph fusion, 97 had all instructions correct. Thirteen of the other 55 had an ease error. Allowing a reference to [set one ratio per directed panel pair](../docs/gather-relative-shift-results.md) recovered all 42 remaining designs. One common ratio per connected component recovered 37. A common multiplicative correction to the predicted ratios recovered 35. Among 209 gather errors, 193 came from joins between garment components. A single invocation of the stitching procedure can combine different interface coefficients.

We [learned directed links](../docs/gather-star-links-results.md) from the joint occurrence of panel pairs and their log ratios in 10,000 training designs. Each predicted group had a root pair and zero or more children. Predicting child ratios from the root's training median changed 203 of 500 command lists. The same 97 designs passed the geometric command test. No new drawing was selected for projection.

Giving the predictor 28 reference ratios at nonsingleton roots across 14 designs raised the count to 109. Direct copying matched the fitted transform. Keeping the supplied roots, their group sizes and whether each child shared a panel with its root, [reassigning child pairs](../docs/gather-link-specificity-results.md) could change the outcome on only one design. Under uniform reassignment the expected count was 108.5. These controls leave little evidence for learned assignment beyond the preserved structure. The twelve additional passes required supplied information and cannot be credited to image generation.

## S303. Can correspondence alone explain the missing verifications?

We [revisited the 30 images](../docs/paired8-exclusive-results.md) verified by just one of the two 8B generators. In 17, the other drawing lacked a complete geometric correspondence. Twelve of these had a compatible signed sewing order. Keeping the solved drawings fixed, we [searched over oriented correspondences](../docs/paired8-signed-residual-results.md). Seven of the twelve admitted a single map satisfying every instruction and every projected length. Six could keep the original panel assignment. The earlier [sewn-only matcher](../docs/sewn-verification-results.md) found all six.

![Among incomplete matches with the correct sewing order, three quarters in each arm fail even under favorable correspondence](paired8_exclusive.svg)

*Across all 500 development inputs, the two bars isolate 48 and 56 outputs. Colors separate the most favorable result possible under fixed panel identities, the extra passes possible with reference-guided reassignment, and the drawings that cannot meet both tests. [Matching only sewn edges](../docs/paired8-free-edge-competition-results.md) reaches the first limit for each arm. These checks omit additional T2 requirements. An image can contribute a drawing to both bars.*

**Could another solver raise these counts?** We [joined the same drawings to the endpoint relaxation](../docs/paired8-joint-reach-results.md). No signed map recovered every predicted instruction on 36 of the 48 Geometry drawings and 37 of the 56 Program drawings. In five additional Program cases, every map recovering the instructions violated at least one relaxed length bound. The remaining 12 and 14 already met both requirements on a common map. With the same commands and 10 mm vertex budget, a different solve alone cannot increase either simultaneous count on these subsets. Verification under the original geometric matcher could still change.

## S304. What does the second drawing recover?

We [used an unconstrained draft to revise the predicted seam commands](../docs/draft-feedback-results.md). Height chose the initial sewing plan. A reader reranked sets of instructions using predicted edge geometry. The coordinate generator and final solver could each use either the original or the revised list. This gave four outcomes on each image without changing a single stitch address.

![Matched and mismatched command lists at drawing and execution](draft_feedback.svg)

*The left matrix counts drawings that obey their own commands. The right requires verification against reference seams, recovery of the commands and self-compliance. The bottom row follows the additional self passes in the right column of the left matrix.*

The primary comparison used identical revised commands in the solver. Introducing these requests at drawing time improved self-compliance by 19.2 percentage points, with a paired 95% interval of 15.27 to 23.64. Joint improved by 0.2 points (0 to 0.66). The one Joint gain failed to preserve both panel IoU and stitch F1. Relative to the original policy at both stages, the revised pipeline gained one self pass and lost five. Its 97 Joint successes were all among the 99 achieved with the earlier global count prediction. The reader trained with geometric labels instead of procedural labels reached 96. Neither reader passed Joint on any of the 42 unfamiliar graphs.

## S305. Does reducing individual seam errors recover the graph?

We [scored each legal plan](../docs/expected-seam-edits-results.md) by the expected number of boundary indices and directed stitches to insert or delete. A stitch requires two named addresses, flip, operation and donor when relevant. Summing model probabilities over all local alternatives containing an item gives its marginal probability $p$. Selecting it contributes $2p-1$ to the utility. For a fixed bundle of connections, different instruction lists obey the same coverage constraints. We can therefore choose the best list locally and then solve the same integer program for the layout.

On 500 images the new decoder made 249 fewer false positive seam predictions and missed 78 more true seams than Height. Including boundary edits reduced the total error count from 12,346 to 12,142. The mean change of −0.408 edits per design had a paired 95% interval of −1.171 to +0.314. Correct multigraphs fell from 331 to 275, with four gains and 60 losses. On 42 unfamiliar multigraphs the count fell from eight to two.

![Local and structural outcomes when the model can change how many stitches to draw](seam_edits.svg)

*Late chooses the layout by address and flip before choosing roles. Joint scores the roles while selecting the layout. Both use the same frozen model. The upper panel shows summed differences on the 50 images where the layouts differ. The lower panel reports all 500 inputs and the 42 unfamiliar graphs.*

Relative to Late, Joint gained one graph and lost nine. All ten changes involved a different stitch total. We then [fixed the stitch count at Late's prediction](../docs/expected-seam-count-results.md) and solved again, leaving the partners and panel identities free. The resulting 20 layout differences from Late produced no changes in graph or signed order success. Only two of the 42 unfamiliar graphs passed in either case. Maintaining a predicted count can prevent losses while leaving the original errors unresolved.

## S306. Do missed panels still rank highly?

We [grouped panel and contact slots](../docs/repeated-presence-results.md) by identical nonconstant occurrence in 10,000 training designs. Dividing each slot's logits by the number of slots in its group left anonymous graph recovery unchanged at 331 of 500 images, with seven gains and seven losses. On the 42 training-unseen multigraphs the count fell from eight to seven. Discounting only the odds of presence gave nine. No policy recovered the complete named commands on any of the 42.

Height missed 49 named panels on these 42 images. Forty belonged to 19 wholly omitted groups across 14 images. All 19 had nonpositive summed log odds over their panel and contact slots. Yet when we retrospectively ranked groups with no selected panel by mean panel log odds, 17 of the 19 were in the first three. With the same candidate sets and scores from the next image, eight were in the first three. The highest-ranked group was a true omission on ten of the 42 inputs. This gap between retrieval and automatic acceptance matters because the method must also decide when to leave a correct design alone. One of the 14 affected designs already matched the reference graph up to panel renaming.

## S307. What happens when the decoder must include a suggested group?

We took the first three suggestions from S306 and [solved the layout three times](../docs/forced-panel-groups-results.md) per image. Each run required all panels of one suggested group. Every other panel, seam partner and multiplicity remained free under the original coverage constraints. All 1,500 plans compiled. Replacing the original with the first choice on every input corrected 21 multigraphs and broke 305. Retaining the original and letting the evaluator choose among all four candidates raised the available correct graphs from 331 to 357 of 500.

![How often a required group leads to the correct sewing structure](forced_panel_groups.svg)

*The upper panel counts images. The lower panel counts individual interventions where the suggested group really was missing. Only evaluation uses the target to identify these interventions.*

On the 42 unfamiliar multigraphs, only two of the 34 original graph failures had a correct alternative. Both also recovered signed sewing order. Neither recovered the named instructions. Among six insertions that recovered the exact panel inventory but left the wrong stitch count, five had every remaining count error on pairs outside the restored group. In four, those errors persisted unchanged from the original plan. A ranker restricted to these alternatives has little room to improve graph coverage on this subset.

## S308. Does the model favor feasible corrections?

Given the panels that Height chose, we [summed over compatible masks and stitch bundles](../docs/cover-count-marginals-results.md). Each combination has weight proportional to the exponential of its original image score. Summing the probability of every option with the same count gives a distribution over multiplicity for each named pair. We chose the feasible layout minimizing the expected number of wrong pair counts.

The sum completed on 418 of 500 designs. With rejections retained as failures, correct graphs fell from 331 to 295. Both decisions recovered the same 295 graphs on the completed designs. In 338 cases the original plan alone held more than half the weight. In 78 others each count separately held a majority. Only two plans changed.

![Feasibility of count corrections and support for correct counts](count_witnesses.svg)

*In the upper panel, an evaluator supplies the true counts. The lower panel evaluates predictions made from the image. A pair is retained if both of its panel names appear in the predicted and target sets. A missing connection on such a pair still counts as an error.*

The [reference-assisted diagnostic](../docs/retained-count-witnesses-results.md) kept every previously correct count fixed. The solver could then repair 388 of 444 retained pair errors, including 112 of 121 on unfamiliar graphs. On the 418 completed cases, independent link probabilities favored the reference at 58 errors. Weighting by all compatible completions reversed 57 of these preferences. On 26 of the 31 affected designs, all locally favored corrections could hold simultaneously without breaking a previously correct count. The legal alternatives often exist, yet the image score favors a different combination. Simply choosing by the independent link probabilities fixed 49 retained errors and introduced 70.

## S309. Can the image identify which counts to change?

For every alternative count with higher independent probability than the current choice, we [forced that count](../docs/count-challenge-results.md) and solved again for all other decisions on the generated panel set. Of 411 proposals, 271 were feasible. Among these, 84 corrected the count on the proposed pair and 140 damaged a correct count. The mean score gain on that pair was almost identical for the two groups. Even a successful local correction often required a different mask or a new assignment of edges elsewhere.

![Local count gains and paired changes in complete graphs](count_challenge.svg)

*Panel A averages over proposals. The last row sums the five preceding terms before rounding. Panel B counts designs. Focal uses only the proposed count gain. Net sums gains over all counts. Agree requires both global and local image features to increase this sum. Shift uses another image for the local contribution test.*

Agree changed 27 of 500 predictions. It repaired 21 pair counts and broke 21, gaining four complete graphs and losing six. The paired difference was −0.4 percentage points (95% contour-group interval −1.70 to +0.85). Even with a reference to choose among the original and all alternatives, graph recovery on the 42 unfamiliar multigraphs rose only from eight to nine. Further selection on this list cannot meet the registered target.

## S310. Transferring simultaneous changes between designs

Within each named panel set in training, we took ordered pairs of distinct stitch-count vectors. Each pair specifies a [change in multiplicities](../docs/count-transitions-results.md). At inference a change can apply when all affected panels exist and all affected counts match the starting values. Unaffected panels can differ. We compared transferring the whole change, splitting it into groups connected by shared panels and splitting it into individual pairs. Each dictionary supplied up to three attempts at a new layout under the same image score and coverage conditions.

![Training support and retention of exact changes on correct panel sets](count_transitions.svg)

*Exact recovery in the figure requires the right count for every named pair. The graph comparison below allows panel renaming. The evaluator chooses a plan using the reference.*

Among 42 unfamiliar graphs, eight initial predictions were correct. Adding the individual changes made nine available. Connected changes yielded 12 and whole changes 14. On all 500 images, whole changes raised graph availability from 331 to 375. Yet always taking the first whole change when proposed lost 328 correct graphs and gained 25, counting an infeasible first change as a failure. This gap motivates testing an explicit decision to keep the original plan.

## S311. Can the training images identify when to keep a proposed change?

For each applicable change we [compared the query image](../docs/transition-votes-results.md) with training images from both sides of that change. Each side of a comparison was represented by its mean normalized image descriptor, normalized again. The two sides shared the same panel inventory. The selector accepted a proposal only if the nearest three comparisons all favored the proposed side, then took the highest mean advantage. Otherwise it kept the original.

On 500 development images the selector made 65 changes using the Whole dictionary. It recovered six correct graphs and lost 30, a paired difference of −4.8 percentage points (95% contour-group interval −7.40 to −2.43). Shifting the query by 250 images gained six and lost 76. All 44 potential gains had enough comparisons, but only six received unanimous support. On the 42 unfamiliar graphs, none of the six potential gains passed that step. Requiring only the nearest comparison recovered one graph and broke five. We retained the original prediction.

## S312. Learning to keep or change a plan

To train on errors similar to those the selector would encounter, we [refit the generator](../docs/heldout-choices-results.md) on the first 8,000 training designs. We rebuilt its vocabulary, routing bands, feature normalization and change dictionary using this prefix. The remaining 2,000 training designs shared no design IDs with the prefix. The new fit produced 4,337 feasible changes on these images. Compared with the original prediction for each image, 152 alternatives repaired a graph, 2,532 broke one and 1,653 left success unchanged.

We fit a three-class regression and accepted the change with highest predicted probability of repair minus probability of damage when positive. Evaluation used the original full generator's frozen alternatives. Structural scores alone gave 17 changes, two gains and three losses. With the additional command features, 21 changes gave five gains and five losses. Relative to the original model the difference in graph success was 0.0 percentage points (95% paired contour-group interval −1.24 to +1.28). Signed orders fell from 323 to 321. Permuting the training outcomes led to no changes. Neither learned selector recovered an additional unfamiliar graph. This experiment used a development split separate from the reserved 2,000-image test.

## S313. Would a perfect graph selector recover the sewing instructions?

We [tested a single consistent correspondence](../docs/transition-instructions-results.md) for each candidate in the Whole list. On the 44 designs for which a new candidate could correct the graph, the best available signed order matched on 36. Requiring the correct operation type at every seam reduced the count to 15. Fourteen also agreed on direction, six on the numerical requirements and five on the discrete contour including free edges.

![Instruction recovery conditional on a new graph match](transition_instructions.svg)

*Each design requires one consistent assignment for all stitches. The upper comparison uses predicted commands at sewn positions. The lower comparison also evaluates the original training mode for each bundle and a universal equality command. All results permit reference selection of a candidate.*

On the 42 unfamiliar graphs the original and proposed plans together contained nine compatible signed orders. None carried the correct predicted type at every stitch. We then allowed the evaluator to choose any [complete trained command vector](../docs/transition-vocabulary-results.md) for each selected bundle. Seven designs admitted all types and directions, but only one admitted all numerical parameters within 3 mm. Keeping every intervening free edge reduced that count to zero. The instruction classifier has room to improve, while the fixed numerical representatives limit how far that improvement could extend.

## S314. When a valid instruction exists, can the image identify it?

We held one predicted layout per image fixed. With the original operation labels, a reference could [select complete numerical instructions](../docs/transition-amounts-results.md) for 119 of 500 designs using one median per label, 191 using all local observations and medians, and 201 using vectors shared across locations with the same ordered label. Allowing the reference to select a different legal label increased the last count to 309. On the 42 unfamiliar graphs the same relaxation increased the count from zero to five.

![Available sewing programs and automatic selections on the same layouts](bundle_success.svg)

*Panel A allows the reference to select intact vectors within each bundle. Panel B uses only the input image at prediction time. Locked preserves the original label, Local restricts examples to the current location, Shared pools them across locations and Shift changes only the image used to vote on amounts. All methods use the same 500 layouts.*

The [image-based reader](../docs/bundle-success-results.md) weighted the predicted label probability by how often a numerical choice satisfied all seams of a bundle in similar training designs. Shared recovered seven complete programs and lost seven relative to Height (0.0 percentage points, paired 95% interval −1.30 to +1.43). All seven lost designs retained a match for operation and direction. Only two of seven newly correct directed designs also passed the amount test. No policy recovered all types on any of the 42 unfamiliar graphs. We retained Height for subsequent comparisons.

## S315. How many seams can share a single supplied ratio?

We let the image model [ask for one gather ratio](../docs/one-gather-results.md). The question, its donor and every proposed destination were frozen before looking up a response. A simulated respondent returned the reference ratio to two decimal places only if both named edges and the donor matched a reference gather. This gives the model extra information, including whether its request was accepted. Of 500 inputs, 189 had no predicted variable gather and 157 requests were declined. The remaining 154 received a ratio.

![Direct and collateral effects of one supplied ratio](one_gather.svg)

*The model asks about the variable gather with the most training-supported recipients. Each such recipient must have occurred with the selected position in at least eight training designs and always shared its ratio. The fixed 1.50 control uses the same recipients and responds on the same designs.*

Changing just the selected seam repaired 136 commands and gained no complete named program. Propagation to the training-supported recipients gained six complete designs and lost none (+1.2 percentage points, paired 95% interval +0.38 to +2.26). Propagation to all variable gathers gained 15 and lost one (+2.8 points, +1.29 to +4.49). That broader rule also broke 31 previously correct unqueried instructions. Neither policy recovered a complete program on any of the 42 unfamiliar graphs.

## S316. Sharing a current value and sharing an edit

We joined the [frozen recipients](../docs/query-gather-response-results.md) to the [earlier one-parameter interventions](../docs/gather-groups.md). Each of 111 unfamiliar contours retained one query across all edits, chosen before any answer. The recorded parameters allowed 165 interventions on 74 designs. The remaining 37 had no candidate. Across 164 edits that changed a declared ratio, 43 changed the selected seam. Across 152 edits that changed the actual donor to receiver arc-length ratio, 39 changed the selected seam on 34 designs. Every one of those 39 also affected other gathers.

| Predicted recipients | Correct peers | Extra peers | Missed peers | Exact edits among 39 | Exact edits among 152 |
|---|---:|---:|---:|---:|---:|
| Selected seam only | 0 | 0 | 102 | 0 | 0 |
| Shared value in training | 49 | 7 | 53 | 16 | 16 |
| All variable gathers | 83 | 175 | 19 | 9 | 9 |

*Peers count directed seam occurrences outside the query on active edits. Inactive edits contribute no successes. The test measures which ratios respond, independently of the size of the change. Repeated edits on a garment are dependent.*

Of 102 affected peers, 19 were absent even from the complete proposed set of variable gathers. Filtering that set by agreement in training removed 34 additional real peers. Neither propagation rule met the advance criterion for editing.

## S317. Can the model suggest which gathers to edit?

The [address audit](../docs/edit-address-capacity-results.md) found every affected gather with the correct direction among the predicted variable gathers on 56 of 152 edits. Only 28 of these 56 involved the preselected seam. The training rule already recovered the entire group on 16 of the 28. Perfect filtering could add at most 12 while keeping that question fixed.

We therefore [proposed sets of directed joins](../docs/edit-scope-proposals-results.md) before choosing a seam. From 10,000 training garments, we collected 1,020 distinct sets of addresses that shared a serialized gather ratio above 1.10 within a garment. An entry was eligible when all its edge pairs appeared in the generated drawing. We ranked entries by their frequency conditional on the required pairs, optionally weighting this score by predicted probabilities of the requested roles and directions.

![Breakdown of missing edit candidates and disagreement between two ways of identifying their joins](edit_scope.svg)

*The top panel compares three suggestions per design against complete sets of responding gathers. The lower panel asks only whether every affected pair can be found on the original drawing. A design can contribute multiple edits.*

With at most three suggestions, the weighted and unweighted rankings each recovered 38 of 152 edits. Weighting gained four and lost four (paired difference 0.00 percentage points, 95% interval −3.60 to +3.73, resampling garments). Replacing image probabilities with training frequencies gave 39 hits. Enforcing the predicted roles as a filter gave 36. These counts allow a designer to choose among the suggestions. We did not execute the proposed changes.

## S318. How correspondence affects the apparent availability of a join

We [crossed panel assignment and edge matching](../docs/edit-map-crossing-results.md) on the same 111 drawings. For each assignment we counted edits for which every affected seam was present with its reference flip. The 68 edits on unfamiliar graphs are included in the 152.

| Panel match | Edge match | Individual joins / 547 | Complete groups / 152 | Unfamiliar graphs / 68 |
|---|---|---:|---:|---:|
| Geometry | Geometry | 171 | 24 | 7 |
| Predicted name | Geometry | 455 | 111 | 49 |
| Geometry | Index | 131 | 17 | 5 |
| Predicted name | Index | 392 | 81 | 36 |

Of 64 groups recovered with names and indices but missed under geometric matching, 62 could be recovered by changing only the panel assignment. The remaining two needed both changes. Among 59 of those 62 with complete panel matches under both assignments, mean Chamfer over affected panels rose from 22.02 to 22.50 mm. Four increases exceeded 3 mm. The other three lacked a geometric counterpart for at least one panel. This sensitivity test uses reference names and does not change the independent evaluator.

We also [located the affected joins on the paired 8B drawings](../docs/edited-join-transfer-results.md) with the original geometric matcher. Geometry covered 15 complete groups and Program covered 18. Rejected designs account for 16 and 13 of the 152 edits respectively and remain in the totals. After projection on Program, Emitted and Procedure each met the original length requirements with stable assignment for the same single group. Neither passed both that check and the check of issued instructions on any group. The native edits identify which joins to evaluate. These measurements concern the unedited drawing.

## S319. When can one numerical answer change the drawing?

We [reused the questions from S315](../docs/gather-drawings-results.md) at two stages. H denotes the original Height instructions and A the answered instructions. The first letter controls coordinate generation and the second controls projection. The Tied policy restricts an answer to the predicted recipients whose ratios always agreed in training. All uses every predicted variable gather. These are simulated answers from independent declarations. All 346 unanswered inputs retained their original scores.

| Policy | Stages | Complete matches | Verified | Joint | T2 | Cut failures | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original | HH | 196 | 103 | 96 | 164 | 86 | .74357 | .76192 |
| All | HA | 196 | 103 | 96 | 166 | 83 | .74330 | .76206 |
| All | AH | 197 | 103 | 96 | 164 | 86 | .74149 | .76846 |
| All | AA | 197 | 109 | 102 | 172 | 87 | .74303 | .76147 |
| Tied | HA | 196 | 104 | 97 | 167 | 84 | .74363 | .76668 |
| Tied | AH | 194 | 103 | 96 | 164 | 84 | .74328 | .76213 |
| Tied | AA | 194 | 107 | 100 | 169 | 86 | .74425 | .76052 |

All AA was the primary intervention. Of the 15 new complete named programs, eight passed jointly. The other seven had incomplete geometric correspondence. Using the same instructions at projection alone recovered two of the 15. Under Tied, four of six new complete named programs passed jointly with AA and one with HA. All denominators retain the 500 inputs. The 42 unfamiliar graphs yielded no Joint success.

Early access to the answer increased Joint success relative to HA by six for All and three for Tied. Both increases came with more cutting failures relative to HA. Neither policy met the timing criteria. Only the secondary Tied AA comparison against HH met the criteria for downstream testing. This comparison involves four gains. Three retained the initial assignment and two preserved both fidelity scores. These subsets can overlap.

## S320. Do reflected panels carry the same sewing instructions?

We [tested reflection](../docs/reflected-vertices-results.md) at three stages on the same 500 development images. First, we learned which panels to reflect from the declarations in 10,000 training patterns. Adjusting the predicted vertices of those panels raised complete geometric correspondence from 196 to 197 drawings. A nearest-shape control with the same number of pairs reached 198. All three drawing policies recovered every instruction on 96 designs each. The number of matched stitches exceeding 3 mm increased from 1,363 to 1,948 with learned links and 1,937 with nearest shapes. The populations of matched stitches changed after adjustment.

Second, for each reference stitch whose two operands had declared mirrors, we traced the reflected operands. After excluding stitches that mapped onto themselves, all 3,025 unordered pairs agreed on flip, operation, donor and amount. In the predicted plans, all ten missing counterparts involved occupied edges. Copying an additional stitch would require replacing an existing partner.

Third, 173 predicted pairs with matching flip disagreed on a command. We tried copying either side, using the more confident bundle and averaging compatible amounts. Allowing the reference to select independently for each pair, including leaving it unchanged, raised the number of programs with correct operations and donors from 201 to 203. Even this upper bound left full numerical success unchanged at 119 when ignoring free edge positions and 78 when retaining them. The bound applies only to these choices on fixed stitch operands.

## S321. Choosing seam partners before drawing a contour

We added [optional mirror decisions](../docs/reflection-decoder-results.md) to the integer decoder for the image-based Height planner. Unlike the post-processing experiment in S320, a decision can replace an occupied partner and change the number of panels. The same image scores and exact endpoint coverage apply to all arms. An eligible panel can remain unpaired for a fixed cost of log(9)/2.

| Requirement when active | Graph | Signed sewing order | Exact structure | Full sewn | Full exact | Orders on 42 unfamiliar graphs |
|---|---:|---:|---:|---:|---:|---:|
| Height | 331 | 323 | 195 | 119 | 78 | 6 |
| Equal edge counts | 333 | 322 | 197 | 119 | 80 | 4 |
| Also reverse the sewn mask | 333 | 322 | 197 | 119 | 80 | 4 |
| Also reflect stitch partners | 334 | 323 | 198 | 119 | 80 | 4 |

The last row restored two missing counterparts with correct addresses and flips, retaining the initiating stitches. Four designs gained a correct order and four lost one. The two losses on unfamiliar graphs occurred with the count preference alone. One removed two panels that carried a correct sewing order under renaming. The other increased the edge counts of two correctly asymmetric panels. The gains in complete programs under exact correspondence were already present with the count preference. None of the policies qualified for geometry generation.

## S322. Which parts of the sewing program remain undecided?

We [disclosed selected mirror declarations](../docs/reflection-information-results.md) to distinguish information about the inventory from constraints on partners. Of 1,384 reference pairs, 969 had identities and counts covered by the learned rules. All four interventions in this comparison use answers from the reference. Each disclosure includes the earlier ones.

| Information available | Correct order | Complete numerical program | Correct order on unfamiliar graphs |
|---|---:|---:|---:|
| Image alone | 323 | 119 | 6 |
| Required panel names | 324 | 119 | 7 |
| Pairing of mirror panels and supported common count choices | 333 | 120 | 9 |
| Exact counts of the paired panels | 354 | 124 | 13 |
| Reversed masks and reflected stitch constraints | 362 | 125 | 13 |

Of the 39 additional correct orders, only six passed numerical verification. We then [checked the offered commands](../docs/reflection-support-results.md) on these fixed plans. An answer-assisted selection of one available label per bundle and one intact vector per label could pass 38 of the 39. The test allows numerical vectors from other addresses with the same ordered typed code. Each garment still needs one consistent correspondence. On unfamiliar graphs this selection passed 11 of the 13 orders, compared with zero using the emitted commands. On the original autonomous layouts the same diagnostic passed five of six.

We returned to image-only generation and [used the complete predicted layout](../docs/layout-reader-results.md) to retrieve training examples. A smoothed label adjustment and a vote for numerical vectors together raised full sewn success from 119 to 127 out of 500. The paired difference was +1.60 percentage points (95% interval +0.19 to +3.09). Using just the structural ranking for vector votes also recovered 127. Shuffling the training layouts relative to the command examples gave 117. The intervention reduced the number with all directions correct from 201 to 199 and gained no passes on unfamiliar contours. These are discrete program checks before curve generation. We retained the original drawing pipeline.

## S323. Does identifying the supply edge lead to a correct sewing program?

Among 32 unfamiliar contours with a correct signed sewing order, Height [assigned an incorrect type or direction](../docs/incident-errors-results.md) on 22. Only four of the 22 admitted a minimum-error correspondence that localized all such mistakes to one panel pair. We trained [two readers](../docs/incident-reader-results.md) to predict the operation, supply side and numerical tolerance from anonymous stitch neighborhoods. Pair used the two incident panels. Incident added features of their other neighbors. The models used no panel names, curve values or absolute addresses. On 1,663 training designs held out by graph group with supplied structures, Incident increased complete direction recovery from 369 to 435 but reduced full numerical recovery from 226 to 220. The selection rule retained Pair. We refitted both on all 10,000 training examples.

On the 500 image-only development plans, each reader supplemented the image probabilities while retaining the generated addresses and partners. We then [changed how amounts were chosen](../docs/incident-amounts-results.md), holding every selected code fixed. The table counts complete designs under a single signed sewn correspondence before drawing.

| Code choice | Correct types and directions | With median amounts | With image votes | With layout votes |
|---|---:|---:|---:|---:|
| Height | 201 | 119 | 118 | 124 |
| Pair with image probabilities | 210 | 118 | 117 | 122 |
| Incident with image probabilities | 213 | 118 | 117 | 123 |
| Layout adjustment from S322 | 199 | 123 | 122 | 127 |

Pair with layout votes gained eight numerical successes and lost five against Height with median amounts. Its paired difference was +0.60 percentage points (95% interval −0.69 to +1.83). It lost five and gained none against the S322 combined layout reader. Of 14 newly directed Pair examples relative to Height, only one passed with layout votes. [Reference-assisted selection](../docs/incident-witness-results.md) among all three sources for each panel pair covered two. An unrestricted search among training vectors and medians with the predicted ordered code covered all 14. Twelve required multiple panel pairs to change their amounts together. The experiment establishes availability conditional on correct directions. It gives no autonomous method for identifying those values.

We also [removed the bundle menu](../docs/incident-free-results.md) and applied the two readers directly to the original 8B free-form generations. Both adapters generated their own contours and partners. Under the fixed initial assignments, Pair recovered complete instructions on 61 Geometry and 55 Program drawings, retaining all 500 inputs per source. Procedure recovered 70 and 64, and had already achieved the joint downstream criterion on 63 and 58. Pair's instruction counts alone precluded a gain on either source. Neither adapter supplied complete geometric correspondence for any of the 111 unfamiliar contours under this assignment. The failure therefore reaches beyond numerical prediction.

Finally, [retrieving eight distinct observed vectors per code](../docs/incident-shortlist-results.md) with the current image covered 136 Pair programs compared with 127 when shifting image queries by 250 positions. The paired interval for the gain was 0 to 3.57 percentage points across 325 contour groups. Neither the image nor the layout comparison met the prespecified positive lower bound. For the 14 newly directed Pair examples, the eight image candidates covered zero, increasing to five at 32. These are reference-assisted upper bounds for those particular lists on a repeatedly used development set.

## S324. What does a panel address tell us about numerical intent?

We [prioritized the same panel contact](../docs/address-factors-results.md) in the image-ranked lists of S323, retaining eight distinct observed vectors per ordered code wherever available. On the same 500 development plans, the Pair reader covered 136 complete programs with global retrieval, 140 with anonymous cyclic contacts and 144 with the full generated address. Prioritizing the pair of panel names alone covered 146 (+2.00 percentage points against global retrieval, 95% interval +0.57 to +3.69). Prioritizing local edge indices and orientation flags covered 141 (+1.00 point, −0.41 to +2.54). The direct comparison between names and positions was inconclusive. The eight-entry results use target answers. With only the first entry, the five policies covered between 111 and 114. None covered any of the 42 unfamiliar graphs at a budget of 32.

We next [gave a predictor the entire correct discrete program](../docs/program-conflicts-results.md) on all 10,000 training examples. A single choice of numerical parameters must apply to every occurrence of that program. The Cartesian product of all acceptable parameter intervals defines a box per garment. We maximized the number of boxes containing one point per group by branching over interval endpoints. Independently, we reconstructed the programs and checked the maximum clique size in each box intersection graph. The two procedures agreed on every group.

| Supplied identifiers | Distinct programs | Designs in conflicting groups | Maximum whole-program passes |
|---|---:|---:|---:|
| Panel ranks | 5,548 | 2,894 | 8,179 |
| Panel names | 5,687 | 2,758 | 8,313 |

In the 622 conflicting named groups, the nearest other image supplied a complete numerical answer for 259 of 2,758 designs. Uniform selection of another member had expectation 244.77 (within-group permutation p = 0.301). Even with access to the answer, 1,963 designs had no correct peer to choose. This low availability makes whole-program retrieval a weak test of visual information.

Of the 2,182 conflicting designs with at least two eligible peers, [allowing an arbitrary mixture of two complete programs](../docs/program-interpolation-results.md) increased coverage from 795 to 1,376. Choosing a different pair of examples and coefficient per panel pair covered 1,524. Granting independent choices on every stitch added no passes. The 658 remaining designs each had at least one acceptable interval outside the other examples' numerical range. This calculation uses training peers at the same recorded addresses. It does not evaluate continuous prediction from an image.

## S325. From continuous support to an autonomous decision

The interpolation study in S324 let the reference select both the source examples and the interpolation coefficients. To test whether a predictor could recover the numbers autonomously, we [trained four-component logistic mixtures](../docs/contact-mixture-results.md) on 74,851 numerical commands at 58,283 panel contacts. Both models read an anonymous oriented stitch neighborhood and image similarities to 256 training anchors. Joint chose one component per panel pair, with a separate continuous output at each stitch. Separate used the same layers and schedule, marginalizing the component index independently for each stitch. We kept generated operands, operation type, supply side and the fixed versus variable gather decision unchanged.

| Source | Original | Joint | Separate | Joint without image input at the numerical head | Joint with shifted image |
|---|---:|---:|---:|---:|---:|
| Height with Both Layout | 127 | 113 | 116 | 117 | 111 |
| Height with Pair Layout | 122 | 108 | 113 | 112 | 108 |
| Geometry with Procedure | 70 | 67 | 69 | 69 | 65 |
| Program with emitted commands | 67 | 67 | 69 | 67 | 63 |

Each row retains the 500 original inputs. Height counts complete numerical instructions on signed sewing orders. The last two rows use each generator's own drawings and fixed initial geometric assignments. On Program, Joint recovered 27 more individual instructions than the original output. Three complete programs were gained and three lost. On Both Layout the net loss was 14 (−2.80 percentage points, paired 95% interval −4.42 to −1.25).

An [audit of the four center vectors](../docs/ease-range-results.md) allowed a reference to select the best component per contact. No selection could recover eight of the fifteen lost Both Layout programs. Changing only ease caps accounted for eleven losses. The 22,573 training caps ranged from zero to 0.10. Reducing the modeled ease range from 0.50 to 0.10 and substituting only the newly trained ease estimates recovered six losses and introduced two. On Program, the complete retrained model reached 69, tying Separate. No model met the criteria for geometric projection. The contact-level support in S324 did not translate into better autonomous selection in this experiment.

## S326. Keeping a panel close to its original outline

The vertex solver leaves the stitch graph intact. The evaluator matches the resulting panels to reference outlines again. In the [original Program comparison](../docs/paired8-panel-switch-results.md) a change of panel assignment accounted for 67 of the 68 images losing stitch F1 after projection. We therefore checked whether each projected panel still had its own starting outline as a nearest neighbor.

We used [Least](../docs/protect-raw-results.md) on the 500 Program drawings and left every fully satisfied primary program alone. When a panel became closer to another original outline, Whole restored the original drawing. Local chose a minimum total distance of vertex reversals while preserving every request initially satisfied under either reader. We excluded failed panel configurations one at a time. A trial could return to the original coordinates after 32 unsuccessful solves or a geometric veto. Neither occurred.

![Changes in F1 and repairs relative to Least](local_identity.svg)

Under Emitted, 82 drawings triggered. Of the original 289 net directed repairs, Local retained 287 and Whole retained 220 in aggregate. Their respective gains in mean stitch F1 were .000745 [−.001208, .002615] and .002921 [.000185, .005946]. Intervals use 10,000 paired resamples of 325 contour groups. Local missed the [decision threshold](../docs/local-identity.md). Procedure also missed it. [All changes and reproduction](../docs/local-identity-results.md).

No choice of rollback changed which drawings passed Verified or Joint within either reader. Procedure added two verifications beyond Emitted and no Joint passes. A selector with access to the reference could attain at most 78 Verified and 64 Joint by choosing among these six intact outputs. A larger Joint count requires a new candidate.

## S327. Two independent drawings of the same design

We reused [Height](../docs/height-drawings-results.md) and [Program](../docs/paired8-results.md) on the same 500 images. Each supplied its own free contours, partners and commands. A selector checks the cut and all supplied requests at 3 mm. It takes Program when Height fails and Program passes. We froze the choices before consulting the independent scores. [S497 and S498](../docs/paired-proposals-results.md) give the exact rules, crossovers and paired intervals.

![Selected and missed successes at two drawing attempts per image](paired_proposals.svg)

The two generators passed Joint on 52 common designs. Height passed on another 26 and Program on another 12. Selection retained all 78 Height passes and recovered eight more. The four missed cases all passed both internal checks on both candidates. None of the 111 unfamiliar contours passed independent verification with either predicted candidate.

| Commands and drawings | Verified | Joint | Mean IoU | Stitch F1 |
|---|---:|---:|---:|---:|
| Equality on Height and Program | 76 | 38 | .7382 | .7627 |
| Lookup on Height and Program | 96 | 78 | .7407 | .7589 |
| Predicted on Height and Program | 93 | 86 | .7416 | .7639 |
| Lookup on Direct and Geometry | 95 | 82 | .7410 | .7600 |

On fixed proposals, swapping lookup for prediction improved Joint by 1.6 percentage points [0.55, 2.80] under paired contour resampling. Switching only the executed program accounted for 1.5 points averaged over both substitution orders. Five of the eight new Joint cases had already passed geometric verification. All seven lost verifications had failed instruction agreement under lookup. Thus Joint can improve while fewer drawings meet independent geometric requirements.

The gains cover only four signed sewing orders. Against the independently generated lookup pair, the Joint difference was 0.8 points [−0.67, 2.35]. Compared with Height alone, the predicted selector lost .002915 in mean IoU and .005419 in stitch F1, exceeding the .002 tolerances. We retain the [registered single-drawing comparison](../docs/reserved-e1.md).

## S328. Missing panel instructions on unfamiliar contours

On 111 unfamiliar designs neither Height nor Program passed independent verification. In 68 cases neither candidate even had the right panel and stitch counts together. On 32 images one or both candidates matched the signed sewing order. We considered all such assignments, retaining the original commands and coordinates. Only five images had a map with correct commands. Two also satisfied the reference lengths under the same map.

![Intact and pooled coverage for unfamiliar designs](unfamiliar_proposals.svg)

We allowed re-pairing and deletion of panels across both candidates. Each target panel required a distinct source panel with compatible sewn positions in cyclic order. Mixing panels covered all position counts on 53 designs. Requiring matching flips, operations, donor roles and numerical agreement reduced coverage to five, even without checking that the borrowed values agreed across the new seams.

With the reference panel structure supplied and unlimited reuse from training, 94 designs had all required role sequences. Only 29 admitted compatible whole numerical vectors, rising to 45 if each position could take a value from a different occurrence of its role sequence. This test uses the reference to select commands. On actual Height drawings only four images had complete matches with correct operations and donor sides, and all four already passed the amount test. Program had no complete matches. Changing amounts alone could add no complete program in this subset. [Protocols, autonomous prediction and paired results](../docs/unfamiliar-proposals-results.md).

## S329. Predicting the number of sewing operations

The two drawings in S328 often had the wrong number of panels and stitches. We trained one image model to predict counts before selecting panel boundaries, connections and instructions. For each of four predicted triples of panels, stitches and distinct contacts between panels, we either supplied or withheld the model's predicted numbers of ease and gather operations. Both arms used the same image, weights and candidate budget.

Before drawing coordinates, we tested whether any correspondence preserved the cyclic order of sewn positions, partners, flips, operations, donors and amounts within 3 mm. The first proposal passed on 117 of 500 images with operation counts and 118 without them. Allowing a reference to choose among four recovered the same 122 designs in both arms, including five of the 111 unfamiliar contours.

Only 51 of those 111 target count combinations appeared in training. We gave the frozen network all five correct counts for one attempt. It realized them on 14 designs. Of 34 designs with the correct signed sewing order, nine also matched every operation and donor, and four met the amount tolerance. Giving only the correct three structural counts recovered the same four complete programs. [Matched comparisons and privileged diagnostic](../docs/predicted-count-prefix-results.md).

## S330. Enforcing operation sequences on each panel

A single predicted bundle already supplies both sides of an instruction. We also required all operations incident on a panel to form a sequence observed on a training panel with the same indexed mask, local flips and self-stitches. This restriction leaves the opposite panels and numerical values free to vary within the generator's vocabulary. Shape omits the local operation labels. Counts includes them while retaining Shape's predicted panel and stitch counts.

![Effect of operation constraints and retrieval of whole numerical vectors](panel_cycles.svg)

On the same 500 development images, Counts kept all 323 signed sewing order matches. Requiring correct operations and donors increased matches from 201 to 207. Requiring all amounts within tolerance increased them from 119 to 121. Releasing the count constraint lost two signed orders and one complete program relative to Counts. On the 111 unfamiliar contours Counts gained two directed matches but remained at five complete programs.

Four of the six newly directed programs still missed amounts on at least two panel pairs. When the reference could choose a different training example for each such pair, three could be corrected. We tested a blind alternative using the most representative intact vector among the 32 nearest images at each predicted connection. This vote lost six complete programs and gained none against the median. Even though the candidate lists contained compatible assignments for 171 designs, the image vote recovered only 115. These are signed tests before drawing coordinates. [Formulation, matched controls and numerical diagnostics](../docs/panel-role-cycles-results.md).

## S331. Weighting difficult panels during image prediction

We kept the generator, labels, initialization and decoding fixed and gave greater weight to panels with high losses within a garment. A control reassigned the loss of each stitch group to other panels while preserving the number of contributions per panel. On 111 unfamiliar contours, the baseline, true assignment and shuffled assignment recovered 32, 36 and 32 signed orders. They recovered five, four and four complete programs. The paired interval for the signed improvement over baseline spans −2.70 to 9.91 percentage points. The true assignment recovered six of 42 unfamiliar multigraphs with correct order and flips, the same total as the baseline. We stopped at one seed under the [registered decision rule](../docs/panel-tail-results.md). The result concerns a discrete prediction before any coordinate optimization.

## S332. How many programs fit before prediction?

We supplied the correct discrete edge states and pair scores to a decoder with one position per edge. It preserved every free subdivision, ordered stitch, flip and instruction on 10,000 training and 500 development designs. In the subset of 42 unfamiliar panel multigraphs, a limit of 56 sewn endpoints excludes all 42. Without this limit a grid of 23 panels by 14 edges admits 22 of them. Allocating the same 322 edge positions across the whole garment admits all 42. This [capacity check](../docs/packed-seam-queries-results.md) uses supplied inputs. It gives no estimate of reconstruction from images.

## S333. Whole-image prediction with a pooled list of edges

We trained paired image generators to predict the count and partition of a shared edge list, then match first and second operands by linear assignment. Both output curve geometry, vertices, placements and ordered seams. Only Program receives operation and amount supervision. Plain defaults to equality on the predicted stitches. We score discrete agreement before solving.

On 500 development images Program recovered all numerical instructions on 28 designs compared with 15 for Plain, gaining 13 and losing none. Signed order fell from 51 to 35, with five gains and 21 losses. Neither arm recovered the signed structure of any of the 111 unfamiliar contours. Providing the correct total edge count changed signed matches from 51 to 45 for Plain and from 35 to 33 for Program. The [paired estimates and replay](../docs/packed-image-results.md) concern the two generated outputs for each image. The command gain cannot establish improved physical compliance.

## S334. Predicting instructions with the structure supplied

Using the same trained weights and the correct total edge count, we replaced panel boundaries and endpoint roles by their references. On 111 unfamiliar contours Program recovered two panel multigraphs and one unsigned sewing order. Supplying all partners still left zero designs with correct flips throughout. Supplying the flips as well exposed another limitation. Program identified every operation type on only five designs, compared with seven for a constant equality control. On all 500 designs the corresponding totals were 103 and 67. This [conditional comparison](../docs/packed-image-intervention-results.md) holds prediction scores fixed and shows that topology recovery alone would leave a substantial instruction error.
