# Generating both ends of a seam

The [inverse wiring diagnostic](conditional-drawing-results.md#s54-can-all-target-seams-be-expressed-on-the-raw-panels) exposed two limitations. A required boundary edge may be absent on the generated garment. Even with available endpoints and supplied instructions, the raw drawing can be too far away for a bounded projection. We introduced a new image-only generator that chooses entire local panel boundaries under a shared stitch index and then predicts continuous coordinates. It has a finite vocabulary of observed local panels and 75 named slots. It never receives the desired panel set, counts, target garment geometry or declarations as input.

## S57. Agreement between panels

Suppose the first and third edges of A join the fourth and first edges of B, respectively. A numbers these joins 1 and 2 in its own boundary order. Walking around B, one encounters 2 before 1. Inserting a free edge at the start of B changes the two absolute indices on B. Nothing in A must change. A self join uses two distinct references on a single boundary.

For each slot the [planner](../experiments/structure/port_panels.py) selects no panel or one of its observed local options. Each position carries a curve class and either a free marker or a partner, contact number and flip. A selected inter-panel contact must occur on both participating panels. Typed also requires the same operation and donor relative to the canonical panel order. Plain discards that field. The solver can combine local options from different training garments in both arms. It need not retrieve a whole garment.

Let $w_i(x)$ be the kernel ridge weight of training image $i$ for query image $x$. We use the [same two image kernels](contact-image-results.md), averaged, with ridge 0.05 and an unpenalized intercept. For each event $E$ on a training panel let $s(E)=\sum_i w_i(x)\mathbf{1}[E_i]$. A candidate contributes

$$
3s(\mathrm{present})+s(\mathrm{curves})+s(\mathrm{contacts})+s(\mathrm{option})-3 .
$$

The curves event requires the same sequence of curve classes in this slot. Contacts requires the same untyped contact sequence including free positions. Option requires the entire local choice, including directed roles only in Typed. Absence contributes zero after subtracting the constant. We maximize total score over coherent combinations with at least one stitch. Signed weights mean the scores need not be probabilities. Solver failure counts as a rejection.

Commands can be read after Plain generation by taking the most frequent directed operation for each pair, ordinal and flip. Typed uses the selected operation. Both take its conditional training median for the allowance or ratio. Equality needs no scalar. Training used 10,000 paired designs with 109,440 panels and 301,662 stitches. [Protocol](port-panels.md)

## S58. Coordinates and control arms

[SewFusion](https://arxiv.org/html/2609.23548v1) also distinguishes discrete topology from continuous panel geometry. Its geometry model uses flow matching. Our experiment isolates whether supplying explicit sewing semantics changes the predicted panel geometry using a common regression estimator.

For each slot and curve class sequence we regress the full vertex array, every quadratic and cubic offset, signed arc sagittas, translations and circular placement angles. Each of the 842 geometry groups has its own training support. A single-example group reproduces its only drawing. Kernel ridge with a free intercept again uses ridge 0.05. Average the image kernel with a kernel over corresponding positions on the boundary. An unsigned position matches if the partner, local contact number and flip agree. The signed score also requires matching operation and local donor role. It weights agreement by $\exp[-(a-b)^2/(2\cdot 0.1^2)]$ for log factors $a,b$. The factor is the gather ratio, one plus the ease bound, or one for an ordinary seam or free edge. Every coordinate is predicted before projection.

| Arm | Panel selection | Drawing context | Program source |
|---|---|---|---|
| Plain | Untyped | Partners | Training readout |
| Readout | Untyped | Partners and readout | Training readout |
| Structure | Typed | Partners | Selected roles |
| Typed | Typed | Partners and selected roles | Selected roles |

Each arm yields raw, equality-projected and program-projected drawings. The Plain raw and equality outputs do not depend on the instruction labels. The extra Plain readout is a supervised postprocessing comparison. It does not participate in choosing Plain's geometry. We score how the same readout or selected commands perform when attached to a fixed solution. A verified design requires independent geometric assignment, satisfaction of the transferred reference, valid cutting, T2 and stable rematching. Joint success additionally requires recovering and satisfying the instruction list. Neither score permits the model to declare a difficult seam a gather and satisfy its own label alone. [Drawing protocol](draw-port-panels.md)

## S59. What can the local alphabet express?

The [reference-assisted test](port-capacity.md) asks whether any choice of local options could recover a target signed discrete contour. The checker permits every renaming of panels and independent cyclic shifts of their boundaries. Curve classes and continuous coordinates are left unconstrained. The second test adds operation and direction, and the third requires numerical agreement on reference receivers. Each constructive witness is assembled and checked by the existing cyclic scorer. A witness does not show that the image model selected it, that the curves match, or that the pattern can be assembled in 3D.


## What changed on 500 development designs?

**Reading the same image after choosing the layout recovered the apparent gain from joint prediction.** The [S57 comparison](../reports/port_layouts.csv) first suggested a gain of 47 complete instruction lists over the training mode. This control could use the image to produce panels, but could no longer use it to choose roles once the panel names and contact addresses were known. We tested that difference in S60.

| Generator and reader | Panel count | Stitch count | Graph | Ordered contacts | With direction | With amount | Also free positions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier Coupled | 417 | 331 | 321 | 309 | 188 | 113 | 78 |
| Plain, training mode | 394 | 326 | 320 | 299 | 96 | 63 | 56 |
| Typed | 383 | 320 | 315 | 294 | 206 | 110 | 76 |
| Plain, Local | 394 | 326 | 320 | 299 | 202 | 109 | 74 |
| Plain, Consensus | 394 | 326 | 320 | 299 | 205 | 110 | 74 |
| Plain, Consensus with shifted image | 394 | 326 | 320 | 299 | 121 | 91 | 60 |

Entries count whole designs. Ordered contacts preserve the cyclic order and flip under panel renaming. Direction includes the operation. Amount checks numerical agreement to 3 mm at the reference receiver. The last column additionally preserves every free edge position under the same correspondence. None of these tests uses the generated coordinates. The panel and stitch count columns are separate marginal tests. No design was dropped.

### S59. Support versus selected layouts

| Scope | Designs | Boundary possible in either arm | Plain / Typed selected boundary | Plain / Typed possible with direction | Plain / Typed possible with amount | Plain / Typed selected with amount |
|---|---:|---:|---:|---:|---:|---:|
| All | 500 | 486 | 189 / 185 | 151 / 459 | 74 / 158 | 56 / 76 |
| Unfamiliar oriented contour | 111 | 97 | 5 / 3 | 8 / 77 | 2 / 12 | 0 / 0 |
| Unfamiliar panel multigraph | 42 | 38 | 1 / 1 | 2 / 29 | 0 / 3 | 0 / 0 |

These [support counts](../reports/port_capacity.csv) require all free positions, even for the unsigned test. No search was unresolved. On unfamiliar panel multigraphs, expanding the local vocabulary alone could raise maximum unsigned coverage by only four designs. Improving selection could in principle recover 37 more from the current options. Even with perfect selection, the Typed address medians permit only three complete programs in this subset. A different amount predictor cannot restore missing panels.

### S60. When must the predictor see the image?

We froze [two late readers](late-port-reader.md) after S57. Both share the Typed training images, kernel weights, vocabulary and numerical readout. Local ranks each role separately at a contact address. Consensus maximizes the Typed objective subject to the finished Plain layout. It can choose only roles that preserve every curve class, free edge, partner, ordinal and flip. Three layouts had no such assignment and reverted to Local. Repeating this optimization on Typed preserved all 500 predictions. The shifted control reads the next image cyclically for role choice only. Its layout still carries information about the correct image.

The [paired analysis](../reports/late_port_pairs.csv) uses 10,000 bootstrap samples of 325 contour groups. Intervals are descriptive 95% percentiles on this development cohort. Typed gained two lists and lost two relative to Consensus, a difference of 0.00 percentage points [−0.80, 0.81]. It gained four and lost three relative to Local, +0.20 [−0.64, 1.11]. Consensus gained 19 and lost none against its shifted control, +3.80 [1.76, 6.21]. On the 111 unfamiliar contours, Typed recovered one ordered list and each late reader recovered two. No method recovered one on the 42 unfamiliar graphs. The [registered comparison](../reports/late_port_gate.csv) failed against both readers. Equal totals do not establish equivalence. In particular, a valid instruction list still has to act on an independently matched drawing.

[All layout scores](../reports/late_port_layouts.csv) · [S57 paired changes](../reports/port_layout_pairs.csv)

## S61. What did the model actually recombine?

A [training membership check](selected-structures.md) found 1,814 panel multigraphs and 3,533 oriented contours among the 10,000 training designs. The multigraph preserves repeated connections and self stitches. The contour adds every edge position, cyclic orientation and flip. We discard slot names, start positions, curve classes and coordinates in both tests.

| Model | New graph among 500 | Distinct new graphs | Familiar graph on 42 | Wrong new graph on 42 | Correct graph on 42 | Correct contour on 42 |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 30 | 30 | 24 | 14 | 4 | 1 |
| Typed | 28 | 28 | 24 | 15 | 3 | 1 |
| Coupled | 43 | 42 | 22 | 14 | 6 | 3 |

[Full counts](../reports/selected_structures.csv) include 92 Typed outputs with contours absent from training. Only three matched an unfamiliar target contour. Producing an unfamiliar combination and preserving the intended design are distinct outcomes. These counts establish novelty relative to the training split only. We did not check the complete GarmentCode library.

## S58 and S60. Execution on 500 development images

The [drawing experiment](../reports/port_drawings.csv) and [late reader](../reports/late_port_drawings.csv) use the same independent verification. Each value in the first five result columns counts designs. T2 alone permits incomplete correspondence. Verified additionally requires a correct, stable assignment and the cut checks. Joint additionally requires every proposed instruction to be correct and satisfied. For the raw and equalized rows the proposed list consists only of equalities.

| Geometry and instruction source | T2 | Verified | Joint | Cutting failure | Raw complete assignment | Mean IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain raw | 11 | 10 | 5 | 38 | 197 | .75696 | .81226 |
| Plain equalized | 100 | 62 | 36 | 36 | 197 | .75172 | .80427 |
| Plain with mode | 94 | 67 | 50 | 36 | 197 | .75156 | .80164 |
| Plain with late consensus | 112 | 76 | 68 | 36 | 197 | .75348 | .79834 |
| Readout | 94 | 66 | 50 | 36 | 168 | .73555 | .75947 |
| Structure | 113 | 75 | 69 | 38 | 195 | .75069 | .79785 |
| Typed | 109 | 74 | 68 | 41 | 188 | .74490 | .79090 |

**Typed failed the [predeclared fidelity requirement](../reports/port_drawing_gate.csv).** Relative to Plain with mode it gained 18 joint successes without losing any. Mean IoU fell by .00666 and stitch F1 by .01074, both exceeding the .002 allowance. It also finished 18 below the earlier 86. [Paired changes](../reports/port_drawing_pairs.csv)

**The stronger control explains the count gain.** Late consensus gained the same 18 net successes over the mode, using the original Plain panel geometry and pairings. Typed and Late each succeeded on one design that the other missed. Their paired joint difference was 0.0 percentage points [−0.59, 0.59]. Typed reduced mean overlap by .00858 [−.01145, −.00561] relative to Late. Late retains access to the image after the geometry decision. Neither comparison establishes a benefit of predicting the roles earlier. [Paired changes and contour bootstrap](../reports/late_port_drawing_pairs.csv)

**Separate the list from the motion.** The same Late instructions pass jointly on 50 of the 500 equality-projected drawings. Their own projection raises that count to 68. Using equalities as both the label and solver control gives 36. Relative to equality, Late gains 20 independently verified drawings but loses six, a net +2.8 points [−1.14, 8.20]. The interval includes zero. Late also lowers stitch F1 by .00593. As the solver leaves the stitches unchanged, changes in geometric correspondence must be considered when interpreting this metric.

No arm verified a whole program on the 42 unfamiliar panel multigraphs. On the 111 unfamiliar contours, Late, Typed and Structure each verified one whole program. There were no generation rejections or solver exceptions. These are development comparisons, separate from the reserved evaluation.

## Replay

Use the private server paths and the six-element argument array in the [server setup](heldout-choice-replay.md#commands-on-the-research-server). This study reuses the [S42 development group assignments](visual-seam-vote-results.md). For fresh runs use a new study directory with the same upstream archives. Call each stage with `--first` and then without a flag. Replay uses `--published` to compare the archived predictions and reports. To keep the optimization library within a single core, bind the process to one allowed CPU. The expensive steps use the sealed image features and private program files. Only aggregate results are versioned.

```bash
s=experiments/structure
ft="${args[0]}"
for step in port_panels draw_port_panels late_port_reader
do
  "${cpu[@]}" "$s/$step.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
done
for step in grade_port_layouts port_capacity grade_late_port_reader selected_structures
do
  "${cpu[@]}" "$s/$step.py" "$ft" "$star" "$paired" "$refs" --published
done
"${cpu[@]}" "$s/draw_late_port_reader.py" "$ft" "$star" "$paired" --published
```

The execution stages use `grade_port_panels.py` followed by `grade_late_execution.py` with the four arguments in the second loop. Run each on its pilot before the full scores. Only use `--published` once the corresponding aggregate tables are available.
