# S491–493. Continuous predictions on generated contacts

[Protocol](contact-mixture.md) · [Model](../experiments/structure/contact_mixture.py) · [Training](../experiments/structure/fit_contact_mixture.py) · [Prediction](../experiments/structure/contact_numbers.py) · [Grading](../experiments/structure/grade_contact_numbers.py)

## From a list of possible values to one prediction

Our [interpolation audit](program-interpolation-results.md) assumed access to the true discrete program and allowed the answer to choose two training examples. We now condition a continuous distribution on each generated contact. The ordered pair of edges identifies a stitch, as in the indexed records in [PatternGSL, Section 3](https://arxiv.org/pdf/2606.24564). The operation, supply side and gather subtype are predictions reused from the original model or lookup. The numerical readout has access to neither reference arcs nor generated coordinates. This isolates the evidence available before a solve. A feedback system such as [DressAgent](https://arxiv.org/abs/2610.15582) also compares the simulated garment with the target during refinement. The present intervention has no such feedback.

Sort the two endpoint descriptions by predicted supply side. Use the S480 graph features and an indicator for ease. An MLP produces 64 features per stitch. For each unordered pair of panels we average these features over its ease and variable gather commands. Each stitch reads its own state, the contact mean and an image embedding. The latter uses standardized cosine similarities of the existing visual descriptors to 256 seeded training images. No original variable amount enters the readout. Equality and fixed 1.10 gathers are copied. Names are used only to find contacts in the proposed graph. The upstream planner and Procedure may themselves depend on named slots.

Each of four components predicts a location and scale per numerical stitch. For each training value r and receiving length L we integrate the logistic density over r ± 3(r + b)/L, with b equal to one for ease and zero for gathering. Joint multiplies the interval probabilities over a contact before mixing. Separate mixes each stitch's probabilities before multiplying. The two share the architecture and the same training schedule. Blind uses Joint with the extra image vector zeroed. Shift uses the trained Joint model and rotates only the numerical image query by 250 places.

We used 74,851 numerical coordinates on 58,283 panel pairs in the 10,000 training designs. The graph branch uses widths 96 and 64, the image branch 64 and the combined hidden layer 96. The log receiver prediction has smooth L1 loss weighted by 0.1. AdamW ran 12 epochs with batches of 128 designs, learning rate 0.002 decaying to 0.0002 by cosine schedule and gradient norm capped at 5. Each arm started with seed 1491. Both 128-design pilots and both full fits produced identical weight hashes and training losses. At inference, each center vector is scored by the mixture mass in its approximate pass interval using the predicted receiver. Joint takes one component index per contact and Separate can take different indices at different stitches.

## Autonomous development results

[Plans](../reports/contact_numbers_plans.csv) · [8B drawings](../reports/contact_numbers_drawings.csv) · [Paired changes](../reports/contact_numbers_pairs.csv) · [Projection decisions](../reports/contact_numbers_gate.csv)

| Operand source and original numbers | Complete directions | Original | Joint | Separate | Blind | Shift |
|---|---:|---:|---:|---:|---:|---:|
| Height, Both Layout | 199 | 127 | 113 | 116 | 117 | 111 |
| Height, Pair Layout | 210 | 122 | 108 | 113 | 112 | 108 |
| Geometry 8B, Procedure | 97 | 70 | 67 | 69 | 69 | 65 |
| Program 8B, Emitted | 96 | 67 | 67 | 69 | 67 | 63 |

Every entry is out of 500. The first two rows check signed sewing order before drawing. The last two require the fixed S482 geometric assignment on independently generated panels. They retain 26 and 32 rejections and 10 and 11 cases with no match. None of the rows is a post-projection score. We reproduced every original decision and checked preservation of roles and correspondence.

On Both Layout, Joint gained one and lost 15 against the incumbent (−2.80 percentage points, 95% interval −4.42 to −1.25). Including free edges changed the count from 85 to 76. On Program, correctly recovered instructions increased from 6,557 to 6,584 out of 14,266 target stitches. Eight additional ease and 19 additional gather instructions accounted for the net gain. Complete programs gained three and lost three (0 points, −0.94 to +0.98). Joint beat the shifted numerical query by four whole programs, but fell two short of Separate. On Geometry it gained three and lost six against Procedure. The intervals use 325 contour groups on a reused development cohort.

None passed the projection criteria. The [next check](contact-centers.md) separates the two operation families and measures whether the four proposals contained correct numbers. These experiments do not address a new generator's geometry, downstream effects or the reserved paired test.

## Reproduction

Use the [S485 environment and feature variables](incident-shortlist-results.md#reproduction) and the [S482 validation paths](incident-free-results.md#reproduction). Keep weights and indexed data in the private root. The first launch of the prediction wrapper ended before predictions because the validation directories were unset. Use both paths below. Each stage includes its eight-case pilot or 128-design training pilot and both full and pilot replays.

```bash
FIT=d284428f750126c78e6551316e205429d28c2439ce4a9f7c834b6c81550b884c
DRAW=be3851a3b59b53415cf9f25b015b7c76c0afa1e09fe10d06205b900c11b13867
run_stage experiments.structure.fit_contact_mixture "$ROOT" "$PAIRED" "$FT" "$TOWER" "$CELLS"
run_stage experiments.structure.contact_numbers "$ROOT" "$PAIRED" "$FT" "$TOWER" "$CELLS" "$val" "$addr" "$FIT"
run_stage experiments.structure.grade_contact_numbers "$ROOT" "$PAIRED" "$REFS" "$val" "$addr" "$DRAW"
python -B -m pytest -q -p no:cacheprovider tests/test_contact_mixture.py tests/test_contact_numbers*.py
```

Protocol c12ca456, training 7eb5cb2c, prediction c4d69453, evaluation 654b9fc4, tables 00f7df65. Full grade `6c061506d8f92ba71b789b04324871588c7ec7d2b92744f5d4072d669ee621bd`.
