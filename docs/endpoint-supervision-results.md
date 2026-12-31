# Learning stitch operations at both endpoints

[Protocol](endpoint-supervision.md) · [Objective](../experiments/structure/endpoint_supervision.py) · [Training](../experiments/structure/train_endpoint_supervision.py) · [Blind generation](../experiments/structure/predict_endpoint_supervision.py) · [Named checks](../experiments/structure/grade_endpoint_supervision.py) · [Anonymous checks](../experiments/structure/grade_endpoint_anonymous.py)

## Where the training signal enters

Imagine that a sleeve edge could connect to one of two cuff edges. Both alternatives could ask the sleeve to supply the extra length. The original classifier treats them as different options. We also score the probability mass they contribute to the same sleeve address. If one alternative reverses the donor, the two choices still agree on the presence of a stitch and its type but differ on the action at the sleeve.

Let $p_{bo}$ denote the probability of option $o$ within the decision for a panel pair $b$. Let $A_{bo}$ list its endpoint addresses paired with their local states. The additional loss is

$$
L=\frac{1}{2}\sum_{i,s}\left(\sum_{b,o}p_{bo}\,\mathbf{1}\{(i,s)\in A_{bo}\}-y_{is}\right)^2 .
$$

Each address $i$ is a predicted panel slot and an edge index. A self stitch contributes two distinct addresses on one panel. The sum of local probabilities is an expected count, which can exceed one before exact-cover decoding. Occupancy has one state for every sewn edge. Kind separates equal, ease and gather. Directed distinguishes the two sides of ease and gather, pooling the two gather ranges for this loss only. All fits keep the [Joint](boundary-energy-results.md) objective, including the same typed instruction supervision. Thus this contrast tests additional supervision at individual endpoints. It does not remove program labels from the controls.

We checked all 603,324 endpoints of 301,662 training stitches against independent expansion of each stored declaration. The three losses used 452, 988 and 1,356 observed address-state combinations. Each planner had 2,035,164 parameters. All networks had the same initialization, image windows, architecture, training inputs, optimizer and 18 minibatch orders. Autograd derivatives were checked against explicit enumeration on a small example. The model saw no target layout, panel coordinates, sewing partners or labels at inference. The slot vocabulary and local connection alternatives came from training. The discrete model produces graph and command proposals, without drawing continuous curves in this experiment.

## Two ways to identify a stitch

The first comparison fixes names and edge indices and checks each unordered stitch address, followed by the type, physical donor and number. It does not test flip. For each design we record the first failed requirement. For example, a donor failure in this breakdown means **all** partners and types were correct and at least one donor was wrong. We used the [existing numerical tolerance](../scripts/score_rule_recovery.py). For predicted value $p$, target value $r$ and target receiver length $l$ in mm, the score requires $l|p-r|/r \leq 3$ for a gather and $l|p-r|/(1+r) \leq 3$ for an ease bound. The modal control attaches the most frequent training command vector to the same structural option. It does not change the proposed partners.

The [secondary comparison](endpoint-anonymous.md) ignores names, allows cyclic rotations and requires sewing order and flip. A pass needs a single consistent alignment across the entire design, once retaining the free edge positions and once comparing sewn positions only. A named pass need not imply an anonymous pass, and the reverse can also fail. Neither test measures a correspondence recovered from the final geometry. Intervals below resample whole contour groups 10,000 times with seed 1212, conditional on these trained weights.

## S408. What changed with fixed addresses?

[Named totals](../reports/endpoint_supervision.csv) · [Paired differences](../reports/endpoint_supervision_pairs.csv) · [First failures](../reports/endpoint_supervision_steps.csv) · [Decision](../reports/endpoint_supervision_gate.csv)

All four planners returned a proposal for all 500 inputs. Each column counts designs. The first four checks are cumulative, with "roles" requiring all addresses, types and physical donors. The last two apply the training-mode reader to the same predicted addresses.

| Model | Addresses | Types | Roles | With amounts | Mode roles | Mode with amounts |
|---|---:|---:|---:|---:|---:|---:|
| Joint |158|122|121|77|99|74|
| Occupancy |165|135|132|82|104|77|
| Kind |161|129|127|84|105|77|
| Directed |159|130|127|82|103|78|

Directed gained nine role passes over Kind and lost nine (0.00 percentage points, paired 95% interval −1.59 to +1.53). Against Occupancy it gained 13 and lost 18 (−1.00, −2.90 to +0.84). Against Joint it gained 24 and lost 18 (+1.20, −1.17 to +3.54). Looking only at the last comparison would miss the results of the two simpler controls. Kind gained nine numerical programs over Joint and lost two (+1.40, +0.19 to +2.78). This secondary result is one of many development comparisons without multiplicity adjustment.

**Why did direction supervision have so little leverage?** Kind missed 339 designs at the address step, 32 more at type, two at donor and 43 at amount. The two isolated donor failures stayed wrong under Directed, one still at donor and the other now at type. Seven of the nine gains over Kind in role recovery came from designs where Kind had missed an address. Two came from type failures. Of the nine losses, six now missed an address and three missed a type. This breakdown is a comparison of two independent predictions. It does not count all possible errors downstream of a failed address.

Among 14,266 target stitches, Directed matched 10,325 pairs and got the type and donor right on 9,702. Kind reached 10,348 and 9,736 respectively. Compared with its own modal reader, Directed improved from 9,367 to 9,702 correct roles and from 103 to 127 whole designs. Requiring the numbers reduced this 24-design advantage to four. Even the control with no endpoint loss kept the original typed classification objective.

| Model | Signed /500 | Exact /500 | Signed /111 | Exact /111 | Graph /42 | Signed /42 | Exact /42 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint |336|211|35|13|8|7|4|
| Occupancy |335|208|33|9|9|8|5|
| Kind |332|211|33|8|10|7|3|
| Directed |327|207|32|8|7|5|3|

Signed tests cyclic sewing order and orientation. Exact also retains the free edge positions. The 111 designs have unfamiliar signed contours. The nested 42 have unfamiliar panel multigraphs. All four models recovered six named role programs and four numerical programs on the 111. None recovered all roles on any of the 42 at fixed addresses.

Directed missed the three-design margin over each simpler objective. It also lost nine signed orders net relative to Joint, beyond the allowed loss of five. No model reached ten graphs, eight signed orders and six exact contours together on the 42. We retained the prior generator and stopped before continuous drawing or solver execution for these fits.

## S409. Allowing panel renaming

[Anonymous totals](../reports/endpoint_anonymous.csv) · [Paired differences](../reports/endpoint_anonymous_pairs.csv) · [Structure overlap](../reports/endpoint_anonymous_overlap.csv)

| Model | Roles, all edges | With amounts | Roles, sewn only | With amounts | Mode roles, sewn only | Mode with amounts |
|---|---:|---:|---:|---:|---:|---:|
| Joint |137|79|209|117|169|112|
| Occupancy |144|80|219|118|163|111|
| Kind |146|83|216|117|167|109|
| Directed |139|80|211|117|170|111|

![Paired changes in role and numerical program recovery](../paper/endpoint_supervision.svg)

Directed trailed Kind in role recovery under both anonymous criteria. With all edge positions retained it gained seven and lost 14 (−1.40 points, −3.17 to +0.22). Using sewn positions alone it gained seven and lost 12 (−1.00, −2.64 to +0.61). In the latter comparison, 317 images had compatible signed orders from both planners. Within those 317 Directed gained four and lost nine. Where only one plan had a compatible order, three gains and three losses canceled. The five-design deficit therefore arises inside the set with two compatible orders. Different plans can still use different partners at fixed addresses.

On Directed's own plans, the emitted operations recovered 211 sewn-only role programs versus 170 with modal commands. Once amounts were included the difference narrowed to 117 versus 111, with six gains and no losses (+1.20 points, +0.22 to +2.31). All four planners already learned from typed training labels. This contrast changes the command reader and cannot establish a benefit from the Directed loss.

Only 124 of the 127 Directed passes by fixed address also passed the sewn-only role check. Another 87 passed only with anonymous sewn order. Retaining all free positions gave 120 joint passes across the two definitions, seven fixed-only and 19 anonymous-only. These discrepancies make it unsafe to infer geometric recovery from a named or anonymous pass.

For the 111 unfamiliar contours, the numbers of complete sewn-only programs including amounts were 4, 4, 3 and 3 in table order. Retaining all edge positions left two per planner. On the 42 unfamiliar graphs, Kind recovered all roles once under each anonymous check. No emitted or modal program from any of the four planners recovered the full numerical program there. No geometric verification, stitch F1 or physical conclusion follows from these checks. The reserved 2,000-image comparison remains separate.

## Reproduction

Use the [original image features and private paths](image-rival-margin-results.md#reproduction) with the pinned Height and Joint training and validation archives. The unchanged decoder also reproduces each archived Height plan. Set PYTHONPATH to the repository root and scripts, use one CPU thread and disable bytecode caching.

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
shared=("$FT" "$DATA" "$SERIAL" "$PLAIN")
image=("$ROOT" "$TOWER" "$CELLS")
receipt() { sha256sum "$ROOT/$1/all/done.json" | cut -d" " -f1; }
python -B -m pytest -p no:cacheprovider -q tests/test_endpoint_supervision.py tests/test_ordered_instructions.py
for phase in "--first" ""; do
  python -B -m experiments.structure.train_endpoint_supervision "${shared[@]}" "$PAIRED" "${image[@]}" $phase
done
trained=$(receipt endpoint_supervision_fit)
for phase in "" "--published" "--full"; do
  python -B -m experiments.structure.predict_endpoint_supervision "${shared[@]}" "${image[@]}" "$trained" $phase
done
plans=$(receipt endpoint_supervision_plans)
for phase in "" "--published" "--full"; do
  python -B -m experiments.structure.grade_endpoint_supervision "$ROOT" "$PAIRED" "$REFS" "$plans" $phase
done
grades=$(receipt endpoint_supervision_grade)
for phase in "" "--published" "--full"; do
  python -B -m experiments.structure.grade_endpoint_anonymous "$ROOT" "$PAIRED" "$REFS" "$plans" "$grades" $phase
done
```

Run each prediction or scoring command with `--full --published` to recompute its archive from the saved inputs. Training resumes verified completed fits. Use a fresh private study directory with the same input archives for independent retraining.

The figure and aggregate consistency tests can run without the image and label archives.

```bash
python -B paper/plot_endpoint_supervision.py
python -B -m pytest -p no:cacheprovider -q tests/test_endpoint_supervision_tables.py tests/test_endpoint_anonymous_tables.py tests/test_endpoint_supervision_plot.py
```

### Private archive receipts

SHA-256 of each full `done.json` in stage order, starting with training. The first eight development ranks are included in the 500. The private archive uses the original validation indices and records the source digest for each design. The public files contain only aggregate counts.

```text
endpoint_supervision_fit    99e70af99fc60c544cf237054fd09d80cd759de49fa344967804c5eadc442fdd
endpoint_supervision_plans  8dd008b98189226eb23f6d5e3d085c9c620d22b4f88871712e2b5455cc29b27c
endpoint_supervision_grade  9d68223e7c7c346ef587aa829c3937e12cb79c6847618d84050add04e739010e
endpoint_anonymous          affea35e1b4b2517372307e0f9c7a1cfdc556517d2663bd046af0f4a2139f031
```
