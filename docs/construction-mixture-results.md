# A shared construction decision before the pattern is drawn

[Training and evaluation protocol](construction-mixture.md) · [Train](../experiments/structure/train_construction_mixture.py) · [Likelihood](../experiments/structure/construction_mixture.py) · [Decode](../experiments/structure/predict_construction_mixture.py) · [Grade](../experiments/structure/grade_construction_mixture.py)

## S419. Joint variation in panel count, partners and operations

A missing panel can require changes to the seams among surviving pieces. The [count intervention](panel-edits-results.md) measured how seldom addition or a different cut was sufficient on unfamiliar graphs. In this experiment the image model can make all three choices together. We use the shared variable earlier than in the [command mixture](shared-command-state-results.md), which held the sewing plan fixed.

For image $x$, slot $j$ and option $v$ let $z_{jv}(x)$ be the spatial planner's logit and $d_{jv}$ a learned scalar. A sign $s$ with uniform prior on $\{-1,1\}$ changes all logits at once. For a fixed sign let

$$p_{js}(v\mid x)=\mathrm{softmax}_v(z_{jv}(x)+s d_{jv}).$$

For a link, an option includes its stitch addresses and an ordered vector of operation types and directions. For a panel it specifies the occupied boundary positions. Absence competes with all other choices. There are [75 panel slots and 202 pair slots](height-routing-results.md) with 3,050 structural alternatives in total, refined into 4,350 options. The same structural alternative can have several observed operation vectors. Each numerical argument comes from the corresponding training median.

* **Shared** maximizes the log of $\frac12\sum_s\prod_j p_{js}(v_j\mid x)$.
* **Independent** maximizes the log of $\prod_j\frac12\sum_s p_{js}(v_j\mid x)$.
* **Structure** uses Shared's likelihood after summing over each correct structural alternative's operation vectors. It sees the refinement vocabulary but no per-example choice of operation. Inference uses the most frequent training vector at the generated addresses.
* **Pooled** reuses Shared's weights and averages the signs independently in each slot at inference.

Each fitted network has 2,039,514 parameters. All three fits used the same initial weights, 10,000 training images, image windows, minibatch order and 18 epochs. We kept the last weights. All networks may create a combination absent from training, subject to the learned inventory of local options.

Shared and Structure each solve two legal assignments, one per sign. Within a sign the solver sums out operation vectors, enforces one choice per slot and requires every occupied position to appear in exactly one stitch. The final comparison uses the sum of **normalized log probabilities** of all chosen structural options, including absence. A lower regret relative to one sign's unconstrained optimum does not imply a higher probability across signs. The selected pair of sign and layout maximizes their joint probability on the feasible set. Summing out the sign before maximizing over whole layouts would be a different decision. Independent and Pooled each require one solve. Prediction costs therefore differ. Shared, Independent and Pooled attach a conditional mode at each selected address. The reference can only enter after the plan archive closes.

For the first eight images we checked each objective against the unpruned integer solver and repeated generation. Above a provisional cost bound we can discard individual options because each contributes nonnegative regret. Search expands the bound until the solution certifies global optimality or a solver failure is recorded. The same eight images are included in all 500 development attempts. For every arm, we count a program only if a common signed rotation and panel assignment aligns all its stitches, operation types, donor directions and numerical arguments under the existing tolerance. Free-edge positions enter the stricter exact test.

### What changed on the same 500 images?

[All counts](../reports/construction_mixture.csv) · [Paired differences](../reports/construction_mixture_pairs.csv) · [First missed requirements](../reports/construction_mixture_transitions.csv) · [Sign comparisons](../reports/construction_mixture_choices.csv) · [Decision](../reports/construction_mixture_gate.csv)

Every arm returned a plan for each input. The table counts attempts. Graph compares the panel multigraph allowing relabeling. Signed adds cyclic sewing order and flip. Kind and donor success require all operations to agree under one allowed correspondence. Full adds numerical recovery. Exact full also requires the correct positions of free edges. Lookup uses the same predicted structural choices but substitutes training modes for commands.

| Planner | Graph | Signed | Kind | Donor | Full | Exact full | Lookup full |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint, earlier planner |347|336|222|209|117|79|112|
| Independent |335|326|213|201|120|81|110|
| Pooled |334|323|225|210|121|81|111|
| Shared |336|327|226|210|120|83|111|
| Structure |339|331|179|166|109|80|109|

**The primary comparison was tied.** Shared gained five complete numerical programs and lost five against Independent. The difference was 0.00 points with a 95% interval from −1.24 to +1.25 percentage points. Resampling used 325 contour groups and 10,000 draws with seed 1212. This interval is conditional on the fitted models. Shared gained 28 and lost 15 on operation types. Adding the donor requirement reduced the net gain to nine. Adding amounts erased it. Comparisons at successive endpoints do not necessarily involve the same switched designs.

Using the same weights, Shared gained one full program and lost two against Pooled. Comparing Shared with Structure yielded 15 gains and four losses (+2.20 points, +0.43 to +4.06). Switching from training modes to predicted commands on Shared's own layouts accounts for nine of the eleven net recoveries (nine gains and zero losses). The other two arise between the models' training modes on their different layouts (six gains and four losses). Independent also gained ten net over the corresponding lookup. The improvement over Structure does not isolate the benefit of a global sign.

### Does the alternative sign propose missing graphs?

A change of sign changed the named panel set on 118 images and panel count on 78. On 110 images it changed the number of connections for at least one named pair of surviving panels, counting self seams. Both the panel count and those multiplicities changed on 53 images, including ten on the 42. Thus the sign can implement coordinated changes.

The last two columns let a reference choose the better sign separately for each endpoint. No predictor receives this information.

| Images | Chose plus | Selected graph | Selected full | Either graph | Either full |
|---|---:|---:|---:|---:|---:|
| All 500 |192|336|120|358|131|
| New contours 111 |49|34|3|40|5|
| New graphs 42 |19|5|0|7|0|

On the 42, even choosing the sign with the reference could recover only seven graphs. Independent and Joint each recovered eight with a single prediction. Shared also recovered only three exact discrete contours here. No candidate fully recovered a numerical program on these 42. These subsets measure unfamiliar combinations from the same development source, with no claim of coverage beyond a component library.

Neither preregistered route to coordinate generation passed. We retain Joint. The candidates can differ in construction, yet on the unfamiliar graphs their union still misses 35 targets. Further tuning a binary selector cannot repair that shortfall. These results precede geometric drawing and the solver. They give no new T2 or assembly scores.

## S420. Did training use both signs?

[Protocol](construction-responsibility.md) · [Posterior calculation](../experiments/structure/construction_responsibility.py) · [Shared](../reports/construction_responsibility_shared.csv) · [Structure](../reports/construction_responsibility_structure.csv)

We disabled dropout and measured each sign's posterior given the supervised choices in a training design. The log odds for plus are the sum of the log probability differences between plus and minus. For Shared we also removed the command evidence by summing over refinements on the same weights. Subtracting these structure-only log odds from the typed log odds isolates the contribution from commands conditional on addresses.

| Fit and evidence | Preferred plus | Mean posterior for plus | At most 5% | At least 95% |
|---|---:|---:|---:|---:|
| Initial, all variants |0|<0.000001|10000|0|
| Shared, structural choices |5035|0.5204|3433|3928|
| Shared, all choices |5050|0.5211|3454|3946|
| Structure, structural choices |4836|0.5014|3634|3715|

The equal prior did not prevent a strong initial preference for minus. The many absent options contribute to the likelihood. After training, both signs carried substantial posterior mass. In Shared, masks and seam addresses contributed mean log odds of 0.765 and 1.004 respectively. Commands contributed a further 0.015 on average. A signed mean allows cancellation across designs. These measurements rule out a one-sided final fit under the registered test. They do not tell us whether the model chooses the right sign at inference.

## Reproduction

Use the CPU environment and private paths in the [profile study](profile-balance-results.md#reproduction). Reuse the original Height receipts, visual features, regional vocabulary, training declarations and profile permutation audit. Neither the 8B networks nor any reserved image enters these experiments. An independent refit needs a fresh private study with the upstream archives in place. Repeating the training command in an existing directory checks saved fit metadata and reuses completed weights.

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
training=("$FT" "$DATA" "$SERIAL" "$PLAIN" "$PAIRED" "$ROOT" "$TOWER" "$CELLS")
inference=("$FT" "$DATA" "$SERIAL" "$PLAIN" "$ROOT" "$TOWER" "$CELLS")
run() { local m=$1; shift; python -B -m "experiments.structure.$m" "$@"; }
receipt() { sha256sum "$ROOT/$1/all/done.json" | cut -d' ' -f1; }
for f in "--first" ""; do run train_construction_mixture "${training[@]}" $f; done
for arm in shared structure; do
  for f in "--first" "" "--published"; do
    run construction_responsibility "${training[@]}" "$arm" $f
  done
done
for f in "" "--published" "--full" "--full --published"; do
  run predict_construction_mixture "${inference[@]}" "$(receipt construction_mixture_fit)" $f
done
for f in "" "--published" "--full" "--full --published"; do
  run grade_construction_mixture "$ROOT" "$PAIRED" "$REFS" \
    "$(receipt construction_mixture_plans)" "$(receipt profile_permutation)" $f
done
python -B -m pytest -q -p no:cacheprovider tests/test_construction_{mixture,choice,legal,grades,responsibility,mixture_tables,responsibility_tables}.py
```

Full SHA-256 receipts for the private runs follow. The last two entries refer to the corresponding arm's receipt in construction_responsibility/all.

```text
construction_mixture_fit              b35d9ff97be11e48179d40f49ec2ffeb8c522c6997a9f0a36eccacf66cc4f814
construction_mixture_plans            a7e703463b3f54081e6eff3c6c3baab2ef6d279cbab2bcc80db0073a27331dd8
construction_mixture_grade            9998cb35d8cc852792e49aa04efde1ff4138f3a59b12b4835f6d3a6778788f79
construction_responsibility_shared     03b3754134b1a943eed5eb82025a798448db095780dcf32872e82743a515463f
construction_responsibility_structure  a6acc633cf391090b5df3b25410170032ed98c47fa89ba4ce7c94fb1fd9bb6fd
```
