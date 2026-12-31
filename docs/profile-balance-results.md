# Which counts fail before the stitch partners are chosen?

[Permutation test](profile-permutation.md) · [Profile totals](../reports/profile_permutation.csv) · [Failure partition](../reports/profile_permutation_steps.csv) · [Code](../experiments/structure/audit_profile_permutation.py)

## S414. A wrong name or a different pattern?

In the [position transfer experiment](rank-transfer-results.md), Joint failed to reproduce either the active panel names or the number of sewn edges on each of them in 35 of 42 designs with previously unseen panel multigraphs. A model can misname a panel and still recover the same sewing graph. We therefore compared the sorted list of sewn degrees, counting a self seam twice. A match between the lists is necessary and sufficient to align the degrees under some permutation. It does not ensure that the permutation will align stitch partners.

We first ignored panels without stitches to test this explanation for the 35. Of 23 active name-set errors, 18 had the wrong number of active panels, four more missed the stitch total and one admitted a permutation matching the degrees. This last design also passed the anonymous graph, signed order and exact contour checks. All 12 failures with the right active names still had a degree mismatch after permutation. Eleven missed the stitch total. **Only one of 35 failures could be explained by renaming.**

The next table restores all isolated panels and applies a different, cumulative test to every attempt. Profile requires identical sorted degrees including zero. Graph compares a multigraph, including parallel edges and self seams. Signed adds cyclic order and flip. Exact also includes all free edge positions.

| Source | Images | Right panel count | Both totals | Profile | Graph | Signed | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint |500|419|355|347|347|336|211|
| Joint, unfamiliar contours |111|68|44|41|41|35|13|
| Joint, unfamiliar graphs |42|24|9|8|8|7|4|
| Occupancy, unfamiliar graphs |42|23|11|9|9|8|5|
| Kind, unfamiliar graphs |42|25|11|10|10|7|3|
| Directed, unfamiliar graphs |42|21|8|7|7|5|3|

For Joint, 145 of the 153 graph misses on the full population already differed in one or both totals. Of the remaining eight profile errors, the predicted profile occurred more often in training in five cases and less often in three. The equality of profile and graph counts in this table is empirical. The Permuted model below has a correct profile with an incorrect graph.

Only six targets on the 42 had a degree profile present among the 10,000 training designs. Joint predicted a training profile on 24 and thus used a familiar profile for 18 of the 36 novel-profile targets. This is descriptive. It does not establish that the observed training frequencies caused the errors.

## S415. Change exposure to rare combinations without changing the mass of either total

[Protocol](profile-balance.md) · [Loss](../experiments/structure/profile_balance.py) · [Training distribution](../reports/profile_weight_exposure.csv) · [Effective sample size](../reports/profile_weight_summary.csv) · [Predictions](../reports/profile_balance.csv) · [Contrasts](../reports/profile_balance_pairs.csv) · [Transitions](../reports/profile_balance_transitions.csv) · [Decision](../reports/profile_balance_gate.csv)

Within each pair of totals, Rare gave a training image with degree profile $d$ weight proportional to $1/\sqrt{f(d)}$, where $f$ is its training frequency. We kept mean weight one in every stratum. Permuted randomly reassigned the same weights within each stratum. Both multiplied the entire per-design objective, including the typed options. Joint used unit weights. The 545 strata contained 1,703 profiles. The weights on 3,544 of 10,000 designs differed between Rare and Permuted. Each weighting had effective sample size 7,633 by the squared sum divided by the sum of squares. For the 971 singleton designs the total weight was 1,523.81 under Rare and 986.06 under Permuted.

We verified the 301,662 training stitches by checking the degree profile of every encoded training example against the original declarations. The three planners had the same 2,035,164 parameters, initialization, input features, spatial windows, optimizer and 18 training orders. They received no target counts at inference. We replayed the original Height plans and independently checked Joint. Each network returned one plan on every image.

| Model | Both totals | Profile | Graph | Signed | Exact | Numerical, named | Numerical, signed | Signed with training lookup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint |355|347|347|336|211|77|117|112|
| Permuted |346|339|338|330|206|81|120|111|
| Rare |339|334|334|321|202|78|115|108|
| Joint, new graphs |9|8|8|7|4|0|0|0|
| Permuted, new graphs |8|8|8|8|3|0|0|0|
| Rare, new graphs |6|6|6|5|4|0|0|0|

On the primary endpoint, Rare gained two profiles over Permuted and lost four among the 42 (−4.76 percentage points, paired 95% interval −16.67 to +7.14). All six switches crossed the boundary between getting both totals right and getting a total wrong. None arose from better allocation of the same totals. Among all 500, Rare gained 22 and lost 27 (−1.00 points, −3.72 to +1.64). Compared with Joint, Rare lost 13 profiles net. The intervals resample contour groups 10,000 times, seed 1212, conditional on the fitted weights.

Numerical recovery requires the types, donors and amounts as well as correspondence. Named fixes the training addresses. Signed allows consistent panel renaming and cyclic rotation while checking sewing order and flip. On Rare plans the typed reader gained seven numerical programs over its modal reader and lost none. Permuted still recovered five more signed numerical programs than Rare. The difference from lookup cannot be attributed to the reweighting.

Rare did not meet the drawing criteria. We retained Joint. Increasing the training weight of rare profiles at fixed totals left all three models without a full numerical program on any new graph. These are discrete slot-planner results. They do not measure coordinates or geometric verification in the two free-form 8B arms.

## Reproduction

Use the [endpoint archives](endpoint-supervision-results.md#reproduction), original features and the same one-thread CPU environment. The first study requires S408 and S410, the second also requires S409. The named and anonymous tests retain all 500 validation ranks, including the first eight. Use the committed tables when checking the full archives.

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
receipt() { sha256sum "$ROOT/$1/all/done.json" | cut -d' ' -f1; }
stage() {
  for f in "" "--published" "--full" "--full --published"; do
    python -B -m "experiments.structure.$1" "${@:2}" $f
  done
}
inputs=("$FT" "$DATA" "$SERIAL" "$PLAIN")
images=("$ROOT" "$TOWER" "$CELLS")
grade=("$ROOT" "$PAIRED" "$REFS")
python -B -m pytest -q -p no:cacheprovider tests/test_panel_profiles.py tests/test_profile_balance.py
python -B -m experiments.structure.audit_profile_permutation "${grade[@]}" --pilot
stage audit_profile_permutation "${grade[@]}"
for f in "--first" ""; do
  python -B -m experiments.structure.train_profile_balance "${inputs[@]}" "$PAIRED" "${images[@]}" $f
done
stage predict_profile_balance "${inputs[@]}" "${images[@]}" "$(receipt profile_balance_fit)"
stage grade_profile_balance "${grade[@]}" "$(receipt profile_balance_plans)" "$(receipt profile_permutation)"
```

Training reuses verified completed weights. For an independent fit start from the same private dependencies without the new fit and downstream archives. Full private receipt hashes are shown below.

```text
profile_permutation    794d341ae514831606681010b235b5d0f9f5a8f42bf6ea1aaa775dae5757eae1
profile_balance_fit    47877f505012048808c305d4e2e5a031fd9dea32e3ad18fdd4387188c0f9b1f1
profile_balance_plans  f3cd45b8f50ae9d5d8ac1871d1445021fa796feb83a86259826ec8183d8dec3b
profile_balance_grade  4b42baf5d5c9cd047fdea68cde714e2931001b15618093cd2621a126b61cd929
```
