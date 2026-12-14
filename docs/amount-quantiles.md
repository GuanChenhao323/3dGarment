# Can coordinated changes to gather amounts recover a complete drawing?

[Four latent programs](garment-modes.md) changed the donor choice and the amount together. Here the model keeps every donor decision. We change only which predicted amounts occur together. A gain with identical per-seam choices would support modeling dependence across stitches.

## Matched generation

The [registration](../reports/daily/2026-12-14.md) covers the same 388 development images (113–500) as the [role study](role-amount.md). The image model supplies the panel plan, pairing, edge vectors, free closure and donor predictions. We retain the original 17 failed plans. We use no target geometry or declarations in [generation](../scripts/draw_amount_quantiles.py).

Each predicted donor has a conditional distribution over 129 uniformly spaced values of the removed fraction u = 1 − 1/r. We take the first bin reaching each of five cumulative probabilities. The median program replays the original prediction. The other four probabilities are .1, .3, .7 and .9.

* **Aligned** uses the same quantile at every donor on a garment.
* **Shuffled** independently permutes the four extra choices at each stitch. Sorting SHA-256 digests of the seed 1212, development rank, stitch index and choice index defines one reproducible permutation. The median remains a complete program in both lists.
* **Blind choice** minimizes the sum of |D₀/r − R₀| over predicted gathers on the free closure, before any instruction-dependent solve. Ties prefer the original, then list order. We report every fixed slot as well.

Reordering preserves every one-dimensional sample, including duplicates. [Ensemble copula coupling](https://arxiv.org/abs/1302.7149) uses rank reordering to restore dependence in multivariate forecasts. We compare a common rank and a shuffle here. Neither estimates a dependence model from a forecast ensemble.

We recompute closure and projection for each distinct program. The [earlier five-choice study](ratio-set-coverage.md) held closure fixed. Every final projection has a 10 mm per-vertex L1 budget from its own closure. Initial drawings can differ by more. The [grader](../scripts/grade_amount_quantiles.py) checks the permutation, the frozen roles, the selector, the budget, and correspondence before and after projection.

We keep all designs in the denominator. T2 can pass with partial matching. Strict also requires complete matching. Verification adds direction, cuts and stable rematching. The aligned blind selector has to beat both the original median and the shuffled selector on overall verification and verification on the 238 nonmodal designs. It also has to improve on the median's projected hits at 648 fixed nonmodal gathers. Any reference-guided maximum is diagnostic. These repeated development comparisons do not touch the 2,000 reserved inputs.

## Blind results and five-choice limits

All three methods solve 371 designs without additional generation, rule or solver failures. The [full score table](../reports/amount_quantiles_scores.csv) also reports the eight nonmedian slot policies without retrospective selection.

| Policy | Changed programs | Complete | T2 | Strict | Verified | Exact verified | Panel IoU | Pair F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original median |0|120|126|77|75|50|.6648|.6713|
| Aligned blind |201|121|125|76|74|50|.6654|.6712|
| Shuffled blind |148|119|124|75|74|50|.6650|.6702|

Both blind selectors lose the same verified garment and gain none relative to the original (−0.26 percentage points, [paired 95% interval](../reports/amount_quantiles_paired.csv) −0.77 to 0). The 238 nonmodal designs contribute two verified garments for the median and one each for the selectors. All three methods verify just one of 76 unseen graphs. The original median stays in use. These paired comparisons resample designs 10,000 times with seed 1212. They do not represent training uncertainty.

[Following the same 648 addresses](../reports/amount_quantiles_trace.csv), median, aligned and shuffled have 86, 56 and 56 raw hits respectively. After closure, the counts are 87, 61 and 69. Projection gives 89, 61 and 70. Each stage uses its stated length definition. In particular, changes between the request and closure measures combine the donor scale, role test and the geometric effect of closure.

[Allowing a reference-guided choice](../reports/amount_quantiles_ceilings.csv) among five solved programs gives at most 77 verified garments with aligned ranks and 76 with shuffled ranks. The lists contain 1,310 and 1,311 distinct programs summed over valid designs. The projected length test on pinned nonmodal gathers gives [256 versus 185 hits](../reports/amount_quantiles_limits.csv) with one choice per design. Picking separately at each seam gives 279 for both. Those local outcomes can be geometrically incompatible.

On the 36 invariant designs, aligned ranks offer three designs meeting all nonmodal lengths and [two meeting every directed requirement and cut check](../reports/amount_quantiles_invariant.csv). The shuffled lists offer zero for both tests. Only one of the two aligned candidates passes independent whole-design verification. We audited all three cases against the sealed per-design traces.

| Development rank | Aligned candidate | What passes | Why the blind result falls short |
|---|---|---|---|
| 272 | .3 | All four nonmodal lengths and the full structural check | The selector finds it. Initial geometric correspondence contains only seven matches. T2 fails and final stitch F1 is .367. |
| 274 | .7 | All eight nonmodal lengths, full verification and F1 of 1 | The selector chooses .1, which misses all eight. The .7 drawing has 24 initial matches and panel IoU .831. |
| 313 | .3 | All ten nonmodal lengths | Five other directed errors remain, cutting fails and matching is incomplete. The selector chooses .1. |

The three cases separate correspondence failure, a missed candidate and remaining constraints. Joint rank selection alone can add at most two verified designs to the original on these inputs. This result gives little reason to tune the selector further.

## Which requirement does the geometry satisfy?

We pin the original initial matches, including partial matches. There are 648 nonmodal gathers on 154 designs. A second check uses the 257 nonmodal gathers on the 36 [unambiguous signed plans](contour-audit.md). Here the declarations agree across all structural correspondences. For a request to count we require it to fit the longest reference donor among all such correspondences. These sets overlap and use different addresses.

Let D and R be the actual projected lengths on the declaration's donor and receiver. On a correctly predicted donor, the signed error for reference ratio t and predicted ratio p satisfies

```text
D/t − R = D(1/t − 1/p) + (D/p − R).
```

The first term is the disagreement between amounts at the same donor length. The second measures how closely the geometry follows the prediction. For the original median we find the following [error counts](../reports/amount_quantiles_decomposition.csv), using a 3 mm threshold on absolute values.

| Address set | Correct direction | Predicted requirement met | Reference met on correct directions | Only amount term fails | Only solver term fails | Both fail |
|---|---:|---:|---:|---:|---:|---:|
| Original matches |480 / 648|479|86|393|0|1|
| Invariant plans |195 / 257|194|38|156|0|1|

On correct donors, no passing sum masks a failed term and no failed sum combines two passing terms for the median. Three more pinned seams and one more invariant seam pass the length test despite an incorrect role. This gives 89 and 39 length passes across all roles. The decomposition conditions on achieved geometry. Changing the instruction can itself move D and R. It does not establish a causal effect of substituting the instruction.

![Meeting the predicted requirement and the cost of coupling five choices](../paper/amount_quantiles.svg)

## Could the same number of amounts cover more targets?

We compare raw requests before any instruction-dependent closure. A hit requires the correct donor and Dᵣ |1/t − 1/p| ≤ 3 mm with reference length Dᵣ. This length is used only for evaluation. For prediction, the [window algorithm](../scripts/cover_amount_windows.py) uses the generated free length D₀ and the conditional distribution of removed fraction. With bin spacing Δ, a center covers all bins within h = floor(3/(D₀ Δ)) positions. We maximize the probability mass in the union of at most B windows.

Each interval has width w = 2h + 1. With Bw below the number of bins, an optimum can use disjoint, full-width intervals. To see this, expand a clipped interval inward and slide overlapping intervals apart into unused space, moving a contiguous block as necessary. This preserves coverage of the union. Equivalently, order the intervals, slide each right until it clears the previous end, then pack any overrun against the right boundary from right to left. All masses are nonnegative. For b windows within the first j bins, either skip bin j or cover the last w bins and add their mass to the optimum at (b−1, j−w). If Bw covers the grid we directly tile it, overlapping the final window when necessary. [Tests](../tests/test_amount_windows.py) compare the dynamic program with exhaustive choices on small grids. Optimality concerns the model's discrete law at D₀. The reference distribution and the actual length after closure can differ.

| Request menu | Pinned hits / 648 | All nonmodal requests / 154 | Invariant hits / 257 | All nonmodal requests / 36 |
|---|---:|---:|---:|---:|
| Original median |86|5|40|0|
| One window |73|7|21|0|
| Five quantiles |261|20|105|1|
| Up to five windows |282|34|106|2|
| Entire 129-bin grid |480|101|195|22|

The [local request maxima](../reports/amount_quantiles_coverage.csv) allow each stitch to choose independently with knowledge of the target. Every correctly directed address admits at least one grid value. Five windows gain 78 hits and lose 57 against quantiles on pinned addresses. The corresponding changes on the invariant subset are 25 and 24. One window performs worse than the median on both sets, failing the predeclared condition for a single-output trial.

### Requiring one list position per design

We [sort the window centers](../scripts/couple_amount_windows.py) by ratio. If there are m ≤ 5 centers, slot k uses zero-based center floor((k + .5)m/5) for k = 0,…,4. We also apply the same shuffle as for quantiles, leaving slot two fixed. Below, each paired entry gives the number of requests covered by the best single position per garment and the number of designs covering all nonmodal requests. The two counts use [reference-guided selection](../reports/amount_quantiles_coupling.csv). These tests cover only nonmodal requests.

| Address set | Aligned quantiles | Shuffled quantiles | Sorted windows | Shuffled windows |
|---|---:|---:|---:|---:|
| Original matches (648 on 154) |235 / 19|173 / 17|221 / 17|171 / 16|
| Complete original matches (175 on 39) |68 / 3|54 / 3|57 / 0|42 / 0|
| Invariant plans (257 on 36) |93 / 1|69 / 0|79 / 0|61 / 0|

Coordinating quantile ranks improves the total number of raw hits available over a shuffled list with identical marginals. Even so, just one invariant design admits a position satisfying all its nonmodal requests. The local advantage of five windows reverses under the single-position requirement. Neither the complete nor the invariant group gains a design from ordered windows, so we stop before an extra window projection run.

## Reproduction

Use the [original drawings and independent grading](role-amount.md#replay), the [structural bounds](contour-audit.md#replay) and their environment. Set A to a new private study directory under the home directory. The helper below runs eight inputs before the remaining 380. The window diagnostics use the sealed draws and run independently of full rematching.

```bash
set -euo pipefail
PY=${PY:-python}
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH"
qrun() {
    "$PY" -B "$@" --first
    "$PY" -B "$@"
}
qrun scripts/draw_amount_quantiles.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$F/full" "$Z/draw" "$A/draw" --workers 3
qrun scripts/grade_amount_quantiles.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$A/draw" "$V/bounds" "$A/grade" --workers 3
qrun scripts/cover_amount_windows.py "${args[@]}" "$F/full" "$Z/draw" "$A/draw" "$A/windows"
audit=("$PAIR" "$REF" "$Z/draw" "$Z/graded" "$A/draw" "$V/bounds" "$A/windows")
qrun scripts/audit_amount_windows.py "${audit[@]}" "$A/audit"
qrun scripts/couple_amount_windows.py "${audit[@]}" "$A/couple"
for f in scores paired trace limits ceilings invariant; do cmp "$A/grade/all/$f.csv" "reports/amount_quantiles_$f.csv"; done
for f in coverage decomposition; do cmp "$A/audit/all/$f.csv" "reports/amount_quantiles_$f.csv"; done
cmp "$A/couple/all/coupling.csv" reports/amount_quantiles_coupling.csv
"$PY" -B scripts/plot_amount_quantiles.py
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{amount_quantiles,amount_windows,amount_quantile_tables}.py
```

To inspect the three aligned candidates from the private archive, run the following after grading.

```bash
"$PY" -B - "$A/grade" "$A/draw" <<'PY'
import sys
from pathlib import Path
from predict_stitch_program import read
from draw_port_stream import checked
from draw_amount_quantiles import LISTS
a,d=map(Path,sys.argv[1:])
s,t=[read(p/'all/done.json')['files'] for p in (a,d)]
for i in range(113,501):
 r=checked(a,s,i)
 if not r["unique"]:continue
 u=checked(d,t,i)
 if not any(r["fixed"][k]["clean"] or r["scores"][k]["verified"] or all(r["fixed"][k]["gather"]) for k in LISTS["aligned"]):continue
 print("rank",i,"pick",u["picks"]["aligned"])
 for k in LISTS["aligned"]:
  v=r["scores"][k];f=r["fixed"][k]
  print(k, f['clean'],f['bad'],sum(f["gather"]),len(f["gather"]),{z:v[z] for z in ['complete','matched','over','t1_fail','t2','strict','verified','iou_ppm','f1_ppm']})
PY
```

Only aggregate tables and the resulting figure are public. Archive manifests retain SHA-256 digests and per-input evidence on the server. In the decomposition table, each named slot partitions outcomes by error category. The row labeled `any` takes separate unions over slots for each column, so its category counts can overlap. The quantile slot suffixes denote tenths. Shuffled slot labels identify positions after permutation.
