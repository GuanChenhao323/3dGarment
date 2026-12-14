# Predicting stitches with a visible panel plan

We ask whether an image decoder can use a predicted plan for the remaining panels when it decides which edges to pair. The [prior count experiment](panel-counts.md) applied a hard decoding mask to an existing generator. We train two new decoders with the plan in their input and compare them under the same mask. Only the two new arms match in architecture, optimizer, initialization and batch order. A historical comparison therefore measures the combined change in model and training.

## Information available to each model

We reuse projected image features and the archived image-only plan predictor. Each panel has a triple of opening, closing and unsewn edge counts. During training the plan comes from training actions. At evaluation it comes from the image. No reference panel names, counts, seam pairs, geometry or declarations are input to the blind methods. We use development ranks 113–500 and keep the 2,000 test designs untouched. The 76 unseen cases use the support flag in [the role study](role-amount.md). It tests absence of the full cyclic topology with stitch flip ignored, including all free edges. An unseen design can have a familiar panel graph. This flag cannot establish novelty outside a component library.

At each step a 96-unit LSTM receives the image embedding, previous action, prefix state and 13 count features. These describe the current and next triple, the sum over later panels, the number of later panels and the remaining triple on the current panel. Every count has a log(1+x) value and a zero indicator. Both decoders predict edge actions, including stitch pointers. The program arm additionally predicts one of equality, ease on either side or gathering on either side, and the corresponding log amount from paired hidden states. It adds 0.4 times classification cross entropy and smooth L1 regression (beta 0.05, masked at equality, averaged over all stitches) to the action loss. We use seed 1212, AdamW and a cosine schedule from 0.003 to 0.0003. After a 128-design pilot, each arm trained for 18 epochs on 10,000 images with 843,748 actions and 301,662 seams per epoch.

## Structure on the original greedy plan

| Decoder | Panel graph | Oriented sewing order | Collapsed free runs | Full cyclic topology |
| --- | ---: | ---: | ---: | ---: |
| Historical mask | 189 | 175 | 169 | 117 |
| Geometry | 212 | 203 | 202 | 125 |
| Program | 210 | 201 | 199 | 125 |

All counts use 388 designs. Panel graph includes loops and multiplicities on sewn panels. Including isolated panels gives identical totals here. Oriented order keeps seam partners, cyclic order and flip while dropping free edges. Collapsing replaces each consecutive run of free edges by one edge. Full topology also checks the number of edges in each run. None of these tests evaluates coordinates.

Geometry gained 25 panel graphs and lost two against the historical mask (+5.93 percentage points, paired bootstrap 95% interval +3.35 to +8.51). Program gained one and lost three against geometry (−0.52 points, −1.55 to +0.52). Both trained models recovered 125 full topologies, with four wins each on different images. We see no clear graph advantage from auxiliary supervision.

## What blocks the unseen cases?

On the 76 unseen designs the geometry decoder recovered 12 panel graphs with greedy plans. Five also occurred somewhere in the [earlier four searches](contour-domains.md), seven were new to this comparison and one prior hit was lost. The program decoder recovered 11. All 12 geometry hits preserved the collapsed cyclic structure. Nine had too few free edges, two too many and one matched exactly. For all 388 designs, 202 geometry predictions matched the collapsed structure. Of these, 126 matched the total number of edges and 125 matched the multiset of panel sizes. All 125 also matched full topology. This motivates checking shape and stitch correspondence before treating unequal subdivisions as a design failure.

Width-eight plan search uses the highest mean log probability including the stop token. One design yielded no completed plan and stays in the denominator. On unseen graphs, geometry and program each selected six hits, while each candidate pool contained 16. Only one full topology was present per pool. The beam need not contain the greedy path. Each “any” entry is a separate reference-assisted maximum over candidates. Extra and missing panels use separate minima, with zero on an empty pool and a separate validity count. Candidate coverage cannot be deployed as selection performance.

[Structure totals](../reports/planned_stitch_structure.csv) · [Paired differences](../reports/planned_stitch_structure_pairs.csv) · [Subdivision and overlap](../reports/planned_stitch_subdivision.csv)

## Locked geometric evaluation

We draw the greedy actions of each trained arm with the same frozen Plain model and free vector closure head. Rule channels are disabled for this drawing. The two arms share a drawing exactly when their action streams agree. We record raw output, all-equal projection, an inference from measured raw lengths and projection with predicted instructions. The program model also reads the geometry arm's history to isolate changing the rule at fixed geometry. Its own replay must agree with its original causal predictions. The measured control encodes the current mismatch and may leave errors untouched. We additionally transfer reference instructions to matched edges and use equality elsewhere as a privileged diagnostic. Each projection uses the same 10 mm motion budget.

The primary development comparison is program with predicted rules against geometry with equality. We also compare both with equality and exchange rules within each drawing. The evaluator records independent rematching, overlap, pairing F1, failure counts, seam errors fixed and introduced, T2 and a stricter verification requiring stable correspondence. A joint pass also needs correct rule recovery within 3 mm and execution of the emitted instructions. A solver satisfying its own instructions alone does not establish correct recovery.

## Reproduction

On the research server use the [count archive](panel-counts.md) for `D`, `Q`, `PAIR` and `REF`, the [vector run](panel-vectors.md#reproduction) for the five-entry `args`, `Rcv` and `H`, the [role run](role-amount.md#replay) for `Z`, and the [previous beams](contour-domains.md) for `C/beams`. Set `PY` to the environment Python. Keep every output under a fresh home directory. Only aggregate tables are published.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
N="$HOME/sim_outputs/planned_stitches"
base=("${args[@]:0:4}")
b=("${base[@]}" "$Q/full/counts" "$Q/full/decode/blind")
run_plan() { nice -n 19 "$PY" -B "scripts/$1.py" "${@:2}"; }
for mode in --first ""; do
    run_plan train_planned_stitches "${base[@]}" "$N/fit" $mode
    run_plan beam_panel_plans "${b[@]}" "$D/full" "$D/out" "$N/plans" $mode
done
for stage in small full; do
    opts=()
    flags=(--first "")
    if [[ $stage == small ]]; then opts=(--small); flags=(--first); fi
    for mode in "${flags[@]}"; do
        run_plan decode_planned_stitches "${b[@]}" "$N/fit" "$N/plans" "$N/$stage" "${opts[@]}" $mode
        run_plan grade_planned_stitches "$PAIR" "$REF" "$Z/graded" "$N/plans" "$N/$stage" "$N/$stage/structure" $mode
        run_plan draw_planned_stitches "${args[@]}" "$Rcv/full/fit" "$H/full" "$N/fit" "$N/$stage" "$N/$stage/drawn" $mode
        run_plan evaluate_planned_stitches "$PAIR" "$REF" "$N/$stage" "$N/$stage/structure" "$N/$stage/drawn" "$N/$stage/verified" $mode
    done
done
for mode in --first ""; do
    run_plan diagnose_planned_contours "$PAIR" "$REF" "$C/beams" "$N/full" "$N/full/structure" "$N/full/subdivision" $mode
done
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{planned_stitches,decode_planned_stitches,planned_stitch_tables}.py
```
