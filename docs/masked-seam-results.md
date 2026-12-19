# How far can a better sewing decision take a generated pattern?

[Prediction protocol](masked-seam-context.md) · [Stitch audit](masked-context-diagnosis.md) · [Fixed reader limit](fixed-reader-limit.md) · [Numerical replay](number-witness.md)

Two frozen 8B adapters each generated boundaries and stitch pairs from the same 500 development images. Geometry generated only drawings. Program also generated operations, which we removed before applying each new classifier. The model controls use a second adapter pass on Geometry (Continued) or the original Program operations (Emitted). Lookup uses a training address table. Every reader in this comparison keeps the same [Contour estimator and Tight solver](symmetric-execution-results.md). The extra pass for Continued makes it a diagnostic.

## What do neighboring edges reveal?

Four side-symmetric networks each saw the same 301,662 training stitches from 10,000 patterns. They predict equality or a directed ease or gather from the two cyclic neighborhoods. The classifier does not see panel names or absolute edge indices. Visible includes lengths, Context hides both target lengths wherever they recur and Structure drops all lengths. Measured uses the Context inputs with training labels inferred from lengths. The scalar estimator that follows all four has access to named addresses and generated lengths. Only the classifier is anonymous.

![Effects of masking on matched stitches and complete instructions](../paper/masked_seams.svg)

[Stitch counts and paired changes](../reports/seam_context_roles.csv) · [Complete instruction sets](../reports/seam_context_ceilings.csv)

Each arm generated 12,452 stitches against 14,266 targets. Initial matching paired 7,823 on Geometry and 7,632 on Program. The role test requires the right type and donor. Equality has no donor. The separate instruction test also requires an amount within tolerance on the reference receiver.

| Geometry, matched only | Correct role | Correct instruction |
|---|---:|---:|
| Lookup | 7,096 | 6,698 |
| Continued | 7,107 | 6,642 |
| Context | 6,982 | 6,543 |
| Visible | 7,053 | 6,607 |
| Structure | 6,948 | 6,546 |
| Measured | 6,553 | 6,115 |

The change from measured to program supervision at the same masked inputs gained 429 correct roles on Geometry. Hiding target lengths under program supervision lost 71 relative to Visible. Of 1,404 initial failures under the reference, 121 switched to correct and 115 to incorrect. Among 6,419 initial passes, 32 switched to correct and 109 to incorrect. These partitions require the reference. They cannot route predictions. On Program the corresponding net changes were +11 and −50.

Even a selector given the answer at each stitch could combine Context and Visible to recover at most 76 complete numerical instruction sets on Geometry, four above the better reader. This missed the registered five-design threshold. The maximum on Program was 71, below the 72 from Emitted with Contour. We stopped work on this selector.

## Executed predictions

[All scores](../reports/masked_context_scores.csv) · [Paired effects of Context](../reports/masked_context_pairs.csv)

Each row keeps 500 designs. Geometry rejected 26 and Program rejected 32. Another 10 and 11 had no initial match. Neither source had any complete initial matches among the 111 unfamiliar target contours. There were 1,198 and 1,190 new projections after reusing identical requests on each drawing. No additional solver or instruction rejections occurred. Full measures recovery of all instructions. Own checks the predicted requirements on the output. Cut counts cutting failures. IoU and stitch F1 assign zero to rejected drawings.

| Drawing | Reader | Full | T2 | Verified | Own | Joint | Cut | IoU | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Geometry | Lookup | 75 | 115 | 80 | 206 | 71 | 37 | 0.6799 | 0.6227 |
| Geometry | Continued | 77 | 116 | 80 | 198 | 74 | 39 | 0.6797 | 0.6238 |
| Geometry | Context | 71 | 107 | 81 | 163 | 68 | 29 | 0.6794 | 0.6191 |
| Geometry | Visible | 72 | 102 | 75 | 205 | 69 | 38 | 0.6798 | 0.6219 |
| Geometry | Structure | 63 | 89 | 67 | 154 | 60 | 42 | 0.6797 | 0.6233 |
| Geometry | Measured | 57 | 88 | 68 | 159 | 55 | 29 | 0.6794 | 0.6207 |
| Program | Lookup | 69 | 109 | 77 | 190 | 64 | 36 | 0.6716 | 0.6069 |
| Program | Emitted | 72 | 110 | 78 | 193 | 68 | 39 | 0.6713 | 0.6082 |
| Program | Context | 68 | 106 | 79 | 163 | 67 | 31 | 0.6714 | 0.6055 |
| Program | Visible | 66 | 105 | 73 | 199 | 65 | 41 | 0.6716 | 0.6054 |
| Program | Structure | 58 | 87 | 65 | 152 | 57 | 44 | 0.6712 | 0.6081 |
| Program | Measured | 53 | 92 | 70 | 160 | 53 | 36 | 0.6713 | 0.6038 |

On Geometry, Context gained one independent verification over Lookup but gained five joint successes and lost eight. The paired joint change was −0.6 percentage points (95% design bootstrap interval −2.0 to +0.8). T2 fell by eight and mean stitch F1 fell by 0.0036. On Program, Context gained seven joint successes and lost four, a net +0.6 points (−0.6 to +1.8). Neither paired interval excludes zero. We used 10,000 paired design resamples with seed 1212. The primary screen failed. A positive sign on Program alone does not justify a switch.

For each of six readers we compared every complete role-correct result with the supplied-role intervention below. All 1,018 such reader-by-drawing scores agreed across all recorded fields. Multiple readers can be correct on one drawing.

## A ceiling on the joint endpoint

[Two interventions](../reports/fixed_reader_changes.csv) · [Necessary conditions](../reports/fixed_reader_limits.csv)

Joint success requires complete initial matching, all instructions correct, satisfaction of the predicted requests and independent verification including stable rematching. On a complete drawing a joint success must assign the correct role at **every** stitch. Once those roles are given, the scalar estimator and projection have no remaining choices. Supplying every correct role and running exactly that pipeline thus gives the largest possible joint count for any role classifier followed by these fixed stages. Verification alone can succeed with a wrong role and has no such ceiling.

| Initial drawing and reader | Actual joint | Supply roles | Supply numbers only | Supply both |
|---|---:|---:|---:|---:|
| Geometry, Lookup | 71 | 81 | 80 | 102 |
| Geometry, Continued | 74 | 81 | 87 | 102 |
| Program, Lookup | 64 | 75 | 72 | 93 |
| Program, Emitted | 68 | 75 | 78 | 93 |

All denominators are 500. Only the first column after the labels is autonomous. The numbers-only column retains the original roles. It counts successes with the exact numerical values on the subset with all roles correct. Every other drawing necessarily fails joint recovery under this intervention. Supplying both is an executable reference witness, without any guarantee that it maximizes the solver's successes. No intervention lost an existing joint success in these comparisons.

The ordering depends on the reader. For the two learned controls, supplying numbers gained 13 and 10 designs, more than the seven each from supplying roles. For Lookup, supplying roles gained 10 and 11 versus nine and eight from numbers. Fixing a role and fixing a number can interact. On Geometry, Continued gained 28 when both were supplied, eight beyond the sum of its two separate net gains. The corresponding excess was eight for Emitted. Counts are paired within a drawing source. The two sources share the same images.

## How much motion is available?

With 10 mm of L1 motion per vertex, 37 of the 141 complete Geometry drawings and 32 of the 126 complete Program drawings failed a necessary condition for at least one true instruction even when shared vertices could move independently on different edges. With true numbers the solver converted 102 of the 104 remaining Geometry candidates and 93 of 94 Program candidates into joint successes. The remaining two and one failed their own residual checks. This leaves little room for a more exact solver under these fixed assumptions. The conclusion does not transfer to new contours, movable controls or new correspondences.

If we require both Contour and true requests to hold at the same lengths with the correct roles, the relaxed feasible counts fall to 97 and 88. Of these, 14 and 12 miss numerical agreement. Geometry loses two more to its own residual check. Program loses one more to T2. This yields the 81 and 75 joint ceilings above. The interval test is a necessary condition. All success counts use actual projected coordinates.

## Can a training number be executed?

[Candidate test](../reports/number_witness.csv) · [Projection replay](../reports/number_replay.csv)

We examined the 13 and 10 gains available with exact numbers and model roles. A training value had to agree with the instruction **and** work on the successful drawing produced by the exact requests. Then we solved again from the raw coordinates. The following rows all use the reference. A supported value may be compatible with the successful drawing even if the local solver cannot reproduce that success.

| Stage | Geometry | Program |
|---|---:|---:|
| Eligible model gains | 13 | 10 |
| Witness requires changes at multiple stitches | 12 | 8 |
| Up to four Contour candidates cover the witness | 4 | 5 |
| Four candidates, nearest admissible to prediction, solve again | 3 | 2 |
| Full training group covers the witness | 11 | 9 |
| Full group, nearest admissible to prediction, solve again | 5 | 4 |
| Choose nearest to target only on failed stitches | 9 | 7 |
| Choose nearest to target on every directed stitch | 10 | 9 |

On Geometry, seven cases required changes only to gather ratios and six only to ease limits. On Program, five required gathers and four required ease. One had a successful drawing compatible with all the estimates but the original local solve had failed. Under the nearest-change policy on the full training group, five designs per arm satisfied their own predicted requests yet missed the transferred residual. Geometry also had one failure of its own requests. Changing the choice at failed addresses alone recovered four and three, respectively, with no losses. A training value near the reference can matter even when a more conservative change satisfies the same instruction test.

## Can a predictor recover this margin?

[Blind protocol](amount-margin.md) · [All paired changes](../reports/amount_margin.csv)

We used identical training numbers, generated lengths and Contour weights. We replaced the reward for falling inside 3 mm with the fraction of tolerances between 0 and 3 mm that each candidate meets. Two prefix sums evaluate the slopes and intercepts of the resulting piecewise linear function. Predictions were sealed before grading.

| Model role source | 1 mm, Contour → Margin | 2 mm | 3 mm |
|---|---:|---:|---:|
| Continued | 68 → 73 | 73 → 73 | 77 → 73 |
| Emitted | 64 → 68 | 68 → 68 | 72 → 68 |

These are complete instruction sets out of 500, before execution. At 2 mm the same totals conceal four gains and four losses on Geometry, three of each on Program. At 3 mm both readers lost four designs and gained none. Lookup lost five on each source. The registered decision required improvement at 2 mm without net loss at 3 mm on both model comparisons. We stopped before projection. The opportunity for numbers persists, but uniform averaging over tolerances did not exploit it.

## Reproduction and checks

Start with the frozen 8B inputs and [Contour training bank](contour-amount-results.md#reproduction-and-checks), [symmetric controls](symmetric-execution-results.md) and [Continued outputs](continued-roles.md). Use the same server environment, from the repository root, with one CPU thread. Keep all per-design archives in the private outputs directory. The following commands show the order for a fresh run.

```bash
set -eo pipefail
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$HOME/venvs/sewable/bin/python"
export CUDA_VISIBLE_DEVICES=""
q="$HOME/sim_outputs/stitch_8b_fb129a5"
val="$q/validation_0bdd7f0f"
addr="$q/address_65cde9b2/canonical_fd036c34"
draw="$addr/inputs/generated"
look="$addr/grade/generated"
out="$q/conditional_amounts"
refs="$HOME/sim_outputs/sft/freeze_v2_len/sft.val.jsonl"
cpu=(nice -n19 "$py" -B)
twice() {
  "${cpu[@]}" "$@" --first
  "${cpu[@]}" "$@"
}
twice scripts/train_masked_seams.py "$q/paired" "$out"
twice scripts/project_masked_seams.py "$val" "$draw" "$out"
twice scripts/grade_masked_seams.py "$val" "$refs" "$draw" "$look" "$out"
twice scripts/audit_masked_seams.py "$val" "$refs" "$draw" "$look" "$out"
twice scripts/fixed_reader_limit.py "$val" "$refs" "$draw" "$look" "$out"
twice scripts/number_witness.py "$val" "$refs" "$draw" "$look" "$out"
twice scripts/number_replay.py "$val" "$refs" "$draw" "$look" "$out"
twice scripts/estimate_amount_margin.py "$val" "$draw" "$out"
twice scripts/grade_amount_margin.py "$val" "$refs" "$draw" "$look" "$out"
"${cpu[@]}" scripts/check_fixed_reader.py "$out"
```

For a sealed archive, use each project or estimate command once with `--replay` and each grade, audit, limit or number command once with `--published`, in place of the two passes. The grade and intervention checks compare archived records and derived tables with their receipts. The stitch audit and margin grade recompute decisions. The pointwise checker compares the stitch audit, geometric scores and supplied roles for every design. Rebuild the chart with `python -B scripts/plot_masked_seams.py`. The [daily record](../reports/daily/2026-12-20.md) lists the source commits, pilot and full digests and the one interrupted scoring run. Only that original interrupted run used the special prefix recovery command.
