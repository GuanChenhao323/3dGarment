# What does a number on a stitch contribute?

A label can tell a solver which side supplies fabric and still leave the amount unspecified. We test how much of the original instruction survives if the reader has to measure it on the drawing. This isolates a property of the representation on **given validation patterns**. The experiment with generated drawings is separate.

## A controlled substitution

We use the 500 paired validation targets from the [8B study](paired-validation.md). We keep their 14,266 pairings, original coordinates and stitch order. The [reader](../scripts/read_paired_amounts.py) takes lengths before any change. Every solve starts from the same coordinates with the same 10 mm L1 allowance per vertex. All five policies use the same solver, initial independent assignment, checker and independent rematching.

- **Measured** receives the drawing and pairings. The [previous length rule](../scripts/compare_visible_repairs.py) assigns equality within 1 mm. Otherwise the longer edge supplies fabric. A length ratio up to 1.10 gives ease and a higher one gives a gather.
- **Typed** receives the original types and donor sides. For donor length D and receiver R, it reads the gather ratio as max(1.1, D/R) and the ease cap as D/R − 1 clipped to [0, .5]. Both readers round inferred values to three decimals. They use a denominator floor of 0.000001 mm.
- **Read gather** reads the gather ratios in this way and retains the original ease caps. **Read ease** does the converse.
- **Original** receives all embedded instructions. On this cohort these agree with the independently transferred labels. It is a positive control.

[Instruction recovery](rule-recovery.md) checks type, operand order where applicable and the effect of the amount on the independent reference receiver within 3 mm. Full requires recovery of every instruction. [Verified](generated-continuation.md#evaluation) requires complete matching, T2, valid cuts, the directed length test and stable correspondence after projection. Joint requires both Verified and Full on the same design. The reference labels enter scoring even for Measured. They cannot be overwritten by the predicted type.

## Calibration on supplied targets

| Reader | Correct instructions | Full | T2 | Verified | Joint | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Measured | 12,971 | 172 | 282 | 256 | 161 | 1.000000 | 1.000000 |
| Typed | 14,026 | 439 | 414 | 351 | 350 | .998585 | .995746 |
| Read gather | 14,053 | 443 | 415 | 359 | 358 | .998563 | .995746 |
| Read ease | 14,239 | 491 | 444 | 366 | 366 | .997201 | .994500 |
| Original | 14,266 | 500 | 448 | 377 | 377 | .997189 | .994500 |

The [drawing results](../reports/paired_amount_targets.csv) give the same 256 verified designs for Measured as for the raw targets. Its inferred requests require no movement on these inputs. Supplying type and direction while still measuring both numbers gains 95 verified designs and loses none. Restoring the original numbers gains a further 26 and loses none. On the [paired design bootstrap](../reports/paired_amount_effects.csv), the latter difference is +5.2 percentage points (95% interval +3.4 to +7.2) for verification and +5.4 (+3.6 to +7.4) for joint success. Mean IoU changes by −.001396 (−.001917 to −.000918). The solver preserves generated stitch connectivity and limits movement. Neither objective enforces a constant silhouette.

Comparing Original with Read gather gives 18 extra verified designs. Comparing Original with Read ease gives 11. The two effects start from different partially supplied programs. Their sum cannot be used as the total number of recovered designs. In particular, a cap specifies an upper bound. A current length ratio inside the interval need not recover that bound.

![Verification, rule recovery and the influence of source flags](../paper/paired_amounts.svg)

## How much depends on uncertain labels?

The [source audit](../scripts/audit_paired_lineage.py) links each address to the [existing harvest trace](declaration-trace.md). We performed this analysis **after** observing the full-cohort effect. A design is flagged if any used stitch carries an unexplained program mismatch or uncertain intent. Absence of a flag does not validate the designer's intent.

| Source group | Designs | Typed verified | Original verified | Original gains | Losses |
|---|---:|---:|---:|---:|---:|
| No flagged stitches | 419 | 341 | 353 | 12 | 0 |
| At least one flagged stitch | 81 | 10 | 24 | 14 | 0 |
| No initial directed error above 3 mm | 289 | 256 | 256 | 0 | 0 |
| At least one such error | 211 | 95 | 121 | 26 | 0 |

The rows are [two partitions](../reports/paired_amount_strata.csv) of the same 500 designs. All gains occur on initially discrepant drawings. Of 240 requests missed by Typed, [208 have source flags](../reports/paired_amount_seams.csv). The 32 remaining misses include 18 gathers and 14 ease seams. On the 419 designs with no flags, the separate losses from reading gather ratios and ease caps are four and nine verified designs. Counting every effect as a gain from learning a precise gather amount would misrepresent these data.

## Replacing every ease bound with one value

The training set contains [22,573 ease instructions](../reports/paired_amount_training.csv) with 101 different caps. The most common cap is 5% (4,769 instructions). We [substitute this value](../scripts/probe_paired_ease_mode.py) on every supplied ease stitch and retain all other declarations. The same mode is selected on the first 128 training examples. This control has access to correct roles, including the donor, on each target. The 261 designs without ease stay in the comparison.

| Cap | Ease hits / 1,089 | T2 | Verified | Joint | Verified among 239 with ease | Joint among 239 with ease |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 5% | 739 | 450 | 373 | 295 | 172 | 94 |
| From edge lengths | 1,062 | 444 | 366 | 366 | 165 | 165 |
| Declared | 1,089 | 448 | 377 | 377 | 176 | 176 |

[Compared with the declarations](../reports/paired_amount_caps.csv), a fixed cap gained six T2 passes and lost four. It gained three verified designs and lost seven. It lost 82 joint successes without a gain. These metrics address different questions. Joint explicitly tests instruction agreement, so this drop does not imply 82 additional physical failures. The comparison shows how similar current geometry scores can coexist with different instructions for subsequent editing. The counts include no edits or physical tests.

## When two tolerances accumulate

We examined the 26 gains after seeing the results. In seven cases Typed already recovered every instruction within tolerance and passed T2. Each still had one failed directed residual. [All seven involved ease](../reports/paired_amount_boundary.csv). The checker issued warnings and never swapped the sides. The declared cap was .050 and the read cap was .052 or .053. On the solved drawing the error at the read cap was 2.955–2.990 mm. With the reference cap it was 3.217–3.669 mm.

For a donor D and receiver R, the excess at cap c is D/(1+c) − R. If the read cap p exceeds c, switching back to c increases this excess by D(p−c)/((1+c)(1+p)). A small change in cap can push an already marginal solve outside tolerance. The instruction check on the reference receiver and the final residual check on the solved geometry are separate tests.

We [applied the existing 1 mm ease refinement](../scripts/probe_paired_margin.py) to **both** inputs on all 500 designs. The refinement sees its own instructions only. The total L1 budget stays at 10 mm per vertex from the original drawing.

| Cohort | Reader | Verified before | Verified after | T2 before | T2 after |
|---|---|---:|---:|---:|---:|
| All 500 | Typed | 351 | 358 | 414 | 414 |
| All 500 | Original | 377 | 387 | 448 | 462 |
| No flags, 419 | Typed | 341 | 348 | 400 | 400 |
| No flags, 419 | Original | 353 | 360 | 406 | 417 |

[After refinement](../reports/paired_amount_margin.csv), all seven cases pass the directed test at 1.252–1.669 mm and verify. Original also gains ten verified drawings elsewhere. Neither reader loses a verified drawing. The gap becomes 29 on the full set and stays at 12 in the unflagged subset. Tighter execution addresses the observed boundary failures. The remaining difference still involves discrepancies already present in the input patterns. We leave the registered paired generator test unchanged.

## Generated inputs and limits

The [generated reader](../scripts/read_generated_amounts.py) verifies the original weight and batch fingerprints, prompt order and independent evaluation records. On the geometry adapter it applies Measured. On the program adapter it applies all five policies. Here Original means the adapter's emitted instructions. A missing instruction list fails all policies needing that list. An invalid drawing fails every policy. We reproduce the archived program outcomes before accepting the new comparison.

The [earlier eight-input pilot](../reports/paired_amount_smoke.csv) has 242 reference stitches. The geometry adapter matches two, the program adapter one. All three matches are plain. Three program generations fail. Every policy verifies zero designs. There is no usable evidence about gather ratios or ease caps from this pilot. It is distinct from the first eight ranks of the paired 500. The reserved 2,000 designs are excluded throughout.

## Replay

Start with the [paired setup](paired-validation.md#reproduction). PAIR is the original paired directory used for the [harvest trace](declaration-trace.md#reproduction), with the same validation targets. Trace is that study's completed trace directory. Use fresh home directories for Read and Live. Keep the associated case files and references on the server. The first-stage output is checked before extending the cohort.

```bash
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cpu=(nice -n19 "$PY" -B)
for n in 8 500; do
    "${cpu[@]}" scripts/read_paired_amounts.py "$Large" "$REF" "$Replay" "$Read/results" --n "$n"
done
"${cpu[@]}" scripts/read_generated_amounts.py "$Large" "$Trial/pred" "$REF" "$Read/pilot"
for stage in first all; do
    flags=()
    if [[ $stage == first ]]; then flags+=(--first); fi
    "${cpu[@]}" scripts/audit_paired_lineage.py "$PAIR" "$REF" "$Trace" "$Read/results" "$Read/flags" "${flags[@]}"
done
for stage in first all; do
    flags=()
    if [[ $stage == first ]]; then flags+=(--first); fi
    "${cpu[@]}" scripts/probe_paired_ease_mode.py "$PAIR" "$REF" "$Read/results" "$Read/flags" "$Read/cap" "${flags[@]}"
done
for stage in first all; do
    flags=()
    if [[ $stage == first ]]; then flags+=(--first); fi
    "${cpu[@]}" scripts/probe_paired_margin.py "$PAIR" "$REF" "$Read/results" "$Read/flags" "$Read/margin" "${flags[@]}"
done
cmp "$Read/margin/all/margin.csv" reports/paired_amount_margin.csv
cmp "$Read/margin/all/boundary.csv" reports/paired_amount_boundary.csv
cmp "$Read/results/all/scores.csv" reports/paired_amount_targets.csv
cmp "$Read/results/all/pairs.csv" reports/paired_amount_effects.csv
cmp "$Read/pilot/first/scores.csv" reports/paired_amount_smoke.csv
cmp "$Read/flags/all/strata.csv" reports/paired_amount_strata.csv
cmp "$Read/flags/all/seams.csv" reports/paired_amount_seams.csv
cmp "$Read/cap/all/scores.csv" reports/paired_amount_caps.csv
cmp "$Read/cap/all/training.csv" reports/paired_amount_training.csv
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{read_paired_amounts,read_generated_amounts,paired_amount_tables}.py

# Run after the validation queue has acquired its lock or after it finishes.
mkdir -p "$Live"
bash scripts/run_paired_amounts.sh "$PY" "$Large" "$Fits" "$Validation" "$REF" "$Live" "$(git rev-parse HEAD)" >"$Live/run.log" 2>&1
```
