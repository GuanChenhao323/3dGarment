# S311. Which layouts become unreachable before the first vertex?

[Protocol](header-coverage.md) · [Implementation](../scripts/header_coverage.py) · [Training coverage](../reports/header_support.csv) · [Individual adapters](../reports/header_sources.csv) · [Availability across predictors](../reports/header_plans.csv)

The two 8B decoders emit the panel and stitch totals before any coordinates. A wrong stitch count precludes complete correspondence under the frozen matcher. The panel count also has to agree for exact layout recovery. Each raw stream produced a readable header. We included rejected drawings in these counts and checked both numbers against every accepted drawing. We did not complete any rejected prefix.

## Which totals could a selector find?

The two objectives shared 10,000 training patterns with 545 distinct pairs of totals. The last two columns count images for which at least one adapter offered both correct numbers in the same output. Choosing the better adapter requires knowing the answer. This bound does not measure a deployable selector.

| Evaluation images | Images | Correct pair seen in training | Geometry and Program agree on a wrong pair | Either raw header correct | Either correct after parsing |
|---|---:|---:|---:|---:|---:|
| Development | 500 | 495 | 118 | 228 | 225 |
| Unfamiliar contour | 111 | 106 | 33 | 8 | 8 |
| Unfamiliar multigraph | 42 | 37 | 9 | 1 | 1 |
| Seven planners missed the stitch count | 26 | 22 | 5 | 1 | 1 |
| External views | 112 | 80 | 56 | 8 | 8 |

The first four sets are nested. On the 42 unfamiliar multigraphs both adapters found the same single correct pair of counts. On the 26 failures shared by [seven other planners](degree-selection-results.md), at least one 8B header had the correct panel count on seven images and the correct stitch count on three. Only one had both, and that drawing parsed. Pooling the parsed 8B results with the seven plans raised availability of a correct pair from 15 to 16 on the 42, and from 409 to 416 on all 500. We do not pass these two adapters' totals to the planner. They miss the registered minimum of four additional correct pairs on the 26. Retrying the grammar after a correct header would add no further image in that set.

Five of the seven external families had the target pair of counts represented in the training set on all 16 views each. Only the skirt with a waistband yielded any correct pairs, eight for Geometry and two for Program. The two jacket families had no training support for the joint count. The hooded jacket had support for each number separately. The [sleeveless jacket](jacket-counts.md) also lacked support for its panel count. These are observations on seven families. Within each series the views do not represent independent construction types. No target declarations were used to assign T2 scores to the external images.

## When does T2 pass with fewer stitches?

[Pass counts](../reports/header_passes.csv) · [Paired transitions](../reports/header_pairs.csv)

| Development method | T2 | Fewer stitches | Same | More | Both counts correct and T2 | Complete correspondence and T2 |
|---|---:|---:|---:|---:|---:|---:|
| Raw Geometry | 80 | 7 | 73 | 0 | 73 | 64 |
| Geometry with Procedure | 109 | 12 | 95 | 2 | 95 | 81 |
| Program with Emitted | 108 | 10 | 92 | 6 | 91 | 78 |

Every comparison starts with 500 inputs. Program with Emitted gained 37 T2 passes over raw Geometry and lost nine. Excluding passes with too few stitches left 33 gains and eight losses. Requiring both counts gave 28 gains and ten losses. Requiring complete correspondence gave 26 gains and 12 losses. The original net gain of 28 cannot be explained solely by a stitch shortfall. The same four net contrasts against Geometry with Procedure were −1, +1, −4 and −3. The three T2 passes by Geometry with Procedure and two by Program with Emitted on the 111 unfamiliar contours all had incorrect stitch totals.

The column missing_stitches sums positive count shortfalls among passing images. A count difference is only a lower bound on absent references. Equal counts can hide wrong links. These are exploratory screens, with the original T2 and reserved protocol unchanged.

## Reproduction

Use the two signed development manifests, the [8B validation and address archives](paired8-results.md), the [external grades and raw headers](external-fronts.md#raw-header-audit) and [S304](degree-selection-results.md). VAL and ADR point to the 8B validation and canonical address folders. EXT contains decoded.json and the external fidelity and headers receipts. PAIRED is the smaller planner's manifest directory. REFS is the frozen development reference file. ROOT contains degree_selection_grade. The 8B paired directory is resolved relative to VAL. The script verifies the ordered reference records before joining the two systems. No render or new decode is needed.

```bash
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export PYTHONHASHSEED=264 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
args=("$VAL" "$ADR" "$EXT" "$PAIRED" "$REFS" "$ROOT")
python -B scripts/header_coverage.py "${args[@]}" --first
python -B scripts/header_coverage.py "${args[@]}"
python -B scripts/header_coverage.py "${args[@]}" --published
python -B -m pytest -p no:cacheprovider -q tests/test_header_coverage*.py
```

The first eight cases in each domain form the pilot. Training inventories are checked after 128 and 10,000 examples. Pilot receipt `4b640e8a2981aa1e15a6cd49e7e2e5978fcd02b0f4e2357c579335d20c99081e`. Full receipt `c5c3bde36c959bbc64c73fcfb04480fa4c9553b0a8259b7b52b2a1b097e01a0d`. The independent rerun recovered the public tables byte for byte.
