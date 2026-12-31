# S428 · Does a forecast of two totals improve the generated sewing graph?

[Protocol](band-degree-totals.md) · [Decoder](../experiments/structure/band_degree_totals.py) · [Scores](../reports/band_totals_scores.csv) · [Transitions](../reports/band_totals_pairs.csv) · [Intervals](../reports/band_totals_intervals.csv) · [Decision](../reports/band_totals_gate.csv)

On 42 unfamiliar panel multigraphs the two large image models together [offered both correct counts on only one image](header-coverage-results.md). A different model, Height, predicts alternative panel masks and stitch bundles for an integer solver. This lets us change how it determines the two counts before it writes the pattern. We use the same frozen Height weights for every arm. This is an internal comparison of that slot planner. The large decoders do not receive new headers.

## Combining evidence before optimization

A boundary mask determines whether a panel exists and how many of its edges need a partner. There were 2,357 distinct vectors of these degrees across 75 slots on 10,000 training layouts. Intact scores the empirical set of full vectors. Split allows the upper 24 slots to come from one training example and the lower 51 from another. There are 1,504 distinct upper vectors and 199 lower ones. The size-matched random split allows 1,156 and 2,314 respectively. Thus the number and diversity of candidates also change with the partition.

Each vector gets the product of the network's degree masses at its slots. We sum these weights within each pair of totals and convolve the upper and lower distributions. Only positive panel counts and positive even endpoint totals can be selected. The original optimizer must match the leading count pair, but can choose any legal set of panel masks, partners and directional operations consistent with it. The vectors contributing to the forecast do not constrain the identities of those panels. We optimize each distinct changed pair once per drawing.

| Images | Method | Both counts | Panel graph | Signed order | Discrete contour | All named requests |
|---|---|---:|---:|---:|---:|---:|
| 500 | Height |340|331|323|195|77|
| | Intact |336|328|317|193|76|
| | Split |330|323|314|192|77|
| | Permuted |330|322|313|191|76|
| 42 unfamiliar graphs | Height |8|8|6|4|0|
| | Intact |0|0|0|0|0|
| | Split |5|4|4|2|0|
| | Permuted |1|1|1|0|0|

## What changed?

All 201 distinct new count-constrained optimizations produced valid layouts. None needed a fallback. Split changed 104 drawings overall and 21 on the 42. It recovered one new panel graph but lost five previously correct graphs on the 42. It gained two correct count pairs and lost five. Even one of the five correct forecasts resulted in the wrong graph. Across 500, Split gained 18 graphs and lost 26. Its 95% percentile interval for the paired difference, resampling 325 target contour groups, was −4.33 to +0.96 percentage points. There is no basis for replacing Height or advancing the top choice to continuous drawing.

The correct pair appeared within the four leading Split forecasts on 16 of 42. This is a coverage result, with no choice by the model among the four. Of the 26 cases in which [seven earlier proposals](degree-selection-results.md) missed the stitch count, the pair appeared on six but never ranked first. This triggered the conditional shortlist check. The [degree histogram study](band-degree-coverage-results.md) separately asks how often those counts can be distributed correctly across panels. Its ranking unit is a vector, so several profiles can share one count pair.

## S430 · What did the four count proposals contain?

[Registered gate](band-count-shortlist.md) · [Cumulative and per-rank scores](../reports/band_count_shortlist.csv) · [Implementation](../experiments/structure/band_count_shortlist.py)

We tested the 26 designs where seven earlier image plans all missed the target stitch count. A wrong pair of totals precludes the correct graph. For this coverage calculation we therefore only needed to optimize the six candidate pairs that agreed with the reference. The reference chose the candidate to check. It did not supply the connections, degree requirements or operations. All six searches returned valid plans.

| Maximum rank | Correct pair available | Correct graph | Correct signed order | Exact discrete boundary | Complete named instructions |
|---|---:|---:|---:|---:|---:|
| 1 |0|0|0|0|0|
| 2 |3|2|1|0|0|
| 3 |4|3|2|0|0|
| 4 |6|4|3|0|0|

Even with oracle choice of the count pair, 20 designs lacked both totals together, two further drawings had wrong connections, one had the right graph but wrong signed order, and three matched the signed order without the complete boundary. None of these 26 recovered every named request. The three signed matches show that a later choice of free edge positions could matter. The counts provide no evidence that selecting the correct pair from this list suffices to generate a usable pattern. We keep the original planner. A useful next objective is to rank combinations of panels together with their boundary and command decisions.

## Reproduction

Use the same single-thread environment, archive inputs and `inputs` array as in the [degree coverage replay](band-degree-coverage-results.md#reproduction). REFS is the independent reference file. Run on the research server.

```bash
for f in "" "--published" "--full"; do
  python -B -m experiments.structure.band_degree_totals "${inputs[@]}" $f
done
for f in "" "--published" "--full" "--full --published"; do
  python -B -m experiments.structure.grade_band_degree_totals "$ROOT" "$PAIRED" "$REFS" $f
done
python -B -m experiments.structure.verify_band_degree_totals "${inputs[@]}"
python -B -m pytest -p no:cacheprovider -q tests/test_band_degree_totals.py tests/test_band_totals_tables.py
```

We repeated the first eight predictions, recomputed the count rankings for all 500 images and checked the saved layout choices, costs, coverage equations, commands, reuse and count constraints for each distinct solution. This verification does not repeat the integer optimization on all 500. For a second complete optimization add `--full --published` to the prediction command. The independent grader replays all inputs separately.

```text
band_degree_totals        0219b83b4dde1fc040a1a0371938fca63a245429f5b2fbcf902fa0e3c5d250e9
grade_band_degree_totals  6d8fa1a8f71e3a6c437f61cd241de3baa7336c873884ac7ed9474e4132c3affe
```

The expansion gate opened. Run the shortlist audit after both full archives exist.

```bash
for f in "" "--published" "--full" "--full --published"; do
  python -B -m experiments.structure.band_count_shortlist "${inputs[@]}" "$REFS" $f
done
python -B -m pytest -p no:cacheprovider -q tests/test_band_count_shortlist.py
```

The full shortlist receipt is `84f9cea3e9e0a0267dd388ed988b0a0319c1ffd4b6e408f1e933776a24098717`. The six additional optimizations and their independent grades were repeated on replay.

### Archive correction during S431

In the original six reference-selected rows, the string indicating a new solve overwrote the envelope's protocol digest. The sealed file hashes were intact. The strict downstream reader rejected the first affected row at rank 68. The current script writes solver_origin separately under band_count_shortlist_v2. The new full digest is `14ce215b6449f8a4a4f7380de635b1145fa999bc421974eefeb8289d7277f7c3`. On the research server [the migration check](../experiments/structure/check_shortlist_migration.py) compares both sets of 500 rows after the explicit field migration, including every prediction and score, and checks the aggregate file byte for byte. Run it with `python -B -m experiments.structure.check_shortlist_migration "$ROOT"` where both histories are available. Fresh runs require only v2.
