# Recovering boundary positions after choosing stitch partners

[Transfer protocol](rank-transfer.md) · [Autonomous proposals](../reports/rank_transfers.csv) · [Paired changes](../reports/rank_transfer_pairs.csv) · [Limits](../reports/rank_transfer_limits.csv) · [Decision](../reports/rank_transfer_gate.csv)

## What is fixed?

A sleeve might use its second and fifth boundary edges for stitches. Another prediction might put those same stitches on the third and sixth edges. We number the sewn edges starting at the original panel origin and keep the partners between these ranks fixed. This leaves room to insert or remove free edges, including before the first stitch. The method does not rotate a panel, change a partner between ranks, or change an instruction. We keep both ranks of a self seam. A boundary change here is a proposal for a discrete mask. No new coordinates are implied.

Each source is a [sealed image-conditioned plan](endpoint-supervision-results.md). We evaluated complete pairs by panel slot and edge index, then operation type and donor, then numerical agreement using the same receiver-length test. The fixed-address scores ignore unstitched panels, trailing free edges and flip. We separately check the flip on every pair. Passing these checks does not establish a valid compiled pattern or a match to a geometric verifier.

## S410. How much can changing indices recover?

An increasing bijection between two finite index sets with equal cardinality maps rank $j$ to rank $j$. For the target pairing to be reachable, the active named slots, number of sewn positions on each, and all pairs of ranks must therefore agree. Conversely, if they do, substituting the target list of occupied indices in each active slot recovers all pairs. No alternative assignment can recover different instructions while preserving rank. This gives a per-design upper bound for any predictor in this class. We [checked the construction by enumeration](../tests/test_rank_transfer.py) with a self seam. A fixed boundary size restricts the largest admissible index. A finite menu instead requires a matching index list on each slot, possibly from different models.

| Joint plan | All 500 | Unfamiliar contours 111 | Unfamiliar graphs 42 |
|---|---:|---:|---:|
| Same active slots |379|56|19|
| Also same degrees |331|37|7|
| Also same rank pairs |252|27|4|
| Exact address pairs before changes |158|11|2|
| Correct numerical programs before changes |77|4|0|
| Numerical limit with original edge counts |94|4|0|
| Numerical limit with any edge counts |115|6|0|
| Numerical limit selecting per panel among four plans |83|4|0|

Among Joint's 342 incomplete address sets, 121 first missed an active slot, 48 missed the sewn count on a slot, 79 missed a rank pairing and 94 could be aligned just by changing occupied indices. Of the 94, at most 38 could restore complete numerical programs. Both potential additions on unfamiliar contours require more edges on at least one panel. The four models together fail to supply even one such full repair. On unfamiliar graphs even the bound on complete directed roles is zero.

We tested a blind majority rule first. If three of the four networks agreed on a panel's edge count and occupied indices with the source degree, Vote copied that description. Otherwise it kept the original. Vote changed 57 of 500 Joint plans, moving occupied indices on 54. Complete pair matches gained seven and lost four. Complete numerical programs gained three and lost none, from 77 to 80 (+0.60 percentage points, 95% contour-group interval 0.00 to +1.60). Using the same transferred pairs with the training-mode reader also gained three and lost none. No unfamiliar contour gained a program. The other source networks gained one, lost one and broke even respectively in table order in the [totals](../reports/rank_transfers.csv). We stopped the voting path before drawing.

## S411. Which alternatives does the image retrieve?

[Protocol](rank-position.md) · [Predictions](../reports/rank_position.csv) · [Support](../reports/rank_position_support.csv) · [Paired changes](../reports/rank_position_pairs.csv) · [Decision](../reports/rank_position_gate.csv)

A separate position reader retrieved the nearest 16 training panels of the same slot and sewn degree, or all if fewer. It used 108,798 active panels from 10,000 training images, covering 290 combinations. All 4,963 active slot queries had support. In the reference-assisted analysis, the original tuple remained an option at every slot. Choosing independently from the full inventory could reach all 115 rank-compatible numerical programs. Choosing from the retrieved tuples could still reach 113, including both potential additions on unfamiliar contours.

For actual prediction, Image took the modal occupied tuple, breaking ties by nearest image. Partner first retained the candidates with fewest mismatches in partner slot, rank and flip. Role further preferred agreement on local directed operation labels. Mode used the most frequent training commands for that conditioning step. Shift changed the retrieval image by 250 ranks. All scores in this table use the unchanged predicted instructions.

| Position rule | Designs edited | Exact contour | Complete pairs | Roles | With amounts | With amounts on 111 |
|---|---:|---:|---:|---:|---:|---:|
| Source |0|211|158|121|77|4|
| Image |226|157|124|94|72|0|
| Partner |172|189|147|113|73|1|
| Role |170|187|147|112|73|1|
| Mode |192|181|142|109|73|1|
| Shift |335|105|81|66|46|1|

Partner improved exact contours over Image by 41 gains against nine losses (+6.40 points, +2.52 to +10.49). It still lost 22 net against Source. Role, Partner and Mode passed precisely the same numerical designs. Role gained six over Source and lost ten (−0.80 points, −2.87 to +0.97). On the 111 it gained none and lost three. All methods retained exactly the same signed sewing orders. The available numerical programs disappeared during selection despite the generous upper bound on the candidate set.

## S412. How many other garments would the right choices require?

[Protocol](rank-donors.md) · [Upper bounds](../reports/rank_donors.csv) · [Minimum count histogram](../reports/rank_donor_histogram.csv) · [Decision](../reports/rank_donor_gate.csv)

For each slot that needed a different index tuple, we formed the set of training IDs in its retrieved list supplying the desired tuple. A minimum hitting set gives the smallest number of training garments needed if individual replacements can be declined. For the stronger restriction requiring all offers of one image to be taken, we intersected the required sets and excluded any image offering an incorrect tuple elsewhere. This latter test can change when a longer list introduces a conflicting offer.

| Allowed selection using the answer | Complete pairs | Numerical programs | Numerical on 111 |
|---|---:|---:|---:|
| Unchanged |158|77|4|
| One image, all offers in the first 4 |197|91|4|
| One image, all offers in the first 16 |225|109|5|
| One image, optional offers |228|110|5|
| Two images, optional offers |238|113|6|
| Any number, optional offers |240|113|6|

Of the 36 additional reachable numerical programs, 32 could be recovered even by using one image wherever it appeared in the lists. Declining some of its offers could recover one more. The last three required two distinct training images. These bounds establish co-occurrence. Picking the right image remains a prediction problem.

## S413. Can the image score identify a coherent correction?

[Protocol](rank-selector.md) · [Scores](../reports/rank_selector.csv) · [Paired changes](../reports/rank_selector_pairs.csv) · [Decision](../reports/rank_selector_gate.csv)

Common summed the difference in Joint mask logits between the proposed and original panel at each offered slot. A single training image supplied all changes. The source was an option with zero score. Separate maximized the same score independently by panel. Subset could decline individual changes from a common image. Shift displaced the image scores by 250, retaining the retrieval lists. These comparisons used no new learned parameters.

| Choice | Designs changed | Exact contours | All pairs | All pairs and flip | All roles | Numerical | Modal numerical |
|---|---:|---:|---:|---:|---:|---:|---:|
| Source |0|211|158|155|121|77|74|
| Separate |134|166|139|136|108|78|75|
| Common |97|177|146|143|113|80|77|
| Subset |134|166|139|136|108|78|75|
| Shift |380|85|74|74|63|48|45|

![Paired gains and losses against Source](../paper/rank_selector.svg)

Common gained two numerical passes over Separate and lost none (+0.40 points, 0.00 to +1.04). It regained eleven exact contours relative to Separate without losing any. Relative to the unchanged Source, Common gained five numerical programs and lost two (+0.60, −0.41 to +1.67). It also gained three exact contours and lost 37 (−6.80, −9.66 to −3.91). The exact contour check retains free positions under anonymous alignment. A numerical pass uses fixed named pairs and ignores free positions outside those addresses, so improvement on one measure can accompany deterioration on the other.

The 111 unfamiliar contours had the same four numerical passes under Source, Separate, Common and Subset. None recovered any numerical program on the 42 unfamiliar graphs. We retained Joint and did not draw or project these proposed masks. At fixed partners between ranks, the main limitation on novel graphs occurs earlier. Of the 42, 23 already differed in active slot membership. Twelve more differed in the number of sewn edges per slot. Among seven remaining designs, four had all the right rank pairs. None of the four also had all the correct types and donors.

All results use the same 500 development attempts and the same fits. Intervals resample the 325 contour groups with replacement 10,000 times, seed 1212. They do not correct for the number of exploratory comparisons. These slot-based tests neither evaluate novel panel vocabularies nor substitute for the reserved free-form comparison.

## Reproduction

Use the [same paths and private archives](endpoint-supervision-results.md#reproduction) as S408, the frozen nearest-image rankings from the [operation contour study](operation-contours-results.md) and the committed aggregate files. Run from the repository root. The commands first run the eight-rank pilot twice. They then seal and independently replay each complete stage. The 128-design step checks only the training reader.

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
receipt() { sha256sum "$ROOT/$1/all/done.json" | cut -d' ' -f1; }
stage() {
  python -B -m "experiments.structure.$1" "${@:2}"
  python -B -m "experiments.structure.$1" "${@:2}" --published
  python -B -m "experiments.structure.$1" "${@:2}" --full
  python -B -m "experiments.structure.$1" "${@:2}" --full --published
}
draw=("$FT" "$DATA" "$SERIAL" "$PLAIN" "$PAIRED" "$ROOT" "$TOWER" "$CELLS")
grade=("$ROOT" "$PAIRED" "$REFS")
stage predict_rank_transfer "$ROOT"
stage grade_rank_transfer "${grade[@]}" "$(receipt rank_transfers)"
python -B -m experiments.structure.predict_rank_position "${draw[@]}" --pilot
stage predict_rank_position "${draw[@]}"
stage grade_rank_position "${grade[@]}" "$(receipt rank_position)"
stage grade_rank_donors "${grade[@]}"
stage predict_rank_selector "${draw[@]}"
stage grade_rank_selector "${grade[@]}" "$(receipt rank_selector)"
```

Each archive contains per-design input digests and validation ranks. The full receipts are the SHA-256 hashes of the private `all/done.json` files.

```text
rank_transfers        2b898e33a10d9808aec138e339784c5e5941b402e713256c49ecda7f710df14a
rank_transfer_grade   c7edaca6d0a413e1bf9bc1231f41be21536a99c1cddb3d2f296a859085e87168
rank_position         921c209fed3287fc017e9368b590cefba3d01adb315b6badd09cc05b5a7d502a
rank_position_grade   cc7e6e15962c99da2bc97ebf007ca2ab898053ad91988895d8d359b6fa325c55
rank_donors           fb486dfa9270a2dbc3a46f424ebfd4010b2bcd297b54752e0146f0782a4c00d1
rank_selector         8989538e233e431e64489307936c5c324059964ac0bb593ae4939ccb8c5a341f
rank_selector_grade   f569ef76aa43c15dc40d35d288d37d2856aa4e73dbb83e26c049f2aa71e882cc
```

The public [construction](../experiments/structure/rank_transfer.py), [coverage solver](../experiments/structure/rank_donors.py), [selector](../experiments/structure/rank_selector.py) and aggregate checks can be tested without data access.

```bash
python -B paper/plot_rank_selector.py
python -B -m pytest -p no:cacheprovider -q tests/test_rank_{transfer,position,donors,selector}.py tests/test_rank_{transfer,position,donor,selector}_tables.py tests/test_rank_selector_plot.py
```
