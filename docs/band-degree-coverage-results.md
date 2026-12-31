# S429 · Separating available panel degrees from image ranking

[Protocol](band-degree-coverage.md) · [Forecasts](../reports/band_profile_scores.csv) · [Paired changes](../reports/band_profile_pairs.csv) · [Decision](../reports/band_profile_gate.csv) · [Ranker](../experiments/structure/band_degree_profiles.py) · [Support check](../experiments/structure/grade_band_degree_profiles.py)

![Training support and ranked recovery on 42 unfamiliar panel graphs](../paper/band_degree_profiles.svg)

We used a fixed image network trained to predict local panel boundaries, stitch partners and their operations. We summed the scores of mask alternatives in probability space for each possible panel degree. A panel degree counts sewn endpoints. One self seam contributes two. The degree histogram is the multiset of these counts across the panels, including zeros for isolated panels. This stage does not choose partners. A correct histogram is necessary for recovering the panel graph.

## Which training decisions can be recombined?

Each of 75 panel slots has a median placement height from the training data. We divided slots into blocks. A block can reuse any distinct vector of slot degrees observed jointly in a training design. No slot may appear twice. Intact uses one block for the garment, Split groups slots above or below 900 mm, and Four also divides at 550 and 1,250 mm. Two random controls permute the same assignments. The independent model permits a different source at every slot. Absent panels are distinct from present panels with zero sewn edges.

To test named support we check each block against its training vocabulary. To allow panel renaming, we remove each possible block histogram from the target multiset and test whether subsequent blocks can consume the remainder. With one slot per block, we solve an assignment to target degrees padded with absences. The degree distributions that survive need not have legal partners.

## How does the image select a candidate?

The fixed network supplies a score for each boundary mask. The score of a named degree vector is the sum of the slot log masses, irrespective of how many training rows support that vector. At each block we retain the four best partial vectors separately for zero, positive odd and positive even endpoint totals. Two partial vectors in a common state admit the same future continuations. A fifth-ranked prefix therefore cannot be needed for a top-four final list. We use lexicographic tie breaking and keep only positive even totals at the end. The [small-instance check](../tests/test_band_degree_profiles.py) tests this against full enumeration including ties.

| Partition | Possible on 42 | In top four on 42 | First on 42 | In top four on 500 | First on 500 |
|---|---:|---:|---:|---:|---:|
| Whole training vectors |6|1|0|412|330|
| Two random blocks |21|2|0|377|325|
| Two height bands |34|11|4|399|325|
| Four random blocks |33|1|0|348|311|
| Four height bands |35|11|5|383|314|
| One block per slot |42|5|4|333|294|

Among 42 unfamiliar graphs, Split covers 26 with the correct panel names and 34 allowing relabeling. Its first four contain 10 correct named vectors and 11 correct histograms. **Eight target histograms are unavailable and 23 are available but missing from the four predictions.** The original Height planner's single legal layout has eight correct histograms. Five of Split's eleven matches are additional to those eight. A four-candidate set has a larger search budget than a single legal output.

Four height bands raise named support from 26 to 30 but lose two existing histogram hits while adding two new ones in the top four. Across 500 images first-choice histogram recovery falls from 325 to 314. Neither requirement for adding the four-band constraint is met. Allowing all independent slots achieves full support but lower top-four recovery. In the hardest 26 cases, Split supports 21 histograms, with two among the top four and none first. Pursuing a larger product of independent choices alone has little support.

All counts are on development images. These are histograms of endpoints before assembly and cannot certify topology, operation recovery or sewability.

## Reproduction

Use the private archives and environment of the [image rival study](image-rival-margin-results.md#reproduction). Use the same reference splits, cached validation channels and full Height checkpoint. The commands read the original training records and never write beside the shared data.

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
inputs=("$FT" "$DATA" "$SERIAL" "$PLAIN" "$PAIRED" "$ROOT" "$TOWER" "$CELLS")
for f in "" "--published" "--full" "--full --published"; do
  python -B -m experiments.structure.band_degree_profiles "${inputs[@]}" $f
done
for f in "" "--published" "--full" "--full --published"; do
  python -B -m experiments.structure.grade_band_degree_profiles "$ROOT" "$PAIRED" $f
done
python -B paper/plot_band_degree_profiles.py
python -B -m pytest -p no:cacheprovider -q tests/test_band_degree_profiles.py tests/test_band_profile_tables.py
```

Both first-eight checks and both full replays reproduced their respective digests. The full SHA-256 receipts are

```text
band_degree_profiles        f652a5fe5c1a0d569a01aa3b197803ec73ce808dea53f84b5be466526ef0d729
grade_band_degree_profiles  ac621711a600c047c5415638167b5ccc3ed9f879fc2a5aff7310d73a0c3b5a89
```
