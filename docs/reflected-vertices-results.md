# S472–474. Reflection between generated panels

## Do learned links improve the drawing?

[Protocol](reflected-vertices.md) · [Scores](../reports/reflected_scores.csv) · [Paired comparisons](../reports/reflected_pairs.csv) · [Link audit](../reports/reflected_links.csv) · [Changes](../reports/reflected_changes.csv) · [Decision](../reports/reflected_gate.csv)

The paired training subset contained 31,256 vertical links on 10,000 designs, of which 31,234 met the 0.5 mm centered vertex check. The minimum support and frequency criteria retained 29 combinations of two slots and a common vertex count. The first 128 records of the source included ten selected examples with 28 links. An initial extraction stopped on surplus equal-length declarations. The corrected extractor reconciled 2,954 such declarations against the existing exclusions and checked identity and geometry before fitting.

On the 500 development images, learned reflection and the count-matched nearest control each selected 790 pairs on 283 drawings. Their sets shared 586 pairs and differed on 112 drawings. Learned skipped 157 candidates involving circular arcs. The 10 mm per-vertex L1 cap was active for 429 learned and 412 nearest pairs. This is additional drawing motion before any seam projection.

| Raw drawing | Complete | Gains / losses | Complete instructions | Cut failures | Matched stitches | Above 3 mm | Mean IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Coupled | 196 | — | 96 | 87 | 10,007 | 1,363 | .743590 | .762581 |
| Learned | 197 | 2 / 1 | 96 | 83 | 10,096 | 1,948 | .744481 | .766125 |
| Nearest | 198 | 3 / 1 | 96 | 82 | 10,093 | 1,937 | .744551 | .766572 |

Every drawing was returned. Complete assignment changed by +0.20 percentage points for Learned (paired 95% interval −0.43 to +0.95) and +0.40 for Nearest (−0.38 to +1.25), resampling 325 contour groups. Both changed the population of matched stitches. The over-tolerance counts compare each drawing to its own transferred targets. They cannot identify exactly which stitches broke. Each method gained and lost one complete instruction set. Complete assignment remained 10/111 on unfamiliar contours and 1/42 on unfamiliar graphs.

The reference programs declared 1,384 links. Under the predicted names Learned hit 724/790, compared with 577/790 for Nearest. Under the **original** geometric transfer the corresponding counts were 483 and 474. Unmapped pairs count as misses among proposals. This audit holds the raw transfer fixed, while the drawing scores above recompute it. Both methods gained complete assignments only among the 178 designs with at least one selected endpoint whose transfers disagreed. Each lost one elsewhere. Neither met the criteria for projection. Do not infer downstream Joint success from raw fidelity.

## Are there free positions to repair by reflection?

[Protocol](reflected-stitches.md) · [Internal consistency](../reports/reflected_stitch_laws.csv) · [Ordered programs](../reports/reflected_stitch_scores.csv) · [Edits](../reports/reflected_stitch_edits.csv) · [Decision](../reports/reflected_stitch_gate.csv)

This test reads the unchanged predicted Height plan, including panels with arcs. A reflected vertex j maps to −j and an edge j to n−1−j. Reversing both edges preserves the stitch flip. The donor follows the operand if sorting changes the order.

| Source | Stitches | Both panels linked | Self-maps | Distinct | Partner | Same flip | Same kind | Same donor if applicable | Same value |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference | 14,266 | 6,936 | 886 | 6,050 | 6,050 | 6,050 | 6,050 | 6,050 | 6,050 |
| Height | 14,004 | 3,341 | 599 | 2,742 | 2,732 | 2,730 | 2,674 | 2,672 | 2,384 |

Counts to the right of Distinct are cumulative, with amounts compared to within 1e−6. Each complete pair appears in both directions. Thus 3,025 unordered pairs of distinct reference stitches obeyed this law, including 430 on unfamiliar graphs. This is an internal property of the source programs on the eligible subset. It does not validate predicted correspondences or imply bilateral symmetry in unrestricted designs.

Height predicted 947 links on 335 designs. All ten missing partners involved occupied endpoints on eight designs. Add and Drop had zero eligible edits. Exchange abstained on eight designs and changed 102. No ordered outcome changed on any design. Ignoring free edge positions gave 323 signed orders, 211 with correct kinds, 201 with correct donor and 119 within numerical tolerance. Keeping free positions gave 195, 134, 129 and 78. On the 42 unfamiliar graphs, only six had the correct signed sewing order and none passed type. No intervention qualified for a drawing test.

## Can sharing a command fix an entire design?

[Protocol](reflected-consensus.md) · [Support](../reports/reflected_consensus_support.csv) · [Independent comparisons](../reports/reflected_consensus_scores.csv) · [Decision](../reports/reflected_consensus_gate.csv)

There were 1,365 distinct pairs with equal flip flags. Of the 173 disagreements, 144 differed only in value, 28 differed in kind and one differed in donor within the same kind. These occurred on 102 designs. Of these designs, 43 already had the correct signed sewing order. On the 42 unfamiliar graphs the corresponding numbers were 21 and two.

| Choice | Designs changed | Correct type | Correct direction | Full | Full with free positions |
|---|---:|---:|---:|---:|---:|
| Original | 0 | 211 | 201 | 119 | 78 |
| First | 102 | 212 | 202 | 119 | 78 |
| Second | 102 | 211 | 201 | 119 | 78 |
| Midpoint | 89 | 211 | 201 | 119 | 78 |
| Confidence | 102 | 212 | 202 | 119 | 78 |
| Reference-assisted upper bound | — | 213 | 203 | 119 | 78 |

The first three score columns omit free edge positions. Confidence used the image model's probability for the original bundle on each side. There were no ties. When retaining free edge positions, only Confidence added a correctly directed design (130 vs 129) among blind policies. No method gained or lost a complete numerical program under either correspondence.

The last row permits separate choices per pair and measures the best **whole-program** score separately under each correspondence. All searches were below the cutoff, with at most 1,024 candidate combinations per design. Incorrect sewing order rules out a numerical pass for every choice on fixed operands. Even using reference answers, the bound added only two directed programs and no numerical passes. On unfamiliar graphs it added one directed program and still left zero numerical passes. Close this menu of post-generation edits. The bound does not cover new amounts, new pairings or joint generation of both sides.

## Reproduction

Use the private inputs and single-thread [environment](band-degree-totals-results.md#reproduction), the [Coupled outputs](count-conditioned-drawings-results.md#reproduction), [Height probabilities](bundle-success-results.md) and the [run_stage function](repeated-presence-results.md#reproduction). On the research server use ROOT for the conditional study, PAIRED for its paired training directory and REFS for the evaluation file. Each stage runs its pilot, pilot verification, full population and published verification. Keep records in the private output directory. No external dataset is needed.

```bash
run_stage experiments.structure.fit_reflection "$ROOT" "$PAIRED" "${REFS%/*}/sft.train.jsonl"
run_stage experiments.structure.reflected_vertices "$ROOT"
run_stage experiments.structure.screen_reflected_vertices "$ROOT" "$PAIRED" "$REFS"
run_stage experiments.structure.reflected_stitches "$ROOT"
run_stage experiments.structure.grade_reflected_stitches "$ROOT" "$PAIRED" "$REFS"
run_stage experiments.structure.reflected_consensus "$ROOT"
run_stage experiments.structure.grade_reflected_consensus "$ROOT" "$PAIRED" "$REFS"
python -B -m pytest -q -p no:cacheprovider tests/test_fit_reflection.py tests/test*reflected*.py
```

| Study | Protocol | Generation | Grading | Tables |
|---|---|---|---|---|
| S472 | 35e9ad51 | a5181e80 and 193a991d | 9b405ae8 | 6c2b644e |
| S473 | 09be3c75 | b11c6e64 | 4a79f4e5 | cd72e61a |
| S474 | d440fc2c | ac52b0a5 | acb36362 | 2dd06321 |

Full training cache, followed by prediction and grading receipts in study order.

```text
fit_reflection de827970f2f42a290885bd0f69971c0a4ddc6201a0f436bc27a38fc539b85744
reflected_vertices 0d2f4711753124bccb370b987de1246f4a809525882f778bc9712f4787960ab3
reflected_screen fa02c59fe45434edf245d7a7497d35159bc3342a7255719394ee70ffd1ffe400
reflected_stitches dcc9c0f5eff53af575b7a1fa0e774d59d6fc451d334c1e0db10d121ff88b372e
reflected_stitch_grade b3a792738335c3d2ec5e64ce829ced687e5d493a52fbddff5238c84b11f75856
reflected_consensus 7a256465efb43ef3da5c627b0b58676e6f30ae2b156bb71e20c571b8ed44970b
reflected_consensus_grade 6f9ad901762740e72cd692a495fa00f1d999fc26e5784a103a944bbec321d81c
```
