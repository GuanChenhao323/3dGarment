# How stable is the initial panel assignment?

We replayed all 177 exact signed structures from [Late](timing-assignment-results.md). The predictions, target geometry, independent declarations and sample counts stayed fixed. Each reference panel's boundary samples started at the same fraction of that panel's own sampling interval. The zero shift reproduced every original panel permutation.

[Protocol](sampling-phase.md) · [Per-shift counts](../reports/sampling_phase.csv) · [Changes across four shifts](../reports/sampling_stability.csv)

A permutation change means at least one generated panel received a different reference panel. Compatibility requires the entire multigraph of panels and stitch multiplicities to agree. This precedes edge matching and instruction checks. It gives no credit for a successful solve. The near-coincident group uses the [19 previously identified designs](support-collision-results.md). The original 118 complete assignments and the single edge-level miss had compatible panel graphs at baseline.

| Reference shift | Changed assignments | Compatible graphs | Gains | Losses |
| --- | ---: | ---: | ---: | ---: |
| Original | 0 | 119 | 0 | 0 |
| Quarter interval | 29 | 121 | 4 | 2 |
| Half interval | 32 | 118 | 3 | 4 |
| Three quarters | 31 | 116 | 3 | 6 |

Across the four settings, 39 of 177 designs changed assignment. Only 15 changed graph compatibility. The shift affected all 19 near-coincident designs, including 18 with a direct change between previously identified panel pairs. Just five of the 19 reached compatibility at any shift. The remaining 14 retained graph conflicts throughout. Four of the other 39 positive-gap designs changed compatibility, as did the isolated miss and five of 118 initially complete designs.

**Decision.** This meets the second diagnostic condition. Assignment sensitivity alone cannot account for most graph failures in the selected group. Check whether multiple panel exchanges jointly preserve the same graph errors or whether particular incorrect connections persist. Keep the original evaluator. A direction of change inferred from only the initial failures would omit losses on other designs.

All variants are diagnostics. The groups were selected from the unshifted assignment. No shift is chosen per garment and no official result is replaced.

Use `python -B experiments/structure/sampling_phase.py ROOT PAIRED REFS` from df5b43f6 with the checkout and scripts on PYTHONPATH. Run the eight-case pilot first and append `--full` for all 500. Use `--published` for a full comparison to the public tables. Full receipt `e9f132d65a75d05d0f87e8e8cb6ddd2bf4051135f43349658c86a4f5aff9f548`.
