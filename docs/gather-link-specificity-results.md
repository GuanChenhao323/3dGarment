# S442. Only one outcome depends on link choice after preserving panel adjacency

[Protocol](gather-link-specificity.md) · [Counts](../reports/gather_link_specificity.csv) · [Exact distributions](../reports/gather_link_distribution.csv)

In [S441](gather-star-links-results.md), 14 designs contained at least one learned link among the 152 with correct directions and full geometric correspondence. Supplying 28 root ratios and copying them fixed 53 child stitches and harmed none. Total command passes rose from 97 to 109. We conditioned on those same supplied values, the predicted root positions and the number of child pairs assigned to each root. Child stitches within a directed panel pair stayed together. Only assignments within one garment could change.

| Competitors | Designs with alternatives | Pass depends on assignment | Always pass | Never pass | Mean passes | Observed | Probability of at least 109 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Same root capacities | 14 | 5 | 104 | 43 | 106.5 | 109 | 1/32 |
| Also preserve panel adjacency | 2 | 1 | 108 | 43 | 108.5 | 109 | 1/2 |

Panel adjacency means that a child pair shares at least one panel with its assigned root pair. In the second row each child retains the yes or no answer from the original assignment. This conditioning retains some information from the learned links. It cannot demonstrate that an autonomous adjacency heuristic would recover those links. It isolates the effect of choosing among otherwise equivalent assignments. Twelve of the 14 designs have no alternatives in this comparison. Only one of the two remaining designs is informative about assignment quality.

For each garment we add child pairs one at a time and count assignments by the remaining capacity vector. We repeat the count allowing only assignments that pass every stitch in that child. Root and singleton errors are checked separately. The ratio of the two counts gives the chance of a complete pass under uniform reassignment. Exact convolution gives the distribution across the 152 designs. The other 348 designs lack the necessary correspondence or direction, so total counts carry over to all 500. The probabilities describe a conditional reassignment exercise. They are not confirmatory significance tests.

Under the adjacency restriction the mean gap is half a design and one outcome is sensitive. Neither meets the thresholds of two and five. We close this branch. The observations support the value of supplied measurements and provide little evidence about learned assignment beyond these controls. The blind image result remains unchanged.

## Reproduction

Continue from [S441](gather-star-links-results.md#reproduction), using the same private archive. No new prediction or reference download is required.

```bash
run_stage experiments.structure.gather_link_specificity "$ROOT"
python -B -m pytest -q -p no:cacheprovider tests/test_gather_link_specificity.py tests/test_gather_link_specificity_tables.py
```

Protocol afd49bf7, code ad3c0a86, public tables 1a1c9893. Full receipt `34b4f0335d95982e5c91b9ddc48509ae3f70f98f17019bfdb1cebd713898fd4e`.
