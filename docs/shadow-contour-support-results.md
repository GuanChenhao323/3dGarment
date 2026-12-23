# S78. Exact contour support in candidate assemblies

[Audit definition](shadow-contour-support.md) · [Results](../reports/shadow_contour_support.csv) · [S77 comparison](contact-preference-results.md)

The evaluator used each reference only after all five choices were sealed. It checked each S74 candidate against the reference multigraph and the cyclic boundary key, including free edges and flips. It verified that exactly one representative of every proposed graph remained after merging. The first five counts in each row are disjoint and exhaustive. Available and retained give the corresponding upper bounds before and after merging.

| Target group | No graph | Graph only | Lost in merge | Missed at selection | Selected | Available | Retained |
|---|---:|---:|---:|---:|---:|---:|---:|
| All 500 | 72 | 189 | 1 | 54 | 184 | 239 | 238 |
| 111 unfamiliar contours | 46 | 49 | 0 | 12 | 4 | 16 | 16 |
| 42 unfamiliar graphs | 26 | 9 | 0 | 5 | 2 | 7 | 7 |

Of 54 graph gains, 25 also recovered the correct boundary. Of 43 graph losses, 26 lost a correct boundary. This accounts for the decrease of one exact contour despite eleven additional graph hits. On the full population only one target was lost by retaining the highest-scoring representative of each anonymous graph.

**Only seven of 42 unfamiliar graphs could yield an exact contour with the existing candidates.** Twenty-six lacked the graph, and nine had the graph but lacked the contour. No exact candidate was lost by merging in this subset. A perfect selector with reference access could add five hits to Local's two. The next comparison should vary how candidate boundaries and port order are generated. Keep an equal proposal budget and measure exact support before training another selector.

The original S74 search had already retained only one layout per named graph. This audit cannot locate losses before that stage. Exact discrete contours do not certify dimensions, ease, gathering or physical assembly.

## Reproduction

Use the [S77 archives](contact-preference-results.md#reproduction). Run the evaluator with `--first` and then without a flag for a fresh study. To verify the records and the published aggregate use

```bash
"${cpu[@]}" "$s/shadow_contour_support.py" "$ft" "$star" "$paired" "$refs" --published
```
