# How often were the confused panels selected?

The [nearest-neighbor training rule](panel-extent.md) reached at least one observed confusion on **46 of 58** designs with a positive panel assignment gap. Expanding to three neighbors reached 47. The larger change was within a design. Coverage of every disagreement rose from 24 to 31 designs.

| Old Late group | Designs | Distinct links | Below 0.001 mm | One neighbor | Three neighbors | Prefer witness | Prefer swap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Positive gap | 58 | 169 | 57 | 75 | 103 | 56 | 56 |
| All incomplete | 59 | 171 | 57 | 76 | 105 | 56 | 58 |
| Complete | 118 | 0 | 0 | 0 | 0 | 0 | 0 |

[Protocol](support-coverage.md) · [All counts](../reports/support_coverage.csv)

A link is an unordered pair of reference panels where the initial geometric assignment disagrees with the archived signed witness, counted once per design. The final two columns use only eligible links. None were excluded for transposition symmetry. All 58 positive-gap assignments changed panel connectivity. These comparisons depend on the chosen witness. A pair in a longer permutation need not itself be the cause of the failure.

**Decision.** The predeclared comparison is inconclusive. Neither ordering predominates on the 112 eligible positive-gap links. A wider neighborhood cannot recover the 57 links omitted for nearly identical vertex support. Test whether including the rest of the boundary separates those reference panels. Keep the model comparison and evaluator fixed.

Reproduce with `python -B experiments/structure/support_coverage.py ROOT PAIRED REFS` from b65d58bf with checkout and scripts on PYTHONPATH. The default checks eight cases. Add `--full` to seal all 500 or `--published` to compare the completed archive with the public table. Full receipt `4e80fc9def9fa1d6b5e7bbec1ed6ac1442bb5c4932deaca4a86193aea24c14b5`.
