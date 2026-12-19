# Does completing a partial program help the image generator?

[Training and blind protocol](masked-plans.md) · [Counts](../reports/masked_plans.csv) · [Paired effects](../reports/masked_effects.csv) · [Hint test](masked-hint-support.md) · [Family decomposition](masked-families.md)

**Keep the original planner.** The new model recovered more ordered structures after a second pass. The advantage disappeared when checking the operation on every stitch. Only four designs became complete and three regressed. None of the 42 designs with an unfamiliar panel multigraph passed the full test.

## Two autonomous passes

The [training procedure](../scripts/train_masked_plans.py) uses partial programs on half the rows in expectation. Each observed slot contributes one embedding. The other rows use the image alone. All three fits share initialization, masking schedule and 18 training epochs over 10,000 examples. Typed learns the real operations. Shuffled sees the same distribution within every structural choice but breaks the association with the image. Marginal learns only structure and uses each selected option's training mode to report instructions. Original is the archived seed-1212 Typed baseline without the additional context pathway.

In the [first pass](../scripts/predict_masked_plans.py) the model sees only the image. It predicts a set of panel boundaries and links with an exact-cover solver. The most confident half of active and inactive choices separately supply context for a second pass. Our approach borrows the idea of confidence-based masking from [MaskGIT's decoder](https://github.com/google-research/maskgit/blob/main/maskgit/libml/parallel_decode.py#L714-L774). Here a slot refers to a whole panel mask or a set of paired stitches and operations. We rank selected choices deterministically and solve again over all slots, using first-pass scores at the visible slots. A visible choice can change in the second solution.

| Fit and pass | Multigraph | Sewn order and flips | Also type | Also donor | Also amount | Exact boundary structure |
|---|---:|---:|---:|---:|---:|---:|
| Original | 308 | 296 | 212 | 199 | 113 | 180 |
| Typed first | 314 | 303 | 210 | 195 | 109 | 186 |
| Typed second | 319 | 308 | 206 | 194 | 110 | 185 |
| Shuffled first | 312 | 302 | 131 | 122 | 94 | 182 |
| Shuffled second | 314 | 302 | 148 | 134 | 103 | 183 |
| Marginal first | 325 | 314 | 170 | 160 | 106 | 188 |
| Marginal second | 311 | 304 | 172 | 159 | 105 | 185 |

Each row covers the same 500 development images, with no rejections. The [grader](../scripts/grade_masked_plans.py) allows panel renaming and cyclic shifts. The columns through amount are cumulative, ignoring free edges and checking commands at 3 mm. The last column is a separate structural check including free edges. None of the columns tests coordinates, cutting or drape.

Typed changed 184 discrete plans and changed only the operation outputs on another 67. It gained 20 and lost 15 designs on sewn order, then gained 13 and lost 17 on the combined order and type check. Its change in complete programs was +0.2 percentage points against its first pass (95% paired image interval −0.8 to +1.2) and −0.6 points against Original (−2.2 to +1.0). Against Original, seven gained and ten lost. The 325-group contour bootstrap also spans zero. Shuffled and Marginal finished seven and five designs below second-pass Typed. These comparisons involve one training seed on a reused development set.

On the 111 unfamiliar contours, Typed recovered two complete programs on the first pass and three on the second. On the 42 unfamiliar multigraphs, the second pass changed 26 structures and a further eight instruction sets. The same count of three designs passed sewn order in each pass. Neither pass recovered all operation types on any of the 42. Both promotion conditions failed.

## Which hints still allow a correct answer?

We separately ask whether a planner with access to the reference could finish the program while respecting **every** hint. These restrictions are stronger than in autonomous inference. We repeated the [full dictionary search](ordered-dictionary-results.md) with [mandatory slots and reserved ports](../scripts/audit_masked_hints.py). Each required link forces both incident panels to be present and every required port to be occupied. No other link may consume those ports. An isolated required panel must appear even if no seam uses it. Each witness was compiled and independently checked. Exhaustive tests on a small dictionary cover self joins, isolated panels, parallel seams, different vectors and absences.

| Fixed first-pass choices on 42 | Ordered structure | Also type | Also donor | Also median amount |
|---|---:|---:|---:|---:|
| None | 42 | 39 | 39 | 3 |
| Visible absences | 42 | 39 | 39 | 3 |
| Also active structure | 18 | 16 | 16 | 3 |
| Also visible operations | 18 | 11 | 11 | 2 |

[All strata](../reports/masked_support.csv). On all 500, directed compatibility fell from 493 to 491, then 377 and 357. Fixing the confident positive choices is costly even before asking how accurately a model fills the remaining slots. No search reached its node limit.

## Separating panel masks from link choices

The [exploratory decomposition](../scripts/audit_hint_families.py) keeps visible absences fixed. It starts with the 39 novel designs that can still recover every directed operation, ignoring amounts. Releasing a panel mask leaves its number of edges and which edges are sewn open to the search. Retaining a link still requires its incident panels and the ports it uses.

| Among those 39 designs | Structural links | Links with operation vectors |
|---|---:|---:|
| Both families can be fixed together | 16 | 11 |
| Fixing masks alone rules out the target, links alone allow it | 3 | 2 |
| Fixing links alone rules out the target, masks alone allow it | 4 | 9 |
| Either family alone rules out the target | 16 | 17 |
| Each alone allows the target but their combination rules it out | 0 | 0 |

[Complete partition](../reports/masked_families.csv). With just panel masks fixed, 20 designs remain feasible. With just structural links, 19 remain. Including operations on the links reduces this to 13. The one-design difference between 20 and 19 is small and reverses on the full cohort (397 versus 404). The more consistent result is overlap. Of the 23 designs lost when fixing both structural families, 16 are already excluded by **either family individually**. On all 500 this intersection accounts for 67 of 114 lost designs. This does not establish that the two errors have a shared physical cause. Every search resolved.

**Decision.** Keep both families revisable. A follow-up should test whether the model can jointly replace a panel and its incident bundles while leaving distant decisions intact. The stronger ablation would remove the same number of randomly selected choices. The comparison must use autonomous plans, since the reference search only determines compatibility.

## Reproduction

Use the [archived projected Typed inputs](typed-links-results.md#replay), [interval grades](interval-neighborhood-results.md) and [full dictionary search](ordered-dictionary-results.md#reproduction). The following commands inherit the CPU environment, paths and `twice` shell function in the dictionary instructions. They assume a fresh output location for the new studies under the existing private root.

```bash
base="$HOME/sim_outputs/visual_a15c70a/frozen_e127656"
args=("$base/project_6eb8869/full/features" "$data" "$base/project_6eb8869/full/fit" "$base/plain_fb1ddfe/full/fit" "$star")
twice scripts/train_masked_plans.py "${args[@]:0:4}" "$paired" "$star"
twice scripts/predict_masked_plans.py "${args[@]}"
twice scripts/grade_masked_plans.py "$star" "$paired" "$refs"
twice scripts/audit_masked_hints.py "$star" "$paired" "$refs"
twice scripts/audit_hint_families.py "$star" "$paired" "$refs"
```

Train on the 128-example pilot before the full training set. Generation uses eight-image batches so ranks 001–008 and 113–120 reproduce identically in the 500-image run. Each scoring step checks the full upstream archive before reading references. To replay an existing study, keep the trained weights, replace each remaining `twice` with `"${cpu[@]}"` and append `--published`. See the [dated record](../reports/daily/2026-12-20.md) for the study digests. Training observations, predictions, weights, assignments and per-design records stay on the server.
