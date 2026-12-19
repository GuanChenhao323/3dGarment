# Can a single scale describe an unfamiliar sewing program?

[Structure protocol](typed-vocabulary-limit.md) · [Observed amounts](dictionary-amount-support.md) · [Compact menus](compact-command-bank.md) · [Quantized scales](shared-dictionary-scale.md)

On 42 images whose panel multigraphs never occurred in training, a search with access to the correct answers could express all 42 ordered sewing structures, 39 directed role programs, but only **three** complete programs with the original median amounts. One continuous scale per varying bundle raised the last count to **34**. Allowing every changing position its own continuous value within the same training range did not add a single design. These are upper bounds on what can be selected from the specified representation, before generating any coordinates.

![Reference-assisted program coverage on new graphs and the full development set](../paper/dictionary_scale.svg)

## What was allowed to vary?

The [Typed planner](typed-links-results.md) has 3,050 structural options across 277 groups. A panel option chooses a mask of occupied edges. A bundle option chooses the links between two panel slots, possibly the same slot. The training set supplies 3,207 nonempty combinations of structural option and directed operation vector, with 181,942 training occurrences. Each vector states the operation, side and, for gathers, whether the amount is at the 1.1 minimum. The original numerical prediction is the componentwise median in log space for each combination. A panel or bundle can be absent. We may freely combine local options while respecting masks, pointers and stream length. Named slots and the finite vocabulary limit this diagnostic.

Identity keeps the original names, indices and free edges. Exact allows panel renaming and cyclic rotation. Sewn also ignores free edges during comparison. Matching a panel requires a single rotation and a single destination for all its links. An unused panel does not disappear. Reflections are excluded. Our [search](../scripts/ordered_dictionary.py) enumerates candidate mask and rotation states per target panel. Each target panel pair induces a binary constraint on their states. A self seam uses the same state at both ends. A tuple of states is allowed at a given level if there is a **single** vector on the corresponding pair that satisfies all the required assignments and that level of agreement. This keeps the permutation of parallel links consistent.

Propagation discards states without a compatible neighbor. It also removes slots already forced at a different panel. Branching on a smallest remaining domain enumerates the rest. Every valid plan induces such states. Conversely, an assignment of distinct slots with compatible bundle choices covers the entire mask at every panel. Each pair uses its own dictionary entry and no other pair can reuse those endpoints. Absent slots and unneeded pairs take their empty choice. The stream budget is 320 actions and the number of target seams never exceeded the 128 live-pointer bound. We compiled every new witness and checked it with the [independent ordered program evaluator](../scripts/audit_ordered_instructions.py). There were no unresolved searches. A separate test exhaustively decodes small dictionaries with loops, parallel seams, reordering and an isolated panel.

| Designs and mapping | Structure | Type | Donor | Median | Open* |
|---|---:|---:|---:|---:|---:|
| All 500, Identity | 495 | 488 | 486 | 171 | 129 |
| All 500, Exact | 496 | 489 | 489 | 173 | 129 |
| All 500, Sewn | 499 | 494 | 493 | 180 | 142 |
| New graphs 42, Identity | 40 | 36 | 36 | 3 | 0 |
| New graphs 42, Exact | 40 | 36 | 36 | 3 | 0 |
| New graphs 42, Sewn | 42 | 39 | 39 | 3 | 1 |

\*Open permits the reference to choose any plan from the [existing menus](within-roster-results.md) and either of the two archived readers on that plan. The other columns allow every consistent combination in the full vocabulary. Each column has its own witness. [All stages and subsets](../reports/typed_vocabulary_limit.csv).

## Where the numbers were lost

We rebuilt training occurrences for each structural and role class and checked all class counts and medians against the original fit. Vector adds the possible numerical vectors from actual training occurrences, maintaining a common row within each bundle. Slot also allows the values at each position to come from different occurrences. Range allows interpolation independently within each position's training extrema. Each setting retains everything available to its left in the table. A number must agree with the target on the independent receiver within 3 mm. For ease this checks the upper limit.

| Subset and mapping | Median | Vector | Slot | Range |
|---|---:|---:|---:|---:|
| All 500, Exact | 173 | 441 | 441 | 473 |
| All 500, Sewn | 180 | 462 | 462 | 479 |
| Unfamiliar contours 111, Exact | 17 | 82 | 82 | 96 |
| Unfamiliar contours 111, Sewn | 17 | 86 | 86 | 97 |
| New graphs 42, Exact | 3 | 29 | 29 | 33 |
| New graphs 42, Sewn | 3 | 30 | 30 | 34 |

[Full numerical support table](../reports/typed_dictionary_numbers.csv). A vector can come from a different training garment on every bundle. No single training design has to have the target topology. The operative restriction here was losing variation inside a role class. Independently recombining different observed numbers at different positions did not improve support. A richer pool still leaves target combinations outside the training ranges.

## Reducing the number of choices

Cover always starts with the median and adds a training vector maximizing the number of previously uncovered training occurrences whose **entire** bundle is within tolerance. Popular selects by total hits without discounting previously covered cases. At width eight both have 10,203 choices summed across the 3,207 classes. Cover reaches 166,729 training occurrences against 151,490 for Popular. On the 500 development designs under Exact, the corresponding upper bounds are 262 and 215 (50 gains, three losses). Each menu admits a complete program on just six of the 42 unfamiliar graphs under Sewn. The additional coverage falls far short of the registered 80% target. [Training evidence](../reports/compact_command_training.csv) · [Capacity by budget](../reports/compact_command_capacity.csv).

The second compression uses a numerical property previously [observed in the training set](typed-capacity-results.md). In 1,361 classes at least one position varies. In the 331 with multiple varying positions, all varying positions share a common log amount on every training occurrence. We verified this again from the original observations. This empirical regularity need not hold in a different drafting system.

Write the common positive scale as p. A gather takes ratio p and ease takes allowance p − 1. For target scale t and receiver length R, an admissible estimate obeys R |p/t − 1| ≤ 3. Intersect these intervals over the changing positions and with the class's training range. Check all constant positions separately. Each feasible value gives a concrete numerical vector, which is recompiled and graded. The range, median and role vector are side information supplied by the dictionary.

For log-uniform cells with positive endpoints a and b, the maximum relative error of a representative p in a cell occurs at an endpoint. Equalizing p/a − 1 and 1 − p/b gives p = 2ab/(a+b). A three-bit menu contains the median and seven such representatives. Five bits retain those eight and add another 24 from a finer partition. This cost is **per varying bundle** after selecting its class. It excludes the structure, class identity and dictionary.

| Designs and mapping | Median | 3 bits | 5 bits | Shared continuous | 5-bit gains / losses against Vector |
|---|---:|---:|---:|---:|---:|
| All 500, Exact | 173 | 258 | 435 | 473 | 23 / 29 |
| All 500, Sewn | 180 | 295 | 450 | 479 | 11 / 23 |
| Unfamiliar contours 111, Exact | 17 | 25 | 80 | 96 | 8 / 10 |
| Unfamiliar contours 111, Sewn | 17 | 34 | 83 | 97 | 5 / 8 |
| New graphs 42, Exact | 3 | 4 | 26 | 33 | 2 / 5 |
| New graphs 42, Sewn | 3 | 6 | 28 | 34 | 2 / 4 |

[Design overlap and all results](../reports/dictionary_scale.csv). The five-bit menu clears the registered threshold on counts. Even counting only programs common to both menus beyond Median, the fractions are (412−173)/(441−173) = 89.2% on all Exact and (26−3)/(30−3) = 85.2% on novel Sewn. Each policy can pick a different alignment. The equality of Shared and Range is observed on this cohort. It is not a general theorem about multiple eased or gathered seams.

**Decision.** The five-bit menu merits a blind prediction test. The numbers above cannot show that an image supplies the missing information. The [cross-stitch weighting experiment](conditional-stitch-lengths-results.md) on the two 8B drawing sources recovered no new complete programs at 3 mm. The [prior continuous regressor](typed-capacity-results.md) was also insufficient on generated plans. A new predictor has to outperform matched controls on autonomous outputs before any claim about verification, novelty or usable garments.

The [subsequent blind comparison](scale-reader-results.md) failed its development screen. Uniform training weights recovered two more complete programs across three repetitions than image-weighted selection from the five-bit menu.

## Reproduction

Use the [Typed data and fit](typed-links-results.md#replay) with the [archived Open comparison](within-roster-results.md#reproduction), in the server environment with one CPU thread. The Typed and Open studies must be intact. The private archives keep all witness assignments, training indices, scores and rejection information. Ranks 001–008 and 113–120 precede the full 001–500. The new fitting step uses only training observations. Each table is generated from the private per-design archives or the training bank.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
py="$HOME/venvs/sewable/bin/python"
refs="$HOME/sim_outputs/sft/freeze_v2_len/sft.val.jsonl"
star="$HOME/sim_outputs/anonymous_e786812/boundary_projected_99f89d8a/conditional_131e9c7c"
paired="$HOME/sim_outputs/stitch_program_0f9e492/paired"
data="$HOME/sim_outputs/visual_a15c70a/frozen_e127656/project_6eb8869/full/data"
cpu=(nice -n19 "$py" -B)
twice() {
  "${cpu[@]}" "$@" --first
  "${cpu[@]}" "$@"
}
twice scripts/audit_dictionary_limit.py "$star" "$paired" "$refs"
twice scripts/audit_dictionary_numbers.py "$data" "$star" "$paired" "$refs"
"${cpu[@]}" scripts/fit_compact_commands.py "$data" "$paired" "$star"
twice scripts/grade_compact_commands.py "$star" "$paired" "$refs"
twice scripts/audit_dictionary_scale.py "$data" "$star" "$paired" "$refs"
```

For completed studies repeat each audit or grade once with `--published` in place of the two passes, and repeat the fitting command with `--replay`. Regenerate the figure with `python -B scripts/plot_dictionary_scale.py`. The [daily record](../reports/daily/2026-12-20.md) pins commits and archive digests.
